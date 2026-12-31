'''
Keep round-1 results on disk instead of in memory, for very deep tiles.

Each round-1 result costs about 12 MB of RAM and all of them must survive
until round 2, so a pole tile with 200,000 exposures cannot fit on a node.
SpilledList behaves like the usual list of results, but stores them as
pickles in a temporary directory. Pickling is exact, so the coadd is
unchanged. Results are packed into ~256 MB chunk files rather than one file
each, to keep the file count (inode quota) low; a chunk is deleted once all
of its results have been consumed.

Spilling only lowers memory when round 2 runs serially (the default, and with
--threads1 alone). The parallel round 2 of --threads cannot be used anyway:
it stops with an error (maskiter is never defined), an existing bug in main.

$UNWISE_SPILL_DIR: where to write (default $SCRATCH). Must not be /tmp on
                   Perlmutter, which is itself in RAM.
'''
import os
import pickle
import tempfile

# Spill when a tile has more exposures than this (about 240 GB of results).
SPILL_THRESHOLD = 20000
CHUNK_BYTES = 256 * 1024 * 1024


def should_spill(nframes):
    return nframes > SPILL_THRESHOLD


class SpilledList(object):
    '''
    List of round-1 results (or None) stored on disk.

    Reading an entry returns a fresh copy: to keep a change made to it,
    assign it back (rimgs[i] = rr).
    '''
    def __init__(self):
        root = os.environ.get('UNWISE_SPILL_DIR') or os.environ.get('SCRATCH')
        if not root:
            raise RuntimeError('Set UNWISE_SPILL_DIR (or SCRATCH) to a '
                               'directory on real storage, not /tmp')
        # deleted by close(), or automatically when the program exits
        self._tmp = tempfile.TemporaryDirectory(prefix='unwise-r1-', dir=root)
        self.dir = self._tmp.name
        self._entries = []  # (chunk, offset, length) per entry, or None
        self._live = []     # number of entries still stored in each chunk
        self._wf = None     # chunk file being appended to (the last chunk)
        self._rc = self._rf = None  # chunk number and file open for reading

    def _path(self, c):
        return os.path.join(self.dir, '%06d.pkl' % c)

    def _write(self, obj):
        if obj is None:
            return None
        if self._wf is None or self._wf.tell() >= CHUNK_BYTES:
            if self._wf is not None:
                self._wf.close()
            self._live.append(0)
            self._wf = open(self._path(len(self._live) - 1), 'wb')
        c = len(self._live) - 1
        off = self._wf.tell()
        pickle.dump(obj, self._wf, protocol=pickle.HIGHEST_PROTOCOL)
        self._live[c] += 1
        return (c, off, self._wf.tell() - off)

    def _read(self, e):
        if e is None:
            return None
        c, off, n = e
        if self._wf is not None and c == len(self._live) - 1:
            self._wf.flush()
        if self._rc != c:
            if self._rf is not None:
                self._rf.close()
            self._rc, self._rf = c, open(self._path(c), 'rb')
        self._rf.seek(off)
        return pickle.loads(self._rf.read(n))

    def _drop(self, e):
        if e is None:
            return
        c = e[0]
        self._live[c] -= 1
        if self._live[c] > 0:
            return
        if self._wf is not None and c == len(self._live) - 1:
            self._wf.close()
            self._wf = None
        if self._rc == c:
            self._rf.close()
            self._rc = self._rf = None
        os.remove(self._path(c))

    def __len__(self):
        return len(self._entries)

    def __iter__(self):
        for e in self._entries:
            yield self._read(e)

    def append(self, obj):
        self._entries.append(self._write(obj))

    def __setitem__(self, i, obj):
        old = self._entries[i]
        self._entries[i] = self._write(obj)
        self._drop(old)

    def pop(self, i=-1):
        e = self._entries.pop(i)
        obj = self._read(e)
        self._drop(e)
        return obj

    def close(self):
        for f in (self._wf, self._rf):
            if f is not None:
                f.close()
        self._wf = self._rf = None
        self._tmp.cleanup()
