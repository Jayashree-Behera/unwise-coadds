'''Keep round-1 results on disk instead of in memory.

Round 1 produces one resampled image per exposure and every one of them has
to survive until round 2 consumes it. Measured on 1869p121, that is where
the memory goes: PHASE_round1 builds up 41.2 GB and the run peaks at
47.6 GB during warp recovery. The cost scales with the number of exposures,
so a typical 4,000-exposure tile fits comfortably while a pole field of
200,000 would need roughly 1.5 TB and cannot run at all.

This stores each round-1 result as a pickle on a fast filesystem and loads
it back on demand, so the resident set holds the coadd planes plus the few
results actually in flight rather than all of them at once. Values are
unchanged: the same objects are already pickled to return them from the
worker processes, and pickling a numpy array round-trips it exactly, so a
spilled run produces bit-identical output.

Spilling trades memory for I/O -- each result is written once and read back
two or three times -- so it is off by default and switches on only when the
exposure count makes it worthwhile. UNWISE_SPILL_THRESHOLD sets that count
(default 60000) and UNWISE_SPILL=0/1 forces it off or on.

The spill directory must be on real storage. Perlmutter compute nodes are
diskless, so /tmp, $TMPDIR and /dev/shm are all tmpfs, and spilling there
would keep every result in RAM while pretending otherwise. $SCRATCH is
preferred and RAM-backed candidates are skipped; UNWISE_SPILL_DIR overrides.
'''
from __future__ import print_function

import atexit
import errno
import os
import pickle
import shutil
import tempfile

# Two different per-exposure sizes, because they measure different things
# and conflating them sets the threshold wrong by a factor of four.
#
# What a held result costs in RAM: round 1 added 41.2 GB across ~3,400
# exposures on 1869p121. That is the figure the spill threshold must use,
# since allocator overhead and worker copies are real memory the OOM killer
# counts.
BYTES_PER_FRAME = 12 * 1024 * 1024

# What a result costs on disk: measured directly at 9.0 GB for 2,974
# exposures on 1497p015, about 3.1 MB each -- a pickled float32 array is
# close to its raw bytes, with none of the in-memory overhead. Rounded up
# for fields whose frames overlap the coadd more.
BYTES_PER_FRAME_DISK = 4 * 1024 * 1024

# Only used when the available memory cannot be determined. A 500 GB node
# cannot hold round 1 for much beyond this, so it is deliberately far below
# the exposure counts that make spilling necessary in the first place.
DEFAULT_THRESHOLD = 20000

# Filesystems that live in RAM. Spilling to one of these is worse than not
# spilling at all: the data stays resident and is paid for twice, once in
# the page cache and once while being written. Perlmutter compute nodes are
# diskless, so /tmp, $TMPDIR and /dev/shm are all tmpfs there -- the obvious
# "node-local scratch" choice is exactly the wrong one.
RAM_FILESYSTEMS = ('tmpfs', 'ramfs', 'devtmpfs')


def _env_int(name, default):
    try:
        v = os.environ.get(name)
        if v is None or v.strip() == '':
            return default
        return int(v)
    except ValueError:
        return default


def _read_int_file(path):
    try:
        with open(path) as f:
            v = f.read().strip()
        return None if v in ('max', '') else int(v)
    except (IOError, OSError, ValueError):
        return None


def memory_budget():
    '''Bytes of RAM this process can realistically use, or None.

    Takes the smaller of what the kernel says is available and whatever
    cgroup limit Slurm has imposed, since exceeding the latter is what
    actually triggers the OOM killer.
    '''
    limits = []
    avail = None
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    avail = int(line.split()[1]) * 1024
                    break
    except (IOError, OSError, ValueError, IndexError):
        pass
    if avail:
        limits.append(avail)
    for path in ('/sys/fs/cgroup/memory.max',
                 '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        v = _read_int_file(path)
        # cgroup v1 reports an absurd sentinel when unlimited.
        if v and v < (1 << 62):
            limits.append(v)
    return min(limits) if limits else None


def spill_threshold():
    '''Exposure count above which round 1 should go to disk.

    Derived from the memory actually available rather than a fixed number,
    because the limit being protected is a quantity of RAM, not a quantity
    of exposures. A fixed count silently becomes wrong on a different node,
    a different thread count or a field whose frames overlap the coadd more.
    UNWISE_SPILL_THRESHOLD overrides it outright.
    '''
    explicit = _env_int('UNWISE_SPILL_THRESHOLD', 0)
    if explicit > 0:
        return explicit
    budget = memory_budget()
    if not budget:
        return DEFAULT_THRESHOLD
    try:
        frac = float(os.environ.get('UNWISE_SPILL_FRACTION', '') or 0.5)
    except ValueError:
        frac = 0.5
    frac = min(max(frac, 0.05), 0.95)
    # Round 1 is not the only thing resident -- the coadd planes, the
    # worker processes and warp recovery all want memory at the same time --
    # so only part of the budget may go to held results.
    n = int((budget * frac) / float(BYTES_PER_FRAME))
    return max(n, 1000)


def should_spill(nframes):
    '''Whether a coadd of `nframes` exposures should keep round 1 on disk.'''
    forced = os.environ.get('UNWISE_SPILL')
    if forced is not None and forced.strip() != '':
        return forced.strip() not in ('0', 'no', 'false', 'False')
    return nframes > spill_threshold()


def filesystem_type(path):
    '''Filesystem type backing `path`, or None if it cannot be determined.

    Resolves against the longest matching mount point so that a bind mount
    or a nested filesystem is reported rather than its parent.
    '''
    try:
        path = os.path.realpath(path)
        with open('/proc/mounts') as f:
            lines = f.readlines()
    except (IOError, OSError):
        return None
    best, best_type = '', None
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        mnt = parts[1].replace('\\040', ' ')
        if path == mnt or path.startswith(mnt.rstrip('/') + '/'):
            if len(mnt) >= len(best):
                best, best_type = mnt, parts[2]
    return best_type


def is_ram_backed(path):
    return filesystem_type(path) in RAM_FILESYSTEMS


def free_bytes(path):
    try:
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize
    except (OSError, AttributeError):
        return None


def spill_root():
    '''Directory to spill into: real storage, large and not in RAM.

    An explicit UNWISE_SPILL_DIR is honoured as given, since the caller may
    know something this does not. Otherwise $SCRATCH is preferred and any
    RAM-backed candidate is skipped -- on a diskless node the usual temp
    directories would silently defeat the whole mechanism.
    '''
    explicit = os.environ.get('UNWISE_SPILL_DIR')
    if explicit:
        if not os.path.isdir(explicit):
            raise RuntimeError(
                'UNWISE_SPILL_DIR=%s does not exist' % explicit)
        if is_ram_backed(explicit):
            print('WARNING: spilling to %s, which is %s (RAM). Round-1 '
                  'results will not leave memory and the peak will not drop.'
                  % (explicit, filesystem_type(explicit)))
        return explicit

    skipped = []
    for var in ('SCRATCH', 'SLURM_TMPDIR', 'TMPDIR'):
        d = os.environ.get(var)
        if not d or not os.path.isdir(d):
            continue
        if is_ram_backed(d):
            skipped.append('%s=%s (%s)' % (var, d, filesystem_type(d)))
            continue
        return d

    d = tempfile.gettempdir()
    if os.path.isdir(d) and not is_ram_backed(d):
        return d
    skipped.append('%s (%s)' % (d, filesystem_type(d)))

    raise RuntimeError(
        'round-1 spilling needs a directory on real storage, but every '
        'candidate is in RAM: %s. Set UNWISE_SPILL_DIR to a path on a '
        'parallel or local filesystem (on Perlmutter, $SCRATCH).'
        % ', '.join(skipped))


def estimate_bytes(nframes, bytes_per_frame=BYTES_PER_FRAME_DISK):
    '''Rough on-disk spill size for `nframes` exposures.

    Peak disk, not cumulative: round 1's write-back supersedes each result
    once, but the old copy's chunk is reclaimed, so what has to fit is one
    copy of everything.
    '''
    return nframes * bytes_per_frame



class R1Store(object):
    '''Chunked pickle store for round-1 results.

    Results are appended into a handful of large chunk files rather than
    written one file per exposure. On a shared parallel filesystem the file
    count is the binding constraint long before the byte count is: a
    200,000-exposure pole field would otherwise create 200,000 files, and
    several of those running at once would exhaust an inode quota that has
    far less headroom than the space quota. Chunking turns that into a few
    hundred large sequential writes, which is also what Lustre is fast at.

    A chunk is deleted once every result in it has been consumed. Round 2
    consumes in the order round 1 produced, so chunks free from the front.
    '''

    DEFAULT_CHUNK_BYTES = 256 * 1024 * 1024

    def __init__(self, root=None, prefix='unwise-r1-', nframes=None,
                 chunk_bytes=None):
        root = root or spill_root()
        self.root = root
        self.fstype = filesystem_type(root)
        # Name the directory after the job and tile so an abandoned spill
        # can be traced back to what left it behind.
        tag = os.environ.get('SLURM_JOB_ID') or str(os.getpid())
        self.dir = tempfile.mkdtemp(prefix='%s%s-' % (prefix, tag), dir=root)
        # Only the process that created the spill may delete it. Round-1
        # workers are forked from this one and inherit the atexit hook
        # below; without this guard the first worker to exit would delete
        # the spill directory out from under the parent.
        self._owner_pid = os.getpid()
        self._closed = False
        self.chunk_bytes = chunk_bytes or (
            _env_int('UNWISE_SPILL_CHUNK_MB', 256) * 1024 * 1024)
        self.nput = 0
        self.nget = 0
        self.bytes = 0
        self.peak_bytes = 0
        self.nchunks = 0
        # Bytes currently on disk, as opposed to cumulative. Round 2 drops
        # each result as it consumes it, so this is what has to fit.
        self.live = 0
        # key -> (chunk index, offset, length)
        self._index = {}
        # chunk index -> number of results still present in it
        self._chunk_live = {}
        self._wchunk = None
        self._wfile = None
        self._woffset = 0
        self._readers = {}
        self.need = estimate_bytes(nframes) if nframes else None
        self.avail = free_bytes(root)
        if self.need and self.avail is not None and self.need > self.avail:
            # Running out of space mid-coadd would waste hours and leave a
            # partial spill behind, so say so now. Not fatal: the estimate
            # is rough and the filesystem is shared, so the number moves.
            print('WARNING: round-1 spill needs about %.1f GB but %s has '
                  '%.1f GB free. The coadd may fail part way through; '
                  'point UNWISE_SPILL_DIR somewhere larger.'
                  % (self.need / 1073741824.0, root,
                     self.avail / 1073741824.0))
        # A crash or an unhandled exception must not leave hundreds of GB
        # on a shared filesystem. This covers normal exit and unhandled
        # exceptions; a SIGKILL still cannot be caught, which is why
        # cleanup_stale() exists.
        atexit.register(self._atexit)

    def _atexit(self):
        if not self._closed and os.getpid() == self._owner_pid:
            print('round-1 spill: cleaning up %s' % self.dir)
            self.close()

    def chunk_path(self, idx):
        return os.path.join(self.dir, 'chunk-%06d.pkl' % idx)

    def _open_write_chunk(self):
        if self._wfile is None or self._woffset >= self.chunk_bytes:
            self._close_write_chunk()
            self._wchunk = self.nchunks
            self.nchunks += 1
            self._wfile = open(self.chunk_path(self._wchunk), 'wb')
            self._woffset = 0
            self._chunk_live[self._wchunk] = 0
        return self._wfile

    def _close_write_chunk(self):
        if self._wfile is not None:
            self._wfile.close()
            self._wfile = None

    def put(self, key, obj):
        blob = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        f = self._open_write_chunk()
        off = self._woffset
        f.write(blob)
        self._woffset += len(blob)
        self._index[key] = (self._wchunk, off, len(blob))
        self._chunk_live[self._wchunk] += 1
        self.nput += 1
        self.bytes += len(blob)
        self.live += len(blob)
        self.peak_bytes = max(self.peak_bytes, self.live)

    def _reader(self, idx):
        f = self._readers.get(idx)
        if f is None:
            f = open(self.chunk_path(idx), 'rb')
            # Round 2 walks the chunks in order, so a couple of handles is
            # all that is ever live; cap it so a random access pattern
            # cannot leak file descriptors.
            if len(self._readers) >= 8:
                _, old = self._readers.popitem()
                old.close()
            self._readers[idx] = f
        return f

    def get(self, key):
        idx, off, length = self._index[key]
        if idx == self._wchunk and self._wfile is not None:
            # The chunk being appended to may hold buffered bytes that the
            # reader cannot see yet. This has to happen on every read, not
            # just when the handle is opened, because more is appended
            # between reads.
            self._wfile.flush()
        f = self._reader(idx)
        f.seek(off)
        blob = f.read(length)
        if len(blob) != length:
            raise IOError('short read from %s: wanted %d bytes at %d, got %d'
                          % (self.chunk_path(idx), length, off, len(blob)))
        self.nget += 1
        return pickle.loads(blob)

    def drop(self, key):
        entry = self._index.pop(key, None)
        if entry is None:
            return
        idx, _, length = entry
        self.live -= length
        self._chunk_live[idx] -= 1
        if self._chunk_live[idx] > 0:
            return
        # Every result in this chunk has been consumed, so reclaim it. If
        # it is the chunk still open for appending, close it out first and
        # let the next put() start a fresh one -- otherwise a fully drained
        # spill would leave its last chunk behind.
        if idx == self._wchunk:
            self._close_write_chunk()
            self._wchunk = None
            self._woffset = 0
        f = self._readers.pop(idx, None)
        if f is not None:
            f.close()
        del self._chunk_live[idx]
        try:
            os.remove(self.chunk_path(idx))
        except OSError as e:
            if e.errno != errno.ENOENT:
                raise

    def close(self):
        # A forked worker inherits this object; only the creator may delete.
        if self._closed or os.getpid() != self._owner_pid:
            return
        self._closed = True
        self._close_write_chunk()
        for f in self._readers.values():
            try:
                f.close()
            except OSError:
                pass
        self._readers.clear()
        shutil.rmtree(self.dir, ignore_errors=True)

    def stats(self):
        return ('spill: %d written, %d read, %.1f GB total, %.1f GB peak '
                'on-disk in %d chunks, %s (%s)'
                % (self.nput, self.nget, self.bytes / 1073741824.0,
                   self.peak_bytes / 1073741824.0, self.nchunks,
                   self.root, self.fstype or 'unknown fs'))


class SpilledList(object):
    '''A list of round-1 results that lives on disk.

    Supports the operations the coadd performs on `rimgs`: len, iteration,
    indexing, assignment (used to release an entry), append, pop(0) and
    clearing. Reads load from disk each time rather than caching, since the
    whole point is to avoid holding more than a few results at once.
    '''

    def __init__(self, store):
        self.store = store
        # Each slot is either a key into the store or None, matching the
        # in-memory version where an entry is either a result or None.
        self._slots = []
        self._next_key = 0

    def _put(self, obj):
        if obj is None:
            return None
        key = self._next_key
        self._next_key += 1
        self.store.put(key, obj)
        return key

    def append(self, obj):
        self._slots.append(self._put(obj))

    def __len__(self):
        return len(self._slots)

    def __iter__(self):
        for slot in self._slots:
            yield None if slot is None else self.store.get(slot)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [None if s is None else self.store.get(s)
                    for s in self._slots[i]]
        slot = self._slots[i]
        return None if slot is None else self.store.get(slot)

    def __setitem__(self, i, value):
        old = self._slots[i]
        if old is not None:
            self.store.drop(old)
        self._slots[i] = self._put(value)

    def __delitem__(self, i):
        if isinstance(i, slice):
            for s in self._slots[i]:
                if s is not None:
                    self.store.drop(s)
            del self._slots[i]
        else:
            if self._slots[i] is not None:
                self.store.drop(self._slots[i])
            del self._slots[i]

    def pop(self, i=-1):
        slot = self._slots.pop(i)
        if slot is None:
            return None
        obj = self.store.get(slot)
        self.store.drop(slot)
        return obj

    def close(self):
        self.store.close()


def cleanup_stale(root=None, older_than_hours=24, dry_run=False):
    '''Remove spill directories left behind by jobs that were killed.

    close() and the atexit hook cover every exit the process can observe,
    but a SIGKILL -- an out-of-memory kill or a hard Slurm timeout -- leaves
    the directory on disk. On a shared filesystem that is hundreds of GB
    nobody is accounting for, so this sweeps up anything old enough that it
    cannot belong to a running job.

    Returns (number removed, bytes reclaimed).
    '''
    import time
    root = root or spill_root()
    cutoff = time.time() - older_than_hours * 3600.0
    nremoved, nbytes = 0, 0
    try:
        entries = os.listdir(root)
    except OSError:
        return (0, 0)
    for name in entries:
        if not name.startswith('unwise-r1-'):
            continue
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        try:
            if os.path.getmtime(d) > cutoff:
                continue
            size = 0
            for dirpath, _, files in os.walk(d):
                for fn in files:
                    try:
                        size += os.path.getsize(os.path.join(dirpath, fn))
                    except OSError:
                        pass
        except OSError:
            continue
        print('%s stale spill %s (%.1f GB)'
              % ('would remove' if dry_run else 'removing', d,
                 size / 1073741824.0))
        if not dry_run:
            shutil.rmtree(d, ignore_errors=True)
        nremoved += 1
        nbytes += size
    return (nremoved, nbytes)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(
        description='Sweep up round-1 spill directories left by killed jobs.')
    p.add_argument('--dir', default=None,
                   help='where to look (default: the usual spill root)')
    p.add_argument('--hours', type=float, default=24.0,
                   help='only remove directories older than this')
    p.add_argument('-n', '--dry-run', action='store_true')
    a = p.parse_args()
    n, b = cleanup_stale(a.dir, a.hours, a.dry_run)
    print('%d stale spill director%s, %.1f GB'
          % (n, 'y' if n == 1 else 'ies', b / 1073741824.0))
