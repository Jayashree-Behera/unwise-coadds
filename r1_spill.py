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
'''
from __future__ import print_function

import errno
import os
import pickle
import shutil
import tempfile

DEFAULT_THRESHOLD = 60000


def _env_int(name, default):
    try:
        v = os.environ.get(name)
        if v is None or v.strip() == '':
            return default
        return int(v)
    except ValueError:
        return default


def spill_threshold():
    return _env_int('UNWISE_SPILL_THRESHOLD', DEFAULT_THRESHOLD)


def should_spill(nframes):
    '''Whether a coadd of `nframes` exposures should keep round 1 on disk.'''
    forced = os.environ.get('UNWISE_SPILL')
    if forced is not None and forced.strip() != '':
        return forced.strip() not in ('0', 'no', 'false', 'False')
    return nframes > spill_threshold()


def spill_root():
    '''Directory to spill into.

    Prefers an explicit setting, then node-local scratch, then $SCRATCH.
    Falls back to the system temp dir, which on a compute node is node-local
    and therefore still fast.
    '''
    for var in ('UNWISE_SPILL_DIR', 'SLURM_TMPDIR', 'TMPDIR', 'SCRATCH'):
        d = os.environ.get(var)
        if d and os.path.isdir(d):
            return d
    return tempfile.gettempdir()


class R1Store(object):
    '''Pickle store for round-1 results, one file per exposure.'''

    def __init__(self, root=None, prefix='unwise-r1-'):
        self.dir = tempfile.mkdtemp(prefix=prefix, dir=root or spill_root())
        self.nput = 0
        self.nget = 0
        self.bytes = 0

    def path(self, key):
        return os.path.join(self.dir, '%08d.pkl' % key)

    def put(self, key, obj):
        fn = self.path(key)
        # Write then rename so a partially written file is never visible as
        # a complete one, and so a crash leaves nothing loadable.
        tmp = fn + '.tmp'
        with open(tmp, 'wb') as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.rename(tmp, fn)
        self.nput += 1
        try:
            self.bytes += os.path.getsize(fn)
        except OSError:
            pass

    def get(self, key):
        with open(self.path(key), 'rb') as f:
            obj = pickle.load(f)
        self.nget += 1
        return obj

    def drop(self, key):
        try:
            os.remove(self.path(key))
        except OSError as e:
            if e.errno != errno.ENOENT:
                raise

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def stats(self):
        return ('spill: %d written, %d read, %.1f GB on %s'
                % (self.nput, self.nget, self.bytes / 1073741824.0, self.dir))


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
