'''Check SpilledList behaves exactly like the list it replaces.

The coadd performs a specific set of operations on `rimgs`: len, iteration,
indexing, assigning None to release an entry, append, pop(0) and clearing.
Any divergence would silently change which exposure is accumulated where,
so this applies the same sequence to a real list and to a SpilledList and
compares after every step.

Also checks that numpy payloads round-trip bit-for-bit, since the whole
premise of spilling is that writing a result to disk and reading it back
cannot change the coadd.
'''
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/..')

import r1_spill


class Payload(object):
    '''Stand-in for a round-1 result: a few arrays and scalars.'''

    def __init__(self, i):
        rng = np.random.RandomState(i)
        self.i = i
        self.rimg = rng.normal(size=(17, 13)).astype(np.float32)
        self.rmask = rng.randint(0, 4, size=(17, 13)).astype(np.uint8)
        self.w = float(rng.rand())
        self.coextent = (i, i + 3, i + 1, i + 4)
        self.scan_id = 'scan%03d' % i
        self.frame_num = i
        # NaN and inf must survive: they occur in real frames and decide
        # which pixels are masked.
        self.rimg[0, 0] = np.nan
        self.rimg[1, 1] = np.inf
        self.rimg[2, 2] = -np.inf

    def same(self, other):
        if other is None:
            return False
        return (self.i == other.i
                and np.array_equal(self.rimg, other.rimg, equal_nan=True)
                and np.array_equal(self.rmask, other.rmask)
                and self.rimg.dtype == other.rimg.dtype
                and self.w == other.w
                and self.coextent == other.coextent
                and self.scan_id == other.scan_id)


def agree(ref, spl, label, failures):
    if len(ref) != len(spl):
        failures.append('%s: len %d vs %d' % (label, len(ref), len(spl)))
        return
    for i in range(len(ref)):
        a, b = ref[i], spl[i]
        if a is None and b is None:
            continue
        if a is None or b is None:
            failures.append('%s: index %d None mismatch (%r vs %r)'
                            % (label, i, a, b))
            continue
        if not a.same(b):
            failures.append('%s: index %d payload differs' % (label, i))
    # Iteration must agree too, not just indexing.
    ra = [None if x is None else x.i for x in ref]
    sa = [None if x is None else x.i for x in spl]
    if ra != sa:
        failures.append('%s: iteration order %r vs %r' % (label, ra, sa))


def main():
    root = tempfile.mkdtemp(prefix='spilltest-')
    failures = []
    try:
        store = r1_spill.R1Store(root=root)
        spl = r1_spill.SpilledList(store)
        ref = []

        n = 12
        for i in range(n):
            p = Payload(i)
            ref.append(p)
            spl.append(p)
        agree(ref, spl, 'after append', failures)

        # Releasing entries, as round 2 does.
        for i in (0, 3, 7, 11):
            ref[i] = None
            spl[i] = None
        agree(ref, spl, 'after release', failures)

        # Replacing an entry with a new payload.
        p = Payload(99)
        ref[5] = p
        spl[5] = p
        agree(ref, spl, 'after replace', failures)

        # The serial round-2 branch drains with pop(0) while counting up.
        popped_ref, popped_spl = [], []
        for _ in range(4):
            a, b = ref.pop(0), spl.pop(0)
            popped_ref.append(None if a is None else a.i)
            popped_spl.append(None if b is None else b.i)
        if popped_ref != popped_spl:
            failures.append('pop(0) order %r vs %r' % (popped_ref, popped_spl))
        agree(ref, spl, 'after pop(0)', failures)

        # Appending after popping, as the recover path does.
        p = Payload(42)
        ref.append(p)
        spl.append(p)
        agree(ref, spl, 'after append post-pop', failures)

        # Counting non-None entries, used to size the cube.
        cr = len([x for x in ref if x is not None])
        cs = len([x for x in spl if x is not None])
        if cr != cs:
            failures.append('non-None count %d vs %d' % (cr, cs))

        # enumerate() must stay aligned, since WISE rows are indexed by it.
        er = [(i, None if x is None else x.i) for i, x in enumerate(ref)]
        es = [(i, None if x is None else x.i) for i, x in enumerate(spl)]
        if er != es:
            failures.append('enumerate %r vs %r' % (er, es))

        # Clearing.
        del ref[:]
        del spl[:]
        agree(ref, spl, 'after clear', failures)

        left = os.listdir(store.dir)
        if left:
            failures.append('files left after clear: %r' % left)

        spl.close()
        if os.path.exists(store.dir):
            failures.append('spill dir survived close()')

        # Threshold logic.
        os.environ.pop('UNWISE_SPILL', None)
        os.environ['UNWISE_SPILL_THRESHOLD'] = '60000'
        checks = [(4000, False), (59999, False), (60000, False),
                  (60001, True), (200000, True)]
        for nf, want in checks:
            got = r1_spill.should_spill(nf)
            if got != want:
                failures.append('should_spill(%d)=%s want %s' % (nf, got, want))
        os.environ['UNWISE_SPILL'] = '1'
        if not r1_spill.should_spill(10):
            failures.append('UNWISE_SPILL=1 did not force spilling on')
        os.environ['UNWISE_SPILL'] = '0'
        if r1_spill.should_spill(10 ** 9):
            failures.append('UNWISE_SPILL=0 did not force spilling off')
        os.environ.pop('UNWISE_SPILL')
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if failures:
        print('FAILURES:')
        for f in failures:
            print('  ', f)
        return 1
    print('RESULT: SpilledList matches list semantics')
    return 0


if __name__ == '__main__':
    sys.exit(main())
