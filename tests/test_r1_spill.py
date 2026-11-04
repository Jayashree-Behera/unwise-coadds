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

        # Chunking: results must survive being packed into shared files,
        # including reads from the chunk still being appended to, and a
        # chunk must be reclaimed once everything in it is consumed. A tiny
        # chunk size forces many chunks out of a handful of payloads.
        store2 = r1_spill.R1Store(root=root, chunk_bytes=4096)
        spl2 = r1_spill.SpilledList(store2)
        ref2 = []
        for i in range(30):
            p = Payload(i)
            ref2.append(p)
            spl2.append(p)
            # Read back immediately: this hits the chunk currently open for
            # writing, whose last bytes may still be buffered.
            if not p.same(spl2[len(spl2) - 1]):
                failures.append('chunked: readback of just-written %d' % i)
        if store2.nchunks < 2:
            failures.append('chunked: expected several chunks, got %d'
                            % store2.nchunks)
        agree(ref2, spl2, 'chunked', failures)

        files_before = len([f for f in os.listdir(store2.dir)
                            if f.startswith('chunk-')])
        # Drain in order, as round 2 does, and watch chunks get reclaimed.
        for i in range(len(ref2)):
            a, b = ref2[i], spl2.pop(0)
            if not a.same(b):
                failures.append('chunked: pop(0) payload %d' % i)
        files_after = len([f for f in os.listdir(store2.dir)
                           if f.startswith('chunk-')])
        if files_after >= files_before:
            failures.append('chunked: chunks not reclaimed (%d -> %d)'
                            % (files_before, files_after))
        if store2.live != 0:
            failures.append('chunked: live bytes %d after full drain'
                            % store2.live)
        spl2.close()

        # Random access across chunks, since the HiLo pass and the
        # accumulation pass each walk the whole list separately.
        store3 = r1_spill.R1Store(root=root, chunk_bytes=4096)
        spl3 = r1_spill.SpilledList(store3)
        ref3 = [Payload(100 + i) for i in range(25)]
        for p in ref3:
            spl3.append(p)
        order = [7, 0, 24, 13, 2, 19, 5, 24, 0, 11]
        for i in order:
            if not ref3[i].same(spl3[i]):
                failures.append('chunked: random access index %d' % i)
        # Two full sequential passes, as the real code does.
        for _ in range(2):
            got = [x.i for x in spl3]
            if got != [p.i for p in ref3]:
                failures.append('chunked: repeated full pass diverged')
        spl3.close()

        # Mutating an element in place does NOT persist through a spilled
        # list, because reads return a fresh copy. This is the bug that made
        # the first spilled coadd differ in 4,176,605 of 4,194,304 pixels:
        # round 1 set rr.included_round1 = True while iterating and round 2
        # read it back, so the flag silently vanished. Callers must write the
        # object back. Pinned here so the contract is explicit rather than
        # discovered again on a real coadd.
        store4 = r1_spill.R1Store(root=root, chunk_bytes=4096)
        spl4 = r1_spill.SpilledList(store4)
        for i in range(5):
            p = Payload(i)
            p.included_round1 = False
            spl4.append(p)
        for i, p in enumerate(spl4):
            p.included_round1 = True  # lost: p is a copy
        if any(p.included_round1 for p in spl4):
            failures.append('mutation persisted without write-back; the '
                            'write-back in _coadd_wise_round1 may now be '
                            'redundant, or this test is wrong')
        # With the write-back the pipeline performs, it must stick.
        for i in range(len(spl4)):
            p = spl4[i]
            p.included_round1 = True
            spl4[i] = p
        if not all(p.included_round1 for p in spl4):
            failures.append('write-back did not persist the mutation')
        # Re-writing every entry must not leak disk space: the superseded
        # copies have to be reclaimed, or a pole field would need twice the
        # scratch it was sized for.
        if store4.live > 2 * sum(1 for _ in spl4) * 2000:
            failures.append('write-back leaked disk: live=%d' % store4.live)
        spl4.close()

        # RAM-backed directories must not be chosen silently: on a diskless
        # node that would keep everything resident while reporting success.
        if r1_spill.filesystem_type('/') is not None:
            saved = dict(os.environ)
            try:
                for v in ('SCRATCH', 'SLURM_TMPDIR', 'TMPDIR',
                          'UNWISE_SPILL_DIR'):
                    os.environ.pop(v, None)
                ram = None
                for cand in ('/dev/shm', '/tmp'):
                    if os.path.isdir(cand) and r1_spill.is_ram_backed(cand):
                        ram = cand
                        break
                if ram is not None:
                    os.environ['TMPDIR'] = ram
                    try:
                        chosen = r1_spill.spill_root()
                        if r1_spill.is_ram_backed(chosen):
                            failures.append(
                                'spill_root() chose RAM-backed %s' % chosen)
                    except RuntimeError:
                        pass  # refusing outright is the correct answer too
            finally:
                os.environ.clear()
                os.environ.update(saved)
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
