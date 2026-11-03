'''Measure and verify get_wise_frames with and without the metadata cache.

Runs the real function three ways -- uncached, cache cold, cache warm --
and compares every column of the resulting frame table. Timing alone is not
enough here: the cache memory-maps its arrays, so the read cost moves from
open() to the first scan of the data. Only an end-to-end call shows the
true cost, and only a full column comparison shows the frame list is
unchanged.
'''
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/..')


def compare(a, b, label):
    ac, bc = sorted(a.get_columns()), sorted(b.get_columns())
    if ac != bc:
        print('  FAIL %s: columns %s vs %s' % (label, ac, bc))
        return False
    if len(a) != len(b):
        print('  FAIL %s: nrows %d vs %d' % (label, len(a), len(b)))
        return False
    ok = True
    for c in ac:
        x, y = a.get(c), b.get(c)
        if x.dtype != y.dtype:
            print('  FAIL %s.%s: dtype %s vs %s' % (label, c, x.dtype, y.dtype))
            ok = False
            continue
        same = (np.array_equal(x, y, equal_nan=True)
                if x.dtype.kind == 'f' else np.array_equal(x, y))
        if not same:
            n = int(np.count_nonzero(x != y))
            print('  FAIL %s.%s: %d differing values' % (label, c, n))
            ok = False
    if ok:
        print('  %s: identical (%d frames, %d columns)' % (label, len(a), len(ac)))
    return ok


def main():
    tile = os.environ.get('TILE', '1497p015')
    band = int(os.environ.get('BAND', '1'))
    cache = os.environ.get('CACHE_DIR',
                           '/pscratch/sd/s/shreeb/shreeb/WISE/metadata_cache')
    ra = float(tile[0:4]) / 10.
    dec = float(tile[5:8]) / 10. * (1. if tile[4] == 'p' else -1.)
    print('tile %s -> RA %.3f Dec %.3f band w%d' % (tile, ra, dec, band))
    print('cache dir:', cache)

    os.environ.pop('UNWISE_META_CACHE', None)
    import logging
    import unwise_coadd
    # unwise_coadd.logger is configured in main(), which we bypass by calling
    # get_wise_frames directly; without this, its debug() calls raise
    # AttributeError on None.
    logging.basicConfig(level=logging.INFO, format='%(message)s',
                        stream=sys.stdout)
    unwise_coadd.logger = logging.getLogger('unwise_coadd')

    def run(label):
        t0 = time.time()
        W = unwise_coadd.get_wise_frames(ra, dec, band)
        return W, time.time() - t0

    print('--- uncached')
    W0, t0 = run('uncached')

    os.environ['UNWISE_META_CACHE'] = cache
    print('--- cache cold (populates)')
    W1, t1 = run('cold')
    print('--- cache warm')
    W2, t2 = run('warm')

    print()
    print('TIMING  uncached %7.1f s | cold %7.1f s | warm %7.1f s'
          % (t0, t1, t2))
    if t2 > 0:
        print('        warm speedup vs uncached: %.2fx' % (t0 / t2))

    ok = compare(W0, W1, 'cold vs uncached')
    ok &= compare(W0, W2, 'warm vs uncached')
    print()
    print('RESULT:', 'IDENTICAL' if ok else 'MISMATCH')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
