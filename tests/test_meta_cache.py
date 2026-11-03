'''Verify the metadata cache returns exactly what a direct read returns.

Checks the real WISE metadata tables, both the ~30M-row index and the
per-phase tables, for identical column sets, dtypes, byte order and values.
A cache that silently changed a dtype or dropped a column would alter the
RA,Dec cut and so the frame list, which is why this compares bit-for-bit
rather than approximately.
'''
import os
import shutil
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/..')

from astrometry.util.fits import fits_table
import meta_cache


def compare(direct, cached, label):
    dc = sorted(direct.get_columns())
    cc = sorted(cached.get_columns())
    if dc != cc:
        print('  FAIL %s: columns differ: %s vs %s' % (label, dc, cc))
        return False
    if len(direct) != len(cached):
        print('  FAIL %s: nrows %d vs %d' % (label, len(direct), len(cached)))
        return False
    ok = True
    for c in dc:
        a = direct.get(c)
        b = cached.get(c)
        if a.dtype != b.dtype:
            print('  FAIL %s.%s: dtype %s vs %s' % (label, c, a.dtype, b.dtype))
            ok = False
            continue
        if a.dtype.byteorder != b.dtype.byteorder:
            print('  FAIL %s.%s: byteorder %s vs %s'
                  % (label, c, a.dtype.byteorder, b.dtype.byteorder))
            ok = False
            continue
        # Exact comparison, including NaN position: a cache that turned a
        # NaN into something else would change which frames pass the cut.
        if a.dtype.kind == 'f':
            same = np.array_equal(a, b, equal_nan=True)
        else:
            same = np.array_equal(a, b)
        if not same:
            print('  FAIL %s.%s: values differ' % (label, c))
            ok = False
    return ok


def main():
    metadir = os.environ.get(
        'UNWISE_META_DIR',
        '/global/cfs/cdirs/desi/users/shreeb/WISE/metadata/neo11/')
    tmp = tempfile.mkdtemp(prefix='metacache-test-')
    print('cache dir:', tmp)
    allok = True
    try:
        cases = [
            ('WISE-index-L1b_w1.fits', ['ra', 'dec']),
            ('WISE-index-L1b_w2.fits', ['ra', 'dec']),
            ('WISE-l1b-metadata-4band.fits',
             ['ra', 'dec', 'scan_id', 'frame_num', 'qual_frame', 'planets',
              'nearby_planets', 'moon_masked', 'dtanneal',
              'w1intmed16ptile', 'w1intmedian', 'w1intstddev']),
            ('WISE-l1b-metadata-neowiser11.fits',
             ['ra', 'dec', 'scan_id', 'frame_num', 'qual_frame', 'planets',
              'nearby_planets', 'moon_masked',
              'w1intmed16ptile', 'w1intmedian', 'w1intstddev']),
        ]
        for name, cols in cases:
            fn = os.path.join(metadir, name)
            if not os.path.exists(fn):
                print('SKIP (missing):', fn)
                continue
            print('===', name, '(%d columns)' % len(cols))

            os.environ.pop('UNWISE_META_CACHE', None)
            t0 = time.time()
            direct = fits_table(fn, columns=cols)
            t_direct = time.time() - t0
            print('  direct read      %7.2f s  (%d rows)'
                  % (t_direct, len(direct)))

            os.environ['UNWISE_META_CACHE'] = tmp
            t0 = time.time()
            cold = meta_cache.cached_fits_table(fn, cols)
            t_cold = time.time() - t0
            print('  cached, cold     %7.2f s' % t_cold)
            allok &= compare(direct, cold, name + ' cold')

            t0 = time.time()
            warm = meta_cache.cached_fits_table(fn, cols)
            t_warm = time.time() - t0
            print('  cached, warm     %7.2f s  (%.1fx vs direct)'
                  % (t_warm, t_direct / max(t_warm, 1e-6)))
            allok &= compare(direct, warm, name + ' warm')

            # Reading a column the file does not have must behave the same
            # cached as uncached rather than poisoning the entry.
            os.environ.pop('UNWISE_META_CACHE', None)
            try:
                d2 = fits_table(fn, columns=cols + ['definitely_not_a_column'])
                direct_err = None
            except Exception as e:
                d2, direct_err = None, type(e).__name__
            os.environ['UNWISE_META_CACHE'] = tmp
            try:
                c2 = meta_cache.cached_fits_table(
                    fn, cols + ['definitely_not_a_column'])
                cached_err = None
            except Exception as e:
                c2, cached_err = None, type(e).__name__
            if direct_err != cached_err:
                print('  FAIL missing-column: direct=%s cached=%s'
                      % (direct_err, cached_err))
                allok = False
            elif direct_err is None:
                allok &= compare(d2, c2, name + ' missing-col')
                print('  missing column   handled identically (no error)')
            else:
                print('  missing column   handled identically (%s)' % direct_err)

        # A changed source file must retire the entry rather than serve
        # stale columns.
        print('=== invalidation')
        probe = os.path.join(tmp, 'probe.fits')
        T = fits_table()
        T.set('ra', np.arange(10, dtype='>f8'))
        T.writeto(probe)
        os.environ['UNWISE_META_CACHE'] = tmp
        a = meta_cache.cached_fits_table(probe, ['ra'])
        time.sleep(0.01)
        T2 = fits_table()
        T2.set('ra', np.arange(10, dtype='>f8') + 100.)
        T2.writeto(probe)
        b = meta_cache.cached_fits_table(probe, ['ra'])
        if np.array_equal(np.asarray(b.ra), np.arange(10) + 100.):
            print('  rewritten file produced fresh data: OK')
        else:
            print('  FAIL: served stale data after the source changed:', b.ra)
            allok = False

        # Disabling the cache must fall back cleanly.
        os.environ.pop('UNWISE_META_CACHE', None)
        c = meta_cache.cached_fits_table(probe, ['ra'])
        if np.array_equal(np.asarray(c.ra), np.arange(10) + 100.):
            print('  disabled cache falls back: OK')
        else:
            print('  FAIL: fallback read wrong')
            allok = False

        # An unwritable cache dir must degrade to a direct read, not crash.
        os.environ['UNWISE_META_CACHE'] = '/proc/cannot/write/here'
        d = meta_cache.cached_fits_table(probe, ['ra'])
        if np.array_equal(np.asarray(d.ra), np.arange(10) + 100.):
            print('  unwritable cache dir degrades gracefully: OK')
        else:
            print('  FAIL: unwritable cache dir broke the read')
            allok = False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print()
    print('RESULT:', 'ALL MATCH' if allok else 'MISMATCHES FOUND')
    return 0 if allok else 1


if __name__ == '__main__':
    sys.exit(main())
