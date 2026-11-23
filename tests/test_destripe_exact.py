'''Check the destripe fast paths reproduce the library calls they replace.

destripe_utils swaps several library calls for faster equivalents; the
coadd must not change by a single bit, so each one is compared exactly
(np.array_equal on the raw bytes, which also distinguishes -0.0 from 0.0
and compares NaN payload positions):

  _dilate             vs scipy.ndimage.binary_dilation
  _nanmedian_small    vs np.nanmedian
  _box_convolve       vs astropy.convolution.convolve (C accelerator)
  _resample_tile      vs resample_with_wcs on the full model and masks

    python tests/test_destripe_exact.py
'''
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/..')

from scipy.ndimage import binary_dilation, gaussian_filter
from astropy.convolution import convolve, Box2DKernel
from astrometry.util.util import Tan
from astrometry.util.resample import resample_with_wcs

import destripe_utils as du
from unwise_utils import get_coadd_tile_wcs

rng = np.random.default_rng(12345)
failures = []


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and a.tobytes() == b.tobytes())


def check(label, ok):
    print('  %s %s' % ('ok  ' if ok else 'FAIL', label))
    if not ok:
        failures.append(label)


print('_dilate')
for frac in (0.0, 1e-4, 0.01, 0.3):
    m = rng.random((257, 311)) < frac
    m[0, 5] = m[-1, -1] = frac > 0    # touch the borders
    for it in (1, 2, 4, 6):
        check('frac=%g iterations=%d' % (frac, it),
              same(du._dilate(m, it), binary_dilation(m, iterations=it)))

print('_nanmedian_small')
for shape, axis in (((1016, 64), 1), ((64, 1016), 0), ((1016, 56), 1), ((7, 5), 1)):
    a = rng.normal(size=shape)
    a[rng.random(shape) < 0.3] = np.nan
    a[rng.random(shape) < 0.05] = 0.0
    a[rng.random(shape) < 0.05] = -0.0
    # all-NaN, single-valid and two-valid slices
    sl = [slice(None)] * 2
    sl[1 - axis] = 0
    a[tuple(sl)] = np.nan
    sl[1 - axis] = 1
    a[tuple(sl)] = np.nan
    a[(1, 0) if axis == 1 else (0, 1)] = 3.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ref = np.nanmedian(a, axis=axis)
    check('shape=%s axis=%d' % (shape, axis), same(du._nanmedian_small(a, axis), ref))
# signed zeros and +-inf ties: np.ma's sum of the middle pair and its +inf
# substitution for masked picks must both be reproduced
bad = 0
for t in range(2000):
    shape = tuple(int(n) for n in rng.integers(1, 90, 2))
    axis = int(rng.integers(0, 2))
    a = rng.choice([0.0, -0.0, 1.0, -1.0, 2.5, np.inf, -np.inf], size=shape)
    a[rng.random(shape) < rng.random()] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        bad += not same(du._nanmedian_small(a, axis), np.nanmedian(a, axis=axis))
check('2000 random arrays with zeros and infs (%d differ)' % bad, bad == 0)

print('_box_convolve')
if du._convolve_nan_interp_c is None:
    print('  skipped: _destripe_c not built (python setup_patch.py build_ext --inplace)')
else:
    for t in range(6):
        a = rng.normal(0, 10.0 ** rng.uniform(-3, 3), (300, 280))
        a[rng.random(a.shape) < rng.uniform(0.01, 0.9)] = np.nan
        a[40:90, 50:140] = np.nan            # hole wider than the kernel
        if t % 2:
            a[a > 0] = -0.0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ref = convolve(a, Box2DKernel(4), nan_treatment='interpolate',
                           boundary='fill', fill_value=np.nan, preserve_nan=False)
            got = du._box_convolve(a)
        check('random image %d' % t, same(got, ref))

print('_resample_tile')
tile_wcs = get_coadd_tile_wcs(149.7, 1.5)
H = W = 2048
model = gaussian_filter(rng.normal(size=(H, W)), 2).astype(np.float32)
groups = []
for density, smooth in ((0.002, 3), (0.0005, 8), (0.0, 1)):
    seeds = rng.random((H, W)) < density
    groups.append(gaussian_filter(seeds.astype(float), smooth) > 0.01)
images = [g.astype(np.float32).view(du._F32NoCopy) for g in groups]
state = np.zeros((H, W), np.uint8)
for k, g in enumerate(groups):
    state |= du._mask_footprint_state(g) << (2 * k)
model_view = np.ascontiguousarray(model).view(du._F32NoCopy)
for t, (dra, ddec, rot) in enumerate(((0.0, 0.0, 10.0), (0.6, -0.4, 47.0), (-0.7, 0.7, 120.0))):
    th = np.deg2rad(rot)
    ps = 2.75 / 3600.
    exp_wcs = Tan(149.7 + dra, 1.5 + ddec, 508.5, 508.5,
                  -ps * np.cos(th), ps * np.sin(th), ps * np.sin(th), ps * np.cos(th),
                  1016., 1016.)
    Yo, Xo, _, _, rims = resample_with_wcs(
        exp_wcs, tile_wcs, [model] + [g.astype(np.float32) for g in groups], 3)
    Yo2, Xo2, vals, bools = du._resample_tile(exp_wcs, tile_wcs, model_view, (images, state))
    ok = same(Yo, Yo2) and same(Xo, Xo2) and same(rims[0], vals)
    ok = ok and all(same(r > 0.5, b) for r, b in zip(rims[1:], bools))
    check('exposure %d (%d px)' % (t, len(Yo)), ok)
    Yo3, Xo3, vals3, bools3 = du._resample_tile(exp_wcs, tile_wcs, None, (images, state))
    check('exposure %d, masks only' % t,
          same(Yo, Yo3) and vals3 is None and all(same(r > 0.5, b) for r, b in zip(rims[1:], bools3)))

print()
if failures:
    print('FAILED: %d check(s)' % len(failures))
    sys.exit(1)
print('All checks passed')
