"""
Remove the per-channel ("lane") stripe pattern from WISE W1/W2 L1b frames.

A star model (the crowdsource model image minus its sky, taken from the
unWISE coadd tiles overlapping the frame) is projected onto the frame and
subtracted. The stripe pattern is then estimated from the masked,
sky-subtracted residual and removed from the frame.

This module holds only the correction *algorithm* -- it has no knowledge of
unwise_coadd.py's frame selection, multiprocessing, or file layout. The
single entry point used by unwise_coadd.py --destripe is `destripe_frame()`,
which corrects one frame already loaded in memory (no re-reading from
disk, since unwise_coadd.py's round 1 has already read the int/unc/msk
files for its own purposes).
"""
import os
import sys
import threading
import numpy as np
import fitsio

from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.stats import sigma_clipped_stats
from astropy.convolution import convolve, Box2DKernel
from astropy.utils.exceptions import AstropyUserWarning

from astrometry.util.resample import resample_with_wcs, OverlapError
import astrometry.util.util as _an_util

from scipy.ndimage import (gaussian_filter1d, gaussian_filter, label,
                           maximum_filter, minimum_filter)
from scipy.fft import next_fast_len, rfft, irfft

from functools import lru_cache
import warnings

try:
    import numba
except ImportError:
    # Without numba, astropy is used, with identical results.
    numba = None

_convolve_nan_interp_c = None
if numba is not None:
    @numba.njit(cache=True, nogil=True)
    def _convolve_nan_interp_c(img, ker):
        """
        astropy.convolution.convolve(img, ker, nan_treatment='interpolate',
        boundary='fill', fill_value=np.nan, preserve_nan=False) for a 2-D
        float64 image that contains at least one NaN, bit for bit:

          - each output pixel sums val*ker and ker over the kernel footprint
            in astropy's order (kernel rows, then columns, kernel flipped),
            skipping NaN and out-of-image pixels, then divides top/bot;
          - a pixel whose footprint is all NaN gets its own (NaN) value back.

        astropy loops pixel by pixel; here the innermost loop runs along an
        output row so it vectorises, while every pixel still receives its
        terms in the same order. A NaN neighbour adds +-0 rather than being
        skipped: the sums start at +0 and can never become -0, so adding a
        signed zero leaves them unchanged. numba does not fuse multiply-adds
        unless fastmath is on, so top += val*ker rounds as in astropy.
        """
        H, W = img.shape
        kh, kw = ker.shape
        wy = kh // 2
        wx = kw // 2
        # NaN pixels as value 0 and weight 0, so the inner loop has no branch
        # (0*k and 0 are the +-0 terms described above)
        val = np.empty((H, W))
        ok = np.empty((H, W))
        for r in range(H):
            for c in range(W):
                v = img[r, c]
                if v == v:
                    val[r, c] = v
                    ok[r, c] = 1.0
                else:
                    val[r, c] = 0.0
                    ok[r, c] = 0.0
        out = np.empty((H, W))
        top = np.empty(W)
        bot = np.empty(W)
        for r in range(H):
            top[:] = 0.0
            bot[:] = 0.0
            for ii in range(kh):
                rr = r - wy + ii
                if rr < 0 or rr >= H:
                    continue  # fill row: all NaN, contributes nothing
                vrow = val[rr]
                orow = ok[rr]
                for jj in range(kw):
                    k = ker[kh - 1 - ii, kw - 1 - jj]
                    d = jj - wx
                    c0 = -d if d < 0 else 0
                    c1 = W - d if d > 0 else W
                    for c in range(c0, c1):
                        top[c] += vrow[c + d] * k
                        bot[c] += orow[c + d] * k
            for c in range(W):
                out[r, c] = img[r, c] if bot[c] == 0 else top[c] / bot[c]
        return out

from unwise_utils import get_coadd_tile_wcs, zeropointToScale


# ---------------------------------------------------------------------------
# Stage timing.
#
# --destripe costs little extra CPU but a lot of extra wall time, which points
# at blocking I/O rather than computation. Accumulate per-stage wall time in
# each worker process so a run can say where the time actually goes, instead
# of guessing. Accumulating is a couple of time() calls per stage; printing is
# off unless $DESTRIPE_TIMING is set to a frame interval, so this is inert in
# normal runs.
# ---------------------------------------------------------------------------
import time

_STAGE_TIME = {}
_STAGE_N = {}
_FRAMES_TIMED = 0


class _stage(object):
    """Context manager accumulating wall time under `name`."""
    __slots__ = ('name', 't0')

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        dt = time.time() - self.t0
        _STAGE_TIME[self.name] = _STAGE_TIME.get(self.name, 0.0) + dt
        _STAGE_N[self.name] = _STAGE_N.get(self.name, 0) + 1
        return False


def timing_report():
    """One-line summary of accumulated stage times for this process."""
    if not _STAGE_TIME:
        return 'destripe timing: nothing recorded'
    total = sum(_STAGE_TIME.values())
    parts = ['%s %.1fs/%d' % (k, _STAGE_TIME[k], _STAGE_N[k])
             for k in sorted(_STAGE_TIME, key=lambda k: -_STAGE_TIME[k])]
    ti = _load_tile.cache_info()
    return ('destripe timing pid=%d frames=%d total=%.1fs | %s | '
            'tile cache %d/%d hit'
            % (os.getpid(), _FRAMES_TIMED, total, '  '.join(parts),
               ti.hits, ti.hits + ti.misses))


def _maybe_report_timing():
    global _FRAMES_TIMED
    _FRAMES_TIMED += 1
    every = int(os.environ.get('DESTRIPE_TIMING', '0') or 0)
    if every > 0 and (_FRAMES_TIMED % every) == 0:
        # diagnostics only: never let a reporting problem fail the frame
        try:
            print(timing_report())
        except Exception as e:
            print('destripe timing report failed:', e)

# crowdsource is not pip-installed; unwise_bgcorr_coadd.py located it by
# appending to sys.path. Do the same, but from $CROWDSOURCE_DIR when set so
# the path is not baked in. Resolved lazily and cached by get_sky_im().
_CROWDSOURCE_DEFAULTS = [
    "/pscratch/sd/s/shreeb/shreeb/crowdsource/crowdsource",
    "/pscratch/sd/s/shreeb/shreeb/crowdsource",
]
_sky_im = None


def get_sky_im():
    """
    Import crowdsource_base.sky_im, extending sys.path if needed.

    Raises ImportError with the paths tried; callers should invoke this once
    up front (see unwise_coadd.get_destripe_context) so a missing crowdsource
    aborts the job rather than silently failing every frame.
    """
    global _sky_im
    if _sky_im is not None:
        return _sky_im
    tried = []
    for cand in ([os.environ["CROWDSOURCE_DIR"]]
                 if os.environ.get("CROWDSOURCE_DIR") else _CROWDSOURCE_DEFAULTS):
        for p in (cand, os.path.join(cand, "crowdsource")):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.append(p)
            tried.append(p)
    try:
        from crowdsource_base import sky_im
    except ImportError as e:
        raise ImportError(
            "could not import crowdsource_base.sky_im, needed by --destripe; "
            "set $CROWDSOURCE_DIR to your crowdsource checkout. Tried: %s (%s)"
            % (", ".join(tried), e))
    _sky_im = sky_im
    return _sky_im

_TILE_W = 2048
_TILE_PS = 2.75 / 3600.0          # unWISE coadd pixel scale [deg/px]
_EXP_HALFDIAG = 1016 * 2.75 / 3600.0 * np.sqrt(2) / 2   # ~0.549 deg
_OVERLAP_PAD = _EXP_HALFDIAG / _TILE_PS + 20            # ~738 px, +20 px safety for SIP/rounding

# unWISE artifact-mask bit groups
_PSF_BITS = sum(1 << b for b in [0, 1, 2, 3, 4, 5, 7, 8, 11, 12, 13, 14, 15,
                                 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
                                 27, 28, 29, 30])
_GALAXY_BIT = (1 << 9)
_BIGOBJ_BIT = (1 << 10)

_PSF_DILATION = 1
_GALAXY_DILATION = 6
_BIGOBJ_DILATION = 6

# Per-exposure summary statistics; see _collect_stats. Written as FITS header
# cards (by save_lanes) and as unwise_coadd.py WISE-table columns
# (lower-cased) when --destripe is active.
STATS_KEYS = ["BGSTAT", "BGWRANGE", "BGMASKF", "BGSKYMED", "BGSKYRNG",
              "BGLANEAM", "BGCOVF"]
_SENTINEL = -999.0   # FITS headers cannot hold NaN

# Stamped into saved lane corrections as UNW_DSTV, and required to match
# before one is reused as a cache entry. Bump this whenever a change to the
# correction would make previously saved frames wrong: files written by an
# older version are then ignored and recomputed rather than silently reused.
# 1 = unwise_bgcorr_coadd.py wrapper (recomputed its own badbits/zeropoint,
#     omitting bit 19 'hard-saturated' on cryo-phase frames)
# 2 = in-pipeline --destripe, using round 1's own maskbits and zeropoint
# 3 = adds the optional per-channel offset correction (--destripe-channels)
# 4 = saves the lane corrections (save_lanes) instead of corrected frames
DESTRIPE_VERSION = 4


def exposure_overlaps_tile(exp_ra, exp_dec, tile_ra, tile_dec):
    """
    Vectorized, conservative test: True if an exposure centred at (exp_ra, exp_dec)
    can overlap the 2048x2048 unWISE tile centred at (tile_ra, tile_dec), for any
    exposure rotation. Gnomonic projection onto the tile's tangent plane, then
    check against the tile box expanded by the exposure half-diagonal.
    Never drops an exposure that touches the tile; keeps a few that don't.
    """
    a = np.radians(np.asarray(exp_ra, dtype=float))
    d = np.radians(np.asarray(exp_dec, dtype=float))
    a0 = np.radians(tile_ra)
    d0 = np.radians(tile_dec)

    cosc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = np.cos(d) * np.sin(a - a0) / cosc
        eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cosc

    # unWISE tile WCS: CRPIX = (W+1)/2, CD1_1 = -ps, CD2_2 = +ps
    crpix = (_TILE_W + 1) / 2.0
    x = crpix - np.degrees(xi) / _TILE_PS
    y = crpix + np.degrees(eta) / _TILE_PS

    lo, hi = 0.5 - _OVERLAP_PAD, _TILE_W + 0.5 + _OVERLAP_PAD
    return (cosc > 0) & (x > lo) & (x < hi) & (y > lo) & (y < hi)


_ATLAS_COORD_CACHE = {}


def _atlas_tile_coords(atlas_data):
    """Per-worker cache of the atlas SkyCoord array, instead of rebuilding it per exposure."""
    key = id(atlas_data)
    if key not in _ATLAS_COORD_CACHE:
        _ATLAS_COORD_CACHE.clear()  # only one atlas per worker process lifetime
        _ATLAS_COORD_CACHE[key] = SkyCoord(
            ra=atlas_data['CRVAL'][:, 0] * u.deg, dec=atlas_data['CRVAL'][:, 1] * u.deg)
    return _ATLAS_COORD_CACHE[key]


_ATLAS_RADEC_CACHE = {}


def _atlas_radec_map(atlas_data):
    """
    Per-worker cache of {coadd_id: (ra, dec)} from the atlas table's precise
    CRVAL column. Used to build each tile's WCS analytically via
    unwise_utils.get_coadd_tile_wcs -- the same construction unwise_coadd.py
    itself uses for every tile WCS, including the final coadd's own cowcs --
    instead of trusting it to a model/mask FITS file's header, which could
    in principle be stale or written with different precision.
    """
    key = id(atlas_data)
    if key not in _ATLAS_RADEC_CACHE:
        _ATLAS_RADEC_CACHE.clear()  # only one atlas per worker process lifetime
        _ATLAS_RADEC_CACHE[key] = {
            cid.strip(): (float(ra), float(dec))
            for cid, (ra, dec) in zip(atlas_data['COADD_ID'], atlas_data['CRVAL'])
        }
    return _ATLAS_RADEC_CACHE[key]


def get_overlapping_coadds(exp_ra, exp_dec, atlas_data, margin_deg=1.7, overlap_only=True):
    with _stage('overlaps'):
        tile_coords = _atlas_tile_coords(atlas_data)
        exp_coord = SkyCoord(ra=exp_ra * u.deg, dec=exp_dec * u.deg)
        sep = tile_coords.separation(exp_coord)
        matched = atlas_data[sep <= margin_deg * u.deg]
    if overlap_only and len(matched) > 0:
        # Conservative geometric overlap test: drops tiles within the radial
        # margin that can't actually overlap this exposure, so
        # _resample_tile doesn't waste a resample_with_wcs call (and
        # OverlapError) on them.
        keep = exposure_overlaps_tile(exp_ra, exp_dec,
                                      matched['CRVAL'][:, 0], matched['CRVAL'][:, 1])
        matched = matched[keep]
    return [cid.strip() for cid in matched['COADD_ID']]


class _F32NoCopy(np.ndarray):
    """A float32 view whose astype(float32) returns itself.

    resample_with_wcs passes `lim.astype(np.float32)` for every input image
    to the interpolator, i.e. a fresh full-tile copy on every call. Cached
    tile images are already float32, so that copy changes nothing but costs
    a 16 MB memcpy per image per exposure.
    """
    def astype(self, dtype, *args, **kwargs):
        if np.dtype(dtype) == self.dtype:
            return self
        return np.ndarray.astype(self, dtype, *args, **kwargs)


# lanczos3_interpolate reads a (2*3+1) x (2*3+1) footprint, clamped at the
# image edges.
_LANCZOS_FOOTPRINT = 7


def _mask_footprint_state(group):
    """Per tile pixel, 0/1 if every pixel in the Lanczos-3 footprint around
    it is 0/1, else 2. A uniform footprint makes the interpolated value a
    weighted sum of zeros (exactly +-0) or of ones (~1), so `> 0.5` is known
    without interpolating. mode='nearest' covers exactly the edge-clamped
    pixels lanczos3_interpolate reads."""
    u8 = group.view(np.uint8)
    hi = maximum_filter(u8, size=_LANCZOS_FOOTPRINT, mode='nearest')
    lo = minimum_filter(u8, size=_LANCZOS_FOOTPRINT, mode='nearest')
    state = np.full(group.shape, 2, np.uint8)
    state[hi == 0] = 0
    state[lo == 1] = 1
    return state


def _read_model_tile(coadd_id, model_dir, band_num):
    model_path = os.path.join(model_dir, f"{coadd_id}.{band_num}.mod.fits")
    if not os.path.exists(model_path):
        return None

    # ext=1 is full model (stars + sky); ext=2 is sky
    with _stage('model_read'):
        ext_model = fitsio.read(model_path, ext=1)
        ext_sky = fitsio.read(model_path, ext=2)
    stars_nanomag = (np.squeeze(ext_model).astype(np.float64) - np.squeeze(ext_sky).astype(np.float64))
    if stars_nanomag.ndim != 2:
        raise ValueError('model %s has shape %s, expected 2-D'
                         % (model_path, stars_nanomag.shape))
    # resample_with_wcs interpolates in float32 anyway; casting once here is
    # the same cast it would do on every call.
    return np.ascontiguousarray(stars_nanomag.astype(np.float32)).view(_F32NoCopy)


def _read_mask_tile(coadd_id, release):
    msk_path = (
        f"/global/cfs/cdirs/cosmo/work/wise/outputs/merge/{release}/fulldepth/"
        f"{coadd_id[:3]}/{coadd_id}/unwise-{coadd_id}-msk.fits.gz"
    )
    if not os.path.exists(msk_path):
        return None

    with _stage('mask_read'):
        msk_data = fitsio.read(msk_path)
    msk_data = msk_data & ~np.int32(1 << 6)   # drop tile-boundary bit

    # Build the three group masks as clean booleans BEFORE reprojection,
    # so the float32 cast below carries only exact 0.0/1.0 values
    groups = [(msk_data & bits) != 0 for bits in (_PSF_BITS, _GALAXY_BIT, _BIGOBJ_BIT)]
    images = [g.astype(np.float32).view(_F32NoCopy) for g in groups]
    # all three footprint states packed 2 bits each, so one gather serves all
    state = np.zeros(msk_data.shape, np.uint8)
    for k, g in enumerate(groups):
        state |= _mask_footprint_state(g) << (2 * k)
    return images, state


@lru_cache(maxsize=12)
def _load_tile(coadd_id, model_dir, band_num, release, ra, dec):
    """
    Cache a tile's star model, artifact mask groups and canonical WCS per
    worker process -- every exposure overlapping a tile would otherwise
    re-read the same files repeatedly. Either part may be None if missing.

    The WCS comes from get_coadd_tile_wcs(ra, dec) -- analytically, from the
    atlas table -- not from a file header (see _atlas_radec_map).
    """
    return (_read_model_tile(coadd_id, model_dir, band_num),
            _read_mask_tile(coadd_id, release),
            get_coadd_tile_wcs(ra, dec))


_real_lanczos3 = _an_util.lanczos3_interpolate
_lanczos_local = threading.local()


def _lanczos3_dispatch(ixi, iyi, dx, dy, laccs, limages):
    fn = getattr(_lanczos_local, 'fn', None)
    if fn is None:
        return _real_lanczos3(ixi, iyi, dx, dy, laccs, limages)
    return fn(ixi, iyi, dx, dy, laccs, limages)


def _resample_tile(wcs_exp, wcs_mod, model, masks):
    """
    One resample_with_wcs call for a tile's model and its three mask groups;
    they share the tile WCS, so the pixel mapping is computed once.

    The model is Lanczos-interpolated as before. Each mask group only needs
    `interpolated > 0.5`, so pixels with a uniform footprint are decided from
    _mask_footprint_state and the interpolator runs only on the rest, giving
    the same booleans as interpolating everything.

    Returns (Yo, Xo, model_values or None, [psf, galaxy, bigobj] bools or None).
    """
    images = [] if model is None else [model]
    if masks is not None:
        images += masks[0]
    out = {}

    def interp(ixi, iyi, dx, dy, laccs, limages):
        if model is not None:
            _real_lanczos3(ixi, iyi, dx, dy, laccs[:1], limages[:1])
        if masks is None:
            out['masks'] = None
            return
        state = masks[1].reshape(-1)[iyi.astype(np.intp) * masks[1].shape[1] + ixi]
        bools = []
        for k, img in enumerate(masks[0]):
            s = (state >> (2 * k)) & 3
            b = s == 1
            mixed = np.flatnonzero(s == 2)
            if len(mixed):
                acc = np.zeros(len(mixed), np.float32)
                _real_lanczos3(ixi[mixed], iyi[mixed], dx[mixed], dy[mixed], [acc], [img])
                b[mixed] = acc > 0.5
            bools.append(b)
        out['masks'] = bools

    _an_util.lanczos3_interpolate = _lanczos3_dispatch
    _lanczos_local.fn = interp
    try:
        Yo, Xo, Yi, Xi, rims = resample_with_wcs(wcs_exp, wcs_mod, images, 3)
    finally:
        _lanczos_local.fn = None
    if 'masks' not in out:
        raise RuntimeError('resample_with_wcs no longer calls lanczos3_interpolate')
    return Yo, Xo, (rims[0] if model is not None else None), out['masks']


def _dilate(mask, iterations):
    """binary_dilation(mask, iterations=iterations) with its default
    (4-connected cross) structure, as shifted ORs."""
    out = np.array(mask, dtype=bool)
    for _ in range(iterations):
        if not out.any():
            break
        prev = out.copy()
        out[1:] |= prev[:-1]
        out[:-1] |= prev[1:]
        out[:, 1:] |= prev[:, :-1]
        out[:, :-1] |= prev[:, 1:]
    return out


def project_tiles_onto_exposure(coadd_ids, model_dir, band_num, release, wcs_exp, shape_out, atlas_data):
    """
    Average projected star model and dilated artifact mask over all
    overlapping tiles. Returns (sum_stars, weight, unwise_flagged).
    """
    sum_stars = np.zeros(shape_out, dtype=np.float64)
    weight = np.zeros(shape_out, dtype=np.float64)
    groups = [np.zeros(shape_out, dtype=bool) for _ in range(3)]

    radec = _atlas_radec_map(atlas_data)
    for coadd_id in coadd_ids:
        ra, dec = radec[coadd_id]
        model, masks, wcs_mod = _load_tile(coadd_id, model_dir, band_num, release, ra, dec)
        if model is None:
            print(f"  [destripe] model not found: {os.path.join(model_dir, coadd_id + '.' + str(band_num) + '.mod.fits')}")
            if masks is None:
                continue
        try:
            with _stage('resample'):
                Yo, Xo, vals, bools = _resample_tile(wcs_exp, wcs_mod, model, masks)
        except OverlapError:
            continue
        flat = Yo.astype(np.intp) * shape_out[1] + Xo    # (Yo, Xo) pairs are unique
        if vals is not None:
            vals = np.asarray(vals, dtype=np.float64)
            ok = np.isfinite(vals)
            if not ok.all():
                flat_ok, vals = flat[ok], vals[ok]
            else:
                flat_ok = flat
            sum_stars.reshape(-1)[flat_ok] += vals
            weight.reshape(-1)[flat_ok] += 1.0
        if bools is not None:
            for g, b in zip(groups, bools):
                g.reshape(-1)[flat[b]] = True

    unwise_flagged = (
        _dilate(groups[0], _PSF_DILATION) |
        _dilate(groups[1], _GALAXY_DILATION) |
        _dilate(groups[2], _BIGOBJ_DILATION)
    )
    return sum_stars, weight, unwise_flagged


def estimate_sky(residual, goodmask, star_mask, unwise_mask, npix=100):
    """
    Estimate 2D spatially varying sky from residual image.
    Uses full mask (goodmask + star_mask + unwise_mask) to exclude
    bright stars, galaxy wings, and artifact regions before fitting.
    """
    sky_im = get_sky_im()
    sky_weight = np.ones(residual.shape, dtype='f4')
    if goodmask is not None:
        sky_weight[~goodmask] = 0.

    sky_weight[star_mask] = 0.
    sky_weight[unwise_mask] = 0.
    sky_weight[~np.isfinite(residual)] = 0.

    sky_map = sky_im(residual.astype('f4'), weight=sky_weight, npix=npix, order=1)
    return sky_map


_KERNEL_SPECTRA = {}


def _smooth(a, sigma, truncate=4.0, min_fft_sigma=8.0, block=32):
    """Gaussian smoothing, equivalent to scipy's gaussian_filter.

    mask_stars smooths with sigma = 100/2.355 and again with four times that.
    At sigma=170 on a 1016-pixel frame scipy builds a 1361-tap kernel, wider
    than the image, and evaluates it directly at every pixel; those two calls
    alone were two thirds of the whole destripe runtime.

    Convolution is far cheaper in the Fourier domain at this kernel size. Using
    scipy's own sampled-and-normalised kernel and symmetric padding (numpy's
    'symmetric' is scipy's 'reflect') reproduces gaussian_filter to ~2e-15,
    i.e. float round-off, so the 5-sigma mask thresholds downstream cannot
    flip. Small sigma falls back to the direct filter, where FFT overhead would
    not pay for itself.

    Rows are transformed `block` at a time so the padded buffer stays in cache;
    each row's transform is independent of the others, so the result is
    bit-identical to transforming all rows at once.

    The input must be finite: a single NaN would contaminate the entire output
    via the transform, so non-finite input takes the direct path instead.
    """
    if sigma < min_fft_sigma or not np.all(np.isfinite(a)):
        return gaussian_filter(a, sigma=sigma, truncate=truncate)

    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kern = np.exp(-0.5 / (sigma * sigma) * x * x)
    kern /= kern.sum()

    out = np.asarray(a, dtype=np.float64)
    for axis in (0, 1):
        src = np.moveaxis(out, axis, -1)
        n = src.shape[-1]
        length = next_fast_len(n + 2 * radius + kern.size - 1)
        key = (sigma, truncate, length)
        kspec = _KERNEL_SPECTRA.get(key)
        if kspec is None:
            kspec = _KERNEL_SPECTRA[key] = rfft(kern, length)
        rows = src if src.ndim == 2 else src.reshape(-1, n)
        res = np.empty(rows.shape)
        # symmetric padding (as np.pad mode='symmetric') written straight into
        # the zero-filled transform buffer rfft(padded, length) would build
        buf = np.zeros((min(block, len(rows)), length))
        for r0 in range(0, len(rows), block):
            r = rows[r0:r0 + block]
            b = buf[:len(r)]
            if radius <= n:
                b[:, radius:radius + n] = r
                b[:, :radius] = r[:, radius - 1::-1] if radius else r[:, :0]
                b[:, radius + n:n + 2 * radius] = r[:, :n - radius - 1:-1] if n > radius else r[:, ::-1]
            else:
                b[:, :n + 2 * radius] = np.pad(r, [(0, 0), (radius, radius)], mode='symmetric')
            spec = rfft(b, axis=-1)
            spec *= kspec
            res[r0:r0 + len(r)] = irfft(spec, length, axis=-1)[:, 2 * radius:2 * radius + n]
        out = np.moveaxis(res.reshape(src.shape), -1, axis)
    return out


def _box_convolve(work):
    """convolve(work, Box2DKernel(4), nan_treatment='interpolate',
    boundary='fill', fill_value=np.nan, preserve_nan=False), through the
    numba version when the input takes astropy's NaN-interpolating path."""
    kernel = Box2DKernel(4)
    if (_convolve_nan_interp_c is None or work.dtype != np.float64
            or work.ndim != 2 or not np.isnan(work.sum())):
        return convolve(work, kernel, nan_treatment='interpolate', boundary='fill',
                        fill_value=np.nan, preserve_nan=False)
    result = _convolve_nan_interp_c(np.ascontiguousarray(work),
                                    np.ascontiguousarray(kernel.array, dtype=np.float64))
    if np.isnan(result.sum()):
        warnings.warn(
            "nan_treatment='interpolate', however, NaN values detected "
            "post convolution. A contiguous region of NaN values, larger "
            "than the kernel size, are present in the input array. "
            "Increase the kernel size to avoid this.",
            AstropyUserWarning,
        )
    return result


def mask_stars(flat_residual, star_mask, unwise_mask, goodmask=None, k_sigma=5.0, rms_fwhm=100, rms_threshold=3):

    work = flat_residual.copy()

    if goodmask is not None:
        work[~goodmask] = np.nan

    work[star_mask] = np.nan

    if unwise_mask is not None:
        work[unwise_mask] = np.nan

    # Compact outliers: > k robust sigma from this exposure's own median
    good = work[np.isfinite(work)]
    center = np.median(good)
    # astropy's mad_std(good), reusing the median just computed
    sigma = np.median(np.abs(good - center), overwrite_input=True) * 1.482602218505602
    bright_locs = np.abs(work - center) > k_sigma * sigma
    bright_mask = _dilate(bright_locs, 2)
    work[bright_mask] = np.nan

    # # Gaussian filter on work
    work_rms = _box_convolve(work)

    # --- Local statistics setup ---
    valid = np.isfinite(work_rms).astype(float)
    work_filled = np.where(np.isfinite(work_rms), work_rms, 0.0)
    sigma_rms = rms_fwhm / 2.355

    sm_mask = _smooth(valid, sigma_rms)
    sm_mean = _smooth(work_filled, sigma_rms)
    sm_mean2 = _smooth(work_filled**2, sigma_rms)

    # np.where evaluates both branches, so divide only where the denominator
    # is usable rather than computing 0/0 and discarding it.
    ok = sm_mask > 0.1
    mean_map = np.zeros_like(sm_mean)
    np.divide(sm_mean, sm_mask, out=mean_map, where=ok)
    mean2_map = np.zeros_like(sm_mean2)
    np.divide(sm_mean2, sm_mask, out=mean2_map, where=ok)
    rms_map = np.full_like(sm_mean, np.nan)
    np.sqrt(np.maximum(mean2_map - mean_map**2, 0.0), out=rms_map, where=ok)

    # --- Cut 1: high local scatter ---
    rms_flag = np.isfinite(rms_map) & (rms_map > rms_threshold)
    work[rms_flag] = np.nan

    # --- Cut 2: smooth coherent excess, hysteresis ---
    broad_sigma = 4.0 * sigma_rms
    sm_mask_b = _smooth(valid, broad_sigma)
    sm_mean_b = _smooth(work_filled, broad_sigma)
    mean_map_ambient = np.zeros_like(sm_mean_b)
    np.divide(sm_mean_b, sm_mask_b, out=mean_map_ambient, where=sm_mask_b > 0.1)
    mean_map_hp = mean_map - mean_map_ambient

    _, hp_center, hp_noise = sigma_clipped_stats(
        mean_map_hp[sm_mask > 0.5], sigma=3.0, maxiters=5
    )
    n_sigma_mean = 5.0
    n_sigma_grow = 2.5

    sig_map = np.zeros_like(mean_map_hp)
    valid_hp = np.isfinite(mean_map_hp)
    sig_map[valid_hp] = (mean_map_hp[valid_hp] - hp_center) / hp_noise

    seed_mask = (sm_mask > 0.3) & (np.abs(sig_map) > n_sigma_mean)
    grow_mask = (sm_mask > 0.3) & (np.abs(sig_map) > n_sigma_grow)

    labeled, n_labels = label(grow_mask)
    # components of grow_mask containing a seed pixel (label 0 = background)
    seeded = np.zeros(n_labels + 1, dtype=bool)
    seeded[labeled[seed_mask]] = True
    seeded[0] = False
    coherent_excess = seeded[labeled]
    work[coherent_excess] = np.nan
    return work, star_mask | unwise_mask, bright_locs, rms_flag, coherent_excess


def _nanmedian_small(a, axis):
    """np.nanmedian(a, axis) for a 2-D float array whose `axis` is shorter
    than 600, where numpy goes through np.ma.median: sort with NaNs last,
    take the middle pair, sum it along the axis, / 2, NaN for an all-NaN
    slice. Done here without the masked-array machinery, with the same
    argsort on the same inf-filled data so even ties order identically, and
    the same ndarray.sum reduction (which turns -0.0 + -0.0 into +0.0)."""
    nan = np.isnan(a)
    order = np.argsort(np.where(nan, np.inf, a), axis=axis)
    srt = np.take_along_axis(a, order, axis=axis)
    count = a.shape[axis] - nan.sum(axis=axis, keepdims=True)
    h = count // 2
    lo = np.where(count % 2 == 1, h, h - 1)
    lh = np.concatenate([np.maximum(lo, 0), np.minimum(h, a.shape[axis] - 1)], axis=axis)
    pair = np.take_along_axis(srt, lh, axis=axis)
    # np.ma swaps a masked (NaN) pick, possible when +inf ties, for +inf
    pair[np.isnan(pair)] = np.inf
    med = pair.sum(axis=axis, keepdims=True)
    np.true_divide(med, 2., out=med)
    med[count == 0] = np.nan
    return np.squeeze(med, axis=axis)


def apply_lane_correction(work_res, flat_residual, band, unwise_mask=None):
    """
    Lane correction only: removes stripes pattern per 64-pixel channel.
    W1: collapses across 64 columns per channel -> corrects along rows
    W2: collapses across 64 rows per channel -> corrects along columns

    work_res  -- star masked residual, used for ESTIMATING the correction
    flat_residual -- unmasked residual, correction is APPLIED here
    Followed by a high pass filter to remove residual large-scale structure.
    """
    lanes = lane_patterns(work_res, band)
    return flat_residual - lane_image(lanes, band, flat_residual.shape)


def lane_patterns(work_res, band):
    """
    The 1-D stripe correction of each of the 16 lanes (see
    apply_lane_correction), as a (16, 1016) float64 array: row i is the value
    subtracted along lane i (W1: per image row, W2: per image column).
    """
    lanes = []
    lane_width = 64
    n_lanes = 16
    smooth_sigma = 3.0
    hp_sigma = 20
    short_axis = 1 if band == 1 else 0

    for i in range(n_lanes):
        s = i * lane_width
        e = min((i + 1) * lane_width, 1016)
        lane_width = e - s  # last lane is < 64
        slc = (slice(None), slice(s, e)) if band == 1 else (slice(s, e), slice(None))

        # Zero out positions with too few valid pixels -- sparse rows/cols
        # occur when a large galaxy dominates the lane. The median of <10
        # pixels is unreliable and can bias the correction.
        n_valid = np.sum(np.isfinite(work_res[slc]), axis=short_axis)
        work_slice = work_res[slc].copy()
        if band == 1:
            work_slice[n_valid < 0.4 * lane_width, :] = np.nan   # mask sparse rows
        else:
            work_slice[:, n_valid < 0.4 * lane_width] = np.nan   # mask sparse columns

        # Estimate from star-masked residual
        pattern = _nanmedian_small(work_slice, short_axis)
        sparse_mask = ~np.isfinite(pattern)

        if sparse_mask.any() and (~sparse_mask).sum() > 2:
            x = np.arange(len(pattern))
            pattern = np.interp(x, x[~sparse_mask], pattern[~sparse_mask])
        else:
            pattern = np.nan_to_num(pattern, nan=0.0)
        cc = pattern #gaussian_filter1d(pattern, sigma=smooth_sigma)

        cc_highpass = cc - gaussian_filter1d(cc, sigma=hp_sigma)
        cc_highpass[sparse_mask] = 0.0  # no correction at sparse position
        lanes.append(cc_highpass)

    return np.array(lanes)


def lane_image(lanes, band, shape):
    """Expand the (16, 1016) lane corrections to a full image of `shape`."""
    img = np.zeros(shape, np.float64)
    for i, cc in enumerate(lanes):
        s = i * 64
        e = min((i + 1) * 64, 1016)
        if band == 1:
            img[:, s:e] = cc[:, None]
        else:
            img[s:e, :] = cc[None, :]
    return img


def apply_lanes(fullimg, lanes, band, uncorrected=None):
    """
    Rebuild a corrected frame from float32 lanes: `fullimg` minus the lane
    corrections, except at `uncorrected` pixels (no star model or sky
    estimate there) and non-finite pixels, which keep their input value.
    destripe_frame(return_lanes=True) uses this too, so computing and
    reloading give the same frame bit for bit. It differs from the float64
    formula (return_lanes=False) only by float32 rounding of the lanes
    (<~6e-5 DN).
    """
    out = fullimg - lane_image(lanes, band, fullimg.shape)
    keep = ~np.isfinite(out)
    if uncorrected is not None:
        keep |= uncorrected
    out[keep] = fullimg[keep]
    return out.astype(fullimg.dtype)


def _fin(x):
    x = float(x)
    return x if np.isfinite(x) else _SENTINEL


def _collect_stats(status, weight, work_res=None, sky_map=None, lane_corr=None, work_range=np.nan):
    """Per-exposure summary numbers, header-safe."""
    return {
        "BGSTAT": status,                                              # OK / NOPROJ / BIGSKY
        "BGWRANGE": _fin(work_range),                                  # p95 - p5 of work_res [DN]
        "BGMASKF": _fin(np.isnan(work_res).mean()) if work_res is not None else _SENTINEL,
        "BGSKYMED": _fin(np.nanmedian(sky_map)) if sky_map is not None else _SENTINEL,
        "BGSKYRNG": _fin(np.subtract(*np.nanpercentile(sky_map, [95, 5])))
                    if sky_map is not None else _SENTINEL,             # sky gradient [DN]
        "BGLANEAM": _fin(np.nanstd(lane_corr)) if lane_corr is not None else _SENTINEL,  # applied stripe amplitude [DN]
        "BGCOVF": _fin((weight > 0).mean()) if weight is not None else _SENTINEL,        # coadd model coverage
    }


def failed_stats():
    """Stats for a frame where the correction raised an exception."""
    return _collect_stats("FAILED", None)


def destripe_frame(fullimg, fullgood, wcs_exp, zp, ra_exp, dec_exp, atlas_data,
                    model_dir, band_num, release,
                    star_dn_threshold=30.0, dilation_iters=4, unwise_dilation_iters=1,
                    sky_gradient_limit=300.0, return_lanes=False):
    """
    Correct one full L1b frame already loaded in memory (no file I/O for the
    frame itself -- the caller, unwise_coadd.py's round 1, has already read
    int/unc/msk). `fullgood` is the caller's own hardware-mask-derived
    good-pixel map (same maskbits used for round 1's own goodmask), so the
    correction's pixel rejection is identical to round 1's.

    Returns (corrected_image, stats), or with return_lanes=True
    (corrected_image, stats, lanes, uncorrected) -- what save_lanes stores;
    lanes is None when the frame is not corrected. With return_lanes=True the
    lanes are float32 and the image is built from them by apply_lanes.
    `corrected_image` is `fullimg`
    unmodified (same array) for the NOPROJ case (no overlapping model found
    -- e.g. no coadd tile has been built yet for this sky position) and for
    the BIGSKY case (residual sky gradient too large to trust the
    correction -- likely a bright extended source or moonlight); only the
    OK case returns an actually-corrected image.
    """
    shape_out = fullimg.shape
    coadd_ids = get_overlapping_coadds(ra_exp, dec_exp, atlas_data)

    sum_stars, weight, unwise_flagged = project_tiles_onto_exposure(
        coadd_ids, model_dir, band_num, release, wcs_exp, shape_out, atlas_data)

    if weight.max() == 0:
        stats = _collect_stats("NOPROJ", weight)
        return (fullimg, stats, None, None) if return_lanes else (fullimg, stats)

    with np.errstate(divide='ignore', invalid='ignore'):
        avg_stars_nm = np.where(weight > 0, sum_stars / weight, np.nan)

    # Convert the model (nanomaggies, zeropoint 22.5) to this frame's DN,
    # using the exact same zp (and formula) unwise_coadd.py's round 1 used
    # to compute `zp` in the first place -- see unwise_utils.zeropointToScale.
    stars_dn = avg_stars_nm * zeropointToScale(zp)
    residual = fullimg - stars_dn

    with _stage('dilate'):
        star_locs = (stars_dn > star_dn_threshold)
        star_mask = _dilate(star_locs, dilation_iters)
        unwise_mask = _dilate(unwise_flagged, unwise_dilation_iters)

    with _stage('sky'):
        sky_map = estimate_sky(residual, fullgood, star_mask, unwise_mask, npix=100)
    flat_residual = residual - sky_map

    with _stage('mask_stars'):
        work_res, combined_mask, _, _, _ = mask_stars(
            flat_residual, star_mask=star_mask, unwise_mask=unwise_mask, goodmask=fullgood,
        )

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p5, p95 = np.nanpercentile(work_res, [5, 95])
        work_range = p95 - p5

    if work_range > sky_gradient_limit:
        stats = _collect_stats("BIGSKY", weight, work_res, sky_map, None, work_range)
        return (fullimg, stats, None, None) if return_lanes else (fullimg, stats)

    with _stage('lane'):
        lanes = lane_patterns(work_res, band_num)
        corr_work_res = flat_residual - lane_image(lanes, band_num, flat_residual.shape)

    corrected = corr_work_res + stars_dn + sky_map

    nan_mask = ~np.isfinite(corrected)
    corrected[nan_mask] = fullimg[nan_mask]

    # For save_lanes: pixels without a star model or sky estimate, which
    # keep their input value.
    uncorrected = ~np.isfinite(stars_dn + sky_map)
    if not uncorrected.any():
        uncorrected = None

    stats = _collect_stats("OK", weight, work_res, sky_map, flat_residual - corr_work_res, work_range)
    _maybe_report_timing()
    if return_lanes:
        # Lanes are saved as float32. Apply exactly those, the same way a
        # later run reusing them does, so a frame's correction is identical
        # whether it is computed here or reloaded.
        lanes = lanes.astype(np.float32)
        return apply_lanes(fullimg, lanes, band_num, uncorrected), stats, lanes, uncorrected
    corrected = corrected.astype(fullimg.dtype)
    return corrected, stats


def lanes_path(savedir, intfn):
    """Where the lane corrections of L1b frame `intfn` are saved, mirroring
    unwise_utils.get_l1b_file's directory layout under `savedir`:
    <savedir>/<scan_id[-2:]>/<scan_id>/<frame_num>/<basename with -int- -> -lanes->."""
    base = os.path.basename(intfn).replace('.gz', '').replace('-int-', '-lanes-')
    scan_id = base[:6]
    frame_dir = base[6:9]
    return os.path.join(savedir, scan_id[-2:], scan_id, frame_dir, base)


def save_lanes(output_path, stats, lanes=None, uncorrected=None):
    """
    Save one frame's correction: the (16, 1016) lane corrections, as
    float32 to halve the storage (see apply_lanes),
    the per-frame stats as header cards, and -- only if any -- the mask of
    pixels left uncorrected. NOPROJ/BIGSKY frames (not corrected) are saved
    with their stats and no lanes, so they are not recomputed either.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    hdr = fitsio.FITSHDR()
    for k in STATS_KEYS:
        v = stats[k]
        if not isinstance(v, str):
            # The frames table stores stats as float32. Header cards keep only
            # 15 digits, which can flip float64 -> float32 rounding, so store
            # the float32 value itself (exact in 15 digits).
            v = float(np.float32(v))
        hdr.add_record({"name": k, "value": v})
    hdr.add_record({"name": "UNW_DSTV", "value": DESTRIPE_VERSION,
                    "comment": "unWISE stripe-correction version"})
    if lanes is None:
        lanes = np.zeros(1, np.float32)  # placeholder; fitsio needs data
    tmp = f"{output_path}.{os.uname().nodename}.{os.getpid()}.tmp"
    with fitsio.FITS(tmp, 'rw', clobber=True) as F:
        F.write(np.ascontiguousarray(lanes, np.float32), header=hdr, extname='LANES')
        if uncorrected is not None:
            F.write(uncorrected.astype(np.uint8), extname='UNCORR', compress='GZIP')
    os.replace(tmp, output_path)


def load_lanes(path, shape):
    """
    Read back a correction written by save_lanes, for a frame of `shape`.
    Returns (lanes, uncorrected, stats) -- lanes is None for a frame that was
    not corrected (NOPROJ/BIGSKY) -- or None if the file is absent,
    unreadable, inconsistent, or was not written by DESTRIPE_VERSION.

    The correction depends only on per-frame inputs, so it is valid for any
    tile. Returning None simply means "recompute", so every failure mode here
    is non-fatal by construction.
    """
    try:
        with fitsio.FITS(path) as F:
            hdr = F['LANES'].read_header()
            if int(hdr["UNW_DSTV"]) != DESTRIPE_VERSION:
                return None
            stats = {}
            for k in STATS_KEYS:
                v = hdr[k]
                stats[k] = v.strip() if isinstance(v, str) else float(v)
            if stats["BGSTAT"] not in ("OK", "NOPROJ", "BIGSKY"):
                return None
            if stats["BGSTAT"] != "OK":
                return None, None, stats
            lanes = F['LANES'].read()
            if (lanes.shape != (16, 1016) or lanes.dtype.kind != 'f'
                    or lanes.dtype.itemsize != 4 or shape != (1016, 1016)):
                return None
            lanes = lanes.astype(np.float32)
            uncorrected = None
            if 'UNCORR' in F:
                uncorrected = F['UNCORR'].read().astype(bool)
                if uncorrected.shape != shape:
                    return None
    except Exception:
        return None
    return lanes, uncorrected, stats
