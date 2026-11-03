'''
On-disk column cache for the WISE metadata tables.

Reading the frame metadata is the largest remaining phase of a coadd. The
tables live on CFS, every tile re-reads the same files, and the index alone
is ~30 million rows of which a few thousand survive the RA,Dec cut.

This module caches the exact columns a caller asks for as .npy files on a
fast filesystem (scratch), then memory-maps them on later reads. Two things
make that a win even when the cache is cold on this node:

  * scratch is substantially faster than CFS, and
  * .npy needs no FITS parsing or byte-swapping -- the bytes on disk are
    already the array.

The arrays are saved exactly as fits_table returned them, preserving dtype
and byte order (the FITS columns are big-endian, e.g. '>f8'), so values
compare bit-for-bit with an uncached read.

The cache is opt-in: set UNWISE_META_CACHE to a writable directory. With it
unset, callers fall through to a plain fits_table() read.

Invalidation is by (realpath, size, mtime_ns, column set). If a source file
is touched or replaced, the key changes and the stale entry is simply never
read again. Entries are published by renaming a fully-written temporary
directory into place, so a crashed or concurrent writer can never expose a
half-written entry.
'''
from __future__ import print_function

import hashlib
import json
import os
import shutil
import tempfile

import numpy as np

from astrometry.util.fits import fits_table


def cache_dir():
    '''Configured cache directory, or None when caching is disabled.'''
    d = os.environ.get('UNWISE_META_CACHE')
    if d is None or d.strip() == '':
        return None
    return d


def _key(path, columns):
    '''Identify a source file and column set.

    mtime_ns and size are part of the key so that replacing a metadata table
    silently retires every entry derived from the old one.
    '''
    st = os.stat(path)
    payload = json.dumps({
        'path': os.path.realpath(path),
        'size': st.st_size,
        'mtime_ns': getattr(st, 'st_mtime_ns', int(st.st_mtime * 1e9)),
        # Sorted so that the same columns requested in a different order
        # share one entry; the caller's order is irrelevant to the contents.
        'columns': sorted(columns),
    }, sort_keys=True)
    digest = hashlib.sha1(payload.encode('utf-8')).hexdigest()[:20]
    return '%s.%s' % (os.path.basename(path), digest)


def _load(entry, mmap=True):
    '''Rebuild a table from a cache entry, or return None if unusable.'''
    meta_fn = os.path.join(entry, 'meta.json')
    if not os.path.exists(meta_fn):
        return None
    try:
        with open(meta_fn) as f:
            meta = json.load(f)
    except Exception:
        return None
    if not meta.get('complete'):
        return None

    T = fits_table()
    mode = 'r' if mmap else None
    for col in meta['columns']:
        fn = os.path.join(entry, col + '.npy')
        if not os.path.exists(fn):
            return None
        try:
            # allow_pickle stays False: these are plain numeric/string
            # arrays, and a cache file should never be able to execute code.
            arr = np.load(fn, mmap_mode=mode, allow_pickle=False)
        except Exception:
            return None
        T.set(col, arr)
    if len(T) != meta['nrows']:
        return None
    return T


def _store(entry, T):
    '''Write a cache entry, publishing it atomically.'''
    # The columns actually returned, which may be fewer than those requested
    # if the source file does not carry them all. The requested set is
    # already part of the key, so recording what was really read keeps a
    # later load faithful to what a direct read would have produced.
    columns = list(T.get_columns())
    parent = os.path.dirname(entry)
    try:
        os.makedirs(parent)
    except OSError:
        if not os.path.isdir(parent):
            raise
    tmp = tempfile.mkdtemp(prefix='.tmp-', dir=parent)
    try:
        for col in columns:
            np.save(os.path.join(tmp, col + '.npy'), T.get(col),
                    allow_pickle=False)
        # meta.json is written last and carries 'complete', so an entry is
        # only ever considered valid once every column is on disk.
        with open(os.path.join(tmp, 'meta.json'), 'w') as f:
            json.dump({'columns': list(columns), 'nrows': len(T),
                       'complete': True}, f)
        os.rename(tmp, entry)
    except OSError:
        # Another process published the same entry first, or the filesystem
        # refused the write. Either way the caller already has the data, so
        # a cache miss next time is the only cost.
        shutil.rmtree(tmp, ignore_errors=True)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def cached_fits_table(fn, columns, mmap=True):
    '''fits_table(fn, columns=columns), served from the column cache.

    Returns exactly the columns requested, with the same values and dtypes a
    direct read would give. Falls back to a direct read whenever the cache is
    disabled or unusable, so this can never be the reason a coadd fails.

    The returned arrays may be read-only memory maps; callers must treat them
    as immutable and index or cut them before modifying anything.
    '''
    root = cache_dir()
    if root is None:
        return fits_table(fn, columns=columns)

    try:
        entry = os.path.join(root, _key(fn, columns))
    except OSError:
        return fits_table(fn, columns=columns)

    T = _load(entry, mmap=mmap)
    if T is not None:
        return T

    T = fits_table(fn, columns=columns)
    try:
        _store(entry, T)
    except Exception as e:
        # Caching is an optimization; never let it break a run.
        print('Warning: could not cache', fn, ':', e)
    return T
