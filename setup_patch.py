"""
Builds the optional C accelerators: patch_image (_patch_image) and the
destripe NaN-interpolating box convolution (_destripe_c).

    python setup_patch.py build_ext --inplace

fast_patch.py and destripe_utils.py import these if present and silently use
their numpy/astropy implementations if not, so building is optional and the
pipeline produces identical output either way.
"""
import numpy as np
from setuptools import setup, Extension

setup(
    name='unwise_patch_image',
    ext_modules=[
        Extension('_patch_image',
                  sources=['_patch_image.c'],
                  include_dirs=[np.get_include()],
                  extra_compile_args=['-O2', '-fno-fast-math']),
        Extension('_destripe_c',
                  sources=['_destripe_c.c'],
                  include_dirs=[np.get_include()],
                  extra_compile_args=['-O3', '-fno-fast-math', '-ffp-contract=off']),
    ],
)
