/*
 * C accelerator for destripe_utils.mask_stars.
 *
 * convolve_nan_interp(image, kernel) reproduces
 *
 *     astropy.convolution.convolve(image, kernel, nan_treatment='interpolate',
 *                                  boundary='fill', fill_value=np.nan,
 *                                  preserve_nan=False)
 *
 * for a 2-D float64 image that contains at least one NaN (the case where
 * astropy takes its NaN-interpolating path), bit for bit:
 *
 *   - each output pixel sums val*ker and ker over the kernel footprint in
 *     astropy's order (kernel rows, then columns, kernel flipped), skipping
 *     NaN and out-of-image pixels, then divides top/bot;
 *   - a pixel whose footprint is all NaN gets its own (NaN) value back.
 *
 * astropy loops pixel by pixel; here the innermost loop runs along an output
 * row so the compiler can vectorise it, while every pixel still receives its
 * terms in the same order. A NaN neighbour adds +-0 rather than being
 * skipped: the accumulators start at +0 and can never become -0, so adding a
 * signed zero leaves them unchanged.
 *
 * Must be compiled without -ffast-math and with -ffp-contract=off so that
 * top += val*ker stays a separate multiply and add, as in astropy.
 *
 * Build:  python setup_patch.py build_ext --inplace
 * If it is not built, destripe_utils falls back to astropy.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>
#include <string.h>

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

static void convolve_rows(const double *img, npy_intp H, npy_intp W,
                          const double *ker, npy_intp kh, npy_intp kw,
                          double *out, double *top, double *bot)
{
    const npy_intp wy = kh / 2, wx = kw / 2;
    npy_intp r, ii, jj, c;

    for (r = 0; r < H; r++) {
        memset(top, 0, W * sizeof(double));
        memset(bot, 0, W * sizeof(double));
        for (ii = 0; ii < kh; ii++) {
            const npy_intp rr = r - wy + ii;
            if (rr < 0 || rr >= H)
                continue;              /* fill row: all NaN, contributes nothing */
            const double *row = img + rr * W;
            for (jj = 0; jj < kw; jj++) {
                const double k = ker[(kh - 1 - ii) * kw + (kw - 1 - jj)];
                const npy_intp d = jj - wx;
                const npy_intp c0 = d < 0 ? -d : 0;
                const npy_intp c1 = d > 0 ? W - d : W;
                for (c = c0; c < c1; c++) {
                    const double v = row[c + d];
                    const int ok = (v == v);
                    top[c] += (ok ? v : 0.0) * k;
                    bot[c] += ok ? k : 0.0;
                }
            }
        }
        const double *self = img + r * W;
        double *o = out + r * W;
        for (c = 0; c < W; c++)
            o[c] = (bot[c] == 0) ? self[c] : top[c] / bot[c];
    }
}

static PyObject *convolve_nan_interp(PyObject *self, PyObject *args)
{
    PyObject *py_img, *py_ker;
    if (!PyArg_ParseTuple(args, "OO", &py_img, &py_ker))
        return NULL;

    PyArrayObject *img = (PyArrayObject *)PyArray_FROMANY(
        py_img, NPY_DOUBLE, 2, 2, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!img)
        return NULL;
    PyArrayObject *ker = (PyArrayObject *)PyArray_FROMANY(
        py_ker, NPY_DOUBLE, 2, 2, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!ker) {
        Py_DECREF(img);
        return NULL;
    }

    const npy_intp H = PyArray_DIM(img, 0), W = PyArray_DIM(img, 1);
    const npy_intp kh = PyArray_DIM(ker, 0), kw = PyArray_DIM(ker, 1);
    if (kh % 2 == 0 || kw % 2 == 0) {
        PyErr_SetString(PyExc_ValueError, "kernel axes must be odd");
        Py_DECREF(img);
        Py_DECREF(ker);
        return NULL;
    }

    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(2, PyArray_DIMS(img), NPY_DOUBLE);
    double *top = malloc(2 * (W > 0 ? W : 1) * sizeof(double));
    if (!out || !top) {
        Py_XDECREF(out);
        free(top);
        Py_DECREF(img);
        Py_DECREF(ker);
        return PyErr_NoMemory();
    }

    Py_BEGIN_ALLOW_THREADS
    convolve_rows((const double *)PyArray_DATA(img), H, W,
                  (const double *)PyArray_DATA(ker), kh, kw,
                  (double *)PyArray_DATA(out), top, top + W);
    Py_END_ALLOW_THREADS

    free(top);
    Py_DECREF(img);
    Py_DECREF(ker);
    return (PyObject *)out;
}

static PyMethodDef methods[] = {
    {"convolve_nan_interp", convolve_nan_interp, METH_VARARGS,
     "astropy convolve(nan_treatment='interpolate', boundary='fill', "
     "fill_value=nan) for 2-D float64 input containing NaN"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_destripe_c", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__destripe_c(void)
{
    import_array();
    return PyModule_Create(&moduledef);
}
