"""Thin ctypes binding over the mantissa shared library.

The library can be compiled for any storage dtype (see config.h; the default is
bfloat16). This binding stays dtype-agnostic by calling the float32 entry point
`tk_linear_forward_f32`: Python always passes plain float buffers, and the C
side quantizes them through whatever storage type it was built for. So the same
Python code exercises float32, bfloat16, fp8, ... just by rebuilding the lib.
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
import threading
import weakref as _weakref
from array import array
from pathlib import Path

try:                                   # optional: enables a zero-copy fast path
    import numpy as _np
except ImportError:                    # binding works without it (plain lists)
    _np = None

__all__ = ["Mantissa", "Prepared", "Trainer", "Session",
           "IDENTITY", "STEP", "SIGN", "RELU", "SIGMOID", "TANH", "GELU"]

# Activation ids must match include/activations.h.
IDENTITY, STEP, SIGN, RELU, SIGMOID, TANH, GELU = range(7)

_f32p = ctypes.POINTER(ctypes.c_float)
_i32p = ctypes.POINTER(ctypes.c_int32)
_u16p = ctypes.POINTER(ctypes.c_uint16)


def _as_c_float(seq, n: int, name: str = "buffer"):
    """Expose `seq` (length n) to C as float32 without a per-element Python copy
    when possible. Returns (arg, writeback): `arg` is what to pass to the C call;
    if `writeback` is not None, call it after the C call to reflect in-place
    mutation back to `seq`.

    Zero-copy (mutation is seen by the caller automatically, writeback=None) for
    a C-contiguous float32 numpy.ndarray or an array('f'); a plain list/tuple is
    boxed into a ctypes buffer and, if the C call mutates it, copied back.
    Any other numpy array (float64, non-contiguous) is copied once to float32
    and copied back the same way -- pass C-contiguous float32 for zero-copy."""
    size = seq.size if _np is not None and isinstance(seq, _np.ndarray) else len(seq)
    if size != n:
        raise ValueError(f"{name}: expected {n} float32 values, got {size}")
    if _np is not None and isinstance(seq, _np.ndarray):
        if seq.dtype == _np.float32 and seq.flags["C_CONTIGUOUS"]:
            return seq.ctypes.data_as(_f32p), None
        # not element by element: a Python float per value is ten times the array
        buf = _np.ascontiguousarray(seq, dtype=_np.float32)
        return buf.ctypes.data_as(_f32p), (lambda: seq.__setitem__(Ellipsis, buf))
    if isinstance(seq, array) and seq.typecode == "f":
        return (ctypes.c_float * n).from_buffer(seq), None
    buf = (ctypes.c_float * n)(*seq)                # list/tuple/other: one copy
    return buf, (lambda: seq.__setitem__(slice(None), buf))


def _overlap(a, b):
    """Two numpy arrays on common memory; one of them is then a view."""
    return (_np is not None and isinstance(a, _np.ndarray) and isinstance(b, _np.ndarray)
            and (a.base is not None or b.base is not None) and _np.may_share_memory(a, b))


def _bind_c_float(seq, n: int, name: str):
    """Pre-bind `seq` (length n) as a float32 pointer for repeated C calls.
    Zero-copy only: a C-contiguous float32 numpy array or an array('f') —
    anything else raises, because a hidden copy would both cost time and break
    the in-place mutation the caller relies on across calls."""
    if _np is not None and isinstance(seq, _np.ndarray):
        if seq.size != n:
            raise ValueError(f"{name}: expected {n} float32 values, got {seq.size}")
        if seq.dtype == _np.float32 and seq.flags["C_CONTIGUOUS"]:
            return seq.ctypes.data_as(_f32p)
        raise TypeError(f"{name}: need a C-contiguous float32 array for a "
                        f"pre-bound pointer (got dtype={seq.dtype})")
    if isinstance(seq, array) and seq.typecode == "f":
        if len(seq) != n:
            raise ValueError(f"{name}: expected {n} float32 values, got {len(seq)}")
        return (ctypes.c_float * n).from_buffer(seq)
    raise TypeError(f"{name}: need a C-contiguous float32 numpy array or "
                    f"array('f') for a pre-bound pointer")


def _as_c_int32(seq, n: int, name: str = "order"):
    """Expose an index sequence (length n) to C as int32. Zero-copy for a
    C-contiguous int32 numpy array; anything else (int64 permutation, list,
    array('i')) is copied into n*4 bytes -- still far cheaper than copying the
    data rows it indexes."""
    size = seq.size if _np is not None and isinstance(seq, _np.ndarray) else len(seq)
    if size != n:
        raise ValueError(f"{name}: expected {n} int32 indices, got {size}")
    if _np is not None and isinstance(seq, _np.ndarray):
        return _np.ascontiguousarray(seq, dtype=_np.int32).ctypes.data_as(_i32p)
    return (ctypes.c_int32 * n)(*(int(i) for i in seq))


def _check_range(seq, stop: int, name: str) -> None:
    """Raise if seq holds an index outside [0, stop). Called only after the C
    side reported a failure (NaN or -1), so the normal path never pays for it."""
    if seq is None or len(seq) == 0:
        return
    lo, hi = int(min(seq)), int(max(seq))
    if lo < 0 or hi >= stop:
        raise ValueError(f"{name}: values must be in [0, {stop}), got {lo}..{hi}")


def _library_path() -> str:
    ext = {"darwin": "dylib", "win32": "dll"}.get(sys.platform, "so")
    here = Path(__file__).resolve().parent           # python/mantissa (or the installed package)
    root = here.parent.parent                        # repo root in a source checkout
    # An explicit path wins over everything. Without this, a source checkout that
    # has a bundled or dist/ library cannot be pointed at a `make lib DTYPE=N`
    # build: the bundled copy is found first, so the caller measures whatever
    # dtype it was built for while believing they selected another.
    override = os.environ.get("MANTISSA_LIB")
    if override:
        if not Path(override).exists():
            raise FileNotFoundError(f"MANTISSA_LIB={override} does not exist")
        return override
    # An installed package only has the bundled library. A source checkout can hold
    # up to three (bundled by `pip install -e`, `make dist`, `make lib`), and an
    # old one would lack functions this file binds, so take the newest build.
    found = [lib for lib in (here / f"libmantissa.{ext}",
                             root / "dist" / f"libmantissa.{ext}",
                             root / "build" / f"libmantissa.{ext}") if lib.exists()]
    if found:
        return str(max(found, key=lambda lib: lib.stat().st_mtime))
    raise FileNotFoundError(
        f"libmantissa.{ext} not found (bundled, dist/, or build/). "
        f"Build it:  make dist   (or reinstall the wheel)"
    )


class Mantissa:
    def __init__(self, path: str | None = None):
        self._lib = ctypes.CDLL(path or _library_path())

        self._lib.tk_dtype_name.restype = ctypes.c_char_p
        self._lib.tk_scalar_size.restype = ctypes.c_int
        self._lib.tk_block_size.restype = ctypes.c_int
        self._lib.tk_elems_per_byte.restype = ctypes.c_int

        # narrow-storage primitives for the resident-weights inference path
        # (Prepared): quantize float32 into the storage dtype, and the narrow
        # GEMV that consumes it. Buffers are opaque bytes (the storage width is
        # tk_scalar_size()), so these take void* rather than a typed pointer.
        self._lib.tk_quantize.restype = None
        self._lib.tk_quantize.argtypes = [_f32p, ctypes.c_void_p, ctypes.c_int]
        self._lib.tk_linear_forward.restype = None
        self._lib.tk_linear_forward.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, _f32p,  # W, x, bias, y
            ctypes.c_int, ctypes.c_int, ctypes.c_int,                  # out_dim, in_dim, act
        ]

        # MX-style block scaling: one E8M0 exponent per TK_BLOCK elements. This
        # is what makes the 4-bit formats usable -- see prepare_blocked.
        self._lib.tk_int8_quantize.restype = None
        self._lib.tk_int8_quantize.argtypes = [
            _f32p, ctypes.c_void_p, _f32p, ctypes.c_int, ctypes.c_int]
        self._lib.tk_int8_linear_forward.restype = ctypes.c_int
        self._lib.tk_int8_linear_forward.argtypes = [      # W, scales, x, bias, y
            ctypes.c_void_p, _f32p, _f32p, _f32p, _f32p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self._lib.tk_quantize_rows.restype = None
        self._lib.tk_quantize_rows.argtypes = [
            _f32p, ctypes.c_void_p, _f32p, ctypes.c_int, ctypes.c_int]
        self._lib.tk_linear_forward_rows.restype = None
        self._lib.tk_linear_forward_rows.argtypes = [      # W, scales, x, bias, y
            ctypes.c_void_p, _f32p, _f32p, _f32p, _f32p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self._lib.tk_quantize_blocked.restype = None
        self._lib.tk_quantize_blocked.argtypes = [
            _f32p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ]
        self._lib.tk_linear_forward_blocked.restype = None
        self._lib.tk_linear_forward_blocked.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8),   # W, W_scales
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8),   # x, x_scales
            _f32p, _f32p,                                      # bias (float32), y
            ctypes.c_int, ctypes.c_int, ctypes.c_int,          # out_dim, in_dim, act
        ]

        self._lib.tk_linear_forward_f32.restype = None
        self._lib.tk_linear_forward_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p,           # W, x, bias, y
            ctypes.c_int, ctypes.c_int,       # out_dim, in_dim
            ctypes.c_int,                     # activation
        ]

        # one float32 SGD training step (forward + backward + update); returns loss
        self._lib.tk_train_step_f32.restype = ctypes.c_float
        self._lib.tk_train_step_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p,           # W, bias, x, target
            ctypes.c_int, ctypes.c_int,       # out_dim, in_dim
            ctypes.c_int, ctypes.c_float,     # activation, lr
        ]

        # a whole epoch of sequential SGD in one call; returns the mean loss
        self._lib.tk_train_epoch_f32.restype = ctypes.c_float
        self._lib.tk_train_epoch_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p,           # W, bias, X, targets
            ctypes.c_int, ctypes.c_int, ctypes.c_int,  # n_samples, out_dim, in_dim
            ctypes.c_int, ctypes.c_float,     # activation, lr
        ]

        # epoch variant with an optional visit order (int32 permutation, no row
        # copies) and an optional in-epoch pre-update mistake count
        self._lib.tk_train_epoch_order_f32.restype = ctypes.c_float
        self._lib.tk_train_epoch_order_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p,           # W, bias, X, targets
            ctypes.c_int, ctypes.c_int, ctypes.c_int,  # n_samples, out_dim, in_dim
            ctypes.c_int, ctypes.c_float,     # activation, lr
            _i32p, ctypes.POINTER(ctypes.c_int),  # order (or NULL), mistakes (or NULL)
        ]

        self._lib.tk_sgd_update_list_f32.restype = None
        self._lib.tk_sgd_update_list_f32.argtypes = [
            ctypes.POINTER(_f32p), ctypes.POINTER(_f32p),
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_float,
        ]
        self._lib.tk_upsample2d_nearest_f32.restype = None
        self._lib.tk_upsample2d_nearest_f32.argtypes = [
            _f32p, _f32p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.tk_upsample2d_nearest_backward_f32.restype = None
        self._lib.tk_upsample2d_nearest_backward_f32.argtypes = \
            self._lib.tk_upsample2d_nearest_f32.argtypes
        self._lib.tk_loss.restype = ctypes.c_float
        self._lib.tk_loss.argtypes = [_f32p, _f32p, _f32p,
                                      ctypes.c_int, ctypes.c_int]

        # one epoch of the mistake-driven Rosenblatt rule; returns mistakes
        self._lib.tk_perceptron_epoch_f32.restype = ctypes.c_int
        self._lib.tk_perceptron_epoch_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p,           # W, bias, X, targets
            ctypes.c_int, ctypes.c_int, ctypes.c_int,  # n_samples, out_dim, in_dim
            ctypes.c_float, _i32p,            # lr, order (or NULL)
        ]

        # CNN primitive family (conv.h; >= 0.2.1) — pure float32, NCHW.
        # Consumers feature-detect with hasattr(tk, "conv2d_forward").
        self._lib.tk_conv2d_out_dim.restype = ctypes.c_int
        self._lib.tk_conv2d_out_dim.argtypes = [ctypes.c_int] * 4

        self._lib.tk_conv2d_forward_f32.restype = None
        self._lib.tk_conv2d_forward_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p, _f32p,    # X, K, bias, Z, Y
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # n, in_c, in_h, in_w
            ctypes.c_int, ctypes.c_int, ctypes.c_int,  # out_c, kh, kw
            ctypes.c_int, ctypes.c_int, ctypes.c_int,  # stride, pad, act
        ]
        self._lib.tk_conv2d_predict_f32.restype = None
        self._lib.tk_conv2d_predict_f32.argtypes = [_f32p] * 4 + [ctypes.c_int] * 10
        self._lib.tk_conv2d_backward_f32.restype = None
        self._lib.tk_conv2d_backward_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p,           # X, K, Z, dY
            _f32p, _f32p, _f32p,                  # dK, db, dX
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # n, in_c, in_h, in_w
            ctypes.c_int, ctypes.c_int, ctypes.c_int,  # out_c, kh, kw
            ctypes.c_int, ctypes.c_int, ctypes.c_int,  # stride, pad, act
        ]
        self._lib.tk_maxpool2d_f32.restype = None
        self._lib.tk_maxpool2d_f32.argtypes = [
            _f32p, _f32p, _i32p,                  # X, Y, argmax
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # n, c, in_h, in_w
            ctypes.c_int, ctypes.c_int,           # pool, stride
        ]
        self._lib.tk_maxpool2d_grad_f32.restype = None
        self._lib.tk_maxpool2d_grad_f32.argtypes = [
            _f32p, _f32p, _f32p,                  # X, dY, dX
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,           # pool, stride
        ]
        self._lib.tk_maxpool2d_backward_f32.restype = None
        self._lib.tk_maxpool2d_backward_f32.argtypes = [
            _f32p, _i32p, _f32p,                  # dY, argmax, dX
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # n, c, in_h, in_w
            ctypes.c_int, ctypes.c_int,           # out_h, out_w
        ]
        self._lib.tk_linear_forward_batch_f32.restype = None
        self._lib.tk_linear_forward_batch_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p, _f32p,    # W, X, bias, Z, Y
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # n, out_dim, in_dim, act
        ]
        self._lib.tk_linear_backward_batch_f32.restype = None
        self._lib.tk_linear_backward_batch_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p,           # W, X, Z, dY
            _f32p, _f32p, _f32p,                  # dW, db, dX
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # n, out_dim, in_dim, act
        ]
        self._lib.tk_bce_logits.restype = ctypes.c_float
        self._lib.tk_bce_logits.argtypes = [_f32p, _f32p, _f32p, ctypes.c_int]
        self._lib.tk_softmax_xent_f32.restype = ctypes.c_float
        self._lib.tk_softmax_xent_f32.argtypes = [
            _f32p, _i32p, _f32p,                  # logits, labels, dlogits
            ctypes.c_int, ctypes.c_int,           # n, classes
        ]
        self._lib.tk_momentum_update_f32.restype = None
        self._lib.tk_momentum_update_f32.argtypes = [
            _f32p, _f32p, _f32p, ctypes.c_int,    # W, dW, v, n
            ctypes.c_float, ctypes.c_float,       # lr, momentum
        ]
        self._lib.tk_adam_update_bf16.restype = None
        self._lib.tk_adam_update_bf16.argtypes = [
            _f32p, _f32p, _u16p, _u16p,           # W, dW, mean, square
            ctypes.c_int, ctypes.c_int,           # n, step
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ]
        self._lib.tk_adam_update_f32.restype = None
        self._lib.tk_adam_update_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p,           # W, dW, mean, square
            ctypes.c_int, ctypes.c_int,           # n, step
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ]
        self._lib.tk_rnn_forward_f32.restype = ctypes.c_int
        self._lib.tk_rnn_forward_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p, _f32p,    # W, b, X, h0, H
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # steps, n, d, u
        ]
        self._lib.tk_rnn_backward_f32.restype = ctypes.c_int
        self._lib.tk_rnn_backward_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p, _f32p,    # W, X, h0, H, dH
            _f32p, _f32p, _f32p,                  # dW, db, dX (or NULL)
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.tk_gru_forward_f32.restype = ctypes.c_int
        self._lib.tk_gru_forward_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p, _f32p, _f32p, _f32p,   # W, U, b, X, S, A, M
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # steps, n, d, u
        ]
        self._lib.tk_gru_backward_f32.restype = ctypes.c_int
        self._lib.tk_gru_backward_f32.argtypes = [
            _f32p, _f32p, _f32p, _f32p, _f32p, _f32p,          # U, S, dH, A, M, dU
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.tk_embedding_backward_f32.restype = ctypes.c_int
        self._lib.tk_embedding_backward_f32.argtypes = [
            _i32p, _f32p, _f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.tk_sgd_update_f32.restype = None
        self._lib.tk_sgd_update_f32.argtypes = [
            _f32p, _f32p, ctypes.c_int, ctypes.c_float,  # W, dW, n, lr
        ]

    @property
    def dtype(self) -> str:
        """Storage type the loaded library was compiled for (e.g. 'bfloat16')."""
        return self._lib.tk_dtype_name().decode()

    def linear_forward(self, W, x, bias, out_dim: int, in_dim: int, act: int,
                       out=None):
        """y = act(W @ x + bias). W is row-major out_dim x in_dim; bias may be None.

        Values are quantized through the library's storage dtype internally.
        Pass W/x/bias as float32 numpy arrays or array('f') to skip the per-
        element copy (see _as_c_float). For repeated calls, pass `out=` (a
        float32 numpy array or array('f') of out_dim) — the result is written
        into it directly and `out` is returned: no per-call output allocation,
        no per-element boxing of the result. Without `out`, returns a fresh list
        of out_dim floats."""
        Wc, _ = _as_c_float(W, out_dim * in_dim, "W")  # read-only inputs: no writeback
        xc, _ = _as_c_float(x, in_dim, "x")
        bc = _as_c_float(bias, out_dim, "bias")[0] if bias is not None else None
        if out is not None:
            yc, y_wb = _as_c_float(out, out_dim, "out")
            self._lib.tk_linear_forward_f32(Wc, xc, bc, yc, out_dim, in_dim, act)
            if y_wb:                          # `out` was a plain list: copy back
                y_wb()
            return out
        yc = (ctypes.c_float * out_dim)()
        self._lib.tk_linear_forward_f32(Wc, xc, bc, yc, out_dim, in_dim, act)
        return list(yc)

    def prepare(self, W, out_dim: int, in_dim: int, bias=None) -> "Prepared":
        """Pre-quantize a dense layer's weights into the storage dtype and hold
        them resident narrow, for repeated inference on fixed weights. The
        returned object's forward() skips linear_forward's per-call
        re-quantization of every weight (linear_forward requantizes W on each
        call) and runs the narrow SIMD kernel directly — measured 1.9x at 16x16
        up to ~35x at 1024x1024 in Python (bf16, serial), at half the weight
        bytes of float32. W is row-major out_dim x in_dim; bias may be None."""
        return Prepared(self._lib, W, out_dim, in_dim, bias)

    def prepare_blocked(self, W, out_dim: int, in_dim: int, bias=None) -> "PreparedBlocked":
        """Like prepare(), but with MX-style block scaling: every TK_BLOCK
        elements share one power-of-two scale, stored as an E8M0 byte alongside
        the narrowed values.

        This is what the 4-bit formats need. fp4 spans 0.5 to 6, so a weight
        matrix with std 0.05 quantizes almost entirely to zero -- on the MNIST
        demo model that is 80.6% accuracy against float32's 91.4%. With per-block
        scales the same weights give 91.2%, still at 4 bits each.

        prepare_rows() is as accurate and faster; this is the layout of the MX
        standard."""
        return PreparedBlocked(self._lib, W, out_dim, in_dim, bias)

    def prepare_int8(self, W, out_dim: int, in_dim: int, bias=None) -> "PreparedInt8":
        """A dense layer for inference with INT8 weights, one scale per row, whatever
        the library's storage type. A quarter of float32's memory."""
        return PreparedInt8(self._lib, W, out_dim, in_dim, bias)

    def prepare_rows(self, W, out_dim: int, in_dim: int, bias=None) -> "PreparedRows":
        """Like prepare(), but with one float32 scale per row of W, and x and bias left
        in float32. On fp4 as accurate as prepare_blocked() and faster."""
        return PreparedRows(self._lib, W, out_dim, in_dim, bias)

    def train_step(self, W, x, target, out_dim: int, in_dim: int,
                   act: int, lr: float, bias=None) -> float:
        """One SGD step on a dense layer. Mutates W (and bias) in place, returns
        the MSE loss before the update. W is row-major out_dim x in_dim.

        Pass W/bias as float32 numpy arrays or array('f') for a zero-copy update
        (mutated directly, no list round-trip); a plain list is copied in and
        copied back."""
        Wc, W_wb = _as_c_float(W, out_dim * in_dim, "W")   # mutated -> may need writeback
        xc, _ = _as_c_float(x, in_dim, "x")
        tc, _ = _as_c_float(target, out_dim, "target")
        bc, b_wb = _as_c_float(bias, out_dim, "bias") if bias is not None else (None, None)
        loss = self._lib.tk_train_step_f32(Wc, bc, xc, tc, out_dim, in_dim, act, lr)
        if W_wb:                              # reflect update back for the copy path
            W_wb()
        if b_wb:
            b_wb()
        return float(loss)

    def train_epoch(self, W, X, targets, n_samples: int, out_dim: int,
                    in_dim: int, act: int, lr: float, bias=None,
                    order=None, mistakes: bool = False):
        """A full epoch of sequential SGD in ONE C call: X is n_samples rows of
        in_dim, targets n_samples rows of out_dim (both flat, row-major).
        Weight updates are numerically identical to calling train_step once per
        sample; the win is one FFI crossing per epoch instead of one per sample.
        Mutates W (and bias) in place; returns the mean pre-update loss.

        order: optional visit sequence (a permutation of range(n_samples)).
        Pass a C-contiguous int32 numpy array for zero-copy (e.g.
        `rng.permutation(n).astype(np.int32)`) -- this replaces materializing
        row-permuted copies of X/targets each epoch, with a bit-identical
        weight trajectory for the same sequence.

        mistakes=True additionally returns the in-epoch mistake count -- the
        number of (sample, output-row) pairs whose PRE-update linear response
        disagreed with the target's sign (target*z <= 0) as the epoch visited
        them -- as a (loss, mistakes) tuple, at no extra pass over the data.
        Note: an in-epoch pre-update count is not the same number as a
        post-epoch pass over the data with the final weights."""
        Wc, W_wb = _as_c_float(W, out_dim * in_dim, "W")
        Xc, _ = _as_c_float(X, n_samples * in_dim, "X")
        tc, _ = _as_c_float(targets, n_samples * out_dim, "targets")
        bc, b_wb = _as_c_float(bias, out_dim, "bias") if bias is not None else (None, None)
        if order is None and not mistakes:
            loss = self._lib.tk_train_epoch_f32(Wc, bc, Xc, tc,
                                                n_samples, out_dim, in_dim, act, lr)
            m = None
        else:
            oc = _as_c_int32(order, n_samples) if order is not None else None
            mc = ctypes.c_int(0) if mistakes else None
            loss = self._lib.tk_train_epoch_order_f32(
                Wc, bc, Xc, tc, n_samples, out_dim, in_dim, act, lr,
                oc, ctypes.byref(mc) if mistakes else None)
            m = mc.value if mistakes else None
            if math.isnan(loss):
                _check_range(order, n_samples, "order")
        if W_wb:
            W_wb()
        if b_wb:
            b_wb()
        return (float(loss), m) if mistakes else float(loss)

    def trainer(self, W, X, targets, n_samples: int, out_dim: int,
                in_dim: int, bias=None) -> "Trainer":
        """Pre-bind a training session over fixed buffers, for the
        epoch-in-a-loop pattern. Measured (Apple M4, 1030x4 float32): one
        perceptron_epoch wrapper call costs ~9.8 us of which only ~3 us is the
        C epoch — the rest is re-deriving ctypes pointers for the same five
        unchanged buffers every epoch. Trainer derives them once; per-epoch
        calls then pass only lr and the visit order. All buffers must be
        C-contiguous float32 (numpy or array('f')) — they are mutated in place
        and must stay alive for the Trainer's lifetime."""
        return Trainer(self._lib, W, X, targets, n_samples, out_dim, in_dim, bias)

    def perceptron_epoch(self, W, X, targets, n_samples: int, out_dim: int,
                         in_dim: int, lr: float, bias=None, order=None) -> int:
        """One epoch of the mistake-driven perceptron rule (Rosenblatt, 1958)
        in ONE C call, plain float32: targets are +-1 (n_samples rows of
        out_dim); per visited sample and row, z = w.x + b, and on a mistake
        (target*z <= 0 -- a zero margin counts) w += lr*target*x,
        b += lr*target. Mutates W (and bias) in place; returns the number of
        mistakes this epoch (0 = the data was separated this pass). `order` as
        in train_epoch. Replaces a per-sample forward + numpy update loop with
        one FFI crossing per epoch."""
        Wc, W_wb = _as_c_float(W, out_dim * in_dim, "W")
        Xc, _ = _as_c_float(X, n_samples * in_dim, "X")
        tc, _ = _as_c_float(targets, n_samples * out_dim, "targets")
        bc, b_wb = _as_c_float(bias, out_dim, "bias") if bias is not None else (None, None)
        oc = _as_c_int32(order, n_samples) if order is not None else None
        m = self._lib.tk_perceptron_epoch_f32(Wc, bc, Xc, tc,
                                              n_samples, out_dim, in_dim, lr, oc)
        if m < 0:
            _check_range(order, n_samples, "order")
        if W_wb:
            W_wb()
        if b_wb:
            b_wb()
        return int(m)

    # ---- CNN primitives (pure float32, NCHW, batch outermost) --------------
    # All buffers are flat, C-contiguous float32 (argmax/labels: int32) numpy
    # arrays for zero-copy; outputs are mutated in place. Feature-detect with
    # hasattr(tk, "conv2d_forward") (needs mantissa-core >= 0.2.1).

    def conv2d_out_dim(self, in_dim: int, k: int, stride: int, pad: int) -> int:
        """Conv/pool output spatial size: (in + 2*pad - k)//stride + 1, or 0
        when the window does not fit or an argument is degenerate.

        Computed in Python, mirroring tk_conv2d_out_dim exactly: the kernel
        derives oh/ow from the C function internally, so the two MUST agree or
        buffer sizes go wrong (tests/test_edges.c and python/test_binding.py
        pin both). The FFI round-trip for this pure integer formula measured
        50% of ALL crossings in a downstream CNN fit (2 per conv/pool call)."""
        if in_dim <= 0 or k <= 0 or stride <= 0 or pad < 0:
            return 0
        span = in_dim + 2 * pad - k
        return span // stride + 1 if span >= 0 else 0

    def conv2d_forward(self, X, K, bias, Z, Y, n: int, in_c: int, in_h: int,
                       in_w: int, out_c: int, kh: int, kw: int,
                       stride: int, pad: int, act: int):
        """Batched conv2d forward: Y = act(conv(X, K) + bias), NCHW.
        X: n*in_c*in_h*in_w, K: out_c*in_c*kh*kw, bias: out_c or None,
        Z (pre-activation): n*out_c*oh*ow, or None for ANY activation when
        no backward pass will follow — inference then skips a full
        output-sized store per layer (backward still requires the saved Z
        for non-identity activations; for identity, Y works: Z == Y there).
        Y: same shape as Z. Returns Y. im2col + GEMM in C,
        one sample's patch matrix at a time, threaded over the batch.
        Measured (M4, VGG 64x32x32->64@3x3 pad 1, batch 16): 24.8 ms serial /
        5.97 ms threaded, 202 GFLOP/s."""
        oh = self.conv2d_out_dim(in_h, kh, stride, pad)
        ow = self.conv2d_out_dim(in_w, kw, stride, pad)
        ysz = n * out_c * oh * ow
        Xc, _ = _as_c_float(X, n * in_c * in_h * in_w, "X")
        Kc, _ = _as_c_float(K, out_c * in_c * kh * kw, "K")
        bc = _as_c_float(bias, out_c, "bias")[0] if bias is not None else None
        Zc, Z_wb = _as_c_float(Z, ysz, "Z") if Z is not None else (None, None)
        Yc, Y_wb = _as_c_float(Y, ysz, "Y")
        self._lib.tk_conv2d_forward_f32(Xc, Kc, bc, Zc, Yc, n, in_c, in_h,
                                        in_w, out_c, kh, kw, stride, pad, act)
        if Z_wb:
            Z_wb()
        if Y_wb:
            Y_wb()
        return Y

    def conv2d_backward(self, X, K, Z, dY, dK, db, dX, n: int, in_c: int,
                        in_h: int, in_w: int, out_c: int, kh: int, kw: int,
                        stride: int, pad: int, act: int):
        """Batched conv2d backward. Writes dK (out_c*in_c*kh*kw, summed over
        the batch), db (out_c, summed, or None) and dX (n*in_c*in_h*in_w, or
        None for the first layer); Z is the saved pre-activation. dK via
        im2col^T accumulation, dX via col2im scatter. Measured (M4, VGG
        64x32x32->64@3x3 pad 1, batch 16): 54.7 ms serial / 16.6 threaded."""
        oh = self.conv2d_out_dim(in_h, kh, stride, pad)
        ow = self.conv2d_out_dim(in_w, kw, stride, pad)
        ysz = n * out_c * oh * ow
        xsz = n * in_c * in_h * in_w
        ksz = out_c * in_c * kh * kw
        Xc, _ = _as_c_float(X, xsz, "X")
        Kc, _ = _as_c_float(K, ksz, "K")
        Zc, _ = _as_c_float(Z, ysz, "Z")
        dYc, _ = _as_c_float(dY, ysz, "dY")
        dKc, dK_wb = _as_c_float(dK, ksz, "dK")
        dbc, db_wb = _as_c_float(db, out_c, "db") if db is not None else (None, None)
        dXc, dX_wb = _as_c_float(dX, xsz, "dX") if dX is not None else (None, None)
        self._lib.tk_conv2d_backward_f32(Xc, Kc, Zc, dYc, dKc, dbc, dXc,
                                         n, in_c, in_h, in_w, out_c, kh, kw,
                                         stride, pad, act)
        for wb in (dK_wb, db_wb, dX_wb):
            if wb:
                wb()

    def maxpool2d(self, X, Y, argmax, n: int, c: int, in_h: int, in_w: int,
                  pool: int, stride: int):
        """Max pooling, no padding, floor semantics: oh = (in_h - pool)//stride
        + 1 (ragged edges dropped). Y: n*c*oh*ow float32; argmax: same shape,
        int32 (pass a numpy int32 array — it receives each winner's flat
        h*in_w + w index, which maxpool2d_backward consumes), or None for
        inference. Returns Y."""
        oh = self.conv2d_out_dim(in_h, pool, stride, 0)
        ow = self.conv2d_out_dim(in_w, pool, stride, 0)
        ysz = n * c * oh * ow
        Xc, _ = _as_c_float(X, n * c * in_h * in_w, "X")
        Yc, Y_wb = _as_c_float(Y, ysz, "Y")
        # argmax is an OUTPUT: _as_c_int32's boxed fallback for non-int32
        # input would be written by C and silently discarded (no writeback)
        # — a later maxpool2d_backward through it would scatter garbage.
        # Found by the binding contract tests; require zero-copy here.
        if _np is not None and isinstance(argmax, _np.ndarray) \
                and argmax.dtype != _np.int32:
            raise TypeError(f"argmax: needs an int32 numpy array (it is "
                            f"written by C); got dtype={argmax.dtype}")
        ac = _as_c_int32(argmax, ysz, "argmax") if argmax is not None else None
        self._lib.tk_maxpool2d_f32(Xc, Yc, ac, n, c, in_h, in_w, pool, stride)
        if Y_wb:
            Y_wb()
        return Y

    def maxpool2d_backward(self, dY, argmax, dX, n: int, c: int, in_h: int,
                           in_w: int, out_h: int, out_w: int):
        """Max pooling backward: zeroes dX (n*c*in_h*in_w) then scatters dY
        (n*c*out_h*out_w) through argmax. Overlapping windows accumulate."""
        ysz = n * c * out_h * out_w
        dYc, _ = _as_c_float(dY, ysz, "dY")
        ac = _as_c_int32(argmax, ysz, "argmax")
        dXc, dX_wb = _as_c_float(dX, n * c * in_h * in_w, "dX")
        self._lib.tk_maxpool2d_backward_f32(dYc, ac, dXc, n, c, in_h, in_w,
                                            out_h, out_w)
        if dX_wb:
            dX_wb()

    def maxpool2d_grad(self, X, dY, dX, n: int, c: int, in_h: int, in_w: int,
                       pool: int, stride: int):
        """Max pooling backward from the layer's input: the winners are found again,
        so maxpool2d can run with argmax=None. Same bits as maxpool2d_backward."""
        self.session().maxpool2d_grad(X, dY, dX, n, c, in_h, in_w, pool, stride)

    def linear_forward_batch(self, W, X, bias, Z, Y, n: int, out_dim: int,
                             in_dim: int, act: int):
        """Batched float32 dense forward (the CNN head): Y = act(X @ W^T +
        bias). X: n*in_dim, W: out_dim*in_dim row-major, Z/Y: n*out_dim
        (Z may be None). Returns Y. Same 4-row register-blocked kernel as the
        conv GEMM."""
        Wc, _ = _as_c_float(W, out_dim * in_dim, "W")
        Xc, _ = _as_c_float(X, n * in_dim, "X")
        bc = _as_c_float(bias, out_dim, "bias")[0] if bias is not None else None
        Zc, Z_wb = _as_c_float(Z, n * out_dim, "Z") if Z is not None else (None, None)
        Yc, Y_wb = _as_c_float(Y, n * out_dim, "Y")
        self._lib.tk_linear_forward_batch_f32(Wc, Xc, bc, Zc, Yc,
                                              n, out_dim, in_dim, act)
        if Z_wb:
            Z_wb()
        if Y_wb:
            Y_wb()
        return Y

    def linear_backward_batch(self, W, X, Z, dY, dW, db, dX, n: int,
                              out_dim: int, in_dim: int, act: int):
        """Batched float32 dense backward: writes dW (out_dim*in_dim, summed
        over the batch), db (out_dim, summed, or None) and dX (n*in_dim, or
        None); Z is the saved pre-activation, dz = dy * act'(z)."""
        Wc, _ = _as_c_float(W, out_dim * in_dim, "W")
        Xc, _ = _as_c_float(X, n * in_dim, "X")
        Zc, _ = _as_c_float(Z, n * out_dim, "Z")
        dYc, _ = _as_c_float(dY, n * out_dim, "dY")
        dWc, dW_wb = _as_c_float(dW, out_dim * in_dim, "dW")
        dbc, db_wb = _as_c_float(db, out_dim, "db") if db is not None else (None, None)
        dXc, dX_wb = _as_c_float(dX, n * in_dim, "dX") if dX is not None else (None, None)
        self._lib.tk_linear_backward_batch_f32(Wc, Xc, Zc, dYc, dWc, dbc, dXc,
                                               n, out_dim, in_dim, act)
        for wb in (dW_wb, db_wb, dX_wb):
            if wb:
                wb()

    def softmax_xent(self, logits, labels, dlogits, n: int, classes: int) -> float:
        """Fused softmax + cross-entropy, numerically stable (row-max
        subtraction): logits n*classes float32, labels n int32 class ids.
        Writes dlogits = (softmax - onehot)/n and returns the mean loss."""
        lc, _ = _as_c_float(logits, n * classes, "logits")
        yc = _as_c_int32(labels, n, "labels")
        dc, d_wb = _as_c_float(dlogits, n * classes, "dlogits")
        loss = self._lib.tk_softmax_xent_f32(lc, yc, dc, n, classes)
        if math.isnan(loss):
            _check_range(labels, classes, "labels")
        if d_wb:
            d_wb()
        return float(loss)

    def bce_logits(self, Z, T, dZ, n: int) -> float:
        """Fused sigmoid + binary cross-entropy over n values, stable at any
        logit: writes dZ = (sigmoid(Z) - T)/n and returns the mean loss. dZ is
        already past the activation, so the layer that made Z is an IDENTITY."""
        Zc, _ = _as_c_float(Z, n, "Z")
        Tc, _ = _as_c_float(T, n, "T")
        dc, d_wb = _as_c_float(dZ, n, "dZ")
        loss = self._lib.tk_bce_logits(Zc, Tc, dc, n)
        if d_wb:
            d_wb()
        return float(loss)

    def sgd_update(self, W, dW, n: int, lr: float):
        """Plain float32 SGD: W -= lr * dW over n elements, in place (the
        narrow-storage counterpart is tk_sgd_step; the CNN family trains
        pure float32)."""
        Wc, W_wb = _as_c_float(W, n, "W")
        dWc, _ = _as_c_float(dW, n, "dW")
        self._lib.tk_sgd_update_f32(Wc, dWc, n, lr)
        if W_wb:
            W_wb()

    def upsample2d(self, X, Y, n: int, c: int, in_h: int, in_w: int, k: int):
        """Nearest-neighbor upsample by integer factor k (NCHW): X
        n*c*in_h*in_w -> Y n*c*(in_h*k)*(in_w*k). Returns Y. The decoder op
        of upsample+conv architectures (Odena, Dumoulin & Olah, 2016).
        Measured vs the numpy broadcast-assign at autoencoder shapes
        (batch 32): 200 -> 41 us and 416 -> 37 us."""
        Xc, _ = _as_c_float(X, n * c * in_h * in_w, "X")
        Yc, Y_wb = _as_c_float(Y, n * c * in_h * k * in_w * k, "Y")
        self._lib.tk_upsample2d_nearest_f32(Xc, Yc, n, c, in_h, in_w, k)
        if Y_wb:
            Y_wb()
        return Y

    def upsample2d_backward(self, dY, dX, n: int, c: int, in_h: int,
                            in_w: int, k: int):
        """Exact adjoint of upsample2d: dX = k x k block-sum of dY
        (dY n*c*(in_h*k)*(in_w*k) -> dX n*c*in_h*in_w). Measured vs numpy's
        fused np.sum(axis=(3,5)): 739 -> 21 us and 1415 -> 30 us (35-47x —
        the reduction iterator degenerates on interleaved length-k axes)."""
        dYc, _ = _as_c_float(dY, n * c * in_h * k * in_w * k, "dY")
        dXc, dX_wb = _as_c_float(dX, n * c * in_h * in_w, "dX")
        self._lib.tk_upsample2d_nearest_backward_f32(dYc, dXc, n, c,
                                                     in_h, in_w, k)
        if dX_wb:
            dX_wb()
        return dX

    def momentum_update(self, W, dW, v, n: int, lr: float, momentum: float):
        """SGD with momentum: v = momentum * v + dW, W -= lr * v, in place.
        C-contiguous float32 numpy arrays; v starts as zeros."""
        self._lib.tk_momentum_update_f32(
            _bind_c_float(W, n, "W"), _bind_c_float(dW, n, "dW"),
            _bind_c_float(v, n, "v"), n, lr, momentum)

    def adam_update(self, W, dW, mean, square, n: int, step: int, lr: float,
                    beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        """Adam (Kingma & Ba, 2015) in place, on C-contiguous float32 numpy
        arrays. mean and square start as zeros; step counts from 1."""
        if step < 1:
            raise ValueError(f"step: expected 1 or more, got {step}")
        self._lib.tk_adam_update_f32(
            _bind_c_float(W, n, "W"), _bind_c_float(dW, n, "dW"),
            _bind_c_float(mean, n, "mean"), _bind_c_float(square, n, "square"),
            n, step, lr, beta1, beta2, eps)

    def adam_update_bf16(self, W, dW, mean, square, n: int, step: int, lr: float,
                         beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        """adam_update with the averages in bfloat16: mean and square are uint16
        arrays, half the memory."""
        self.session().adam_update_bf16(W, dW, mean, square, n, step, lr, beta1, beta2, eps)

    def sgd_update_list(self, Ws, dWs, lr: float):
        """SGD over a LIST of parameter tensors in ONE crossing:
        Ws[i] -= lr * dWs[i], elementwise, C-contiguous float32 numpy arrays
        only (in-place mutation is the point). Bit-identical to calling
        sgd_update per tensor; a 16-float bias update costs more to cross
        than to compute, and a small model updates 8-12 tensors per batch."""
        count = len(Ws)
        if len(dWs) != count:
            raise ValueError(f"Ws has {count} tensors but dWs has {len(dWs)}")
        wp = (_f32p * count)()
        dp = (_f32p * count)()
        ns = (ctypes.c_int * count)()
        for i, (w, d) in enumerate(zip(Ws, dWs)):
            if d.size != w.size:
                raise ValueError(f"tensor {i}: W has {w.size} elements, "
                                 f"dW has {d.size}")
            wp[i] = _bind_c_float(w, w.size, f"Ws[{i}]")
            dp[i] = _bind_c_float(d, d.size, f"dWs[{i}]")
            ns[i] = w.size
        self._lib.tk_sgd_update_list_f32(wp, dp, ns, count, lr)

    def mse_loss(self, Y, T, dY, n: int) -> float:
        """Fused MSE loss + seed gradient over flat length-n float32 buffers
        (tk_loss, TK_LOSS_MSE): writes dY = 2*(Y-T)/n, returns mean((Y-T)^2).
        Exposed for API completeness — the C loop is scalar and memory-bound,
        so a well-formed numpy expression is not slower; use whichever keeps
        your loop's buffers stable."""
        Yc, _ = _as_c_float(Y, n, "Y")
        Tc, _ = _as_c_float(T, n, "T")
        dc, d_wb = _as_c_float(dY, n, "dY")
        loss = self._lib.tk_loss(Yc, Tc, dc, n, 0)
        if d_wb:
            d_wb()
        return float(loss)

    def session(self) -> "Session":
        """An identity-memoized view of the CNN-primitive methods for
        training loops over fixed buffers — see Session."""
        return Session(self)


class Program:
    """C calls written down by Session.record() and repeated by run(): the same
    functions on the same converted arguments, with none of the Python in between.

    It keeps the arrays whose pointers it holds alive, so a replay cannot write into
    freed memory. It cannot know that a caller has put another array in their place:
    record again after replacing one. Return values are not checked either, so a call
    that can fail (the recurrences, for want of memory) does not belong in one."""

    __slots__ = ("_calls", "_arrays")

    def __init__(self):
        self._calls = []
        self._arrays = []

    def __len__(self):
        return len(self._calls)

    def run(self):
        """Repeat the calls in order. Returns what the last one returned."""
        out = None
        for fn, args in self._calls:
            out = fn(*args)
        return out


class _Recording:
    """Stands in for the library while Session.record() is open."""

    def __init__(self, session, program):
        self._session, self._lib, self._program = session, session._lib, program

    def __getattr__(self, name):
        fn = getattr(self._lib, name)
        if not name.startswith("tk_"):
            return fn

        def call(*args):
            # now, not at the end: a view made for this call alone is gone by then
            self._program._arrays += self._session._arrays_behind(args)
            self._program._calls.append((fn, args))
            return fn(*args)
        return call


class _Record:
    def __init__(self, session):
        self._session, self._program = session, Program()

    def __enter__(self):
        s = self._session
        if isinstance(s._lib, _Recording):
            raise RuntimeError("Session.record() is already open")
        s._lib = _Recording(s, self._program)
        return self._program

    def __exit__(self, *exc):
        s = self._session
        s._lib = s._lib._lib
        return False


class Session:
    """The CNN-primitive methods with identity-memoized pointers: same
    signatures, same semantics, but each distinct array's ctypes pointer is
    derived once and reused for as long as the same object keeps arriving
    (a memo hit is a dict lookup plus an `is` check, not a numpy `.ctypes`
    walk — the walk costs ~1.3 µs and the Trainer work showed it dominating
    small-op calls).

    Built for the mantissa-cnn training-loop shape: parameters, scratch and
    staging buffers are allocated once per fit and refilled in place, so
    after the first batch every call here is pure FFI. Measured on the
    LeNet-5/MNIST fit (M4): pointer conversion was ~12% of wall time
    (16.8k conversions); a Session removes almost all of it.

    The memo references its arrays WEAKLY: a cached entry is used only while
    the exact same object is still alive (checked by identity on every hit),
    and arrays the caller drops are not kept alive by the Session. The first
    version held strong references — measured downstream, that retained every
    fresh inference slice and per-batch noise array for the model's lifetime
    (~100 KB per predict call / per denoise batch, unbounded). Buffers must
    be C-contiguous numpy arrays (float32; int32 for argmax/labels): the
    zero-copy requirement is the point, so anything else raises instead of
    silently copying. Volatile arrays (a fresh object per call) still work —
    they simply pay the one-time pointer walk each call; reuse a staging
    buffer to get memo hits."""

    _SWEEP_AT = 4096   # purge dead weakref entries when the memo grows past this

    def __init__(self, tk: "Mantissa"):
        self._tk = tk
        self._lib = tk._lib
        self._fmemo = {}
        self._imemo = {}
        self._sweep_at = self._SWEEP_AT
        self._lmemo = {}   # sgd_update_list pointer-array memo

    def record(self):
        """``with session.record() as program:`` runs the block as usual and writes
        down every C call it makes. ``program.run()`` then repeats those calls.

        For a training step that makes the same calls on the same buffers every
        time: the layers and this class cost 2 to 4 µs per call in Python, which
        is half the time of a small dense network. Only C calls are repeated, so
        the block must not depend on Python work between them (a mask drawn with
        numpy, a number that changes from step to step)."""
        return _Record(self)

    def _arrays_behind(self, args):
        """The arrays whose pointers are among the arguments of a call being made."""
        owner = {id(p): (ref,) for memo in (self._fmemo, self._imemo)
                 for ref, p in memo.values()}
        owner.update((id(pointers[0]), refs) for refs, pointers in self._lmemo.values())
        return [ref() for a in args for ref in owner.get(id(a), ())]

    @staticmethod
    def _memo_get(memo, arr, n, name):
        hit = memo.get(id(arr))
        if hit is not None and hit[0]() is arr:
            if arr.size != n:       # same array, but this call needs another length
                raise ValueError(f"{name}: expected {n} values, got {arr.size}")
            return hit[1]
        return None

    def _memo_put(self, memo, arr, p):
        # id() keys stay valid only while the object lives; the identity check
        # in _memo_get makes a recycled id at worst a rebind, never a stale
        # pointer. Dead entries are swept in bulk so the dict stays bounded
        # even under a fresh-array-per-call pattern.
        if len(memo) >= self._sweep_at:
            for k in [k for k, v in memo.items() if v[0]() is None]:
                del memo[k]
            self._sweep_at = max(self._SWEEP_AT, 2 * len(memo))   # the living alone may pass it
        try:
            memo[id(arr)] = (_weakref.ref(arr), p)
        except TypeError:                     # non-weakrefable (array('f'))
            pass                              # correct, just unmemoized
        return p

    def _fp(self, arr, n: int, name: str):
        # the hit of _memo_get, written out: this runs several times per layer and
        # step, and the extra call is 3% of training a small network
        hit = self._fmemo.get(id(arr))
        if hit is not None and hit[0]() is arr and arr.size == n:
            return hit[1]
        self._memo_get(self._fmemo, arr, n, name)     # known, but another length: raises
        _bind_c_float(arr, n, name)           # validation (raises on misuse)
        if not isinstance(arr, _np.ndarray):  # array('f'): valid but unmemoized
            return _bind_c_float(arr, n, name)
        # Pointer built from the raw address, NOT data_as(): numpy's data_as
        # embeds a strong reference to the array inside the pointer object
        # (its use-after-free guard), which would re-pin every array through
        # the weakref memo — measured: 50 volatile slices stayed alive. The
        # caller's own reference keeps the array valid for the duration of
        # each C call; between calls the weakref identity check protects us.
        return self._memo_put(self._fmemo, arr,
                              ctypes.cast(arr.ctypes.data, _f32p))

    def _ip(self, arr, n: int, name: str, dtype="int32", pointer=_i32p):
        p = self._memo_get(self._imemo, arr, n, name)
        if p is not None:
            return p
        if not (_np is not None and isinstance(arr, _np.ndarray)
                and arr.dtype == dtype and arr.flags["C_CONTIGUOUS"]):
            raise TypeError(f"{name}: Session needs a C-contiguous {dtype} "
                            f"numpy array")
        if arr.size != n:
            raise ValueError(f"{name}: expected {n} {dtype} values, got {arr.size}")
        return self._memo_put(self._imemo, arr,
                              ctypes.cast(arr.ctypes.data, pointer))

    def _up(self, arr, n: int, name: str):
        return self._ip(arr, n, name, "uint16", _u16p)

    def conv2d_out_dim(self, in_dim: int, k: int, stride: int, pad: int) -> int:
        return self._tk.conv2d_out_dim(in_dim, k, stride, pad)

    def conv2d_forward(self, X, K, bias, Z, Y, n, in_c, in_h, in_w,
                       out_c, kh, kw, stride, pad, act):
        oh = self.conv2d_out_dim(in_h, kh, stride, pad)
        ow = self.conv2d_out_dim(in_w, kw, stride, pad)
        ysz = n * out_c * oh * ow
        self._lib.tk_conv2d_forward_f32(
            self._fp(X, n * in_c * in_h * in_w, "X"),
            self._fp(K, out_c * in_c * kh * kw, "K"),
            self._fp(bias, out_c, "bias") if bias is not None else None,
            self._fp(Z, ysz, "Z") if Z is not None else None,
            self._fp(Y, ysz, "Y"),
            n, in_c, in_h, in_w, out_c, kh, kw, stride, pad, act)
        return Y

    def conv2d_predict(self, X, K, bias, Y, n, in_c, in_h, in_w,
                       out_c, kh, kw, stride, pad, act):
        """conv2d_forward when no backward pass follows."""
        oh = self.conv2d_out_dim(in_h, kh, stride, pad)
        ow = self.conv2d_out_dim(in_w, kw, stride, pad)
        self._lib.tk_conv2d_predict_f32(
            self._fp(X, n * in_c * in_h * in_w, "X"),
            self._fp(K, out_c * in_c * kh * kw, "K"),
            self._fp(bias, out_c, "bias") if bias is not None else None,
            self._fp(Y, n * out_c * oh * ow, "Y"),
            n, in_c, in_h, in_w, out_c, kh, kw, stride, pad, act)
        return Y

    def conv2d_backward(self, X, K, Z, dY, dK, db, dX, n, in_c, in_h, in_w,
                        out_c, kh, kw, stride, pad, act):
        oh = self.conv2d_out_dim(in_h, kh, stride, pad)
        ow = self.conv2d_out_dim(in_w, kw, stride, pad)
        ysz = n * out_c * oh * ow
        xsz = n * in_c * in_h * in_w
        ksz = out_c * in_c * kh * kw
        self._lib.tk_conv2d_backward_f32(
            self._fp(X, xsz, "X"), self._fp(K, ksz, "K"),
            self._fp(Z, ysz, "Z"), self._fp(dY, ysz, "dY"),
            self._fp(dK, ksz, "dK"),
            self._fp(db, out_c, "db") if db is not None else None,
            self._fp(dX, xsz, "dX") if dX is not None else None,
            n, in_c, in_h, in_w, out_c, kh, kw, stride, pad, act)

    def maxpool2d(self, X, Y, argmax, n, c, in_h, in_w, pool, stride):
        oh = self.conv2d_out_dim(in_h, pool, stride, 0)
        ow = self.conv2d_out_dim(in_w, pool, stride, 0)
        ysz = n * c * oh * ow
        self._lib.tk_maxpool2d_f32(
            self._fp(X, n * c * in_h * in_w, "X"), self._fp(Y, ysz, "Y"),
            self._ip(argmax, ysz, "argmax") if argmax is not None else None,
            n, c, in_h, in_w, pool, stride)
        return Y

    def maxpool2d_backward(self, dY, argmax, dX, n, c, in_h, in_w,
                           out_h, out_w):
        ysz = n * c * out_h * out_w
        self._lib.tk_maxpool2d_backward_f32(
            self._fp(dY, ysz, "dY"), self._ip(argmax, ysz, "argmax"),
            self._fp(dX, n * c * in_h * in_w, "dX"),
            n, c, in_h, in_w, out_h, out_w)

    def maxpool2d_grad(self, X, dY, dX, n, c, in_h, in_w, pool, stride):
        oh = self.conv2d_out_dim(in_h, pool, stride, 0)
        ow = self.conv2d_out_dim(in_w, pool, stride, 0)
        size = n * c * in_h * in_w
        self._lib.tk_maxpool2d_grad_f32(
            self._fp(X, size, "X"), self._fp(dY, n * c * oh * ow, "dY"),
            self._fp(dX, size, "dX"), n, c, in_h, in_w, pool, stride)

    def linear_forward_batch(self, W, X, bias, Z, Y, n, out_dim, in_dim, act):
        self._lib.tk_linear_forward_batch_f32(
            self._fp(W, out_dim * in_dim, "W"), self._fp(X, n * in_dim, "X"),
            self._fp(bias, out_dim, "bias") if bias is not None else None,
            self._fp(Z, n * out_dim, "Z") if Z is not None else None,
            self._fp(Y, n * out_dim, "Y"), n, out_dim, in_dim, act)
        return Y

    def linear_backward_batch(self, W, X, Z, dY, dW, db, dX, n,
                              out_dim, in_dim, act):
        self._lib.tk_linear_backward_batch_f32(
            self._fp(W, out_dim * in_dim, "W"), self._fp(X, n * in_dim, "X"),
            self._fp(Z, n * out_dim, "Z"), self._fp(dY, n * out_dim, "dY"),
            self._fp(dW, out_dim * in_dim, "dW"),
            self._fp(db, out_dim, "db") if db is not None else None,
            self._fp(dX, n * in_dim, "dX") if dX is not None else None,
            n, out_dim, in_dim, act)

    def softmax_xent(self, logits, labels, dlogits, n, classes) -> float:
        loss = self._lib.tk_softmax_xent_f32(
            self._fp(logits, n * classes, "logits"),
            self._ip(labels, n, "labels"),
            self._fp(dlogits, n * classes, "dlogits"), n, classes)
        if math.isnan(loss):
            _check_range(labels, classes, "labels")
        return float(loss)

    def bce_logits(self, Z, T, dZ, n) -> float:
        return float(self._lib.tk_bce_logits(
            self._fp(Z, n, "Z"), self._fp(T, n, "T"), self._fp(dZ, n, "dZ"), n))

    def rnn_forward(self, W, b, X, h0, H, steps, n, d, u):
        """h[t] = tanh([x[t], h[t-1]] W^T + b) for all steps, see rnn.h."""
        if not self._lib.tk_rnn_forward_f32(
                self._fp(W, u * (d + u), "W"), self._fp(b, u, "b"),
                self._fp(X, steps * n * d, "X"), self._fp(h0, n * u, "h0"),
                self._fp(H, steps * n * u, "H"), steps, n, d, u):
            raise MemoryError("rnn_forward")
        return H

    def rnn_backward(self, W, X, h0, H, dH, dW, db, dX, steps, n, d, u):
        """Backpropagation through time: dW, db, and dX unless it is None."""
        if not self._lib.tk_rnn_backward_f32(
                self._fp(W, u * (d + u), "W"), self._fp(X, steps * n * d, "X"),
                self._fp(h0, n * u, "h0"), self._fp(H, steps * n * u, "H"),
                self._fp(dH, steps * n * u, "dH"), self._fp(dW, u * (d + u), "dW"),
                self._fp(db, u, "db"),
                None if dX is None else self._fp(dX, steps * n * d, "dX"),
                steps, n, d, u):
            raise MemoryError("rnn_backward")

    def gru_forward(self, W, U, b, X, S, A, M, steps, n, d, u):
        """A gated recurrent unit over all steps, see rnn.h. S[0] is the state to
        start from, S[1:] receives the others; A and M are for gru_backward."""
        if not self._lib.tk_gru_forward_f32(
                self._fp(W, 3 * u * d, "W"), self._fp(U, 3 * u * u, "U"),
                self._fp(b, 3 * u, "b"), self._fp(X, steps * n * d, "X"),
                self._fp(S, (steps + 1) * n * u, "S"), self._fp(A, 3 * steps * n * u, "A"),
                self._fp(M, steps * n * u, "M"), steps, n, d, u):
            raise MemoryError("gru_forward")
        return S

    def gru_backward(self, U, S, dH, A, M, dU, steps, n, u):
        """Backpropagation through time: dU, and in A the gradient of X W^T + b."""
        if not self._lib.tk_gru_backward_f32(
                self._fp(U, 3 * u * u, "U"), self._fp(S, (steps + 1) * n * u, "S"),
                self._fp(dH, steps * n * u, "dH"), self._fp(A, 3 * steps * n * u, "A"),
                self._fp(M, steps * n * u, "M"), self._fp(dU, 3 * u * u, "dU"),
                steps, n, u):
            raise MemoryError("gru_backward")

    def embedding_backward(self, ids, dY, dW, n, rows, dim):
        """dW[ids[i]] += dY[i], starting from zeros."""
        if not self._lib.tk_embedding_backward_f32(
                self._ip(ids, n, "ids"), self._fp(dY, n * dim, "dY"),
                self._fp(dW, rows * dim, "dW"), n, rows, dim):
            _check_range(ids, rows, "ids")
        return dW

    def momentum_update(self, W, dW, v, n, lr, momentum):
        self._lib.tk_momentum_update_f32(self._fp(W, n, "W"), self._fp(dW, n, "dW"),
                                         self._fp(v, n, "v"), n, lr, momentum)

    def adam_update(self, W, dW, mean, square, n, step, lr,
                    beta1=0.9, beta2=0.999, eps=1e-8):
        if step < 1:
            raise ValueError(f"step: expected 1 or more, got {step}")
        self._lib.tk_adam_update_f32(
            self._fp(W, n, "W"), self._fp(dW, n, "dW"), self._fp(mean, n, "mean"),
            self._fp(square, n, "square"), n, step, lr, beta1, beta2, eps)

    def adam_update_bf16(self, W, dW, mean, square, n, step, lr,
                         beta1=0.9, beta2=0.999, eps=1e-8):
        if step < 1:
            raise ValueError(f"step: expected 1 or more, got {step}")
        self._lib.tk_adam_update_bf16(
            self._fp(W, n, "W"), self._fp(dW, n, "dW"), self._up(mean, n, "mean"),
            self._up(square, n, "square"), n, step, lr, beta1, beta2, eps)

    def sgd_update(self, W, dW, n, lr):
        self._lib.tk_sgd_update_f32(self._fp(W, n, "W"),
                                    self._fp(dW, n, "dW"), n, lr)

    def upsample2d(self, X, Y, n, c, in_h, in_w, k):
        self._lib.tk_upsample2d_nearest_f32(
            self._fp(X, n * c * in_h * in_w, "X"),
            self._fp(Y, n * c * in_h * k * in_w * k, "Y"),
            n, c, in_h, in_w, k)
        return Y

    def upsample2d_backward(self, dY, dX, n, c, in_h, in_w, k):
        self._lib.tk_upsample2d_nearest_backward_f32(
            self._fp(dY, n * c * in_h * k * in_w * k, "dY"),
            self._fp(dX, n * c * in_h * in_w, "dX"),
            n, c, in_h, in_w, k)
        return dX

    def sgd_update_list(self, Ws, dWs, lr):
        """One crossing for the whole parameter list. The pointer arrays are
        memoized per Ws-list identity, and a hit re-verifies the identity of
        EVERY tensor (weakref + `is`, ~60 ns each) — replacing a tensor in
        the list triggers a clean rebuild, never a stale pointer."""
        hit = self._lmemo.get(id(Ws))
        if hit is not None:
            refs, args = hit
            if len(refs) == len(Ws) + len(dWs) and all(
                    r() is t for r, t in zip(refs, Ws)) and all(
                    r() is t for r, t in zip(refs[len(Ws):], dWs)):
                self._lib.tk_sgd_update_list_f32(*args, lr)
                return
        count = len(Ws)
        if len(dWs) != count:
            raise ValueError(f"Ws has {count} tensors but dWs has {len(dWs)}")
        wp = (_f32p * count)()
        dp = (_f32p * count)()
        ns = (ctypes.c_int * count)()
        for i, (w, d) in enumerate(zip(Ws, dWs)):
            if d.size != w.size:
                raise ValueError(f"tensor {i}: W has {w.size} elements, "
                                 f"dW has {d.size}")
            wp[i] = ctypes.cast(self._fp(w, w.size, f"Ws[{i}]"), _f32p)
            dp[i] = ctypes.cast(self._fp(d, d.size, f"dWs[{i}]"), _f32p)
            ns[i] = w.size
        try:
            refs = tuple(_weakref.ref(t) for t in list(Ws) + list(dWs))
            self._lmemo[id(Ws)] = (refs, (wp, dp, ns, count))
        except TypeError:
            pass
        self._lib.tk_sgd_update_list_f32(wp, dp, ns, count, lr)

    def mse_loss(self, Y, T, dY, n) -> float:
        return float(self._lib.tk_loss(self._fp(Y, n, "Y"),
                                       self._fp(T, n, "T"),
                                       self._fp(dY, n, "dY"), n, 0))


class Trainer:
    """A training session with pre-bound pointers: W (out_dim x in_dim), X
    (n_samples x in_dim), targets (n_samples x out_dim) and optional bias are
    converted to C pointers ONCE, so each epoch call crosses the FFI with no
    per-buffer conversion work. Construct via Mantissa.trainer().

    Semantics are identical to the corresponding Mantissa methods — same C
    entry points, same buffers, bit-identical weight trajectories; only the
    per-call Python overhead is gone. W and bias are mutated in place by the
    epoch calls, exactly as with the un-bound methods.

    The Trainer holds references to the arrays it binds, but the pointers are
    to the arrays' CURRENT storage: do not resize or reassign them mid-session.
    """

    def __init__(self, lib, W, X, targets, n_samples: int, out_dim: int,
                 in_dim: int, bias=None):
        self._lib = lib
        self.n_samples, self.out_dim, self.in_dim = n_samples, out_dim, in_dim
        self._Wp = _bind_c_float(W, out_dim * in_dim, "W")
        self._Xp = _bind_c_float(X, n_samples * in_dim, "X")
        self._tp = _bind_c_float(targets, n_samples * out_dim, "targets")
        self._bp = _bind_c_float(bias, out_dim, "bias") if bias is not None else None
        self._refs = (W, X, targets, bias)            # keep the storage alive

    def perceptron_epoch(self, lr: float, order=None) -> int:
        """One mistake-driven epoch (see Mantissa.perceptron_epoch); returns
        the mistake count. `order` as in train_epoch."""
        oc = _as_c_int32(order, self.n_samples) if order is not None else None
        m = int(self._lib.tk_perceptron_epoch_f32(
            self._Wp, self._bp, self._Xp, self._tp,
            self.n_samples, self.out_dim, self.in_dim, lr, oc))
        if m < 0:
            _check_range(order, self.n_samples, "order")
        return m

    def train_epoch(self, act: int, lr: float, order=None, mistakes: bool = False):
        """One epoch of sequential SGD (see Mantissa.train_epoch); returns the
        mean pre-update loss, or (loss, in-epoch mistakes) with mistakes=True."""
        if order is None and not mistakes:
            return float(self._lib.tk_train_epoch_f32(
                self._Wp, self._bp, self._Xp, self._tp,
                self.n_samples, self.out_dim, self.in_dim, act, lr))
        oc = _as_c_int32(order, self.n_samples) if order is not None else None
        mc = ctypes.c_int(0) if mistakes else None
        loss = self._lib.tk_train_epoch_order_f32(
            self._Wp, self._bp, self._Xp, self._tp,
            self.n_samples, self.out_dim, self.in_dim, act, lr,
            oc, ctypes.byref(mc) if mistakes else None)
        if math.isnan(loss):
            _check_range(order, self.n_samples, "order")
        return (float(loss), mc.value) if mistakes else float(loss)

    def margins(self, out):
        """Linear responses z_s = w . x_s for every sample, WITHOUT bias, into
        `out` (C-contiguous float32, length n_samples; returned). Single-output
        layers only: with out_dim == 1 the whole batch is one row-parallel GEMV
        (X as the weight matrix, w as the input). The caller adds its scalar
        bias — one vectorized add — and keeps full control of the comparison
        (the post-epoch convergence count this exists for).

        Pure float32, like the epochs it judges: rounding X and w through the
        storage dtype here would flip the sign of samples near the boundary."""
        if self.out_dim != 1:
            raise ValueError(f"margins() needs out_dim == 1, got {self.out_dim}")
        yp = _bind_c_float(out, self.n_samples, "out")
        self._lib.tk_linear_forward_batch_f32(self._Xp, self._Wp, None, None, yp,
                                              1, self.n_samples, self.in_dim, IDENTITY)
        return out


class Prepared:
    """A dense layer whose weights are pre-quantized into the library's storage
    dtype and held resident narrow (half the bytes of float32 at bf16/fp16).
    Construct via Mantissa.prepare(). forward() narrows only the small input
    vector per call and runs the narrow C kernel (tk_linear_forward), so it
    skips the per-weight re-quantization that linear_forward does on every call.

    Results are bit-identical to tk_linear_forward. They differ from
    Mantissa.linear_forward by at most a ULP or two: both quantize through the
    same storage dtype, but the narrow kernel and the f32 path reduce in
    different orders (the reduction-order envelope documented in DESIGN.md)."""

    def __init__(self, lib, W, out_dim: int, in_dim: int, bias=None):
        self._lib = lib
        self.out_dim, self.in_dim = out_dim, in_dim
        ssz = lib.tk_scalar_size()
        self._W = self._narrow(W, out_dim * in_dim, ssz, "W")
        self._bias = self._narrow(bias, out_dim, ssz, "bias") if bias is not None else None
        self._xbytes = ssz * in_dim
        self._scratch = threading.local()      # the narrowed input, one per calling thread

    def _narrow(self, src, n: int, ssz: int, name: str):
        srcc, _ = _as_c_float(src, n, name)
        dst = (ctypes.c_char * (ssz * n))()
        self._lib.tk_quantize(srcc, dst, n)
        return dst

    def forward(self, x, act: int, out=None):
        """y = act(W @ x + bias) using the resident narrow weights. x is narrowed
        into a buffer kept per calling thread, so that threads can share the layer.
        Pass `out=` (a float32 numpy array or array('f') of out_dim) to avoid the
        per-call output allocation; otherwise a fresh list is returned."""
        xc, _ = _as_c_float(x, self.in_dim, "x")
        xbuf = getattr(self._scratch, "x", None)
        if xbuf is None:
            xbuf = self._scratch.x = (ctypes.c_char * self._xbytes)()
        self._lib.tk_quantize(xc, xbuf, self.in_dim)
        if out is not None:
            yc, y_wb = _as_c_float(out, self.out_dim, "out")
            self._lib.tk_linear_forward(self._W, xbuf, self._bias, yc,
                                        self.out_dim, self.in_dim, act)
            if y_wb:
                y_wb()
            return out
        yc = (ctypes.c_float * self.out_dim)()
        self._lib.tk_linear_forward(self._W, xbuf, self._bias, yc,
                                    self.out_dim, self.in_dim, act)
        return list(yc)

class PreparedInt8:
    """A dense layer with INT8 weights. Construct via Mantissa.prepare_int8()."""

    def __init__(self, lib, W, out_dim: int, in_dim: int, bias=None):
        self._lib = lib
        self.out_dim, self.in_dim = out_dim, in_dim
        Wc, _ = _as_c_float(W, out_dim * in_dim, "W")
        self._W = (ctypes.c_int8 * (out_dim * in_dim))()
        self._scales = (ctypes.c_float * out_dim)()
        lib.tk_int8_quantize(Wc, self._W, self._scales, out_dim, in_dim)
        self._bias = None
        if bias is not None:
            bp, _ = _as_c_float(bias, out_dim, "bias")
            self._bias = (ctypes.c_float * out_dim)(*bp[:out_dim])   # a snapshot, like W

    def forward(self, x, act: int, out=None):
        """y = act(W @ x + bias)."""
        xc, _ = _as_c_float(x, self.in_dim, "x")
        yc, y_wb = ((ctypes.c_float * self.out_dim)(), None) if out is None \
            else _as_c_float(out, self.out_dim, "out")
        if not self._lib.tk_int8_linear_forward(self._W, self._scales, xc, self._bias, yc,
                                                self.out_dim, self.in_dim, act):
            raise MemoryError("tk_int8_linear_forward could not allocate scratch")
        if out is None:
            return list(yc)
        if y_wb:
            y_wb()
        return out

class PreparedRows:
    """A dense layer whose rows are stored narrow, each with a float32 scale of its
    own. Construct via Mantissa.prepare_rows()."""

    def __init__(self, lib, W, out_dim: int, in_dim: int, bias=None):
        self._lib = lib
        self.out_dim, self.in_dim = out_dim, in_dim
        epb = lib.tk_elems_per_byte()
        row_bytes = lib.tk_scalar_size() * ((in_dim + epb - 1) // epb)
        Wc, _ = _as_c_float(W, out_dim * in_dim, "W")
        self._W = (ctypes.c_char * (row_bytes * out_dim))()
        self._scales = (ctypes.c_float * out_dim)()
        lib.tk_quantize_rows(Wc, self._W, self._scales, out_dim, in_dim)
        self._bias = None
        if bias is not None:
            bp, _ = _as_c_float(bias, out_dim, "bias")
            self._bias = (ctypes.c_float * out_dim)(*bp[:out_dim])   # a snapshot, like W

    def forward(self, x, act: int, out=None):
        """y = act(W @ x + bias)."""
        xc, _ = _as_c_float(x, self.in_dim, "x")
        if out is x or _overlap(x, out):          # a row would read what others wrote
            own = (ctypes.c_float * self.in_dim)()
            ctypes.memmove(own, xc, ctypes.sizeof(own))
            xc = own
        yc, y_wb = ((ctypes.c_float * self.out_dim)(), None) if out is None \
            else _as_c_float(out, self.out_dim, "out")
        self._lib.tk_linear_forward_rows(self._W, self._scales, xc, self._bias, yc,
                                         self.out_dim, self.in_dim, act)
        if out is None:
            return list(yc)
        if y_wb:
            y_wb()
        return out

class PreparedBlocked:
    """A dense layer quantized with MX-style block scaling: TK_BLOCK elements
    share one power-of-two scale, kept as an E8M0 byte next to the narrowed
    values. Construct via Mantissa.prepare_blocked().

    Each row of W is blocked on its own, so a block never spans two rows, and
    bias stays float32 -- out_dim values, too few to matter for memory, and
    narrowing them would add error for nothing."""

    def __init__(self, lib, W, out_dim: int, in_dim: int, bias=None):
        self._lib = lib
        self.out_dim, self.in_dim = out_dim, in_dim
        ssz = lib.tk_scalar_size()
        self.block = lib.tk_block_size()
        self._nb = (in_dim + self.block - 1) // self.block
        self._u8 = ctypes.POINTER(ctypes.c_uint8)
        # fp4 packs two elements per byte, so a row is not in_dim bytes wide and
        # the row stride has to come from the library rather than be assumed.
        epb = lib.tk_elems_per_byte()
        self._rowb = ssz * ((in_dim + epb - 1) // epb)

        Wc, _ = _as_c_float(W, out_dim * in_dim, "W")
        self._W = (ctypes.c_char * (self._rowb * out_dim))()
        self._Ws = (ctypes.c_uint8 * (out_dim * self._nb))()
        # Row by row, because a block must not span two rows. _as_c_float hands
        # back a POINTER, so the row offset has to be real pointer arithmetic:
        # ctypes.byref(ptr, off) offsets the pointer variable, not the data.
        base = ctypes.cast(Wc, ctypes.c_void_p).value
        fsz = ctypes.sizeof(ctypes.c_float)
        for o in range(out_dim):
            row = ctypes.cast(base + o * in_dim * fsz, _f32p)
            dst = ctypes.cast(ctypes.byref(self._W, o * self._rowb), ctypes.c_void_p)
            sc = ctypes.cast(ctypes.byref(self._Ws, o * self._nb), self._u8)
            lib.tk_quantize_blocked(row, dst, sc, in_dim)

        self._bias = None
        if bias is not None:
            bp, _ = _as_c_float(bias, out_dim, "bias")
            self._bias = (ctypes.c_float * out_dim)(*bp[:out_dim])   # a snapshot, like W
        self._scratch = threading.local()      # the quantized input, one per calling thread

    def forward(self, x, act: int, out=None):
        """y = act(W @ x + bias) with both operands block-scaled. x is quantized
        into buffers kept per calling thread, the same as Prepared.forward."""
        xc, _ = _as_c_float(x, self.in_dim, "x")
        held = getattr(self._scratch, "x", None)
        if held is None:
            held = self._scratch.x = ((ctypes.c_char * self._rowb)(),
                                      (ctypes.c_uint8 * self._nb)())
        xq, xs = held
        self._lib.tk_quantize_blocked(xc, xq, xs, self.in_dim)
        yc, y_wb = ((ctypes.c_float * self.out_dim)(), None) if out is None \
            else _as_c_float(out, self.out_dim, "out")
        self._lib.tk_linear_forward_blocked(self._W, self._Ws, xq, xs, self._bias, yc,
                                            self.out_dim, self.in_dim, act)
        if out is None:
            return list(yc)
        if y_wb:
            y_wb()
        return out

