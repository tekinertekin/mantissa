"""Smoke test for the CNN-primitive bindings: conv2d forward cross-checked
against a naive numpy im2col reference, conv2d backward against numpy analytic
gradients, maxpool round-trip, batched dense, softmax-xent and sgd_update on
random data. Exact float32 equality is NOT expected across different summation
orders (C reduces 8-wide NEON chains, numpy pairwise) — np.allclose with
rtol=1e-4 is the bar. Run from python/ after `make dist`:

    /path/to/python python/test_conv_binding.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mantissa import Mantissa, IDENTITY, RELU, TANH  # noqa: E402

failures = 0


def check(ok, msg):
    global failures
    if not ok:
        failures += 1
    print(f"  [{'OK' if ok else '!!'}] {msg}")


def im2col_ref(X, kh, kw, stride, pad):
    """(n, c, h, w) -> (n, oh*ow, c*kh*kw), zero-padded patches."""
    n, c, h, w = X.shape
    oh = (h + 2 * pad - kh) // stride + 1
    ow = (w + 2 * pad - kw) // stride + 1
    Xp = np.pad(X, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    cols = np.empty((n, oh * ow, c * kh * kw), dtype=X.dtype)
    for oy in range(oh):
        for ox in range(ow):
            patch = Xp[:, :, oy * stride:oy * stride + kh,
                       ox * stride:ox * stride + kw]
            cols[:, oy * ow + ox, :] = patch.reshape(n, -1)
    return cols, oh, ow


def act_ref(z, act):
    return {IDENTITY: lambda v: v, RELU: lambda v: np.maximum(v, 0),
            TANH: np.tanh}[act](z)


def act_grad_ref(z, act):
    return {IDENTITY: lambda v: np.ones_like(v),
            RELU: lambda v: (v > 0).astype(v.dtype),
            TANH: lambda v: 1 - np.tanh(v) ** 2}[act](z)


def test_conv(tk, n, in_c, in_h, in_w, out_c, kh, kw, stride, pad, act, name):
    rng = np.random.default_rng(7)
    f32 = np.float32
    X = rng.standard_normal(n * in_c * in_h * in_w).astype(f32)
    K = rng.standard_normal(out_c * in_c * kh * kw).astype(f32) * f32(0.5)
    b = rng.standard_normal(out_c).astype(f32)
    oh = tk.conv2d_out_dim(in_h, kh, stride, pad)
    ow = tk.conv2d_out_dim(in_w, kw, stride, pad)
    ysz = n * out_c * oh * ow
    Z = np.empty(ysz, dtype=f32)
    Y = np.empty(ysz, dtype=f32)
    tk.conv2d_forward(X, K, b, Z, Y, n, in_c, in_h, in_w, out_c, kh, kw,
                      stride, pad, act)

    Yp = np.empty_like(Y)
    tk.session().conv2d_predict(X, K, b, Yp, n, in_c, in_h, in_w, out_c, kh, kw,
                                stride, pad, act)
    check(np.allclose(Yp, Y, rtol=1e-6, atol=1e-6), f"conv2d_predict == forward's Y ({name})")

    # numpy reference: im2col patches @ K^T, channel-major output
    cols, oh_r, ow_r = im2col_ref(X.reshape(n, in_c, in_h, in_w),
                                  kh, kw, stride, pad)
    assert (oh, ow) == (oh_r, ow_r)
    Zr = np.einsum("npk,ok->nop", cols, K.reshape(out_c, -1)) \
        + b[None, :, None]
    check(np.allclose(Z, Zr.ravel(), rtol=1e-4, atol=1e-5),
          f"conv2d_forward Z == numpy im2col reference ({name})")
    check(np.allclose(Y, act_ref(Zr, act).ravel(), rtol=1e-4, atol=1e-5),
          f"conv2d_forward Y == act(Z) reference ({name})")

    # backward vs numpy analytic gradients
    dY = rng.standard_normal(ysz).astype(f32)
    dK = np.empty_like(K)
    db = np.empty_like(b)
    dX = np.empty_like(X)
    tk.conv2d_backward(X, K, Z, dY, dK, db, dX, n, in_c, in_h, in_w,
                       out_c, kh, kw, stride, pad, act)
    dz = dY.reshape(n, out_c, oh * ow) * act_grad_ref(Zr, act).astype(f32)
    dK_r = np.einsum("nop,npk->ok", dz, cols).ravel()
    db_r = dz.sum(axis=(0, 2))
    dcols = np.einsum("nop,ok->npk", dz, K.reshape(out_c, -1))
    # col2im: scatter patch gradients back (loop mirrors im2col_ref)
    dX_r = np.zeros((n, in_c, in_h + 2 * pad, in_w + 2 * pad), dtype=f32)
    for oy in range(oh):
        for ox in range(ow):
            dX_r[:, :, oy * stride:oy * stride + kh,
                 ox * stride:ox * stride + kw] += \
                dcols[:, oy * ow + ox, :].reshape(n, in_c, kh, kw)
    dX_r = dX_r[:, :, pad:pad + in_h, pad:pad + in_w].ravel()
    check(np.allclose(dK, dK_r, rtol=1e-4, atol=1e-4),
          f"conv2d_backward dK == numpy reference ({name})")
    check(np.allclose(db, db_r, rtol=1e-4, atol=1e-4),
          f"conv2d_backward db == numpy reference ({name})")
    check(np.allclose(dX, dX_r, rtol=1e-4, atol=1e-4),
          f"conv2d_backward dX == numpy reference ({name})")


def test_maxpool(tk):
    rng = np.random.default_rng(11)
    n, c, ih, iw, pool, stride = 2, 3, 5, 7, 2, 2   # ragged both edges
    oh, ow = tk.conv2d_out_dim(ih, pool, stride, 0), tk.conv2d_out_dim(iw, pool, stride, 0)
    check((oh, ow) == (2, 3), f"maxpool floor semantics 5x7/2 -> {oh}x{ow}")
    X = rng.standard_normal(n * c * ih * iw).astype(np.float32)
    Y = np.empty(n * c * oh * ow, dtype=np.float32)
    am = np.empty(n * c * oh * ow, dtype=np.int32)
    tk.maxpool2d(X, Y, am, n, c, ih, iw, pool, stride)
    Xr = X.reshape(n, c, ih, iw)
    Yr = Xr[:, :, :oh * stride, :ow * stride] \
        .reshape(n, c, oh, stride, ow, stride).max(axis=(3, 5))
    check(np.array_equal(Y, Yr.ravel()), "maxpool2d Y == numpy reference")

    dY = rng.standard_normal(Y.size).astype(np.float32)
    dX = np.empty_like(X)
    tk.maxpool2d_backward(dY, am, dX, n, c, ih, iw, oh, ow)
    check(np.isclose(dX.sum(), dY.sum(), rtol=1e-5)
          and np.count_nonzero(dX) == Y.size,
          "maxpool2d_backward scatters every gradient exactly once")


def test_dense_softmax_sgd(tk):
    rng = np.random.default_rng(13)
    f32 = np.float32
    n, od, idim = 8, 10, 32
    W = rng.standard_normal(od * idim).astype(f32) * f32(0.3)
    X = rng.standard_normal(n * idim).astype(f32)
    b = rng.standard_normal(od).astype(f32)
    Z = np.empty(n * od, dtype=f32)
    Y = np.empty(n * od, dtype=f32)
    tk.linear_forward_batch(W, X, b, Z, Y, n, od, idim, TANH)
    Zr = X.reshape(n, idim) @ W.reshape(od, idim).T + b
    check(np.allclose(Z, Zr.ravel(), rtol=1e-4, atol=1e-5)
          and np.allclose(Y, np.tanh(Zr).ravel(), rtol=1e-4, atol=1e-5),
          "linear_forward_batch == numpy reference")

    dY = rng.standard_normal(n * od).astype(f32)
    dW = np.empty_like(W)
    db = np.empty_like(b)
    dX = np.empty_like(X)
    tk.linear_backward_batch(W, X, Z, dY, dW, db, dX, n, od, idim, TANH)
    dz = dY.reshape(n, od) * (1 - np.tanh(Zr) ** 2).astype(f32)
    check(np.allclose(dW, (dz.T @ X.reshape(n, idim)).ravel(), rtol=1e-4, atol=1e-4)
          and np.allclose(db, dz.sum(axis=0), rtol=1e-4, atol=1e-4)
          and np.allclose(dX, (dz @ W.reshape(od, idim)).ravel(), rtol=1e-4, atol=1e-4),
          "linear_backward_batch == numpy reference")

    logits = rng.standard_normal(n * od).astype(f32) * f32(3.0)
    labels = rng.integers(0, od, n).astype(np.int32)
    dl = np.empty(n * od, dtype=f32)
    loss = tk.softmax_xent(logits, labels, dl, n, od)
    lr = logits.reshape(n, od).astype(np.float64)
    p = np.exp(lr - lr.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    loss_r = -np.log(p[np.arange(n), labels]).mean()
    onehot = np.zeros((n, od))
    onehot[np.arange(n), labels] = 1.0
    check(np.isclose(loss, loss_r, rtol=1e-5),
          f"softmax_xent loss {loss:.5f} == numpy {loss_r:.5f}")
    check(np.allclose(dl, ((p - onehot) / n).ravel(), rtol=1e-4, atol=1e-6),
          "softmax_xent dlogits == (softmax - onehot)/n")

    W0 = W.copy()
    tk.sgd_update(W, dW, W.size, 0.01)
    check(np.allclose(W, W0 - np.float32(0.01) * dW),
          "sgd_update W -= lr*dW")

    for name, api in (("tk", tk), ("session", tk.session())):
        A, B, v, m, s = W0.copy(), W0.copy(), *(np.zeros_like(W0) for _ in range(3))
        api.momentum_update(A, dW, v, A.size, 0.01, 0.9)
        api.momentum_update(A, dW, v, A.size, 0.01, 0.9)
        check(np.allclose(A, W0 - np.float32(0.029) * dW),
              f"{name}.momentum_update: two steps, the second 1.9 times as long")
        api.adam_update(B, dW, m, s, B.size, 1, 0.01)
        check(np.allclose(B, W0 - 0.01 * np.sign(dW), atol=1e-5),
              f"{name}.adam_update: the first step is the learning rate")
        try:
            api.adam_update(B, dW, m, s, B.size, 0, 0.01)
        except ValueError as e:
            check(str(e) == "step: expected 1 or more, got 0" and np.isfinite(B).all(),
                  f"{name}.adam_update: step 0 is refused, the weights are untouched")
        else:
            check(False, f"{name}.adam_update: step 0 is refused")
        C, mean, square = W0.copy(), *(np.zeros(W0.shape, np.uint16) for _ in range(2))
        api.adam_update_bf16(C, dW, mean, square, C.size, 1, 0.01)
        check(np.allclose(C, B, atol=1e-7),
              f"{name}.adam_update_bf16: the first step is the same")


def test_rnn(tk):
    s, rng = tk.session(), np.random.default_rng(4)
    steps, n, d, u = 5, 3, 4, 6
    f = lambda *shape: rng.normal(size=shape).astype(np.float32)
    W, b, X, h, dH = f(u, d + u), f(u), f(steps, n, d), f(n, u), f(steps, n, u)
    H = np.empty((steps, n, u), np.float32)
    s.rnn_forward(W, b, X, h, H, steps, n, d, u)
    want, state = [], h
    for x in X:
        state = np.tanh(np.concatenate([x, state], axis=1) @ W.T + b)
        want.append(state)
    check(np.allclose(H, want, atol=1e-5), "rnn_forward == the recurrence in numpy")
    dW, db, dX = np.empty_like(W), np.empty_like(b), np.empty_like(X)
    s.rnn_backward(W, X, h, H, dH, dW, db, dX, steps, n, d, u)
    wantW, wantb, wantX, later = 0, 0, np.empty_like(X), 0
    for t in reversed(range(steps)):
        dz = (1 - H[t] ** 2) * (dH[t] + later)
        wantW = wantW + dz.T @ np.concatenate([X[t], H[t - 1] if t else h], axis=1)
        wantb, wantX[t], later = wantb + dz.sum(axis=0), dz @ W[:, :d], dz @ W[:, d:]
    check(all(np.allclose(*pair, atol=1e-4) for pair in ((dW, wantW), (db, wantb), (dX, wantX))),
          "rnn_backward == the chain rule in numpy")
    again = np.empty_like(W)
    s.rnn_backward(W, X, h, H, dH, again, db, None, steps, n, d, u)
    check(np.array_equal(again, dW), "rnn_backward again, without dX")
    ids, dW = np.array([1, 0, 1], np.int32), np.empty((2, 4), np.float32)
    s.embedding_backward(ids, X[0], dW, 3, 2, 4)
    check(np.array_equal(dW, [X[0, 1], X[0, 0] + X[0, 2]]), "embedding_backward adds rows")
    try:
        s.embedding_backward(ids, X[0], dW[:1], 3, 1, 4)
        check(False, "embedding_backward: id out of range")
    except ValueError as e:
        check("ids" in str(e), "embedding_backward: id out of range")


def main():
    tk = Mantissa()
    print(f"CNN binding smoke test (lib dtype={tk.dtype}; conv family is f32):")
    check(hasattr(tk, "conv2d_forward"), "feature detection: conv2d_forward")
    test_rnn(tk)
    test_conv(tk, n=2, in_c=3, in_h=8, in_w=6, out_c=5, kh=3, kw=2,
              stride=1, pad=1, act=TANH, name="s1 p1 3x2 tanh")
    test_conv(tk, n=3, in_c=2, in_h=9, in_w=7, out_c=4, kh=3, kw=3,
              stride=2, pad=2, act=RELU, name="s2 p2 3x3 relu")
    test_conv(tk, n=1, in_c=1, in_h=28, in_w=28, out_c=6, kh=5, kw=5,
              stride=1, pad=0, act=IDENTITY, name="LeNet C1")
    test_maxpool(tk)
    test_dense_softmax_sgd(tk)
    print("FAILED" if failures else "ALL PASSED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
