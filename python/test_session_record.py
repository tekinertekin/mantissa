"""Session.record(): a repeated step must leave the same bits as the ordinary one.

Run from the repository root:  python3 python/test_session_record.py
"""
import gc
import os
import sys
import weakref

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import mantissa

failed = 0


def check(ok, what):
    global failed
    failed += not ok
    print("  [%s] %s" % ("OK" if ok else "FAIL", what))


N, D, H, C = 8, 20, 16, 5
s = mantissa.Mantissa().session()
rng = np.random.default_rng(0)
X, Y1, Y2 = (np.empty((N, k), np.float32) for k in (D, H, C))
y = np.empty(N, np.int32)
W = [rng.standard_normal((H, D)).astype(np.float32) * 0.3, np.zeros(H, np.float32),
     rng.standard_normal((C, H)).astype(np.float32) * 0.3, np.zeros(C, np.float32)]
dW = [np.empty_like(w) for w in W]
dY1, dlogits = np.empty_like(Y1), np.empty_like(Y2)


def forward():
    s.linear_forward_batch(W[0], X, W[1], None, Y1, N, H, D, mantissa.RELU)
    s.linear_forward_batch(W[2], Y1, W[3], None, Y2, N, C, H, mantissa.IDENTITY)
    return s.softmax_xent(Y2, y, dlogits, N, C)


def step():
    loss = forward()
    s.linear_backward_batch(W[2], Y1, Y2, dlogits, dW[2], dW[3], dY1, N, C, H, mantissa.IDENTITY)
    s.linear_backward_batch(W[0], X, Y1, dY1, dW[0], dW[1], None, N, H, D, mantissa.RELU)
    s.sgd_update_list(W, dW, 0.05)
    return loss


def batch(seed):
    r = np.random.default_rng(seed)
    X[:] = r.standard_normal(X.shape)
    y[:] = r.integers(0, C, N)


start = [w.copy() for w in W]
losses = []
for seed in (1, 2, 3):
    batch(seed)
    losses.append(step())
want = [w.copy() for w in W]

for w, w0 in zip(W, start):
    w[:] = w0
batch(1)
with s.record() as program:
    first = step()
check(len(program) == 6 and first == losses[0], "the block runs as usual, six calls written down")
for seed in (2, 3):
    batch(seed)
    program.run()
check(all(np.array_equal(a, b) for a, b in zip(W, want)), "three steps: same bits either way")

with s.record() as program:
    loss = forward()
check(program.run() == loss, "run() returns what the last call returned")

lib = s._lib
for what, error in (("a record inside a record is refused", RuntimeError),
                    ("an error in the block passes through", KeyError)):
    try:
        with s.record():
            if error is KeyError:
                raise KeyError
            with s.record():
                pass
        caught = False
    except error:
        caught = True
    check(caught and s._lib is lib, what + " and the session goes on")

A, B = np.ones((4, 3), np.float32), np.full(12, 2, np.float32)
with s.record() as program:
    s.sgd_update(A, B, 12, 0.5)
    s.sgd_update(A.reshape(-1), B, 12, 0.0)      # a view that lives for this call only
alive = weakref.ref(A)
del A, B
gc.collect()
program.run()
check(alive() is not None and np.all(alive() == -1.0), "a program keeps its arrays alive")
del program
gc.collect()
check(alive() is None, "and lets go of them when it goes")

print("ALL PASSED" if not failed else "%d FAILED" % failed)
sys.exit(failed != 0)
