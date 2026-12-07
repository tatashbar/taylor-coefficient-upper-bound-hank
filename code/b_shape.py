"""Shape of b_k = a_k - a_{-k} in the canonical household block (Lemma 2 of version 1.1): where the second
differences are negative, where b_k is increasing, and the size of b_k there.
Usage: python b_shape.py T K"""
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')
from sequence_jacobian.hetblocks.hh_sim import hh_extended, example_calibration
T, K = int(sys.argv[1]), int(sys.argv[2])
cal = example_calibration()
cal.update(dict(n_a=300, max_a=500))
ss = hh_extended.steady_state(cal)
R, B = 1 + cal['r'], ss['A']
s = T // 2
J = hh_extended.jacobian(ss, inputs=['w', 'r'], outputs=['A'], T=T)
JY = np.asarray(J['A']['w'])
Jr = np.zeros((T, T))
Jr[:, :-1] = np.asarray(J['A']['r'])[:, 1:]
ks = np.arange(-K, K + 1)
cr = np.array([Jr[s + k, s] for k in ks])
cY = np.array([JY[s + k, s] for k in ks])
cb = cr + B * (np.where(ks == 0, 1.0, 0.0) - cY) / R
for name, c in [('a_r', cr), ('debt-rule numerator', cb)]:
    b = np.array([c[K + k] - c[K - k] for k in range(1, K + 1)])
    d2 = b[:-2] - 2 * b[1:-1] + b[2:]          # d2[k-1] = b_k - 2 b_{k+1} + b_{k+2}, k = 1..K-2
    tol = 1e-12 * np.max(np.abs(b))
    neg = np.nonzero(d2 < -tol)[0] + 1
    inc = np.nonzero(b[1:] > b[:-1] + tol)[0] + 1   # k with b_{k+1} > b_k
    print(f"{name} (T={T}, K={K}): max b_k = {b.max():.4f} at k = {b.argmax() + 1}")
    print(f"  k with b_k - 2b_(k+1) + b_(k+2) < 0 (beyond 1e-12 max|b|): {list(neg) if len(neg) < 60 else str(list(neg[:30])) + ' ...'}")
    print(f"  k with b_(k+1) > b_k: {list(inc) if len(inc) < 60 else str(list(inc[:30])) + ' ...'}")
    print(f"  most negative second difference {d2.min():.3e} at k = {d2.argmin() + 1}; |b_k| < 1e-6 from k = {np.argmax(np.abs(b) < 1e-6) + 1}")
