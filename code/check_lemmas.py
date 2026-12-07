"""Numerical checks of the new statements of version 1.1 on random examples (they are proved in the paper;
this program only guards against slips in the formulas).
1. Counting formula: for random real trigonometric polynomials f, the winding number by unwrapping equals
   sum_j eps_j (s_j - s_{j+1}) / 2, and |wind| <= N + 1.
2. The kernel S_n(w) = sum_{j=1}^n sum_{k=1}^j sin(k w) equals ((n+1) sin w - sin((n+1) w)) / (4 sin^2(w/2))
   and is positive on (0, pi).
3. Summation by parts: sum_k b_k sin(k w) = sum_k (b_k - 2 b_{k+1} + b_{k+2}) S_k(w) for b with finite support,
   and the sum is positive on (0, pi) for convex null sequences that are not identically zero.
4. Monotone decreasing coefficients alone do not suffice: b = (1, 1, 0, ...) gives sin w + sin 2w < 0 near pi."""
import numpy as np

from halfplane_lib import symbol_fft, omega_half, halfplane, wind_unwrap

rng = np.random.default_rng(20261208)
om = omega_half()
# 1. counting formula
bad, maxN, viol = 0, 0, 0
for trial in range(2000):
    deg = rng.integers(1, 9)
    coef = rng.normal(size=2 * deg + 1)
    d = symbol_fft(coef, -deg)
    if np.min(np.abs(d)) < 1e-3 * np.max(np.abs(d)):
        continue
    r = halfplane(d, 1e-12)
    wu = wind_unwrap(d)
    if not abs(r['wind_formula'] - wu) < 1e-6:
        bad += 1
    if abs(wu) > r['N'] + 1 + 1e-9:
        viol += 1
    maxN = max(maxN, r['N'])
print(f"1. counting formula: {bad} disagreements and {viol} violations of |wind| <= N+1 in 2000 random "
      f"polynomials of degree up to 8 (largest N seen {maxN})")
# 2. the kernel
w = om[1:-1]
worst, minpos = 0.0, np.inf
for nn in range(1, 301):
    direct = sum(sum(np.sin(k * w) for k in range(1, j + 1)) for j in range(1, nn + 1)) if nn <= 40 else None
    closed = ((nn + 1) * np.sin(w) - np.sin((nn + 1) * w)) / (4 * np.sin(w / 2) ** 2)
    if direct is not None:
        worst = max(worst, np.max(np.abs(direct - closed)) / np.max(np.abs(closed)))
    minpos = min(minpos, np.min(closed / np.sin(w)))
print(f"2. kernel: largest relative error of the closed form for n <= 40: {worst:.1e}; "
      f"min over n <= 300 and the grid of S_n(w)/sin(w): {minpos:.3e} (positive: {minpos > 0})")
# 3. summation by parts and positivity for convex null sequences
worst, minval = 0.0, np.inf
for trial in range(500):
    K = rng.integers(2, 60)
    # convex null sequence with support 1..K: b_k = sum_m c_m (m - k)_+ with c_m >= 0 (not all zero: c_m > 0
    # for some m >= 2; the terms m = 0, 1 vanish for k >= 1)
    c = rng.exponential(size=K + 1) * (rng.random(K + 1) < 0.5)
    c[rng.integers(2, K + 1)] += 1.0
    b = np.array([sum(c[m] * max(m - k, 0) for m in range(K + 1)) for k in range(1, K + 2)])
    lhs = sum(b[k - 1] * np.sin(k * w) for k in range(1, len(b) + 1))
    bb = np.concatenate([b, [0.0, 0.0]])
    d2 = bb[:-2] - 2 * bb[1:-1] + bb[2:]
    S = lambda nn: ((nn + 1) * np.sin(w) - np.sin((nn + 1) * w)) / (4 * np.sin(w / 2) ** 2)
    rhs = sum(d2[k - 1] * S(k) for k in range(1, len(b) + 1))
    worst = max(worst, np.max(np.abs(lhs - rhs)) / np.max(np.abs(lhs)))
    minval = min(minval, np.min(lhs / np.sin(w)))
print(f"3. summation by parts: largest relative error {worst:.1e}; min of sum b_k sin(kw)/sin(w) over 500 "
      f"convex null sequences: {minval:.3e} (positive: {minval > 0})")
# 4. monotone is not enough
v = np.sin(w) + np.sin(2 * w)
print(f"4. b = (1, 1, 0, ...): min of sin w + sin 2w on (0, pi) = {v.min():.4f} (negative for w > 2 pi / 3)")
