"""Half-plane test for the winding number of a symbol f with real coefficients.

On the upper half circle z = exp(i w), 0 <= w <= pi, let v(w) = Im f.  Split [0, pi] at the sign
changes of v.  With s_j the sign of Re f at 0, at the sign changes and at pi, and eps_j the sign of v
on the piece between point j and point j+1, the winding number of f is
    sum_j eps_j (s_j - s_{j+1}) / 2          (Proposition 3 of version 1.1).
The functions below evaluate symbols by FFT, count the sign changes of v on a grid, apply the formula
and compare it with the winding number obtained by unwrapping the argument."""
import numpy as np

NFFT = 40000            # points on the full circle; the half circle [0, pi] gets NFFT/2 + 1 = 20001 points


def symbol_fft(coef, kmin, n=NFFT):
    """Values of sum_k coef[k - kmin] z^k at z = exp(2 pi i j / n), j = 0..n/2 (the half circle)."""
    c = np.zeros(n, complex)
    for idx, ck in enumerate(coef):
        c[(kmin + idx) % n] += ck
    # sum_k c_k exp(i k w_j) = n * ifft(c)[j]
    vals = n * np.fft.ifft(c)
    return vals[: n // 2 + 1]


def omega_half(n=NFFT):
    return 2 * np.pi * np.arange(n // 2 + 1) / n


def wind_unwrap(d):
    """Winding number over the full circle from values on [0, pi], using conjugate symmetry."""
    full = np.concatenate([d, np.conj(d[::-1][1:])])
    return np.sum(np.diff(np.unwrap(np.angle(full)))) / (2 * np.pi)


def halfplane(d, rel_tol=1e-9):
    """Sign changes of Im d on the open interval (0, pi) and the winding number from the formula.

    Grid points with |Im d| <= rel_tol * max|d| are treated as zeros of Im d (no sign).  A sign change
    is a pair of consecutive signed points with opposite signs.  Returns a dict."""
    d = np.asarray(d)
    scale = np.max(np.abs(d))
    tol = rel_tol * scale
    v = d.imag.copy()
    interior = np.arange(1, len(d) - 1)
    signed = interior[np.abs(v[interior]) > tol]
    out = dict(scale=scale, tol=tol, n_signed=len(signed), n_interior=len(interior))
    s0, spi = np.sign(d[0].real), np.sign(d[-1].real)
    out['s0'], out['spi'] = int(s0), int(spi)
    out['endpoint_imag'] = (abs(d[0].imag), abs(d[-1].imag))
    if len(signed) == 0:
        # Im d is zero (to tolerance) on the whole interval: d is real there, and nonzero, so of one sign
        out.update(N=0, crossings=[], eps=[], s=[s0, spi],
                   wind_formula=0.0 if s0 == spi else float('nan'), min_abs_re_at_cross=None,
                   max_abs_imag_rel=np.max(np.abs(v[interior])) / scale)
        return out
    eps = np.sign(v[signed])
    change = np.nonzero(eps[1:] != eps[:-1])[0]
    crossings, s_cross, re_cross, worst_ratio = [], [], [], 0.0
    for c in change:
        i, j = signed[c], signed[c + 1]
        seg = np.arange(i, j + 1)
        k = seg[np.argmin(np.abs(v[seg]))]
        crossings.append(k)
        # the real part must keep one sign across the bracketing points: otherwise the curve passes
        # near the origin and the grid cannot place the crossing on one side of it
        re_seg = d[seg].real
        if np.any(np.sign(re_seg) != np.sign(re_seg[0])):
            worst_ratio = np.inf
        s_cross.append(np.sign(d[k].real))
        re_cross.append(abs(d[k].real))
        worst_ratio = max(worst_ratio, abs(v[k]) / abs(d[k].real) if d[k].real != 0 else np.inf)
    s = [s0] + s_cross + [spi]
    eps_runs = [eps[0]] + [eps[c + 1] for c in change]
    w = sum(eps_runs[j] * (s[j] - s[j + 1]) / 2 for j in range(len(eps_runs)))
    out.update(N=len(crossings), crossings=crossings, eps=[int(e) for e in eps_runs], s=[int(x) for x in s],
               wind_formula=float(w), min_abs_re_at_cross=min(re_cross) if re_cross else None,
               im_over_re_at_cross=worst_ratio)
    return out


def report(name, d, om, rel_tol=1e-9):
    r = halfplane(d, rel_tol)
    wu = wind_unwrap(d)
    lines = [f"{name}: f(1)={d[0].real:.6e} f(-1)={d[-1].real:.6e} max|f|={r['scale']:.3e} min|f|={np.min(np.abs(d)):.3e}"]
    lines.append(f"  sign changes of Im f on (0,pi): N={r['N']}  (grid {len(d)} points, zero tolerance {r['tol']:.1e}, "
                 f"signed interior points {r['n_signed']} of {r['n_interior']})")
    if r['N'] > 0:
        lines.append("  at w = " + ', '.join(f"{om[k]:.4f}" for k in r['crossings'][:20])
                     + (' ...' if r['N'] > 20 else ''))
        lines.append(f"  signs of Re f at 0, crossings, pi: {r['s'][:22]}{' ...' if r['N'] > 20 else ''}")
        lines.append(f"  smallest |Re f| at a crossing {r['min_abs_re_at_cross']:.3e};  |Im f|/|Re f| there <= {r['im_over_re_at_cross']:.1e}")
    elif r['n_signed'] == 0:
        lines.append(f"  Im f is zero to tolerance on (0,pi): max |Im f|/max|f| = {r['max_abs_imag_rel']:.1e}")
    lines.append(f"  signs of Im f on the pieces: {r['eps'][:21]}{' ...' if len(r['eps']) > 21 else ''}")
    verdict = ('half-plane test: wind = %+d' % r['wind_formula']) if r['N'] == 0 and r['wind_formula'] == r['wind_formula'] \
        else ('counting formula: wind = %+d' % r['wind_formula'] if r['wind_formula'] == r['wind_formula'] else 'formula undefined')
    lines.append(f"  {verdict};  winding number by unwrapping the argument: {wu:+.2f};  agree: {abs(r['wind_formula'] - wu) < 1e-6}")
    return '\n'.join(lines), r, wu


def b_sequence(coef, kmin, K):
    """b_k = c_k - c_{-k} for k = 1..K, with c the coefficients (c[k - kmin] is the coefficient of z^k)."""
    c = lambda k: coef[k - kmin] if 0 <= k - kmin < len(coef) else 0.0
    return np.array([c(k) - c(-k) for k in range(1, K + 1)])


def convexity_report(b, name):
    """Tests the conditions of Lemma 2 on b_1..b_K (the tail beyond K is taken as zero)."""
    K = len(b)
    bb = np.concatenate([b, [0.0, 0.0]])
    d2 = bb[:-2] - 2 * bb[1:-1] + bb[2:]
    neg = np.nonzero(d2 < -1e-12 * np.max(np.abs(b)))[0] + 1
    lines = [f"{name}: b_1..b_5 = {', '.join('%.4e' % x for x in b[:5])}; b at k=10,50,100,200: "
             + ', '.join('%.3e' % b[k - 1] for k in [10, 50, 100, 200] if k <= K)]
    lines.append(f"  sign of b_k: {int(np.sum(b > 0))} positive, {int(np.sum(b < 0))} negative of {K}; "
                 f"second differences negative at {len(neg)} indices"
                 + (f" (first ones: {list(neg[:10])})" if len(neg) else ''))
    lines.append(f"  convex and tending to zero (sufficient condition of Lemma 2): {len(neg) == 0 and np.all(b >= 0)}")
    first_lag = abs(b[0]) - np.sum(np.arange(2, K + 1) * np.abs(b[1:]))
    lines.append(f"  first-lag dominance |b_1| - sum_k>=2 k|b_k| = {first_lag:.4e}  (holds: {first_lag > 0})")
    return '\n'.join(lines)
