"""Half-plane test in the canonical household block of Section 4 (hh_extended of sequence-jacobian 1.0.0,
example calibration with n_a=300, max_a=500, as in taylor.py and debt_rule_check.py).

Fixed taxes and debt: D1 = kappa a_r / (1 - beta/z), so wind D1 = wind a_r.
Debt rule of Corollary 2: D1 = kappa [a_r + B (1 - a_Y)/R] / (1 - beta/z).
For a_r, for the bracket of the debt rule and for D1 itself (kappa = 1), prints the number of sign changes of the
imaginary part on (0, pi), the winding number given by the counting formula and by unwrapping, and tests the
sufficient conditions of Lemma 2 on b_k = c_k - c_{-k}.
Usage: python halfplane_canonical.py T K   (horizon of the Jacobian, leads and lags kept)"""
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')
from sequence_jacobian.hetblocks.hh_sim import hh_extended, example_calibration
from halfplane_lib import symbol_fft, omega_half, report, b_sequence, convexity_report

T, K = int(sys.argv[1]), int(sys.argv[2])
cal = example_calibration()
cal.update(dict(n_a=300, max_a=500))
ss = hh_extended.steady_state(cal)
beta, R, B = cal['beta'], 1 + cal['r'], ss['A']
s = T // 2
J = hh_extended.jacobian(ss, inputs=['w', 'r'], outputs=['A'], T=T)
JY = np.asarray(J['A']['w'])
Jr = np.zeros((T, T))
Jr[:, :-1] = np.asarray(J['A']['r'])[:, 1:]  # ex-ante dating of the real rate, as in taylor.py
ks = np.arange(-K, K + 1)
cY = np.array([JY[s + k, s] for k in ks])
cr = np.array([Jr[s + k, s] for k in ks])
cb = cr + B * (np.where(ks == 0, 1.0, 0.0) - cY) / R  # coefficients of a_r + B (1 - a_Y)/R
om = omega_half()
z = np.exp(1j * om)
ar, aY, br = symbol_fft(cr, -K), symbol_fft(cY, -K), symbol_fft(cb, -K)
print(f"canonical household block T={T} K={K}: beta={beta:.4f} R={R:.4f} B=A={B:.4f}")
print(f"  a_r(1)={ar[0].real:.4f} a_r(-1)={ar[-1].real:.5f} a_Y(1)={aY[0].real:.4f} a_Y(-1)={aY[-1].real:.5f}")
print(f"  tail of the column: |a_k| at k=+-{K}: {abs(cr[-1]):.2e} {abs(cr[0]):.2e}")
for name, d in [('a_r (fixed taxes and debt)', ar),
                ('D1/kappa = a_r/(1-beta/z) (fixed taxes and debt)', ar / (1 - beta / z)),
                ('bracket a_r + B(1-a_Y)/R (debt rule)', br),
                ('D1/kappa = bracket/(1-beta/z) (debt rule)', br / (1 - beta / z))]:
    print(report(name, d, om)[0])
print(f"  Re(1 - beta/z) >= {np.min((1 - beta / z).real):.4f} on the circle (so 1 - beta/z does not wind)")
print(convexity_report(b_sequence(cr, -K, K), 'b_k for a_r'))
print(convexity_report(b_sequence(cb, -K, K), 'b_k for the debt-rule bracket'))
print('  a_k for k = -5..5 (a_r):', ', '.join('%.4f' % cr[K + k] for k in range(-5, 6)))
print('  b_k for k = 1..12 (a_r):', ', '.join('%.4f' % x for x in b_sequence(cr, -K, 12)))
