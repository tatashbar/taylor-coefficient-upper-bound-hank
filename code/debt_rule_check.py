"""Canonical household block under the fiscal rule of Auclert, Majic, Rognlie and Straub (2025): taxes keep
debt inclusive of interest, (1 + r_t) B_t, constant. The symbol under a Taylor rule is then
    theta(z) = a(z) + [a_r(z) + B (1 - a(z)) / (1 + r)] (phi - 1/z) kappa / (1 - beta/z),
so D1(z) = kappa [a_r(z) + B (1 - a(z)) / (1 + r)] / (1 - beta/z).
Prints the bracket at z = 1 and z = -1, the value predicted for z = -1 by the Euler-saver formula,
    [eis * C_u / 2 + B (1 - s_u)] / (R (1 + R)),
the winding number of D1 / kappa, and the winding number of theta on a grid of phi."""
import warnings

import numpy as np

warnings.filterwarnings('ignore')
from sequence_jacobian.hetblocks.hh_sim import hh_extended, example_calibration

cal = example_calibration()
cal.update(dict(n_a=300, max_a=500))
ss = hh_extended.steady_state(cal)
inn = ss.internals['hh']
D, a, c, y = inn['D'], inn['a'], inn['c'], inn['y']
un = a > cal['min_a'] + 1e-8
R = 1 + cal['r']
beta = cal['beta']
eis = cal['eis']
B = ss['A']
Cu = (D * c * un).sum()
su = (D * y[:, None] * un).sum() / (D * y[:, None]).sum()
T, K = 800, 300
s = T // 2
J = hh_extended.jacobian(ss, inputs=['w', 'r'], outputs=['A'], T=T)
JY = np.asarray(J['A']['w'])
Jr = np.zeros((T, T))
Jr[:, :-1] = np.asarray(J['A']['r'])[:, 1:]  # ex-ante dating of the real rate
ks = np.arange(-K, K + 1)
col = lambda M: np.array([M[s + k, s] for k in ks])
sym = lambda M, z: (col(M)[None, :] * z[:, None] ** ks[None, :]).sum(1)
om = np.linspace(0, 2 * np.pi, 8001)
z = np.exp(1j * om)
aY, ar = sym(JY, z), sym(Jr, z)
br = ar + B * (1 - aY) / R


def wind(v):
    return int(np.round(np.sum(np.diff(np.unwrap(np.angle(v)))) / (2 * np.pi)))


one, mone = np.array([1 + 0j]), np.array([-1 + 0j])
b1 = (sym(Jr, one) + B * (1 - sym(JY, one)) / R)[0].real
bm = (sym(Jr, mone) + B * (1 - sym(JY, mone)) / R)[0].real
pred = (eis * Cu / 2 + B * (1 - su)) / (R * (1 + R))
print(f"B={B:.4f} R={R:.4f} beta={beta:.4f} eis={eis} C_u={Cu:.4f} s_u={su:.4f}")
print(f"fixed taxes and debt:   a_r(1)={sym(Jr, one)[0].real:.3f}  a_r(-1)={sym(Jr, mone)[0].real:.4f}  wind(a_r/(1-beta/z))={wind(ar / (1 - beta / z))}")
print(f"debt rule of AMRS 2025: bracket(1)={b1:.3f}  bracket(-1)={bm:.4f}  Euler-saver formula for bracket(-1)={pred:.4f}  wind(bracket/(1-beta/z))={wind(br / (1 - beta / z))}")
for kappa in [0.0062, 0.05, 0.1, 0.5]:
    out = []
    for phi in [0.9, 1.1, 1.275, 1.5, 3, 10, 30, 100, 1000]:
        fixed = wind(aY + ar * (phi - 1 / z) * kappa / (1 - beta / z))
        rule = wind(aY + br * (phi - 1 / z) * kappa / (1 - beta / z))
        out.append(f"{phi}:{fixed}/{rule}")
    print(f"kappa={kappa}: winding number of the symbol, fixed taxes / debt rule, by phi: " + " ".join(out))
