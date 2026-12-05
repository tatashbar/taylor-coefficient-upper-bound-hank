"""Check the frequency-pi formula a_r(-1) ~ (eis*C_u/(2R) - E)/(1+R) in the canonical household.
E = net interest exposure of unconstrained households (= A here: no tax response to r)."""
import numpy as np, warnings, sys
warnings.filterwarnings('ignore')
from sequence_jacobian.hetblocks.hh_sim import hh_extended, example_calibration
T, K = 800, 300; s = T // 2
def run(eis, beta, sd_e=0.7):
    cal = example_calibration(); cal.update(dict(n_a=300, max_a=500, eis=eis, beta=beta, sd_e=sd_e))
    ss = hh_extended.steady_state(cal)
    inn = ss.internals['hh']
    D, a, c = inn['D'], inn['a'], inn['c']
    uncon = a > cal['min_a'] + 1e-8
    Cu = (D * c * uncon).sum(); mass_u = (D * uncon).sum()
    A, C, R = ss['A'], ss['C'], 1 + cal['r']
    J = hh_extended.jacobian(ss, inputs=['w', 'r'], outputs=['A'], T=T)
    Jr = np.zeros((T, T)); Jr[:, :-1] = np.asarray(J['A']['r'])[:, 1:]   # ex-ante dating
    JY = np.asarray(J['A']['w'])
    ks = np.arange(-K, K + 1)
    col = lambda M: np.array([M[s + k, s] for k in ks])
    ar_m1 = (col(Jr) * (-1.0) ** ks).sum(); ar_1 = col(Jr).sum()
    aY_m1 = (col(JY) * (-1.0) ** ks).sum()
    pred = (eis * Cu / (2 * R) - A) / (1 + R)
    om = np.linspace(0, 2 * np.pi, 4001); z = np.exp(1j * om)
    sym = (col(Jr)[None, :] * z[:, None] ** ks[None, :]).sum(1)
    w = np.round(np.sum(np.diff(np.unwrap(np.angle(sym)))) / (2 * np.pi))
    return dict(eis=eis, beta=beta, A=A, C=C, Cu=Cu, mass_u=mass_u, ar_m1=ar_m1, pred=pred, ar_1=ar_1, aY_m1=aY_m1, wind=w)
rows = []
for eis in [0.25, 0.5, 1, 2, 4, 8]:
    for beta in [1 - 0.12/4, 1 - 0.08/4, 1 - 0.04/4]:
        rows.append(run(eis, beta))
        r = rows[-1]
        print(f"eis={eis:5} beta={beta:.4f} A={r['A']:7.3f} C={r['C']:.3f} Cu={r['Cu']:.3f} share_uncon={r['mass_u']:.2f} "
              f"a_r(-1)={r['ar_m1']:8.3f} formula={r['pred']:8.3f} a_r(1)={r['ar_1']:9.1f} wind(a_r)={r['wind']:.0f} a_Y(-1)={r['aY_m1']:.3f}", flush=True)
