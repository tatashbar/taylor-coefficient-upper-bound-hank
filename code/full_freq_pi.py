"""Frequency-pi check in the toolkit one-asset HANK household (endogenous labor, taxes r*B with skill incidence)."""
import numpy as np, sys, warnings
warnings.filterwarnings('ignore')
from sequence_jacobian.examples.hank import *
B = float(sys.argv[1]) if len(sys.argv) > 1 else 5.6
household = hh.add_hetinputs([transfers, wages, make_grids]).add_hetoutputs([labor_supply])
m = create_model([household, firm, monetary, fiscal, mkt_clearing, nkpc])
mss = create_model([household, firm, monetary, fiscal, mkt_clearing, nkpc_ss])
cal = {'r': 0.005, 'rstar': 0.005, 'eis': 0.5, 'frisch': 0.5, 'B': B, 'mu': 1.2, 'rho_s': 0.966,
       'sigma_s': 0.5, 'kappa': 0.1, 'phi': 1.5, 'Y': 1., 'Z': 1., 'pi': 0., 'nS': 7, 'amax': 150, 'nA': 200}
cali = mss.solve_steady_state(cal, {'beta': 0.986, 'vphi': 0.8}, {'asset_mkt': 0., 'NE': 1.}, solver='broyden_custom')
ss = m.steady_state(cali)
inn = ss.internals[household.name]
D, a, c, e = inn['D'], inn['a'], inn['c'], inn['e_grid']
uncon = a > inn['a_grid'][0] + 1e-8
R = 1 + ss['r']; eis = ss['eis']
Cu = (D * c * uncon).sum()
De = (D * e[:, None]); tau_u = (De * uncon).sum() / De.sum()
Au = (D * a * uncon).sum()
T = 800; s = T // 2; K = 350
J = household.jacobian(ss, inputs=['r', 'Tax', 'w', 'Div'], outputs=['A', 'C', 'NE'], T=T)
def ante(M):
    M = np.asarray(M); out = np.zeros_like(M); out[:, :-1] = M[:, 1:]; return out
ks = np.arange(-K, K + 1)
at_m1 = lambda M: (np.array([M[s + k, s] for k in ks]) * (-1.0) ** ks).sum()
Ar = ante(np.asarray(J['A']['r']) + B * np.asarray(J['A']['Tax']))
Cr = ante(np.asarray(J['C']['r']) + B * np.asarray(J['C']['Tax']))
E_u = Au - tau_u * B
pred = (eis * Cu / (2 * R) - E_u) / (1 + R)
print(f"B={B} beta={ss['beta']:.4f} A={ss['A']:.3f} C={ss['C']:.3f} Cu={Cu:.3f} uncon share of tax={tau_u:.3f} E_u={E_u:.3f}")
print(f"  a_r(-1) household+fiscal = {at_m1(Ar):.4f}; deterministic-Euler formula = {pred:.4f}; c_r(-1) = {at_m1(Cr):.4f}")
print(f"  identity check: -(E + c_r(-1))/(1+R) with aggregate E = A - B = {ss['A']-B:.3f}: {-(ss['A']-B + at_m1(Cr))/(1+R):.4f}")
Nr = ante(np.asarray(J['NE']['r']) + B * np.asarray(J['NE']['Tax']))
print(f"  identity with labor income: -(E + c_r(-1) - w*NE_r(-1))/(1+R) = {-(ss['A']-B + at_m1(Cr) - ss['w']*at_m1(Nr))/(1+R):.4f}; w*NE_r(-1) = {ss['w']*at_m1(Nr):.4f}")
