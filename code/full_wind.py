import numpy as np, sys, warnings
warnings.filterwarnings('ignore')
from sequence_jacobian.examples.hank import *
household = hh.add_hetinputs([transfers, wages, make_grids]).add_hetoutputs([labor_supply])
m = create_model([household, firm, monetary, fiscal, mkt_clearing, nkpc])
mss = create_model([household, firm, monetary, fiscal, mkt_clearing, nkpc_ss])
cal = {'r': 0.005, 'rstar': 0.005, 'eis': 0.5, 'frisch': 0.5, 'B': 5.6, 'mu': 1.2, 'rho_s': 0.966,
       'sigma_s': 0.5, 'kappa': 0.1, 'phi': 1.5, 'Y': 1., 'Z': 1., 'pi': 0., 'nS': 7, 'amax': 150, 'nA': 200}
cali = mss.solve_steady_state(cal, {'beta': 0.986, 'vphi': 0.8}, {'asset_mkt': 0., 'NE': 1.}, solver='broyden_custom')
ss0 = m.steady_state(cali)
T = 600; s = T//2; L = 250
ins, outs = ['w', 'Y', 'pi'], ['asset_mkt', 'goods_mkt', 'nkpc_res']
omega = np.linspace(0, 2*np.pi, 4001)
z = np.exp(1j*omega)
for kappa, phis in [(0.5, [0.9])]:
    for phi in phis:
        ss = ss0.copy(); ss['phi'] = phi; ss['kappa'] = kappa
        M = m.jacobian(ss, inputs=ins, outputs=outs, T=T).pack(T)
        A = np.zeros((len(z), 3, 3), complex)
        for i in range(3):
            for j in range(3):
                col = M[i*T:(i+1)*T, j*T + s]
                for k in range(-L, L+1):
                    A[:, i, j] += col[s+k] * z**k
        d = np.linalg.det(A)
        w = np.sum(np.diff(np.unwrap(np.angle(d)))) / (2*np.pi)
        print(f"kappa={kappa} phi={phi}: winding of det = {w:.2f}, min|det|={np.abs(d).min():.2e}", flush=True)
