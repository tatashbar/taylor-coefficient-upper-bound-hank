import numpy as np, sys, warnings
warnings.filterwarnings('ignore')
from sequence_jacobian.examples import hank
import sequence_jacobian as sj
from sequence_jacobian.examples.hank import *
nS, nA = int(sys.argv[1]), int(sys.argv[2])
household = hh.add_hetinputs([transfers, wages, make_grids]).add_hetoutputs([labor_supply])
blocks = [household, firm, monetary, fiscal, mkt_clearing, nkpc]
blocks_ss = [household, firm, monetary, fiscal, mkt_clearing, nkpc_ss]
m = create_model(blocks); mss = create_model(blocks_ss)
cal = {'r': 0.005, 'rstar': 0.005, 'eis': 0.5, 'frisch': 0.5, 'B': 5.6, 'mu': 1.2, 'rho_s': 0.966,
       'sigma_s': 0.5, 'kappa': 0.1, 'phi': 1.5, 'Y': 1., 'Z': 1., 'pi': 0., 'nS': nS, 'amax': 150, 'nA': nA}
cali = mss.solve_steady_state(cal, {'beta': 0.986, 'vphi': 0.8}, {'asset_mkt': 0., 'NE': 1.}, solver='broyden_custom')
ss0 = m.steady_state(cali)
print('beta', ss0['beta'], 'A', ss0['A'])
T = 500
unknowns, targets = ['w', 'Y', 'pi'], ['asset_mkt', 'goods_mkt', 'nkpc_res']
for kappa in [float(k) for k in sys.argv[3].split(',')]:
    out = []
    for phi in [0.8, 0.95, 1.05, 1.3, 1.6, 2.0, 3.0, 5.0, 10.0, 30.0]:
        ss = ss0.copy(); ss['phi'] = phi; ss['kappa'] = kappa
        HU = m.jacobian(ss, inputs=unknowns, outputs=targets, T=T)
        M = HU.pack(T)
        sv = np.linalg.svd(M, compute_uv=False)
        out.append(f"phi={phi}: {sv[-1]:.1e}")
    print(f"kappa={kappa}:", '; '.join(out), flush=True)
