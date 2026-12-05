import numpy as np, sys, warnings
warnings.filterwarnings('ignore')
from sequence_jacobian.examples.hank import *
nS, nA, B = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
household = hh.add_hetinputs([transfers, wages, make_grids]).add_hetoutputs([labor_supply])
m = create_model([household, firm, monetary, fiscal, mkt_clearing, nkpc])
mss = create_model([household, firm, monetary, fiscal, mkt_clearing, nkpc_ss])
cal = {'r': 0.005, 'rstar': 0.005, 'eis': 0.5, 'frisch': 0.5, 'B': B, 'mu': 1.2, 'rho_s': 0.966,
       'sigma_s': 0.5, 'kappa': 0.1, 'phi': 1.5, 'Y': 1., 'Z': 1., 'pi': 0., 'nS': nS, 'amax': 150, 'nA': nA}
cali = mss.solve_steady_state(cal, {'beta': 0.986, 'vphi': 0.8}, {'asset_mkt': 0., 'NE': 1.}, solver='broyden_custom')
ss0 = m.steady_state(cali)
T = int(sys.argv[5]) if len(sys.argv) > 5 else 500
def smin(phi, kappa):
    ss = ss0.copy(); ss['phi'] = phi; ss['kappa'] = kappa
    M = m.jacobian(ss, inputs=['w', 'Y', 'pi'], outputs=['asset_mkt', 'goods_mkt', 'nkpc_res'], T=T).pack(T)
    return np.linalg.svd(M, compute_uv=False)[-1]
sing = lambda s: s < 1e-6
print(f"nS={nS} nA={nA} B={B} beta={ss0['beta']:.4f} T={T}")
for kappa in [float(k) for k in sys.argv[4].split(',')]:
    lo, hi = 1.05, 400.0
    if not sing(smin(hi, kappa)):
        print(f"kappa={kappa}: determinate at phi={hi}, no upper edge below it"); continue
    for _ in range(14):
        mid = np.sqrt(lo*hi)
        if sing(smin(mid, kappa)): hi = mid
        else: lo = mid
    print(f"kappa={kappa}: upper edge between {lo:.3f} and {hi:.3f}; smin at 1.02 = {smin(1.02, kappa):.1e}, at 0.98 = {smin(0.98, kappa):.1e}", flush=True)
