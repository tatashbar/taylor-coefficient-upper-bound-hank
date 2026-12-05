import numpy as np, sys, warnings, time
warnings.filterwarnings('ignore')
from sequence_jacobian.examples import two_asset
_, ss0, m, unknowns, targets, exo = two_asset.dag()
T = int(sys.argv[2]) if len(sys.argv) > 2 else 300
print('ss beta', ss0['beta'], 'unknowns', unknowns, 'targets', targets, 'T', T, flush=True)
def smin(phi, kp, kw=None):
    ss = ss0.copy(); ss['phi'] = phi; ss['kappap'] = kp
    if kw is not None: ss['kappaw'] = kw
    M = m.jacobian(ss, inputs=unknowns, outputs=targets, T=T).pack(T)
    s = np.linalg.svd(M, compute_uv=False)
    return s[-1], s[0]
t0 = time.time()
for phi in [0.95, 1.05, 1.5]:
    print('kp=0.1 phi', phi, 'smin,smax', smin(phi, 0.1), round(time.time()-t0,1), flush=True)
sing = lambda phi, kp, kw=None: smin(phi, kp, kw)[0] < 1e-6
for spec in sys.argv[1].split(';'):
    kp, kw = [float(x) for x in spec.split(',')]
    lo, hi = 1.05, 400.0
    if not sing(hi, kp, kw):
        print(f"kp={kp} kw={kw}: determinate at phi={hi}", flush=True); continue
    for _ in range(14):
        mid = np.sqrt(lo*hi)
        if sing(mid, kp, kw): hi = mid
        else: lo = mid
    print(f"kp={kp} kw={kw}: upper edge between {lo:.3f} and {hi:.3f}", flush=True)
