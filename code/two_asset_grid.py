import numpy as np, sys, warnings
warnings.filterwarnings('ignore')
from sequence_jacobian.examples import two_asset
_, ss0, m, unknowns, targets, exo = two_asset.dag()
kp = float(sys.argv[1]); kw = float(sys.argv[2])
phis = [0.5, 0.9, 0.98, 1.02, 1.1, 2, 5, 10, 30, 100, 300, 1000]
for T in [200, 400, 800]:
    row = []
    for phi in phis:
        ss = ss0.copy(); ss['phi'] = phi; ss['kappap'] = kp; ss['kappaw'] = kw
        M = m.jacobian(ss, inputs=unknowns, outputs=targets, T=T).pack(T)
        row.append(np.linalg.svd(M, compute_uv=False)[-1])
    print(f"kp={kp} kw={kw} T={T}: " + " ".join(f"{p}:{s:.1e}" for p, s in zip(phis, row)), flush=True)
