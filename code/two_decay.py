import numpy as np, warnings
warnings.filterwarnings('ignore')
from sequence_jacobian.examples import two_asset
_, ss0, m, ins, outs, _ = two_asset.dag()
T = 1200; s = T//2
for phi in [1.5, 2.5]:
    ss = ss0.copy(); ss['phi'] = phi
    M = m.jacobian(ss, inputs=ins, outputs=outs, T=T).pack(T)
    for i in range(3):
        for j in range(3):
            col = M[i*T:(i+1)*T, j*T+s]
            print(phi, outs[i], ins[j], 'max', f"{np.abs(col).max():.2e}", 'at |k|>200', f"{np.abs(np.r_[col[:s-200], col[s+200:]]).max():.2e}", 'at |k|>500', f"{np.abs(np.r_[col[:s-500], col[s+500:]]).max():.2e}")
