"""Robustness of the two-asset sign test at one calibration: D1(+-1) vs truncation L, and finite-horizon singular values.
Usage: BETA=.. CHI1=.. python3 two_asset_check.py Bg Bh tw"""
import numpy as np, os, sys, warnings, time
warnings.filterwarnings('ignore')
from sequence_jacobian.examples import two_asset as ta
Bg, Bh, tw = map(float, sys.argv[1:4])
ssm, ss0, m, ins, outs, _ = ta.dag()
cal = {k: ss0[k] for k in ['Y','N','r','rstar','delta','pi','kappap','muw','G','eis','frisch','chi0','chi2','epsI','omega',
                           'kappaw','phi','nZ','nB','nA','nK','bmax','amax','kmax','rho_z','sigma_z']}
cal.update({'K': 10., 'tot_wealth': tw, 'Bh': Bh, 'Bg': Bg})
cali = ssm.solve_steady_state(cal, {'beta': float(os.environ.get('BETA', ss0['beta'])), 'chi1': float(os.environ.get('CHI1', ss0['chi1']))},
                              {'asset_mkt': 0., 'B': 'Bh'}, solver='broyden_custom')
ss1 = m.steady_state(cali)
def packed(phi, TT):
    ss = ss1.copy(); ss['phi'] = phi
    return m.jacobian(ss, inputs=ins, outputs=outs, T=TT).pack(TT)
T = int(os.environ.get('T', 3200)); s = T // 2
Ma, Mb = packed(1.5, T), packed(2.5, T)
def sym(M, zz, L):
    A = np.zeros((3, 3), complex)
    for i in range(3):
        for j in range(3):
            col = M[i*T:(i+1)*T, j*T + s]; k = np.arange(-L, L+1)
            A[i, j] = np.sum(col[s+k] * zz**k)
    return np.linalg.det(A)
for L in [int(x) for x in os.environ.get("LS", "400,800,1100").split(",")]:
    out = []
    for zz in [1., -1.]:
        Da, Db = sym(Ma, zz, L), sym(Mb, zz, L); D1 = Db - Da; D0 = Da - 1.5*D1
        out.append(f"D1({int(zz)})={D1.real:.4e} Phi({int(zz)})={(-D0/D1).real:.3f}")
    print(f"Bg={Bg} Bh={Bh} L={L} " + " ".join(out), flush=True)
for TT in [300, 600, 1000]:
    print(f"  T={TT} smallest sv: " + " ".join(f"{phi}:{np.linalg.svd(packed(phi, TT), compute_uv=False)[-1]:.1e}" for phi in [1.5, 5, 20, 50, 200, 1000]), flush=True)
