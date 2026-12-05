"""Map the upper edge in the toolkit two-asset HANK across government debt Bg and liquid holdings Bh.
Equity value p = tot_wealth - Bg. Recalibrates beta and chi1 to clear the asset market and hit Bh.
Usage: T=1600 L=750 python3 two_asset_map.py Bg Bh tot_wealth [K]"""
import numpy as np, os, sys, warnings, time
warnings.filterwarnings('ignore')
from sequence_jacobian.examples import two_asset as ta
from sequence_jacobian import create_model
Bg, Bh, tw = map(float, sys.argv[1:4]); K = float(sys.argv[4]) if len(sys.argv) > 4 else 10.
ssm, ss0, m, ins, outs, _ = ta.dag()
cal = {k: ss0[k] for k in ['Y','N','r','rstar','delta','pi','kappap','muw','G','eis','frisch','chi0','chi2','epsI','omega',
                           'kappaw','phi','nZ','nB','nA','nK','bmax','amax','kmax','rho_z','sigma_z']}
cal.update({'K': K, 'tot_wealth': tw, 'Bh': Bh, 'Bg': Bg})
t0 = time.time()
cali = ssm.solve_steady_state(cal, {'beta': float(os.environ.get('BETA', ss0['beta'])), 'chi1': float(os.environ.get('CHI1', ss0['chi1']))}, {'asset_mkt': 0., 'B': 'Bh'}, solver='broyden_custom')
ss1 = m.steady_state(cali)
T, L = int(os.environ.get('T', 1600)), int(os.environ.get('L', 750)); s = T // 2
om = np.linspace(0, np.pi, 2001); z = np.exp(1j * om)
def packed(phi, TT):
    ss = ss1.copy(); ss['phi'] = phi
    return m.jacobian(ss, inputs=ins, outputs=outs, T=TT).pack(TT)
def detsym(M):
    A = np.zeros((len(z), 3, 3), complex)
    for i in range(3):
        for j in range(3):
            col = M[i*T:(i+1)*T, j*T + s]
            A[:, i, j] = sum(col[s+k] * z**k for k in range(-L, L+1))
    return np.linalg.det(A)
def wind(d):
    full = np.concatenate([d, np.conj(d[::-1][1:])]); return np.sum(np.diff(np.unwrap(np.angle(full)))) / (2*np.pi)
Da, Db = detsym(packed(1.5, T)), detsym(packed(2.5, T)); D1 = Db - Da; D0 = Da - 1.5 * D1
Phi = -D0 / D1
sv = {phi: np.linalg.svd(packed(phi, 300), compute_uv=False)[-1] for phi in [1.5, 3, 5, 10, 20, 50, 100, 1000]}
print(f"Bg={Bg} Bh={Bh} tw={tw} K={K} p={ss1['p']:.2f} beta={ss1['beta']:.4f} mup={ss1['mup']:.3f} "
      f"D1(1)={D1[0].real:.3e} D1(-1)={D1[-1].real:.4f} wind={wind(D1):.2f} Phi(1)={Phi[0].real:.4f} Phi(-1)={Phi[-1].real:.2f} "
      f"sv300 " + " ".join(f"{k}:{v:.1e}" for k, v in sv.items()) + f" [{time.time()-t0:.0f}s]", flush=True)
