"""Affine-in-phi decomposition of the determinant symbol: D(z;phi) = D0(z) + phi*D1(z).
Usage: python3 affine.py one  kappa         (toolkit one-asset HANK)
       python3 affine.py two  kappap kappaw (toolkit two-asset HANK)
       python3 affine.py rank kappa         (matching representative-agent model)"""
import numpy as np, sys, warnings
warnings.filterwarnings('ignore')
which = sys.argv[1]
import os
T, L = int(os.environ.get('T', 600)), int(os.environ.get('L', 250)); s = T // 2
if which == 'one':
    from sequence_jacobian.examples.hank import *
    household = hh.add_hetinputs([transfers, wages, make_grids]).add_hetoutputs([labor_supply])
    m = create_model([household, firm, monetary, fiscal, mkt_clearing, nkpc])
    mss = create_model([household, firm, monetary, fiscal, mkt_clearing, nkpc_ss])
    cal = {'r': 0.005, 'rstar': 0.005, 'eis': 0.5, 'frisch': 0.5, 'B': 5.6, 'mu': 1.2, 'rho_s': 0.966,
           'sigma_s': 0.5, 'kappa': 0.1, 'phi': 1.5, 'Y': 1., 'Z': 1., 'pi': 0., 'nS': 7, 'amax': 150, 'nA': 200}
    cali = mss.solve_steady_state(cal, {'beta': 0.986, 'vphi': 0.8}, {'asset_mkt': 0., 'NE': 1.}, solver='broyden_custom')
    ss0 = m.steady_state(cali); ss0['kappa'] = float(sys.argv[2])
    ins, outs = ['w', 'Y', 'pi'], ['asset_mkt', 'goods_mkt', 'nkpc_res']
elif which == 'rank':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rank_core import m, ss0
    ss0['kappa'] = float(sys.argv[2])
    ins, outs = ['w', 'Y', 'pi'], ['euler', 'labor_mkt', 'nkpc_res']
else:
    from sequence_jacobian.examples import two_asset
    _, ss0, m, ins, outs, _ = two_asset.dag()
    ss0['kappap'] = float(sys.argv[2]); ss0['kappaw'] = float(sys.argv[3])
beta = ss0['beta']
omega = np.linspace(0, np.pi, 2001); z = np.exp(1j * omega)
def detsym(phi):
    ss = ss0.copy(); ss['phi'] = phi
    M = m.jacobian(ss, inputs=ins, outputs=outs, T=T).pack(T)
    n = len(ins); A = np.zeros((len(z), n, n), complex)
    for i in range(n):
        for j in range(n):
            col = M[i*T:(i+1)*T, j*T + s]
            A[:, i, j] = sum(col[s+k] * z**k for k in range(-L, L+1))
    return np.linalg.det(A)
Da, Db, Dc = detsym(1.5), detsym(2.5), detsym(40.0)
D1 = Db - Da; D0 = Da - 1.5 * D1
aff_err = np.max(np.abs(Dc - (D0 + 40 * D1))) / np.max(np.abs(Dc))
def wind(d):  # full circle using conjugate symmetry of real-coefficient symbols
    full = np.concatenate([d, np.conj(d[::-1][1:])])
    return np.sum(np.diff(np.unwrap(np.angle(full)))) / (2*np.pi)
Phi = -D0 / D1
cross = [omega[i] for i in range(1, len(omega)-1) if np.sign(Phi[i].imag) != np.sign(Phi[i+1].imag)]
print(f"model={which} args={sys.argv[2:]} beta={beta:.4f}")
print(f"  affine check rel err at phi=40: {aff_err:.1e}")
print(f"  D1(1)={D1[0].real:.4e}  D1(-1)={D1[-1].real:.4e}  wind(D1)={wind(D1):.2f}")
print(f"  D0(1)={D0[0].real:.4e}  D0(-1)={D0[-1].real:.4e}  wind(D0)={wind(D0):.2f}")
print(f"  Phi(1)={Phi[0].real:.4f}  Phi(-1)={Phi[-1].real:.4f}  interior real-axis crossings at omega={['%.3f' % c for c in cross]}")
print('  Phi at interior crossings:', ['%.3f@%.3f' % (Phi[i].real, omega[i]) for i in range(1, len(omega)-1) if np.sign(Phi[i].imag) != np.sign(Phi[i+1].imag)][:12])
tail = None
print(f"  max_omega |D0/D1| = {np.max(np.abs(Phi)):.3f}  min|D1|={np.min(np.abs(D1)):.2e}")
for phi in [0.9, 1.5, 0.5*(Phi[0].real+Phi[-1].real) if Phi[-1].real > Phi[0].real else 3.0] + [float(x) for x in os.environ.get('SWEEP','1000').split(',')]:
    print(f"  wind(D0+phi*D1) at phi={phi:.3f}: {wind(D0 + phi*D1):.2f}")
