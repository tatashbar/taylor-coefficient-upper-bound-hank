"""Half-plane test for D1 in the toolkit models of Table 1 and the counterfactuals of Table 2.

D0 and D1 are built as in affine.py (one-asset, two-asset, representative agent) and two_asset_cf.py (Table 2):
from the middle column of Jacobians with horizon T, keeping L leads and lags, with D1 = D(2.5) - D(1.5) and
D0 = D(1.5) - 1.5 D1.  The symbols are evaluated by FFT at 20,001 frequencies on [0, pi] (the 2,001 frequencies of
affine.py are every tenth of them).  For D1 the program prints the number of sign changes of Im D1 on (0, pi),
the winding number from the counting formula and by unwrapping, and the convexity test on b_k = d_k - d_{-k}
for the Fourier coefficients d_k of D1.
Usage: T=1600 L=750 python halfplane_models.py one 0.5
       T=1600 L=750 python halfplane_models.py rank 0.5
       T=1600 L=750 python halfplane_models.py two 0.1 0.1
       T=1600 L=750 python halfplane_models.py cf MODE        (MODE = base, float, notax, both)"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from halfplane_lib import NFFT, symbol_fft, omega_half, report, wind_unwrap, convexity_report

which = sys.argv[1]
T, L = int(os.environ.get('T', 1600)), int(os.environ.get('L', 750))
s = T // 2
if which == 'one':
    from sequence_jacobian.examples.hank import *
    household = hh.add_hetinputs([transfers, wages, make_grids]).add_hetoutputs([labor_supply])
    m = create_model([household, firm, monetary, fiscal, mkt_clearing, nkpc])
    mss = create_model([household, firm, monetary, fiscal, mkt_clearing, nkpc_ss])
    cal = {'r': 0.005, 'rstar': 0.005, 'eis': 0.5, 'frisch': 0.5, 'B': 5.6, 'mu': 1.2, 'rho_s': 0.966,
           'sigma_s': 0.5, 'kappa': 0.1, 'phi': 1.5, 'Y': 1., 'Z': 1., 'pi': 0., 'nS': 7, 'amax': 150, 'nA': 200}
    cali = mss.solve_steady_state(cal, {'beta': 0.986, 'vphi': 0.8}, {'asset_mkt': 0., 'NE': 1.}, solver='broyden_custom')
    ss0 = m.steady_state(cali)
    ss0['kappa'] = float(sys.argv[2])
    ins, outs = ['w', 'Y', 'pi'], ['asset_mkt', 'goods_mkt', 'nkpc_res']
elif which == 'rank':
    from rank_core import m, ss0
    ss0['kappa'] = float(sys.argv[2])
    ins, outs = ['w', 'Y', 'pi'], ['euler', 'labor_mkt', 'nkpc_res']
elif which == 'two':
    from sequence_jacobian.examples import two_asset
    _, ss0, m, ins, outs, _ = two_asset.dag()
    ss0['kappap'] = float(sys.argv[2])
    ss0['kappaw'] = float(sys.argv[3])
elif which == 'cf':
    # the construction of two_asset_cf.py, without the finite-horizon singular values
    from sequence_jacobian import simple, create_model, combine
    from sequence_jacobian.examples import two_asset as ta
    mode = sys.argv[2]
    _, ss0, m0, ins, outs, _ = ta.dag()
    household = ta.hh.add_hetinputs([ta.income, ta.make_grids])
    production = combine([ta.labor, ta.investment])
    production_solved = production.solved(unknowns={'Q': 1., 'K': 10.}, targets=['inv', 'val'], solver='broyden_custom')

    @simple
    def pfix(pss):
        p = pss
        return p

    @simple
    def finance_float(i, pi, r, omega):
        rb = r - omega
        ra = r
        fisher = 1 + i(-1) - (1 + r) * (1 + pi)
        return rb, ra, fisher

    @simple
    def fiscal_notax(rss, w, N, G, Bg):
        tax = (rss * Bg + G) / w / N
        return tax

    blocks = {'base': [household, ta.pricing_solved, ta.arbitrage_solved, production_solved, ta.dividend, ta.taylor,
                       ta.fiscal, ta.share_value, ta.finance, ta.wage, ta.union, ta.mkt_clearing],
              'float': [household, ta.pricing_solved, pfix, production_solved, ta.dividend, ta.taylor,
                        ta.fiscal, finance_float, ta.wage, ta.union, ta.mkt_clearing],
              'notax': [household, ta.pricing_solved, ta.arbitrage_solved, production_solved, ta.dividend, ta.taylor,
                        fiscal_notax, ta.share_value, ta.finance, ta.wage, ta.union, ta.mkt_clearing],
              'both': [household, ta.pricing_solved, pfix, production_solved, ta.dividend, ta.taylor,
                       fiscal_notax, finance_float, ta.wage, ta.union, ta.mkt_clearing]}[mode]
    m = create_model(blocks)
    ss0 = ss0.copy()
    ss0['pss'] = ss0['p']
    ss0['rss'] = ss0['r']
else:
    raise SystemExit('unknown model')

om = omega_half()
n = len(ins)


def detsym(phi):
    ss = ss0.copy()
    ss['phi'] = phi
    M = m.jacobian(ss, inputs=ins, outputs=outs, T=T).pack(T)
    A = np.zeros((len(om), n, n), complex)
    for i in range(n):
        for j in range(n):
            col = M[i * T:(i + 1) * T, j * T + s]
            A[:, i, j] = symbol_fft(col[s - L:s + L + 1], -L)
    return np.linalg.det(A)


Da, Db = detsym(1.5), detsym(2.5)
D1 = Db - Da
D0 = Da - 1.5 * D1
Phi = -D0 / D1
tag = '_'.join([which] + sys.argv[2:]) + f'_T{T}_L{L}'
outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'outputs')
np.savez_compressed(os.path.join(outdir, f'symbols_{tag}.npz'), omega=om, D0=D0, D1=D1)
print(f"model={which} args={sys.argv[2:]} T={T} L={L}")
print(f"  D1(1)={D1[0].real:.4e} D1(-1)={D1[-1].real:.4e} Phi(1)={Phi[0].real:.4f} Phi(-1)={Phi[-1].real:.4f} "
      f"max|Phi|={np.max(np.abs(Phi)):.3f}")
txt, r, wu = report('D1', D1, om)
print(txt)
# the same test on the 2,001 frequencies of affine.py
txt2, r2, wu2 = report('D1 on the 2,001-point grid of affine.py', D1[::10], om[::10])
print('  ' + txt2.replace('\n', '\n  '))
# Fourier coefficients of D1 (exact for the truncated symbol: D1 has degree at most n*L < NFFT/2)
full = np.concatenate([D1, np.conj(D1[::-1][1:-1])])
coef = np.fft.fft(full) / NFFT           # coef[k] is the coefficient of z^k (k taken mod NFFT)
Kc = n * L
b = np.array([(coef[k] - coef[-k]).real for k in range(1, Kc + 1)])
print(f"  largest imaginary part of a Fourier coefficient of D1 (should be rounding): {np.max(np.abs(coef.imag)):.1e}")
if np.max(np.abs(b)) < 1e-12 * np.max(np.abs(D1)):
    print(f"  b_k = d_k - d_{{-k}} for D1 is zero to rounding (max |b_k| = {np.max(np.abs(b)):.1e}): Im D1 vanishes identically")
else:
    print('  ' + convexity_report(b, 'b_k = d_k - d_{-k} for D1').replace('\n', '\n  '))
