"""Counterfactuals in the toolkit two-asset HANK, to find why it passes the sign test.
mode base   : toolkit model as is
mode float  : equity value held fixed at steady state and the illiquid return set to the short rate
              (illiquid wealth becomes a floating-rate claim; isolates the revaluation of equity)
mode notax  : taxes do not respond to the rate (tax = (r_ss*Bg + G)/(wN))
mode both   : float and notax together
Usage: T=1600 L=750 python3 two_asset_cf.py MODE"""
import numpy as np, os, sys, warnings
warnings.filterwarnings('ignore')
from sequence_jacobian import simple, create_model, combine
from sequence_jacobian.examples import two_asset as ta
mode = sys.argv[1]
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
ss0 = ss0.copy(); ss0['pss'] = ss0['p']; ss0['rss'] = ss0['r']
T, L = int(os.environ.get('T', 1600)), int(os.environ.get('L', 750)); s = T // 2
om = np.linspace(0, np.pi, 2001); z = np.exp(1j * om)
def packed(phi, TT):
    ss = ss0.copy(); ss['phi'] = phi
    return m.jacobian(ss, inputs=ins, outputs=outs, T=TT).pack(TT)
def detsym(phi):
    M = packed(phi, T); A = np.zeros((len(z), 3, 3), complex)
    for i in range(3):
        for j in range(3):
            col = M[i*T:(i+1)*T, j*T + s]
            A[:, i, j] = sum(col[s+k] * z**k for k in range(-L, L+1))
    return np.linalg.det(A)
def wind(d):
    full = np.concatenate([d, np.conj(d[::-1][1:])]); return np.sum(np.diff(np.unwrap(np.angle(full)))) / (2*np.pi)
print(f"mode={mode} T={T} L={L}", flush=True)
for TT in [300, 600]:
    print(f"  finite T={TT} smallest singular values:", ' '.join(f"{phi}:{np.linalg.svd(packed(phi, TT), compute_uv=False)[-1]:.1e}" for phi in [0.9, 1.5, 5, 20, 100, 1000]), flush=True)
Da, Db = detsym(1.5), detsym(2.5); D1 = Db - Da; D0 = Da - 1.5 * D1
print(f"  D1(1)={D1[0].real:.4e} D1(-1)={D1[-1].real:.4e} wind(D1)={wind(D1):.2f}  Phi(1)={(-D0/D1)[0].real:.4f} Phi(-1)={(-D0/D1)[-1].real:.3f}", flush=True)
