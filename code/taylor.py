import numpy as np, sequence_jacobian as sj
from sequence_jacobian.hetblocks.hh_sim import hh_extended, example_calibration
import sys
cal = example_calibration()
cal.update(dict(n_a=300, max_a=500))
if len(sys.argv) > 1: cal['sd_e'] = float(sys.argv[1])
ss = hh_extended.steady_state(cal)
A, C = ss['A'], ss['C']
beta = cal['beta']
T = 800
J = hh_extended.jacobian(ss, inputs=['w', 'r'], outputs=['A'], T=T)
JY, Jr_post = J['A']['w'], J['A']['r']
# ex-ante rate: dr_post_t = dr_ante_{t-1}  => A_r^ante = A_r^post @ L  (L: lag)
Jr = np.zeros_like(Jr_post); Jr[:, :-1] = Jr_post[:, 1:]
s = T // 2; K = 250
def symbol(Jm):
    ks = np.arange(-K, K+1)
    jk = np.array([Jm[s+k, s] for k in ks])
    return lambda z: (jk[None, :] * z[:, None] ** ks[None, :]).sum(1)
aY, ar = symbol(JY), symbol(Jr)
om = np.linspace(1e-4, 2*np.pi - 1e-4, 8001)
z = np.exp(1j*om)
AY, AR = aY(z), ar(z)
def wind(vals):
    ph = np.unwrap(np.angle(vals)); return int(np.round((ph[-1]-ph[0])/(2*np.pi)))
print(f"A={A:.3f} C={C:.3f} beta={beta:.4f} aY(1)={aY(np.array([1+0j]))[0].real:.3f} ar(1)={ar(np.array([1+0j]))[0].real:.3f} wind(aY)={wind(AY)} wind(ar)={wind(AR)}")
half = (om > 0) & (om < np.pi)
X = np.imag((1 - beta/z) * AY / AR)[half]
print("sufficient condition: min Im[(1-beta/z) aY/ar] on (0,pi) =", X.min(), " max =", X.max())
aY1, ar1 = aY(np.array([1+0j]))[0].real, ar(np.array([1+0j]))[0].real
aYm, arm = aY(np.array([-1+0j]))[0].real, ar(np.array([-1+0j]))[0].real
for kappa in [0.0062, 0.02, 0.05, 0.1, 0.5]:
    phis = np.linspace(-2, 3, 501)
    w_ = np.array([wind(AY + AR*(ph - 1/z)*kappa/(1 - beta/z)) for ph in phis])
    det = phis[w_ == 0]
    formula = 1 - (1-beta)/kappa * aY1/ar1
    phim = -1 - (1+beta)/kappa * aYm/arm
    lo = det.min() if len(det) else None
    contiguous = len(det) and np.all(w_[phis >= lo] == 0)
    print(f"kappa={kappa}: ARS threshold {formula:.4f}; numerical determinacy region phi > {lo:.3f} (contiguous above: {bool(contiguous)}); z=-1 crossing at phi={phim:.3f}; winds seen {sorted(set(w_))}")

print("wind(a_post) =", wind(symbol(Jr_post)(z)))
# finite-T check: smallest singular value of A_Taylor = A_Y + A_r (phi I - F) kappa Kmat
F = np.eye(T, k=1)
Kmat = np.triu(beta ** np.subtract.outer(np.arange(T), np.arange(T)).T.clip(0) * (np.subtract.outer(np.arange(T), np.arange(T)) <= 0))
for kappa, phi in [(0.5, 1.2), (0.5, 2.0), (0.5, 0.9), (0.05, 1.5), (0.05, 0.9), (0.05, 30.0)]:
    M = JY + Jr @ (phi*np.eye(T) - F) @ (kappa*Kmat)
    sv = np.linalg.svd(M, compute_uv=False)
    print(f"kappa={kappa} phi={phi}: two smallest singular values {sv[-1]:.2e} {sv[-2]:.2e}")
oh = om[half]
g = -X / np.sin(oh)   # Im Phi(e^{iw}) = 0 exactly when kappa = g(w)
print("kappa values where Phi crosses the real axis off z=+-1: range of g on (0,pi):", g.min(), g.max())
pos = g[g > 0]
print("positive part of that range:", (pos.min(), pos.max()) if len(pos) else None)
for kappa in [0.5, 0.2]:
    phis = np.linspace(0.9, 2.0, 1101)
    w_ = np.array([wind(AY + AR*(ph - 1/z)*kappa/(1 - beta/z)) for ph in phis])
    zero = phis[w_ == 0]
    print(f"kappa={kappa}: determinate window [{zero.min():.3f}, {zero.max():.3f}]; z=-1 formula gives upper edge {-1 - (1+beta)/kappa * aYm/arm:.3f}")
print("aY(-1)=", aYm, " ar(-1)=", arm)
