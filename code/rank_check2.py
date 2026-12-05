import numpy as np, warnings
warnings.filterwarnings('ignore')
from sequence_jacobian import simple, create_model
from sequence_jacobian.examples.hank import firm, monetary, nkpc

@simple
def ra(Y, w, r, pi, mu, kappa, beta, eis, frisch, vphi):
    C = Y - mu/(mu-1)/(2*kappa) * (1+pi).apply(np.log)**2 * Y
    euler = beta * (1 + r(+1)) * (C(+1) / C) ** (-1/eis) - 1
    NE = (w * C ** (-1/eis) / vphi) ** frisch
    return C, euler, NE

@simple
def lab(NE, L):
    labor_mkt = NE - L
    return labor_mkt

m = create_model([firm, monetary, nkpc, ra, lab])
ss0 = m.steady_state({'Y': 1., 'Z': 1., 'pi': 0., 'r': 0.005, 'rstar': 0.005, 'mu': 1.2, 'kappa': 0.1,
                      'phi': 1.5, 'beta': 1/1.005, 'eis': 0.5, 'frisch': 0.5, 'vphi': 1/1.2, 'w': 1/1.2})
T = 500
for kappa in [0.1, 0.5, 1.0]:
    out = []
    for phi in [0.95, 1.05, 10.0, 25.0, 30.0, 35.0, 50.0, 100.0, 200.0, 400.0]:
        ss = ss0.copy(); ss['phi'] = phi; ss['kappa'] = kappa
        M = m.jacobian(ss, inputs=['w', 'Y', 'pi'], outputs=['euler', 'labor_mkt', 'nkpc_res'], T=T).pack(T)
        out.append(f"phi={phi}: {np.linalg.svd(M, compute_uv=False)[-1]:.1e}")
    print(f"RANK kappa={kappa}:", '; '.join(out))
