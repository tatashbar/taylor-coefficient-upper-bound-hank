"""Closed-form upper edge Phi(-1) = -1 + (1+beta) s_u / (kappa (E_u - eis C_u/(2R))) vs ARS-formula edge in the canonical household."""
import numpy as np, warnings
warnings.filterwarnings('ignore')
from sequence_jacobian.hetblocks.hh_sim import hh_extended, example_calibration
cal = example_calibration(); cal.update(dict(n_a=300, max_a=500))
ss = hh_extended.steady_state(cal); inn = ss.internals['hh']
D, a, c, y = inn['D'], inn['a'], inn['c'], inn['y']
un = a > cal['min_a'] + 1e-8; R = 1 + cal['r']; b = cal['beta']; eis = cal['eis']
Cu = (D*c*un).sum(); Eu = (D*a*un).sum(); su = (D*y[:, None]*un).sum() / (D*y[:, None]).sum()
den = Eu - eis*Cu/(2*R)
print(f"s_u={su:.4f} Cu={Cu:.4f} E_u={Eu:.4f} denominator={den:.4f}")
for k in [0.0062, 0.02, 0.05, 0.1]:
    print(f"kappa={k}: closed-form Phi(-1) = {-1 + (1+b)*su/(k*den):.3f}")
