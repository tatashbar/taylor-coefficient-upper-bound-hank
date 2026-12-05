import sys, warnings, numpy as np; warnings.filterwarnings('ignore')
from sequence_jacobian.examples import two_asset as ta
ssm, ss0, m, ins, outs, _ = ta.dag()
cal = {k: ss0[k] for k in ['Y','N','r','rstar','delta','pi','kappap','muw','G','eis','frisch','chi0','chi2','epsI','omega',
                           'kappaw','phi','nZ','nB','nA','nK','bmax','amax','kmax','rho_z','sigma_z']}
cal.update({'K': 10., 'tot_wealth': 14., 'Bh': 1.04, 'Bg': 2.8})
beta, chi1 = ss0['beta'], ss0['chi1']
path = [tuple(map(float, a.split(','))) for a in sys.argv[1:]]  # Bg,Bh,tw,K steps
for Bg, Bh, tw, K in path:
    cal.update({'Bg': Bg, 'Bh': Bh, 'tot_wealth': tw, 'K': K})
    try:
        c = ssm.solve_steady_state(cal, {'beta': beta, 'chi1': chi1}, {'asset_mkt': 0., 'B': 'Bh'}, solver='broyden_custom')
        beta, chi1 = c['beta'], c['chi1']; print(Bg, Bh, tw, K, 'ok', round(beta, 5), round(chi1, 4), flush=True)
    except Exception as e:
        print(Bg, Bh, tw, K, 'FAIL', beta, chi1, flush=True)
