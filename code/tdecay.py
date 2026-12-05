import numpy as np, sys, warnings
warnings.filterwarnings('ignore')
sys.argv = ['x', '7', '200', '5.6', '0.5']
exec(open('edge_scan.py').read().split("sing = lambda")[0].replace("T = int(sys.argv[5]) if len(sys.argv) > 5 else 500", "T = 500"))
for phi in [20.0, 60.0]:
    res = []
    for TT in [200, 400, 800]:
        T = TT
        res.append(f"T={TT}: {smin(phi, 0.5):.1e}")
    print(f"kappa=0.5 phi={phi}:", '; '.join(res), flush=True)
