import numpy as np, itertools, time
from atsim.generate import generate, DEFECT_TYPES
from atsim import pipeline as P, baselines as B, metrics as M
L,S=generate(20000,seed=0); y=L.is_defective.values
t=time.time(); ev=P.run(L,S); print('t',time.time()-t)
for c in ['z_uni','z_cond','er_dev']: print(c, np.percentile(ev[c][~y],[50,90,99,99.9]).round(3))
for use in [dict(iforest=False), {}]:
    best=None
    for tu,tc,dl,ct,q in itertools.product([3,3.5,4,5],[3.5,4,5,6],[0.1,0.15,0.2,0.3],[0.1,0.15],[0.95,0.98,0.99,1.01]):
        d=P.decide(ev,dict(tau_u=tu,tau_c=tc,delta=dl,cat=ct,q_if=q),use); m=M.detection(y,d.flag.values,d.score.values)
        if best is None or m['f1']>best[0]: best=(m['f1'],tu,tc,dl,ct,q,{k:round(v,3) for k,v in m.items()})
    print(use,best)
