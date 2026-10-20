import itertools, json, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from atsim.generate import generate, DEFECT_TYPES
from atsim import pipeline as P, metrics as M, baselines as B
from run_experiments import tune, f1_fast
Lv,Sv=generate(20000,seed=100); yv=Lv.is_defective.values
ev=P.run(Lv,Sv); th=tune(ev,yv); print('th',th)
L,S=generate(20000,seed=1); y=L.is_defective.values
e=P.run(L,S); d=P.decide(e,th); m=M.detection(y,d.flag.values,d.score.values)
print({k:round(v,3) for k,v in m.items() if k in('precision','recall','f1','fpr','auroc','leak')})
sp=P.aux(e)['specs']; ok=(sp.attr.values==S.true_attr.values)|(pd.isna(sp.attr.values)&(S.true_attr.values=='other'))
sch=S.true_attr.values!='other'
print('key acc schema',ok[sch].mean(),'distractor ok',ok[~sch].mean())
print({k:round(v,2) for k,v in M.per_defect_recall(L,d.flag.values,DEFECT_TYPES).items() if not k.endswith('_n')})
json.dump(th,open('/tmp/th_quick.json','w'))
