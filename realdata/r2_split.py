import json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, real_eval as R
print('thresholds', R.THF)
L,S=R.load(); sp=pd.read_csv('split.csv'); L=L.merge(sp[['listing_id','split']])
rows=[]; det_all=[]
for ref in (False, True):
    res,_=R.run_methods(L.drop(columns=['split']),S,ref=ref)
    for m,(f,s,ev,aux) in res.items():
        for split in ['dev','test']:
            k=L.split.values==split; lab=L.audit.values
            r=dict(method=m,reference=ref,split=split,flagged=int(f[k].sum()),n=int(k.sum()))
            for c in ['DEFECT','DEFECT_OOS','CONFLICT','CLEAN']:
                r[c]=f"{int(f[k&(lab==c)].sum())}/{int((k&(lab==c)).sum())}"
            rows.append(r)
        if m=='AbleNexus-V':
            hard=[",".join(h for h in R.P.HARD if ev[h].values[i]) for i in range(len(ev))]
            d=L[['listing_id','split','name','seller','audit']].copy(); d['reference']=ref; d['flag']=f
            d['hard']=hard; d['z_uni']=ev.z_uni.values.round(2); d['z_cond']=ev.z_cond.values.round(2)
            d['er']=ev.er_dev.values.round(2); d['cat']=ev.cat_margin.values.round(2); det_all.append(d)
t=pd.DataFrame(rows); t.to_csv(f'{R.OUT}/r2_audit.csv',index=False); print(t.to_string())
D=pd.concat(det_all); D.to_csv(f'{R.OUT}/r2_flags_detail.csv',index=False)
x=D[(D.split=='test')&D.flag&(D.reference==False)]
pd.set_option('display.width',250); print(x.to_string())
