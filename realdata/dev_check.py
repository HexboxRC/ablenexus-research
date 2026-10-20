import json, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import real_eval as R
R.THF = json.load(open('/tmp/th_quick.json'))
L, S = R.load(); sp = pd.read_csv('split.csv'); L = L.merge(sp[['listing_id','split']])
dev = L.split.values == 'dev'
t1 = R.r1(L[dev].reset_index(drop=True), S[S.listing_id.isin(L[dev].listing_id)].reset_index(drop=True)) if False else None
# r1 needs positional ids: evaluate on full corpus but report dev rows only
res, _ = R.run_methods(L, S, ref=bool(int(sys.argv[1]) if len(sys.argv) > 1 else 0))
for m, (f, s, ev, aux) in res.items():
    lab = L.audit.values
    print(m, 'flagged dev', f[dev].sum(), {c: f"{f[dev & (lab == c)].sum()}/{(dev & (lab == c)).sum()}" for c in ['DEFECT','DEFECT_OOS','CONFLICT','CLEAN']})
f, s, ev, aux = res['AbleNexus-V']
x = L[dev & f][['listing_id','name','audit']].copy()
hard = [",".join(h for h in R.P.HARD if ev[h].values[i]) for i in range(len(ev))]
x['hard'] = [hard[i] for i in np.where(dev & f)[0]]
x['zu'] = ev.z_uni.values[dev & f].round(1); x['zc'] = ev.z_cond.values[dev & f].round(1); x['er'] = ev.er_dev.values[dev & f].round(2); x['cat'] = ev.cat_margin.values[dev & f].round(2)
print(x.to_string())
