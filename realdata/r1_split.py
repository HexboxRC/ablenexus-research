import sys, warnings; warnings.filterwarnings('ignore')
import pandas as pd, real_eval as R
L,S=R.load(); sp=pd.read_csv('split.csv'); L=L.merge(sp[['listing_id','split']])
out=[]
for split in ['dev','test']:
    ids=L[L.split==split].listing_id
    Ls=L[L.split==split].copy(); Ss=S[S.listing_id.isin(ids)].copy()
    m={v:i for i,v in enumerate(Ls.listing_id)}
    Ls['listing_id']=Ls.listing_id.map(m); Ss['listing_id']=Ss.listing_id.map(m)
    Ss=Ss.sort_values('listing_id',kind='stable').reset_index(drop=True); Ls=Ls.reset_index(drop=True)
    t=R.r1(Ls,Ss); t['split']=split; out.append(t)
t=pd.concat(out); t.to_csv(f'{R.OUT}/r1_normalisation.csv',index=False); print(t.round(3).to_string())
