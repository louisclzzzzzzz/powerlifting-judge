import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
d=pd.read_csv("data/predictions/depth_eval__squats_v7.oof.csv")
d=d[d.in_pop.astype(str).str.lower().isin(["true","1"])].copy()
print("n",len(d),"refus",int(d.y_depth.sum()))
P="attn_vitl-depth-s3"
pairs=[("ft2_nd - gel_nd",f"{P}-f16-ft2_ndepth__broadcast",f"{P}-f16-ft2-gel_ndepth__broadcast"),
       ("ft2 - gel",f"{P}-f16-ft2__broadcast",f"{P}-f16-ft2-gel__broadcast"),
       ("ft2_nd - s3_nd",f"{P}-f16-ft2_ndepth__broadcast",f"{P}_ndepth__broadcast"),
       ("ft2 - s3",f"{P}-f16-ft2__broadcast",f"{P}__broadcast"),
       ("gel_nd - s3_nd",f"{P}-f16-ft2-gel_ndepth__broadcast",f"{P}_ndepth__broadcast"),
       ("centre_nd - s3_nd (bc)",f"{P}-centre_ndepth__broadcast",f"{P}_ndepth__broadcast"),
       ("centre_nd - s3_nd (ath)",f"{P}-centre_ndepth__athlete",f"{P}_ndepth__athlete")]
ath=d.athlete.values; ua=np.unique(ath); idx={a:np.where(ath==a)[0] for a in ua}
rng=np.random.default_rng(0); B=[np.concatenate([idx[a] for a in rng.choice(ua,len(ua))]) for _ in range(2000)]
y=d.y_depth.values.astype(int)
for name,a,b in pairs:
    m=d[a].notna()&d[b].notna(); 
    xa,xb=d[a].values,d[b].values
    obs=roc_auc_score(y[m],xa[m])-roc_auc_score(y[m],xb[m])
    ds=[]
    for s in B:
        s=s[m.values[s]]; yy=y[s]
        if yy.min()==yy.max(): continue
        ds.append(roc_auc_score(yy,xa[s])-roc_auc_score(yy,xb[s]))
    lo,hi=np.percentile(ds,[2.5,97.5])
    print(f"{name:26s} n={m.sum()} {obs:+.3f} [{lo:+.3f} ; {hi:+.3f}]")
