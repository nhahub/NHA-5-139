"""Diagnostic control 2 (not a candidate): does a plain degree-2 polynomial Ridge (standardized, alpha 10, no tuning) on the same day-1 features
reach the SVR level? If yes, SVR's gain is smooth nonlinearity, not a leak. Same rows/seasons."""
import os, numpy as np, pandas as pd, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
import explain_uncertainty as EU, validity_phase as V
PP = pickle.load(open(f'{V.WORK_DIR}/val_preds_r2_w3.pkl','rb')); rows=[]
for crop in ['wheat','rice']:
    df = V.arch[V.arch.crop==crop]; locs = sorted(df.location.unique()); seasons = sorted(df.season.unique())
    S = {(l,s): EU.prep(df[(df.location==l)&(df.season==s)]) for l in locs for s in seasons}
    out=[]
    for s in seasons[2:]:
        Xtr, rtr = EU.build_xy([S[(l,x)] for l in locs for x in seasons if x < s])
        sc = StandardScaler().fit(Xtr); pf = PolynomialFeatures(2, include_bias=False); sc2 = StandardScaler().fit(pf.fit_transform(sc.transform(Xtr)))
        f = lambda X: sc2.transform(pf.transform(sc.transform(X)))
        m = Ridge(alpha=10.0).fit(f(Xtr), rtr)
        for l in locs:
            d = S[(l,s)]; t = EU.targets(d); idx = np.where(~np.isnan(t))[0]
            out.append(pd.DataFrame({'location':l,'season':s,'date':pd.to_datetime(d.date.values[idx]),'poly2': d.etc.values[idx]+m.predict(f(d[EU.F].values[idx]))}))
    o = PP[crop][1].copy(); o['date']=pd.to_datetime(o.date); o=o[o.season>seasons[1]]
    sv = pd.read_csv(f'{V.OUT}/svr_{crop}_h1_preds.csv'); sv['date']=pd.to_datetime(sv.date)
    m = o.merge(pd.concat(out),on=['location','season','date']).merge(sv[['location','season','date','svr']],on=['location','season','date'])
    for k in ['poly2','svr','lgbm_residual','ridge_residual']: rows.append(dict(crop=crop,model=k,MAE=float((m[k]-m.y_true).abs().mean())))
R=pd.DataFrame(rows); R.to_csv(f'{V.OUT}/svr_control_poly_h1.csv',index=False); print(R.round(4).to_string(index=False))
