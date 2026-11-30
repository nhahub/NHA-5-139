"""Diagnostic control (not a new candidate): is the SVR gain at day 1 due to its epsilon-insensitive (L1-like) loss, matched to the MAE metric?
LightGBM residual-on-persistence with objective=l1, default constants (no tuning), same rows/seasons. Compared with SVR and the L2 LightGBM."""
import os, numpy as np, pandas as pd, lightgbm as lgb, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import explain_uncertainty as EU, validity_phase as V
PP = pickle.load(open(f'{V.WORK_DIR}/val_preds_r2_w3.pkl','rb')); rows=[]
for crop in ['wheat','rice']:
    df = V.arch[V.arch.crop==crop]; locs = sorted(df.location.unique()); seasons = sorted(df.season.unique())
    S = {(l,s): EU.prep(df[(df.location==l)&(df.season==s)]) for l in locs for s in seasons}
    out=[]
    for s in seasons[2:]:
        Xtr, rtr = EU.build_xy([S[(l,x)] for l in locs for x in seasons if x < s])
        p = dict(objective='l1', learning_rate=0.05, num_leaves=7, min_data_in_leaf=5, feature_fraction=0.9, verbosity=-1, num_threads=1, seed=V.SEED, deterministic=True, force_row_wise=True)
        m = lgb.train(p, lgb.Dataset(Xtr, rtr), 200)
        for l in locs:
            d = S[(l,s)]; t = EU.targets(d); idx = np.where(~np.isnan(t))[0]
            out.append(pd.DataFrame({'location':l,'season':s,'date':pd.to_datetime(d.date.values[idx]),'lgbm_l1': d.etc.values[idx]+m.predict(d[EU.F].values[idx])}))
    o = PP[crop][1].copy(); o['date']=pd.to_datetime(o.date); o=o[o.season>seasons[1]]
    sv = pd.read_csv(f'{V.OUT}/svr_{crop}_h1_preds.csv'); sv['date']=pd.to_datetime(sv.date)
    m = o.merge(pd.concat(out),on=['location','season','date']).merge(sv[['location','season','date','svr']],on=['location','season','date'])
    assert len(m)==len(o)
    for k in ['lgbm_l1','svr','lgbm_residual','ridge_clim']:
        rows.append(dict(crop=crop,model=k,MAE=float((m[k]-m.y_true).abs().mean())))
    d = V.season_diffs(m,'lgbm_l1','lgbm_residual'); rows.append(dict(crop=crop,model='lgbm_l1_vs_l2_gain_pct',MAE=float(-d.mean()/(m.lgbm_residual-m.y_true).abs().mean()*100), wins=int((d<0).sum())))
    d = V.season_diffs(m,'svr','lgbm_l1'); rows.append(dict(crop=crop,model='svr_vs_lgbm_l1_gain_pct',MAE=float(-d.mean()/(m.lgbm_l1-m.y_true).abs().mean()*100), wins=int((d<0).sum())))
R=pd.DataFrame(rows); R.to_csv(f'{V.OUT}/svr_control_l1_h1.csv',index=False); print(R.round(4).to_string(index=False))
