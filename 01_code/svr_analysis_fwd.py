import pickle, numpy as np, pandas as pd
from scipy import stats
import validity_phase as V
PP = pickle.load(open(f'{V.WORK_DIR}/val_preds_r2_w3.pkl','rb')); OUT = V.OUT
rows = []; mae = []
for crop in ['wheat','rice']:
    for task, h in (('h1', 1), ('week', 'week')):
        o = PP[crop][h].copy(); o['date'] = pd.to_datetime(o.date); first = sorted(o.season.unique())[0]; o = o[o.season > first]
        s = pd.read_csv(f'{OUT}/svrfwd_{crop}_{task}_preds.csv'); s['date'] = pd.to_datetime(s.date)
        m = o.merge(s[['location','season','date','svr','y_chk']], on=['location','season','date'], how='inner')
        assert len(m) == len(o), (crop, task, len(m), len(o)); assert np.allclose(m.y_true, m.y_chk, atol=1e-6)
        refs = ['persistence','clim_s3','damped','ridge_clim','ridge_residual','lgbm_residual','lgbm_clim']
        for k in ['svr'] + refs: mae.append(dict(crop=crop, task=task, model=k, MAE=float((m[k]-m.y_true).abs().mean())))
        for ref in refs:
            d = V.season_diffs(m, 'svr', ref); ref_mae = float((m[ref]-m.y_true).abs().mean())
            tci = stats.t.interval(0.95, len(d)-1, loc=d.mean(), scale=stats.sem(d))
            rows.append(dict(crop=crop, task=task, ref=ref, ref_MAE=ref_mae, svr_MAE=float((m.svr-m.y_true).abs().mean()),
                             svr_gain_pct=float(-d.mean()/ref_mae*100), diff_t95_lo_pct=float(-tci[1]/ref_mae*100), diff_t95_hi_pct=float(-tci[0]/ref_mae*100),
                             wins=int((d < 0).sum()), n_seasons=len(d), p_signflip=V.signflip_p(d.values)))
M = pd.DataFrame(mae); T = pd.DataFrame(rows)
M.to_csv(f'{OUT}/svrfwd_mae.csv', index=False); T.to_csv(f'{OUT}/svrfwd_tests.csv', index=False)
print(M.pivot_table(index=['crop','task'], columns='model', values='MAE').round(4).to_string())
print(T.round(4).to_string(index=False))
