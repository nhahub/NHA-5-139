#!/usr/bin/env python3
"""Round 2 interval evaluation: conditional coverage on PRE-KNOWN variables (stage, month, predicted-level tercile),
season-clustered coverage with t-interval, conservative quantile method. Uses round-1 predictions pickle (unchanged columns)."""
import pickle, numpy as np, pandas as pd
from scipy import stats
import validity_phase as V
OUT = V.OUT
PP = pickle.load(open(f'{V.WORK_DIR}/val_preds.pkl','rb'))
def iscore(y, lo, hi, a=0.2):
    return (hi-lo) + (2/a)*np.maximum(lo-y,0) + (2/a)*np.maximum(y-hi,0)
def expanding(o, pt, lag):
    """symmetric abs-error conformal from all earlier realised out-of-sample errors (target date <= origin date), pooled over locations"""
    o = o.sort_values(['date','location']).reset_index(drop=True)
    err = (o[pt]-o.y_true).abs().values; dates = pd.to_datetime(o.date).values
    tdate = dates + np.timedelta64(lag,'D')
    q = np.full(len(o), np.nan)
    order = np.argsort(tdate)
    ud = np.unique(dates)
    sorted_err = []; ptr = 0; ts = tdate[order]
    for dte in ud:
        while ptr < len(order) and ts[ptr] <= dte:
            sorted_err.append(err[order[ptr]]); ptr += 1
        m = dates == dte
        if len(sorted_err) >= 100:
            n = len(sorted_err); q[m] = np.quantile(sorted_err, min(np.ceil((n+1)*0.8)/n, 1.0), method='higher')
    return o, q
def pastq_signed(o, ref, s):
    r = (o[o.season < s].y_true - o[o.season < s][ref]).values
    return np.quantile(r, [0.1, 0.9])
rep = []; cond = []
for crop in ['wheat','rice']:
    P = PP[crop]
    for task, h, lag in (('h1', 1, 1), ('week', 'week', 7)):
        o = P[h].copy(); o['date'] = pd.to_datetime(o.date)
        seasons = sorted(o.season.unique()); first = seasons[1]
        o2, q = expanding(o, 'lgbm_residual', lag)
        o2['lo_exp'] = o2.lgbm_residual - q; o2['hi_exp'] = o2.lgbm_residual + q
        for ref, name in (('persistence','pers_q'), ('clim_s3','clim_q')):
            lo = np.full(len(o2), np.nan); hi = np.full(len(o2), np.nan)
            for s in seasons[1:]:
                ql, qh = pastq_signed(o2, ref, s) if s > seasons[0] else (np.nan, np.nan)
                m = (o2.season == s).values
                lo[m] = o2.loc[m, ref] + ql; hi[m] = o2.loc[m, ref] + qh
            o2['lo_'+name] = lo; o2['hi_'+name] = hi
        if h == 1:
            c = pd.read_csv(f'{V.WORK_DIR}/explain_out/{crop}_h1_interval_predictions.csv'); c['date'] = pd.to_datetime(c.date)
            o2 = o2.merge(c[['location','season','date','cqr_lo','cqr_hi']], on=['location','season','date'], how='left')
            o2['lo_cqr'] = o2.cqr_lo; o2['hi_cqr'] = o2.cqr_hi
        ev = o2[(o2.season >= first) & o2.lo_exp.notna()].copy()
        ev['stage'] = [V.stage_of(a, crop) for a in ev.age]
        ev['month'] = pd.to_datetime(ev.date).dt.month
        ev['ptile'] = pd.qcut(ev.lgbm_residual, 3, labels=['low','mid','high'])
        ev['ptop10'] = ev.lgbm_residual >= ev.lgbm_residual.quantile(0.9)
        for m in ['cqr','exp','pers_q','clim_q']:
            if f'lo_{m}' not in ev: continue
            lo, hi = ev['lo_'+m], ev['hi_'+m]; cov = ((ev.y_true>=lo)&(ev.y_true<=hi))
            ps = ev.assign(c=cov).groupby('season').c.mean()
            tci = stats.t.interval(0.95, len(ps)-1, loc=ps.mean(), scale=stats.sem(ps))
            rep.append(dict(crop=crop, task=task, method=m, n=int(len(ev)), coverage=float(cov.mean()),
                            season_mean_cov=float(ps.mean()), season_t95_lo=float(tci[0]), season_t95_hi=float(tci[1]),
                            season_min=float(ps.min()), season_max=float(ps.max()), mean_width=float((hi-lo).mean()),
                            interval_score=float(iscore(ev.y_true, lo, hi).mean())))
            for key in ('stage','month','ptile','ptop10'):
                for k, g in ev.assign(c=cov).groupby(key, observed=True):
                    cond.append(dict(crop=crop, task=task, method=m, by=key, level=str(k), n=int(len(g)), coverage=float(g.c.mean())))
R = pd.DataFrame(rep); C = pd.DataFrame(cond)
R.to_csv(f'{OUT}/round2_interval_summary.csv', index=False); C.to_csv(f'{OUT}/round2_interval_conditional.csv', index=False)
print(R.round(3).to_string(index=False))
print(C[(C.by.isin(['ptop10','ptile','stage']))&(C.method.isin(['cqr','exp']))].round(3).to_string(index=False))
