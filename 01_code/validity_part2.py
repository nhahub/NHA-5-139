#!/usr/bin/env python3
"""Part 3 (tuning / climatology-window audit) and Part 4 (interval baselines, conditional coverage). Past-only."""
import itertools, pickle, json, numpy as np, pandas as pd, lightgbm as lgb
import validity_phase as V
OUT = V.OUT
PP = pickle.load(open(f'{V.WORK_DIR}/val_preds.pkl','rb'))

GRID = [dict(num_leaves=nl, rounds=r) for nl in (3,7,15) for r in (100,200,400)]
def fit_pred(Xtr, rtr, Xte, g):
    p, r = V.lgbm({'num_leaves': g['num_leaves']}, g['rounds'])
    return lgb.train(p, lgb.Dataset(Xtr, rtr), r).predict(Xte)
def design(S, locs, seasons, xs, h):
    X, R = [], []
    for l in locs:
        for x in xs:
            d = S[(l,x)]; t = V.tgt(d.etc.values, h); ok = ~np.isnan(t)
            X.append(d[V.F].values[ok]); R.append((t - d.etc.values)[ok])
    return np.vstack(X), np.concatenate(R)
def test_block(S, locs, s, h):
    X, base, y = [], [], []
    for l in locs:
        d = S[(l,s)]; t = V.tgt(d.etc.values, h); ok = ~np.isnan(t)
        X.append(d[V.F].values[ok]); base.append(d.etc.values[ok]); y.append(t[ok])
    return np.vstack(X), np.concatenate(base), np.concatenate(y)

tun = []
for crop in ['wheat','rice']:
    P, S, locs, seasons = V.run_crop(crop)
    fixed_idx = GRID.index(dict(num_leaves=7, rounds=200))
    for s in seasons[2:]:
        Xtr, Rtr = design(S, locs, seasons, [x for x in seasons if x < s-1], 1)
        Xv, bv, yv = test_block(S, locs, s-1, 1)
        val = [float(np.abs(bv + fit_pred(Xtr, Rtr, Xv, g) - yv).mean()) for g in GRID]
        pick = int(np.argmin(val))
        Xa, Ra = design(S, locs, seasons, [x for x in seasons if x < s], 1)
        Xt, bt, yt = test_block(S, locs, s, 1)
        res = [float(np.abs(bt + fit_pred(Xa, Ra, Xt, g) - yt).mean()) for g in GRID]
        tun.append(dict(crop=crop, season=s, picked=str(GRID[pick]), fixed_MAE=res[fixed_idx], nested_MAE=res[pick],
                        best_grid_MAE_in_hindsight=min(res), worst_grid_MAE=max(res)))
T = pd.DataFrame(tun); T.to_csv(f'{OUT}/validity_tuning_nested_h1.csv', index=False)
print(T.groupby('crop')[['fixed_MAE','nested_MAE','best_grid_MAE_in_hindsight','worst_grid_MAE']].mean().round(4))

win = []
for crop in ['wheat','rice']:
    P, S, locs, seasons = V.run_crop(crop)
    for w in (0,1,3,5,7):
        for h in V.HS:
            err = []
            for s in seasons[1:]:
                for l in locs:
                    Es = [S[(l,x)].etc.values for x in seasons if x < s]
                    ct = V.clim_target(V.smooth_clim(Es, w), h); y = V.tgt(S[(l,s)].etc.values, h); ok = ~np.isnan(y)
                    err.append(np.abs(ct[ok]-y[ok]))
            lg = P[h]; win.append(dict(crop=crop, w=w, task=f'h{h}' if h!='week' else 'week',
                                       clim_MAE=float(np.concatenate(err).mean()), lgbm_MAE=float((lg.lgbm_residual-lg.y_true).abs().mean())))
W_ = pd.DataFrame(win); W_.to_csv(f'{OUT}/validity_clim_window.csv', index=False)
print(W_.pivot_table(index=['crop','task'], columns='w', values='clim_MAE').round(4))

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
            n = len(sorted_err); q[m] = np.quantile(sorted_err, min(np.ceil((n+1)*0.8)/n, 1.0))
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
        ev['ytile'] = pd.qcut(ev.y_true, 3, labels=['low','mid','high'])
        ev['top10'] = ev.y_true >= ev.y_true.quantile(0.9)
        for m in ['cqr','exp','pers_q','clim_q']:
            if f'lo_{m}' not in ev: continue
            lo, hi = ev['lo_'+m], ev['hi_'+m]; cov = ((ev.y_true>=lo)&(ev.y_true<=hi))
            ps = ev.assign(c=cov).groupby('season').c.mean()
            rep.append(dict(crop=crop, task=task, method=m, n=int(len(ev)), coverage=float(cov.mean()),
                            season_min=float(ps.min()), season_max=float(ps.max()), mean_width=float((hi-lo).mean()),
                            interval_score=float(iscore(ev.y_true, lo, hi).mean())))
            for key in ('stage','month','ytile','top10'):
                for k, g in ev.assign(c=cov).groupby(key, observed=True):
                    cond.append(dict(crop=crop, task=task, method=m, by=key, level=str(k), n=int(len(g)), coverage=float(g.c.mean())))
R = pd.DataFrame(rep); C = pd.DataFrame(cond)
R.to_csv(f'{OUT}/validity_interval_summary.csv', index=False); C.to_csv(f'{OUT}/validity_interval_conditional.csv', index=False)
print(R.round(3).to_string(index=False))
print(C[(C.by.isin(['top10','stage']))].round(3).to_string(index=False))
