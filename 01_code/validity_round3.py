#!/usr/bin/env python3
"""WATER OS round 3 (25 Nov 2026): (A) Kc-adjusted simple baselines, (B) interval calibration
on all past seasons (leave-one-season-out cross-conformal) vs the original one-season calibration, (C) parameter/seed
sensitivity. No new data, no allocation. Target = formula ETc, retrospective on reanalysis. Usage: python validity_round3.py A|B|C"""
import os, sys, pickle, itertools, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import validity_phase as V
OUT = V.OUT; arch = V.arch; SEED = V.SEED
PP = pickle.load(open(f'{V.WORK_DIR}/val_preds_r2_w3.pkl', 'rb'))
CROPS = ['wheat', 'rice']

def kc_baselines(crop, h):
    """Kc-adjusted persistence. kc_pers = ETc_t * Kc(t+h)/Kc(t) (= ET0_t * Kc(t+h)); week: sum of Kc over t+1..t+7.
    kc_t7 = trailing-7-day mean ET0 * Kc(target) (smoother ET0 level, known Kc curve)."""
    df = arch[arch.crop == crop]; rows = []
    for (l, s), d in df.groupby(['location', 'season']):
        d = d.sort_values('date').reset_index(drop=True); n = len(d)
        kc = d.kc.values; e0 = d.et0.values; e0_7 = pd.Series(e0).rolling(7, min_periods=1).mean().values
        kt = np.full(n, np.nan); 
        if h == 'week':
            for i in range(n-7): kt[i] = kc[i+1:i+8].sum()
        else: kt[:n-h] = kc[h:]
        rows.append(pd.DataFrame({'location': l, 'season': s, 'date': pd.to_datetime(d.date), 'kc_pers': e0*kt, 'kc_t7': e0_7*kt}))
    return pd.concat(rows)

def partA():
    res = []; tests = []
    for crop in CROPS:
        for h in V.HS:
            o = PP[crop][h].copy(); o['date'] = pd.to_datetime(o.date)
            o = o.merge(kc_baselines(crop, h), on=['location', 'season', 'date'], how='left')
            first = sorted(o.season.unique())[0]; o = o[o.season > first]
            assert o.kc_pers.notna().all()
            task = f'h{h}' if h != 'week' else 'week'
            for m in ['persistence', 'kc_pers', 'kc_t7', 'clim_s3', 'damped', 'ridge_clim', 'lgbm_residual']:
                res.append(dict(crop=crop, task=task, model=m, MAE=float((o[m]-o.y_true).abs().mean())))
            for m, ref in [('lgbm_residual', 'kc_pers'), ('lgbm_residual', 'kc_t7'), ('kc_pers', 'persistence'),
                           ('lgbm_residual', 'persistence'), ('ridge_clim', 'kc_pers'), ('kc_pers', 'damped')]:
                d = V.season_diffs(o, m, ref)
                tests.append(dict(crop=crop, task=task, model=m, ref=ref, ref_MAE=float((o[ref]-o.y_true).abs().mean()),
                                  model_MAE=float((o[m]-o.y_true).abs().mean()), gain_pct=float(-d.mean()/(o[ref]-o.y_true).abs().mean()*100),
                                  wins=int((d < 0).sum()), n_seasons=len(d), p_signflip=V.signflip_p(d.values)))
    R = pd.DataFrame(res); T = pd.DataFrame(tests)
    R.to_csv(f'{OUT}/round3_A_kc_mae.csv', index=False); T.to_csv(f'{OUT}/round3_A_kc_tests.csv', index=False)
    print(R.pivot_table(index=['crop', 'task'], columns='model', values='MAE').round(4).to_string())
    print(T.round(4).to_string(index=False))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import explain_uncertainty as EU

def iscore(y, lo, hi, a=0.2):
    return (hi-lo) + (2/a)*np.maximum(lo-y, 0) + (2/a)*np.maximum(y-hi, 0)

def scores(models, series_list):
    E = []
    for d in series_list:
        t = EU.targets(d); ok = ~np.isnan(t); x = d[EU.F].values[ok]; y = t[ok]; b = d.etc.values[ok]
        E.append(np.maximum(b + models[0].predict(x) - y, y - (b + models[1].predict(x))))
    return np.concatenate(E)

def qhat_of(E):
    n = len(E); return float(np.quantile(E, min(np.ceil((n+1)*0.8)/n, 1.0)))

def partB():
    rep = []; cond = []
    for crop in CROPS:
        df = arch[arch.crop == crop]; locs = sorted(df.location.unique()); seasons = sorted(df.season.unique())
        series = {(l, s): EU.prep(df[(df.location == l) & (df.season == s)]) for l in locs for s in seasons}
        days = []
        for si, s in enumerate(seasons[1:]):
            if si < 1: continue
            past = [x for x in seasons if x < s]
            Xtr, rtr = EU.build_xy([series[(l, x)] for l in locs for x in past])
            qlo = EU.train_q(Xtr, rtr, EU.A_LO); qhi = EU.train_q(Xtr, rtr, EU.A_HI)
            E_by = {}
            for x in past:
                oth = [y for y in past if y != x]
                Xc, rc = EU.build_xy([series[(l, y)] for l in locs for y in oth])
                m = (EU.train_q(Xc, rc, EU.A_LO), EU.train_q(Xc, rc, EU.A_HI))
                E_by[x] = scores(m, [series[(l, x)] for l in locs])
            q_all = qhat_of(np.concatenate(list(E_by.values())))
            last3 = past[-3:]; q_l3 = qhat_of(np.concatenate([E_by[x] for x in last3]))
            for l in locs:
                d = series[(l, s)]; t = EU.targets(d); idx = np.where(~np.isnan(t))[0]
                x_ = d[EU.F].values[idx]; y = t[idx]; b = d.etc.values[idx]
                rlo = b + qlo.predict(x_); rhi = b + qhi.predict(x_)
                days.append(pd.DataFrame({'location': l, 'season': s, 'date': d.date.values[idx], 'age': d.age.values[idx], 'y_true': y,
                                          'pred': b + EU.train_l2(Xtr, rtr).predict(x_) if False else np.nan,
                                          'loso_lo': rlo - q_all, 'loso_hi': rhi + q_all, 'l3_lo': rlo - q_l3, 'l3_hi': rhi + q_l3,
                                          'raw_lo': rlo, 'raw_hi': rhi, 'q_all': q_all, 'q_l3': q_l3}))
        D = pd.concat(days)
        orig = pd.read_csv(f'{V.WORK_DIR}/explain_out/{crop}_h1_interval_predictions.csv'); orig['date'] = pd.to_datetime(orig.date)
        D['date'] = pd.to_datetime(D.date)
        D = D.merge(orig[['location', 'season', 'date', 'cqr_lo', 'cqr_hi', 'qhat']].rename(columns={'qhat': 'q_orig'}), on=['location', 'season', 'date'])
        D.to_csv(f'{OUT}/round3_B_{crop}_h1_intervals.csv', index=False)
        D['stage'] = [V.stage_of(a, crop) for a in D.age]
        for drop in (0, 2):
            ss = sorted(D.season.unique())[drop:]; ev = D[D.season.isin(ss)].copy()
            ev['top10'] = ev.pred.notna() if False else False
            for m, lo, hi in [('orig_cqr_1season', 'cqr_lo', 'cqr_hi'), ('cqr_loso_all_past', 'loso_lo', 'loso_hi'),
                              ('cqr_last3_seasons', 'l3_lo', 'l3_hi'), ('raw_quantiles_uncalibrated', 'raw_lo', 'raw_hi')]:
                cov = ((ev.y_true >= ev[lo]) & (ev.y_true <= ev[hi])); ps = ev.assign(c=cov).groupby('season').c.mean()
                from scipy import stats
                tci = stats.t.interval(0.95, len(ps)-1, loc=ps.mean(), scale=stats.sem(ps))
                rep.append(dict(crop=crop, dropped_first=drop, n_seasons=len(ps), method=m, coverage=float(cov.mean()), t95_lo=float(tci[0]), t95_hi=float(tci[1]),
                                season_min=float(ps.min()), season_max=float(ps.max()), season_sd=float(ps.std()), width=float((ev[hi]-ev[lo]).mean()),
                                interval_score=float(iscore(ev.y_true, ev[lo], ev[hi]).mean())))
                if drop == 0:
                    lvl = ev.assign(c=cov)
                    for k, g in lvl.groupby('stage'): cond.append(dict(crop=crop, method=m, by='stage', level=str(k), n=len(g), coverage=float(g.c.mean())))
    R = pd.DataFrame(rep); C = pd.DataFrame(cond)
    R.to_csv(f'{OUT}/round3_B_interval_summary.csv', index=False); C.to_csv(f'{OUT}/round3_B_interval_by_stage.csv', index=False)
    print(R.round(3).to_string(index=False)); print(C.round(3).to_string(index=False))

def partC():
    res = []
    for crop in CROPS:
        df = arch[arch.crop == crop]; locs = sorted(df.location.unique()); seasons = sorted(df.season.unique())
        series = {(l, s): EU.prep(df[(df.location == l) & (df.season == s)]) for l in locs for s in seasons}
        o = PP[crop][1].copy(); first = sorted(o.season.unique())[0]; evs = [s for s in sorted(o.season.unique()) if s > first]
        grid = [dict(name='default', leaves=7, rounds=200, lr=0.05, mdl=5, ff=0.9, seed=SEED)]
        for sd in (1, 2, 3): grid.append(dict(name=f'seed{sd}', leaves=7, rounds=200, lr=0.05, mdl=5, ff=0.9, seed=sd))
        for lv in (3, 15): grid.append(dict(name=f'leaves{lv}', leaves=lv, rounds=200, lr=0.05, mdl=5, ff=0.9, seed=SEED))
        for rd in (100, 400): grid.append(dict(name=f'rounds{rd}', leaves=7, rounds=rd, lr=0.05, mdl=5, ff=0.9, seed=SEED))
        grid.append(dict(name='min_leaf20', leaves=7, rounds=200, lr=0.05, mdl=20, ff=0.9, seed=SEED))
        grid.append(dict(name='ff1.0', leaves=7, rounds=200, lr=0.05, mdl=5, ff=1.0, seed=SEED))
        for g in grid:
            errs = []; seas = {}
            for s in evs:
                Xtr, rtr = EU.build_xy([series[(l, x)] for l in locs for x in seasons if x < s])
                p = dict(objective='regression_l2', learning_rate=g['lr'], num_leaves=g['leaves'], min_data_in_leaf=g['mdl'], feature_fraction=g['ff'],
                         verbosity=-1, num_threads=1, seed=g['seed'], deterministic=True, force_row_wise=True)
                m = lgb.train(p, lgb.Dataset(Xtr, rtr), g['rounds']); e = []
                for l in locs:
                    d = series[(l, s)]; t = EU.targets(d); idx = np.where(~np.isnan(t))[0]
                    e.append(np.abs(d.etc.values[idx] + m.predict(d[EU.F].values[idx]) - t[idx]))
                seas[s] = float(np.concatenate(e).mean()); errs.append(np.concatenate(e))
            res.append(dict(crop=crop, config=g['name'], MAE=float(np.concatenate(errs).mean()), **{f's{k}': v for k, v in seas.items()}))
            print(crop, g['name'], round(res[-1]['MAE'], 4), flush=True)
        for a in (1.0, 10.0, 100.0):
            errs = []
            for s in evs:
                Xtr, rtr = EU.build_xy([series[(l, x)] for l in locs for x in seasons if x < s])
                sc = StandardScaler().fit(Xtr); rm = Ridge(alpha=a).fit(sc.transform(Xtr), rtr)
                for l in locs:
                    d = series[(l, s)]; t = EU.targets(d); idx = np.where(~np.isnan(t))[0]
                    errs.append(np.abs(d.etc.values[idx] + rm.predict(sc.transform(d[EU.F].values[idx])) - t[idx]))
            res.append(dict(crop=crop, config=f'ridge_residual_alpha{a:g}', MAE=float(np.concatenate(errs).mean())))
            print(crop, 'ridge_residual', a, round(res[-1]['MAE'], 4), flush=True)
        for m in ['persistence', 'damped', 'ridge_clim', 'lgbm_residual']:
            oo = o[o.season > first]; res.append(dict(crop=crop, config=f'round2_{m}', MAE=float((oo[m]-oo.y_true).abs().mean())))
    pd.DataFrame(res).to_csv(f'{OUT}/round3_C_sensitivity_h1.csv', index=False)

def partC2():
    """ridge_clim (the strongest simple model) vs ridge alpha, all horizons, via validity_phase machinery (alpha global)."""
    res = []
    for a in (1.0, 100.0):
        V.ALPHA = a
        for crop in CROPS:
            P, S, locs, seasons = V.run_crop(crop, 3)
            for h in V.HS:
                o = P[h]; o = o[o.season > seasons[1]]
                res.append(dict(alpha=a, crop=crop, task=f'h{h}' if h != 'week' else 'week', ridge_clim_MAE=float((o.ridge_clim-o.y_true).abs().mean()),
                                lgbm_residual_MAE=float((o.lgbm_residual-o.y_true).abs().mean()), damped_MAE=float((o.damped-o.y_true).abs().mean())))
            print(a, crop, 'done', flush=True)
    pd.DataFrame(res).to_csv(f'{OUT}/round3_C_ridge_clim_alpha.csv', index=False)

if __name__ == '__main__':
    {'A': partA, 'B': partB, 'C': partC, 'C2': partC2}[sys.argv[1]]()
