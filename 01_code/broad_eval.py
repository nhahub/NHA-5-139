#!/usr/bin/env python3
"""WATER OS BROAD multi-season, multi-location ETc forecast evaluation v1 (25 Nov 2026).
Extends the single-season multi-horizon eval to 11 seasons x 4 Delta locations
(NASA POWER archive, exact project target pipeline, validated replication).

Protocol (fixed before running; nothing tuned on results):
- Tested units: (location, season) pairs, seasons 2..11 per location (season 1 = initial
  training corpus only). Wheat tested 2015-16 .. 2024-25 (10 seasons x 4 loc = 40 units);
  rice tested 2016 .. 2025 (40 units).
- ML models: Ridge / LightGBM residual-on-persistence, one direct model per horizon
  (1..7 days) and one for the 7-day total, frozen at tested-season start, trained on ALL
  past seasons pooled across the 4 locations (no location feature: tests whether ONE model
  generalizes across seasons and Delta locations). Same features and hyperparameters as the
  single-season eval (origin-day weather, age, etc0, d_etc, t7; seed 20261124). No within-
  season refit (harder for ML than v1's weekly refits, cleaner cross-season claim).
- Baselines (per location, past data only, updated daily): persistence; trailing-7 mean
  (within season, partial window at season start, as v1); stage climatology (past realised
  values at the target day's stage, same location); day-of-season climatology (mean of past
  SEASONS' values at the target day's age, same location - only possible with >1 season).
- Leakage: no future data anywhere; a baseline climatology uses only values realised on or
  before the origin day; ML trains only on fully past seasons.
- Metrics: MAE per task per crop, pooled over the 40 tested units. CI: cluster bootstrap
  resampling the 40 (location, season) units (1000 for CI, 10000 for p-values). Success rule
  (same shape as the pre-registered single-season rule): ML beats the best baseline with the
  cluster CI below zero; Holm-adjusted p across the 16 tests per crop reported alongside.
"""
import json, os
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SEED = 20261124
STAGES = {'wheat': (30, 65, 40, 30), 'rice': (30, 30, 60, 30)}
W = ['temperature_c', 'tmax_c', 'tmin_c', 'humidity_pct', 'rainfall_mm',
     'wind_speed_m_s', 'solar_radiation_mj_m2_day']
BASELINES = ['persistence', 'trailing7', 'stage_clim', 'season_clim']
MLS = ['ridge_residual', 'lgbm_residual']
HORIZONS = [1, 2, 3, 4, 5, 6, 7, 'week']

def stage_of_age(age, crop):
    b = np.cumsum(STAGES[crop])
    return int(np.searchsorted(b[:-1], age, side='right'))

def prep(d):
    d = d.sort_values('date').reset_index(drop=True)
    d['etc_lag1'] = d.etc.shift(1).fillna(d.etc)
    d['d_etc'] = d.etc - d.etc_lag1
    d['t7'] = d.etc.rolling(7, min_periods=1).mean()
    return d

def targets(d, h):
    y = d.etc.values; n = len(d); t = np.full(n, np.nan)
    if h == 'week':
        for i in range(n - 7):
            t[i] = y[i + 1:i + 8].sum()
    else:
        t[:n - h] = y[h:]
    return t

def run_crop(df, crop):
    F = W + ['age', 'etc', 'd_etc', 't7']
    locs = sorted(df.location.unique())
    seasons = sorted(df.season.unique())
    series = {(l, s): prep(df[(df.location == l) & (df.season == s)]) for l in locs for s in seasons}
    preds = {h: [] for h in HORIZONS}
    for s in seasons[1:]:
        past = [series[(l, x)] for l in locs for x in seasons if x < s]
        for h in HORIZONS:
            span = 7 if h == 'week' else h
            scale = 7 if h == 'week' else 1
            Xtr, rtr = [], []
            for d in past:
                t = targets(d, h)
                ok = ~np.isnan(t)
                Xtr.append(d[F].values[ok]); rtr.append((t - d.etc.values * scale)[ok])
            Xtr = np.vstack(Xtr); rtr = np.concatenate(rtr)
            p = dict(objective='regression_l2', learning_rate=0.05, num_leaves=7, min_data_in_leaf=5,
                     feature_fraction=0.9, verbosity=-1, num_threads=1, seed=SEED,
                     deterministic=True, force_row_wise=True)
            m2 = lgb.train(p, lgb.Dataset(Xtr, rtr), 200)
            sc = StandardScaler().fit(Xtr)
            m3 = Ridge(alpha=10.0).fit(sc.transform(Xtr), rtr)
            for l in locs:
                d = series[(l, s)]
                t = targets(d, h)
                ok = ~np.isnan(t)
                idx = np.where(ok)[0]
                n = len(d)
                pers = d.etc.values * scale
                tr7 = d.t7.values * scale
                stc = np.full(n, np.nan); sec = np.full(n, np.nan)
                hist_age = np.concatenate([series[(l, x)].age.values for x in seasons if x < s])
                hist_etc = np.concatenate([series[(l, x)].etc.values for x in seasons if x < s])
                hist_stage = np.array([stage_of_age(a, crop) for a in hist_age])
                for i in idx:
                    age_t = d.age.values[i]
                    tgt_ages = [age_t + k for k in (range(1, 8) if h == 'week' else [h])]
                    cur_mask = d.date.values < d.date.values[i]
                    cur_age = d.age.values[cur_mask]; cur_etc = d.etc.values[cur_mask]
                    cur_stage = np.array([stage_of_age(a, crop) for a in cur_age])
                    pa = np.concatenate([hist_age, cur_age]); pe = np.concatenate([hist_etc, cur_etc])
                    ps = np.concatenate([hist_stage, cur_stage])
                    for ta in tgt_ages:
                        st = stage_of_age(ta, crop)
                        m = ps == st
                        v1 = pe[m].mean() if m.any() else pe.mean()
                        m2s = pa == ta
                        v2 = pe[m2s].mean() if m2s.any() else np.nan
                        if np.isnan(v2): v2 = v1
                        stc[i] = (stc[i] if not np.isnan(stc[i]) else 0.0) + v1
                        sec[i] = (sec[i] if not np.isnan(sec[i]) else 0.0) + v2
                x = d[F].values[idx]
                base = d.etc.values[idx] * scale
                out = pd.DataFrame({'location': l, 'season': s, 'date': d.date.values[idx],
                                    'age': d.age.values[idx], 'y_true': t[idx],
                                    'persistence': pers[idx], 'trailing7': tr7[idx],
                                    'stage_clim': stc[idx], 'season_clim': sec[idx],
                                    'lgbm_residual': base + m2.predict(x),
                                    'ridge_residual': base + m3.predict(sc.transform(x))})
                preds[h].append(out)
    return {h: pd.concat(v, ignore_index=True) for h, v in preds.items()}

def cluster_boot(diff, units, nboot, seed=SEED):
    """diff: array of per-day diffs; units: array of unit ids. Resample units with replacement."""
    u = np.unique(units); rng = np.random.default_rng(seed); means = np.empty(nboot)
    by_unit = {x: diff[units == x] for x in u}
    for i in range(nboot):
        pick = rng.choice(u, len(u), replace=True)
        means[i] = np.concatenate([by_unit[x] for x in pick]).mean()
    return means

def evaluate(preds, crop):
    res = {}
    tests = []
    for h in HORIZONS:
        o = preds[h]
        units = (o.location + ':' + o.season.astype(str)).values
        mae = {k: float((o[k] - o.y_true).abs().mean()) for k in BASELINES + MLS}
        best = min(BASELINES, key=lambda k: mae[k])
        per_loc = {l: {k: float((g[k] - g.y_true).abs().mean()) for k in BASELINES + MLS}
                   for l, g in o.groupby('location')}
        entry = {'task': f'h{h}' if h != 'week' else 'weekly_total', 'n_days': int(len(o)),
                 'n_units': int(o.groupby(['location', 'season']).ngroups),
                 'MAE': mae, 'best_baseline': best, 'MAE_by_location': per_loc,
                 'diff_vs_best': {}, 'diff_vs_persistence': {}}
        for m in MLS:
            for refname, ref in [('best', best), ('persistence', 'persistence')]:
                diff = ((o[m] - o.y_true).abs() - (o[ref] - o.y_true).abs()).values
                mb = cluster_boot(diff, units, 1000)
                ci = [float(np.percentile(mb, 2.5)), float(np.percentile(mb, 97.5))]
                mp = cluster_boot(diff, units, 10000)
                pv = float(min(2 * min((mp >= 0).mean(), (mp <= 0).mean()), 1.0))
                entry[f'diff_vs_{refname}'][m] = {'diff': float(diff.mean()), 'ci95_cluster': ci, 'p': pv}
                if refname == 'best':
                    tests.append({'crop': crop, 'task': entry['task'], 'model': m, 'p': pv,
                                  'diff': float(diff.mean()), 'lo': ci[0], 'hi': ci[1],
                                  'rule_met_nominal': bool(ci[1] < 0)})
        res[f'h{h}' if h != 'week' else 'week'] = entry
    return res, tests

if __name__ == '__main__':
    DATA_DIR = os.environ.get('WATEROS_DATA_DIR', 'data')
    os.makedirs(f'{DATA_DIR}/out', exist_ok=True)
    df = pd.read_parquet(f'{DATA_DIR}/archive_daily.parquet')
    report = {'protocol': dict(seed=SEED, design='frozen-at-season-start, pooled past-season training across 4 locations, no within-season refit',
                               tested_units='seasons 2..11 x 4 locations', leakage='no future data',
                               success_rule='beat best baseline, cluster-bootstrap CI (40 units) below zero; Holm across 16 tests/crop reported'),
              'crops': {}}
    alltests = []
    for crop in ['wheat', 'rice']:
        sub = df[df.crop == crop]
        preds = run_crop(sub, crop)
        for h, o in preds.items():
            o.to_csv(f'{DATA_DIR}/out/broad_{crop}_{"week" if h == "week" else "h" + str(h)}_predictions.csv', index=False)
        res, tests = evaluate(preds, crop)
        report['crops'][crop] = res
        alltests += tests
        print(crop, 'done', flush=True)
    td = pd.DataFrame(alltests)
    adj = []
    for crop, g in td.groupby('crop'):
        order = g.p.sort_values().index; m = len(order); running = 0; a = {}
        for rank, i in enumerate(order):
            running = max(running, min((m - rank) * g.p[i], 1.0)); a[i] = running
        adj.append(pd.Series(a))
    td['p_holm_crop'] = pd.concat(adj).sort_index()
    td.to_csv(f'{DATA_DIR}/out/broad_tests.csv', index=False)
    json.dump(report, open(f'{DATA_DIR}/out/broad_report.json', 'w'), indent=1, ensure_ascii=False)
    cols = ['crop', 'task', 'model', 'diff', 'lo', 'hi', 'p', 'rule_met_nominal', 'p_holm_crop']
    print(td[cols].round(4).to_string(index=False))
