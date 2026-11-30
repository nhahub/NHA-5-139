#!/usr/bin/env python3
"""Random Forest (exploratory, 25 Nov 2026). Same forward-chained inner folds, rows, seasons and baselines as validity_svr_fwd.py.
Day 1 = residual on persistence, weekly = residual on leave-one-season-out climatology. Prespecified 2x2 grid (min_samples_leaf 5/20, max_features 0.5/1.0),
100 trees, seed 0, no scaling needed. Inner fold: hold out v (one of the 3 most recent past seasons with >= 2 earlier seasons), train only on seasons
strictly before v. The first test season of each crop has no valid inner fold and uses the declared default. Usage: python validity_rf_fwd.py CROP TASK"""
import sys, itertools, time, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import validity_phase as V
OUT = V.OUT; F = V.F; arch = V.arch
STRIDE, INNER_STRIDE, W = 1, 2, 3
GRID = [dict(leaf=l, mf=m) for l, m in itertools.product([5, 20], [0.5, 1.0])]
DEFAULT = dict(leaf=5, mf=0.5)

def load(crop):
    df = arch[arch.crop == crop]; locs = sorted(df.location.unique()); seasons = sorted(df.season.unique())
    S = {(l, x): V.prep(df[(df.location == l) & (df.season == x)]) for l in locs for x in seasons}
    return S, locs, seasons

def rows(S, locs, T, e, task, stride):
    """training rows from seasons T, eval rows for season e. All climatology comes from seasons in T only
    (training season x: T minus x; eval season: all of T). Returns Xtr, ytr, Xe, ye, base_e, keys_e."""
    h = 1 if task == 'h1' else 'week'; sc = 7 if h == 'week' else 1
    Xtr, ytr = [], []
    for l in locs:
        for x in T:
            d = S[(l, x)]; t = V.tgt(d.etc.values, h); ok = np.where(~np.isnan(t))[0][::stride]
            if task == 'h1':
                Xtr.append(d[F].values[ok]); ytr.append(t[ok] - d.etc.values[ok])
            else:
                Cx = V.smooth_clim([S[(l, y)].etc.values for y in T if y != x], W); ctx = V.clim_target(Cx, h)
                Xtr.append(np.column_stack([d[F].values, Cx, ctx, ctx - Cx*sc])[ok]); ytr.append(t[ok] - ctx[ok])
    Xe, ye, be, keys = [], [], [], []
    for l in locs:
        d = S[(l, e)]; t = V.tgt(d.etc.values, h); idx = np.where(~np.isnan(t))[0]
        if task == 'h1':
            Xe.append(d[F].values[idx]); be.append(d.etc.values[idx])
        else:
            C = V.smooth_clim([S[(l, y)].etc.values for y in T], W); ct = V.clim_target(C, h)
            Xe.append(np.column_stack([d[F].values, C, ct, ct - C*sc])[idx]); be.append(ct[idx])
        ye.append(t[idx]); keys.append(pd.DataFrame({'location': l, 'season': e, 'date': pd.to_datetime(d.date.values[idx])}))
    return np.vstack(Xtr), np.concatenate(ytr), np.vstack(Xe), np.concatenate(ye), np.concatenate(be), pd.concat(keys)

def fit_predict(Xtr, ytr, Xe, p):
    m = RandomForestRegressor(n_estimators=100, min_samples_leaf=p['leaf'], max_features=p['mf'], random_state=0, n_jobs=1).fit(Xtr, ytr)
    return m.predict(Xe)

def run(crop, task):
    S, locs, seasons = load(crop); res = []; chosen = []
    for s in seasons[2:]:
        past = [x for x in seasons if x < s]; t0 = time.time()
        if len([v for v in past[-3:] if len([x for x in past if x < v]) >= 2]) < 1:
            best = DEFAULT; src = 'default(no valid forward inner fold)'
        else:
            inner = [v for v in past[-3:] if len([x for x in past if x < v]) >= 2]
            cache = {v: rows(S, locs, [x for x in past if x < v], v, task, INNER_STRIDE) for v in inner}
            sc_ = []
            for p in GRID:
                err = []
                for v in inner:
                    Xtr, ytr, Xe, ye, be, _ = cache[v]
                    pr = fit_predict(Xtr, ytr, Xe, p); err.append(np.abs(be + pr - ye).mean() if task == 'h1' else np.abs(be + pr - ye).mean())
                sc_.append(np.mean(err))
            best = GRID[int(np.argmin(sc_))]; src = 'nested forward-chained'
        Xtr, ytr, Xe, ye, be, keys = rows(S, locs, past, s, task, STRIDE)
        pr = fit_predict(Xtr, ytr, Xe, best)
        k = keys.copy(); k['rf'] = be + pr; k['y_chk'] = ye; res.append(k)
        chosen.append(dict(crop=crop, task=task, season=s, source=src, **best, secs=round(time.time()-t0, 1)))
        print(crop, task, s, src, best, round(time.time()-t0, 1), flush=True)
    pd.concat(res).to_csv(f'{OUT}/rffwd_{crop}_{task}_preds.csv', index=False)
    pd.DataFrame(chosen).to_csv(f'{OUT}/rffwd_{crop}_{task}_chosen.csv', index=False)

if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
