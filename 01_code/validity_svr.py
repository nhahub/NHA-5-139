#!/usr/bin/env python3
"""WATER OS SVR comparison (25 Nov 2026). Both crops, day 1 (residual on persistence) and weekly total (residual on
leave-one-season-out climatology), same 9 test seasons and baselines as round 2. RBF SVR, StandardScaler fitted on training rows only.
Hyperparameters chosen by nested PAST-season validation: for test season s, inner folds hold out one past season v and train on the other
past seasons only; the scaler, the climatology features and the training targets of an inner fold use only that fold's training seasons
(neither the held-out inner season v nor the test season s). Needs >= 3 past seasons; with fewer, the middle grid point is used (declared).
Training rows are subsampled by STRIDE (every k-th day) for speed; inner tuning uses INNER_STRIDE. Usage: python validity_svr.py CROP TASK"""
import sys, itertools, time, numpy as np, pandas as pd
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import validity_phase as V
OUT = V.OUT; F = V.F; arch = V.arch
STRIDE, INNER_STRIDE, W = 1, 2, 3
GRID = [dict(C=C, gamma=g, eps=e) for C, g, e in itertools.product([0.3, 1.0, 3.0, 10.0, 30.0], [0.005, 0.02, 0.07, 0.2], [0.05, 0.15, 0.4])]
DEFAULT = dict(C=1.0, gamma=0.07, eps=0.15)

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
    sc = StandardScaler().fit(Xtr)
    m = SVR(kernel='rbf', C=p['C'], gamma=p['gamma'], epsilon=p['eps']*float(np.std(ytr))).fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xe))

def run(crop, task):
    S, locs, seasons = load(crop); res = []; chosen = []
    for s in seasons[2:]:
        past = [x for x in seasons if x < s]; t0 = time.time()
        if len(past) < 3:
            best = DEFAULT; src = 'default(<3 past seasons)'
        else:
            inner = past[-3:]
            cache = {v: rows(S, locs, [x for x in past if x != v], v, task, INNER_STRIDE) for v in inner}
            sc_ = []
            for p in GRID:
                err = []
                for v in inner:
                    Xtr, ytr, Xe, ye, be, _ = cache[v]
                    pr = fit_predict(Xtr, ytr, Xe, p); err.append(np.abs(be + pr - ye).mean() if task == 'h1' else np.abs(be + pr - ye).mean())
                sc_.append(np.mean(err))
            best = GRID[int(np.argmin(sc_))]; src = 'nested past-season'
        Xtr, ytr, Xe, ye, be, keys = rows(S, locs, past, s, task, STRIDE)
        pr = fit_predict(Xtr, ytr, Xe, best)
        k = keys.copy(); k['svr'] = be + pr; k['y_chk'] = ye; res.append(k)
        chosen.append(dict(crop=crop, task=task, season=s, source=src, **best, secs=round(time.time()-t0, 1)))
        print(crop, task, s, src, best, round(time.time()-t0, 1), flush=True)
    pd.concat(res).to_csv(f'{OUT}/svr_{crop}_{task}_preds.csv', index=False)
    pd.DataFrame(chosen).to_csv(f'{OUT}/svr_{crop}_{task}_chosen.csv', index=False)

if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
