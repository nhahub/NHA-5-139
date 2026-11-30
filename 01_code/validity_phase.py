#!/usr/bin/env python3
"""WATER OS forecast VALIDITY phase (25 Nov 2026). Past-only; no allocation. Reads broad_eval v2 predictions.
Parts: (1) stronger baselines, (2) season-win counts + exact sign-flip tests, (3) tuning/window audit,
(4) interval baselines + conditional coverage, (5) learning curve.  Target = formula ETc, not irrigation need."""
import json, itertools, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
SEED = 20261124
ALPHA = 10.0
DATA_DIR = os.environ.get('WATEROS_DATA_DIR', 'data')
WORK_DIR = os.environ.get('WATEROS_WORK_DIR', 'work')
BE = DATA_DIR
OUT = f'{WORK_DIR}/val_out'; os.makedirs(OUT, exist_ok=True)
W = ['temperature_c','tmax_c','tmin_c','humidity_pct','rainfall_mm','wind_speed_m_s','solar_radiation_mj_m2_day']
F = W + ['age','etc','d_etc','t7']
HS = [1,2,3,4,5,6,7,'week']
STAGES = {'wheat': (30,65,40,30), 'rice': (30,30,60,30)}
arch = pd.read_parquet(f'{BE}/archive_daily.parquet')

def prep(d):
    d = d.sort_values('date').reset_index(drop=True)
    d['d_etc'] = d.etc - d.etc.shift(1).fillna(d.etc)
    d['t7'] = d.etc.rolling(7, min_periods=1).mean()
    return d

def tgt(y, h):
    n = len(y); t = np.full(n, np.nan)
    if h == 'week':
        for i in range(n-7): t[i] = y[i+1:i+8].sum()
    else: t[:n-h] = y[h:]
    return t

def smooth_clim(Es, w):
    C = np.mean(Es, axis=0); n = len(C)
    return np.array([C[max(0,a-w):a+w+1].mean() for a in range(n)])

def clim_target(C, h):
    n = len(C); t = np.full(n, np.nan)
    if h == 'week':
        for i in range(n-7): t[i] = C[i+1:i+8].sum()
    else: t[:n-h] = C[h:]
    return t

def lgbm(p_over=None, rounds=200):
    p = dict(objective='regression_l2', learning_rate=0.05, num_leaves=7, min_data_in_leaf=5, feature_fraction=0.9,
             verbosity=-1, num_threads=1, seed=SEED, deterministic=True, force_row_wise=True)
    if p_over: p.update(p_over)
    return p, rounds

def stage_of(age, crop):
    return int(np.searchsorted(np.cumsum(STAGES[crop])[:-1], age, side='right'))

def build_rows(S, locs, seasons, s, h, w=3):
    """training/test design matrices with clim features, past-only clim from seasons < s per location"""
    sc = 7 if h == 'week' else 1
    out = {}
    for l in locs:
        Es = [S[(l,x)].etc.values for x in seasons if x < s]
        C = smooth_clim(Es, w); ct = clim_target(C, h)
        out[l] = (C, ct)
    return out

def run_crop(crop, w=3):
    df = arch[arch.crop == crop]
    locs = sorted(df.location.unique()); seasons = sorted(df.season.unique())
    S = {(l,x): prep(df[(df.location==l)&(df.season==x)]) for l in locs for x in seasons}
    base = {h: pd.read_csv(f'{BE}/out/broad_{crop}_{"week" if h=="week" else "h"+str(h)}_predictions.csv') for h in HS}
    new = {h: [] for h in HS}
    for s in seasons[1:]:
        for h in HS:
            sc = 7 if h == 'week' else 1
            cl = build_rows(S, locs, seasons, s, h, w)
            has_loso = s != seasons[1]
            if has_loso:
                Xtr, ytr, a_tr, b_tr = [], [], [], []
                for l in locs:
                    for x in seasons:
                        if x >= s: continue
                        Cx = smooth_clim([S[(l,y)].etc.values for y in seasons if y < s and y != x], w); ctx = clim_target(Cx, h)
                        d = S[(l,x)]; t = tgt(d.etc.values, h); ok = ~np.isnan(t)
                        Xtr.append(np.column_stack([d[F].values, Cx, ctx, ctx - Cx*sc])[ok]); ytr.append((t - ctx)[ok])
                        a_tr.append((d.etc.values - Cx)[ok] * sc); b_tr.append((t - ctx)[ok])
                Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr)
                a = np.concatenate(a_tr); b = np.concatenate(b_tr)
                rho = float((a*b).sum() / (a*a).sum())
                scx = StandardScaler().fit(Xtr); rm = Ridge(alpha=ALPHA).fit(scx.transform(Xtr), ytr)
                p, r = lgbm(); gm = lgb.train(p, lgb.Dataset(Xtr, ytr), r)
            for l in locs:
                C, ct = cl[l]; d = S[(l,s)]; t = tgt(d.etc.values, h); idx = np.where(~np.isnan(t))[0]
                X = np.column_stack([d[F].values, C, ct, ct - C*sc])[idx]
                nan = np.full(len(idx), np.nan)
                new[h].append(pd.DataFrame({'location': l, 'season': s, 'date': d.date.values[idx], 'clim_s3': ct[idx],
                    'damped': ct[idx] + rho*(d.etc.values[idx]-C[idx])*sc if has_loso else nan,
                    'ridge_clim': ct[idx] + rm.predict(scx.transform(X)) if has_loso else nan,
                    'lgbm_clim': ct[idx] + gm.predict(X) if has_loso else nan, 'rho': rho if has_loso else np.nan}))
    P = {}
    for h in HS:
        n = pd.concat(new[h]); b = base[h].copy()
        b['date'] = pd.to_datetime(b.date); n['date'] = pd.to_datetime(n.date)
        P[h] = b.merge(n, on=['location','season','date'], how='inner')
        assert len(P[h]) == len(b), (crop, h, len(P[h]), len(b))
    return P, S, locs, seasons

def season_diffs(o, m, ref):
    g = o.assign(dd=(o[m]-o.y_true).abs()-(o[ref]-o.y_true).abs()).groupby('season').dd.mean()
    return g

def signflip_p(d):
    d = np.asarray(d); n = len(d); obs = abs(d.mean())
    flips = np.array(list(itertools.product([-1,1], repeat=n)))
    return float((np.abs((flips*d).mean(axis=1)) >= obs - 1e-12).mean())

def boot_ci(d, B=10000, seed=SEED):
    rng = np.random.default_rng(seed); d = np.asarray(d)
    mb = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    return [float(np.percentile(mb,2.5)), float(np.percentile(mb,97.5))]

def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min((m-r)*ps[i], 1.0)); adj[i] = run
    return adj

def main(w=3):
    rows = []; maes = []; PP = {}
    for crop in ['wheat','rice']:
        P, S, locs, seasons = run_crop(crop, w); PP[crop] = P
        first = seasons[1]
        for h in HS:
            o = P[h]; o = o[o.season > first]; task = f'h{h}' if h != 'week' else 'week'
            for k in ['persistence','clim_s3','damped','ridge_clim','lgbm_clim','lgbm_residual','ridge_residual']:
                maes.append({'crop':crop,'task':task,'window':w,'model':k,'MAE':float((o[k]-o.y_true).abs().mean())})
            strong = ['persistence','clim_s3','damped','ridge_clim']
            mm = {k: float((o[k]-o.y_true).abs().mean()) for k in strong}
            best = min(mm, key=mm.get)
            prespec = 'damped' if h == 1 else 'clim_s3'
            comps = [('lgbm_residual', best, 'post_hoc_best'), ('lgbm_residual', prespec, 'prespecified'),
                     ('lgbm_residual', 'ridge_residual', 'vs_ridge'), ('lgbm_residual', 'persistence', 'vs_persistence'),
                     ('ridge_residual', prespec, 'prespecified')]
            for m, ref, kind in comps:
                d = season_diffs(o, m, ref)
                rows.append({'crop':crop,'task':task,'window':w,'kind':kind,'model':m,'ref':ref,
                             'ref_MAE':float((o[ref]-o.y_true).abs().mean()),'model_MAE':float((o[m]-o.y_true).abs().mean()),
                             'mean_season_diff':float(d.mean()),'wins':int((d<0).sum()),'n_seasons':len(d),
                             'p_signflip':signflip_p(d.values)})
    T = pd.DataFrame(rows)
    T.to_csv(f'{OUT}/round2_season_tests_w{w}.csv', index=False)
    pd.DataFrame(maes).to_csv(f'{OUT}/round2_mae_w{w}.csv', index=False)
    import pickle; pickle.dump(PP, open(f'{WORK_DIR}/val_preds_r2_w{w}.pkl','wb'))
    conf = T[(T.task=='h1') & (((T.kind=='prespecified')&(T.model=='lgbm_residual'))|(T.kind=='vs_ridge'))].copy()
    conf['p_holm_4'] = holm(conf.p_signflip.values)
    print('WINDOW', w); print(conf[['crop','kind','ref','ref_MAE','model_MAE','wins','n_seasons','p_signflip','p_holm_4']].round(4).to_string(index=False))
    print(T[(T.kind=='prespecified')&(T.model=='lgbm_residual')][['crop','task','ref','ref_MAE','model_MAE','wins','p_signflip']].round(4).to_string(index=False))
    return T

if __name__ == '__main__':
    for w in (3, 7):
        main(w)
