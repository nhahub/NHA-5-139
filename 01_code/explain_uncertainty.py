#!/usr/bin/env python3
"""WATER OS: next-day (h1) model explanation (TreeSHAP) + uncertainty intervals
(quantile LightGBM + split-conformal, CQR), evaluated per season, per crop.

Protocol identical to broad_eval.py v2 (frozen at season start, pooled past-season
training across the 4 locations, no within-season refit, same features / hyperparameters
/ seed). Leakage rules:
- Models for test season s train only on seasons < s.
- Conformal calibration scores for test season s come from season s-1 predicted by
  models trained only on seasons < s-1 (out-of-sample calibration). Exception: the
  first tested season has no earlier calibration season, so its calibration is
  in-sample on season 1 (flagged in output).
SHAP pitfall handling: gridded weather features are correlated, so we report feature
RANKS with season-level spread, not causal claims.
"""
import json, os
import numpy as np, pandas as pd, lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 20261124
COVER = 0.80
A_LO, A_HI = (1 - COVER) / 2, 1 - (1 - COVER) / 2
W = ['temperature_c', 'tmax_c', 'tmin_c', 'humidity_pct', 'rainfall_mm',
     'wind_speed_m_s', 'solar_radiation_mj_m2_day']
F = W + ['age', 'etc', 'd_etc', 't7']
NICE = {'temperature_c': 'Mean temperature', 'tmax_c': 'Max temperature',
        'tmin_c': 'Min temperature', 'humidity_pct': 'Humidity',
        'rainfall_mm': 'Rainfall', 'wind_speed_m_s': 'Wind speed',
        'solar_radiation_mj_m2_day': 'Solar radiation', 'age': 'Crop age (day of season)',
        'etc': "Today's ETc (persistence base)", 'd_etc': "Today's ETc change vs yesterday",
        't7': 'Trailing 7-day mean ETc'}

def prep(d):
    d = d.sort_values('date').reset_index(drop=True)
    d['etc_lag1'] = d.etc.shift(1).fillna(d.etc)
    d['d_etc'] = d.etc - d.etc_lag1
    d['t7'] = d.etc.rolling(7, min_periods=1).mean()
    return d

def targets(d, h=1):
    y = d.etc.values; n = len(d); t = np.full(n, np.nan)
    t[:n - h] = y[h:]
    return t

def train_l2(Xtr, rtr):
    p = dict(objective='regression_l2', learning_rate=0.05, num_leaves=7, min_data_in_leaf=5,
             feature_fraction=0.9, verbosity=-1, num_threads=1, seed=SEED,
             deterministic=True, force_row_wise=True)
    return lgb.train(p, lgb.Dataset(Xtr, rtr), 200)

def train_q(Xtr, rtr, alpha):
    p = dict(objective='quantile', alpha=alpha, learning_rate=0.05, num_leaves=7,
             min_data_in_leaf=5, feature_fraction=0.9, verbosity=-1, num_threads=1,
             seed=SEED, deterministic=True, force_row_wise=True)
    return lgb.train(p, lgb.Dataset(Xtr, rtr), 200)

def build_xy(past_series, h=1):
    Xtr, rtr = [], []
    for d in past_series:
        t = targets(d, h)
        ok = ~np.isnan(t)
        Xtr.append(d[F].values[ok]); rtr.append((t - d.etc.values)[ok])
    return np.vstack(Xtr), np.concatenate(rtr)

def run_crop(df, crop, outdir, rng):
    locs = sorted(df.location.unique())
    seasons = sorted(df.season.unique())
    series = {(l, s): prep(df[(df.location == l) & (df.season == s)]) for l in locs for s in seasons}
    day_rows, shap_rows, bees = [], [], []
    for si, s in enumerate(seasons[1:]):
        past = [series[(l, x)] for l in locs for x in seasons if x < s]
        Xtr, rtr = build_xy(past)
        m_l2 = train_l2(Xtr, rtr)
        q_lo = train_q(Xtr, rtr, A_LO); q_hi = train_q(Xtr, rtr, A_HI)
        calib_s = seasons[si]
        in_sample_calib = (si == 0)
        if in_sample_calib:
            qc_lo, qc_hi, calib_series_src = q_lo, q_hi, [series[(l, calib_s)] for l in locs]
        else:
            past_c = [series[(l, x)] for l in locs for x in seasons if x < calib_s]
            Xc, rc = build_xy(past_c)
            qc_lo = train_q(Xc, rc, A_LO); qc_hi = train_q(Xc, rc, A_HI)
            calib_series_src = [series[(l, calib_s)] for l in locs]
        E = []
        for d in calib_series_src:
            t = targets(d); ok = ~np.isnan(t)
            x = d[F].values[ok]; y = t[ok]; base = d.etc.values[ok]
            lo = base + qc_lo.predict(x); hi = base + qc_hi.predict(x)
            E.append(np.maximum(lo - y, y - hi))
        E = np.concatenate(E)
        ncal = len(E)
        qhat = float(np.quantile(E, min(np.ceil((ncal + 1) * COVER) / ncal, 1.0)))
        for l in locs:
            d = series[(l, s)]
            t = targets(d); ok = ~np.isnan(t)
            idx = np.where(ok)[0]
            x = d[F].values[idx]; y = t[idx]; base = d.etc.values[idx]
            pred = base + m_l2.predict(x)
            rlo = base + q_lo.predict(x); rhi = base + q_hi.predict(x)
            clo, chi = rlo - qhat, rhi + qhat
            contrib = m_l2.predict(x, pred_contrib=True)
            day_rows.append(pd.DataFrame({
                'location': l, 'season': s, 'date': d.date.values[idx], 'age': d.age.values[idx],
                'y_true': y, 'pred_lgbm': pred, 'raw_lo': rlo, 'raw_hi': rhi,
                'cqr_lo': clo, 'cqr_hi': chi, 'qhat': qhat, 'in_sample_calib': in_sample_calib}))
            shap_rows.append(pd.DataFrame([{
                'season': s, 'location': l,
                **{f: np.abs(contrib[:, j]).mean() for j, f in enumerate(F)},
                **{f'sign_{f}': contrib[:, j].mean() for j, f in enumerate(F)}}]))
            take = rng.choice(len(idx), size=min(400, len(idx)), replace=False)
            for j, f in enumerate(F):
                bees.append(pd.DataFrame({'crop': crop, 'season': s, 'feature': f,
                                          'fval': x[take, j], 'shap': contrib[take, j]}))
    days = pd.concat(day_rows, ignore_index=True)
    shap_season = pd.concat(shap_rows, ignore_index=True)
    bees = pd.concat(bees, ignore_index=True)
    return days, shap_season, bees

def coverage_tables(days):
    rows = []
    for (season,), g in days.groupby(['season']):
        y = g.y_true.values
        rows.append({'season': int(season), 'n_days': len(g),
                     'raw_coverage': float(((y >= g.raw_lo) & (y <= g.raw_hi)).mean()),
                     'cqr_coverage': float(((y >= g.cqr_lo) & (y <= g.cqr_hi)).mean()),
                     'raw_width': float((g.raw_hi - g.raw_lo).mean()),
                     'cqr_width': float((g.cqr_hi - g.cqr_lo).mean()),
                     'mae_lgbm': float((g.pred_lgbm - y).abs().mean()),
                     'in_sample_calib': bool(g.in_sample_calib.iloc[0])})
    return pd.DataFrame(rows)

def main():
    DATA_DIR = os.environ.get('WATEROS_DATA_DIR', 'data')
    WORK_DIR = os.environ.get('WATEROS_WORK_DIR', 'work')
    outdir = f'{WORK_DIR}/explain_out'
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    df = pd.read_parquet(f'{DATA_DIR}/archive_daily.parquet')
    report = {'protocol': dict(
        horizon=1, coverage_target=COVER, seed=SEED,
        design='same as broad_eval v2: frozen-at-season-start, pooled past seasons, 4 locations, no within-season refit',
        shap='LightGBM built-in TreeSHAP (pred_contrib) on residual model; residual space mm/day; ranks with season spread, not causal',
        cqr='quantile LightGBM (0.10/0.90) + split-conformal; calibration on season s-1 with models trained without s-1 (out-of-sample); first tested season in-sample, flagged'),
        'crops': {}}
    cov_all, shap_all = {}, {}
    for crop in ['wheat', 'rice']:
        days, shap_season, bees = run_crop(df[df.crop == crop].copy(), crop, outdir, rng)
        days.to_csv(f'{outdir}/{crop}_h1_interval_predictions.csv', index=False)
        shap_season.to_csv(f'{outdir}/{crop}_shap_by_season.csv', index=False)
        bees.to_csv(f'{outdir}/{crop}_shap_beeswarm_sample.csv', index=False)
        cov = coverage_tables(days)
        cov.to_csv(f'{outdir}/{crop}_coverage_by_season.csv', index=False)
        cov_all[crop] = cov; shap_all[crop] = shap_season
        imp = shap_season[F]
        order = imp.mean().sort_values(ascending=False).index.tolist()
        ranks = imp.rank(axis=1, ascending=False)
        report['crops'][crop] = {
            'shap_importance': [{'feature': f,
                                 'mean_abs_shap_mm_day': round(float(imp[f].mean()), 4),
                                 'season_std': round(float(imp[f].std()), 4),
                                 'mean_rank': round(float(ranks[f].mean()), 2),
                                 'rank_min': int(ranks[f].min()), 'rank_max': int(ranks[f].max()),
                                 'mean_signed': round(float(shap_season[f'sign_{f}'].mean()), 4)}
                                for f in order],
            'coverage': {
                'target': COVER,
                'raw_overall': float(((days.y_true >= days.raw_lo) & (days.y_true <= days.raw_hi)).mean()),
                'cqr_overall': float(((days.y_true >= days.cqr_lo) & (days.y_true <= days.cqr_hi)).mean()),
                'cqr_by_season_min': float(cov.cqr_coverage.min()),
                'cqr_by_season_max': float(cov.cqr_coverage.max()),
                'raw_width_mean': float((days.raw_hi - days.raw_lo).mean()),
                'cqr_width_mean': float((days.cqr_hi - days.cqr_lo).mean()),
                'mae_lgbm_check': float((days.pred_lgbm - days.y_true).abs().mean()),
                'n_days': int(len(days))}}
        print(crop, 'done', flush=True)
    json.dump(report, open(f'{outdir}/explain_uncertainty_report.json', 'w'), indent=1)
    return report, cov_all, shap_all

if __name__ == '__main__':
    report, cov_all, shap_all = main()
    for crop in ['wheat', 'rice']:
        c = report['crops'][crop]['coverage']
        print(crop, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in c.items()}))
        print(cov_all[crop].round(3).to_string(index=False))
