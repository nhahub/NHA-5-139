"""Multi-season, harder-scarcity test. Reuses wo2 (optimizer + simulator) unchanged.
Per (crop, season, location): real archive ETc replaces the single-season ETc; forecasts are
SVR (past-season-only, from the validity runs) or climatology of PAST seasons only (no peeking).
Zone soil/area/stage parameters are the same declared scenario values as before."""
import numpy as np, pandas as pd, os, sys
os.environ.setdefault('WO_DATA', '/tmp/run/wateros_endtoend/data')
import wo2
D = os.environ.get('WATEROS_DATA_DIR', '/tmp/full/data'); P = os.environ.get('SVR_PRED_DIR', '/tmp/proj/data')
ARCH = pd.read_parquet(f'{D}/archive_daily.parquet')
def _tmpl(case):
    f = pd.read_parquet(wo2.DATA + 'zone_daily_forcing.parquet'); f = f[f.case_id == case]
    zs = pd.read_csv(wo2.DATA + 'zones.csv'); zs = zs[zs.case_id == case].set_index('zone_id')
    return {z: (g.sort_values('days_since_planting'), zs.loc[z, 'area_ha']) for z, g in f.groupby('zone_id')}
TM = {c: _tmpl(c) for c in ('wheat', 'rice')}
PRED = {}
for c in ('wheat', 'rice'):
    p = pd.read_csv(f'{P}/svr_{c}_h1_preds.csv'); p['date'] = pd.to_datetime(p.date); PRED[c] = p
def series(case, loc, season):
    a = ARCH[(ARCH.crop == case) & (ARCH.location == loc)]
    cur = a[a.season == season].sort_values('age'); etc = cur.etc.values
    past = a[a.season < season].pivot(index='age', columns='season', values='etc').sort_index()
    clim = past.mean(axis=1).reindex(cur.age).values
    p = PRED[case]; p = p[(p.location == loc) & (p.season == season)].copy()
    tgt = p.date + pd.Timedelta(days=1); s = pd.Series(p.svr.values, index=tgt)
    ratio = np.ones(len(cur))
    for i, d in enumerate(cur.date):
        if d in s.index: ratio[i] = s[d] / etc[i]
    return etc, clim, ratio
def set_base(case, loc, season):
    etc, clim, ratio = series(case, loc, season); out = {}
    for z, (g, area) in TM[case].items():
        n = len(g); assert n == len(etc), (n, len(etc))
        out[z] = dict(etc=etc, stage=g.growth_stage.values, taw=g.TAW_mm.values, p=g.p_adjusted.values,
                      ratio=ratio, norm=clim, area=area)
    wo2._BASE[case] = out; wo2.E90[case] = (0.0, 0.0)
