# Run order: python3 run_exp.py (needs wo2.py from 04_optimizer, archive_daily.parquet, svr_*_h1_preds.csv), then python3 analyze_ms.py
import pandas as pd, numpy as np, glob, sys
R = pd.concat([pd.read_csv(f) for f in glob.glob('out/ms_*.csv')]); R.to_csv('multiseason_all_results.csv', index=False)
rng = np.random.default_rng(1)
key = ['case', 'season', 'location', 'supply', 'scenario', 'C_days']
def boot(x, n=2000):
    g = x.groupby(['season', 'location']).d.mean().values   # one number per weather set
    bs = [rng.choice(g, len(g)).mean() for _ in range(n)]
    return g.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(g)
out = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)
for case, met in [('wheat', 'yield_idx'), ('rice', 'sat')]:
    df = R[R.case == case]
    P(f'===== {case.upper()} metric={met} (x100), weather sets={df.groupby(["season","location"]).ngroups}, conditions per method={len(df)//df.method.nunique()}')
    P(df.pivot_table(index='supply', columns='method', values=met).mul(100).round(1).to_string())
    P('weakest zone (min_zone x100):'); P(df.pivot_table(index='supply', columns='method', values='min_zone').mul(100).round(1).to_string())
    P('service days (%) :'); P(df.pivot_table(index='supply', columns='method', values='service').mul(100).round(1).to_string())
    w = df.pivot_table(index=key, columns='method', values=met).reset_index()
    w['best_simple'] = w[['by_area', 'by_demand']].max(axis=1)
    # best simple at ANY tank size within the same weather set / supply / scenario
    anyt = w.groupby(['case', 'season', 'location', 'supply', 'scenario']).best_simple.transform('max'); w['best_simple_anytank'] = anyt
    def cmp(a, b, label):
        d = (w[a] - w[b]) * 100; t = w.assign(d=d)
        m, lo, hi, n = boot(t)
        P(f'{label}: mean {d.mean():+.2f} pts; CI over {n} weather sets [{lo:+.2f},{hi:+.2f}]; win {(d>0.2).sum()} tie {(d.abs()<=0.2).sum()} loss {(d<-0.2).sum()} of {len(d)}')
        P('   by supply:', t.groupby('supply').d.mean().round(2).to_dict(), '| by tank:', t.groupby('C_days').d.mean().round(2).to_dict())
    cmp('LP_clim', 'best_simple', 'LP (no ML) minus best simple rule, same tank')
    cmp('LP_svr', 'best_simple', 'LP + SVR minus best simple rule, same tank')
    cmp('LP_svr', 'LP_clim', 'ML VALUE: LP+SVR minus LP+climatology')
    cmp('LP_oracle', 'LP_svr', 'perfect forecast minus SVR (room left for forecasting)')
    cmp('LP_svr', 'best_simple_anytank', 'LP + SVR minus best simple rule at ANY tank size')
    t = w.assign(d=(w.LP_svr - w.best_simple) * 100); t2 = t[t.supply <= 0.65]
    P('LP+SVR vs best simple, hard scarcity only (supply 50/65%):', 'mean %+.2f' % t2.d.mean())
    tank = df[df.method == 'LP_svr'].pivot_table(index=['season', 'location', 'supply', 'scenario'], columns='C_days', values=met)
    P('tank value (LP+SVR): C3-C0 %+.2f, C14-C0 %+.2f' % (((tank[3] - tank[0]) * 100).mean(), ((tank[14] - tank[0]) * 100).mean()))
open('multiseason_summary.txt', 'w').write('\n'.join(out))
