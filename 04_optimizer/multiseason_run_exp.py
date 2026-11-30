import sys, os, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wo3, wo2
LOCS = ['central', 'east', 'north', 'south']
SEAS = {'wheat': range(2016, 2025), 'rice': range(2017, 2026)}
SCEN = [('none', 0, 0, True), ('cut40x20_surprise', 0.4, 20, False), ('cut40x45_surprise', 0.4, 45, False)]
METH = [('by_area', 'area', None, 0), ('by_demand', 'demand', None, 0), ('LP_clim', 'mpc', 'clim', 10),
        ('LP_svr', 'mpc', 'svr', 10), ('LP_oracle', 'mpc', 'oracle', 10)]
for case in ['wheat', 'rice']:
    for season in SEAS[case]:
        for loc in LOCS:
            fn = f'out/ms_{case}_{season}_{loc}.csv'
            if os.path.exists(fn): continue
            wo3.set_base(case, loc, season)
            d = wo2.make_design(season * 10 + LOCS.index(loc), case=case); rows = []
            for q in (0.5, 0.65, 0.8):
                for sc, cut, cl, known in SCEN:
                    for C in (0, 3, 14):
                        for m, pol, info, H in METH:
                            r = wo2.simulate(d, pol, info, H, C, q, 'flat', cut, 70, cl, known=known)
                            rows.append(dict(case=case, season=season, location=loc, supply=q, scenario=sc, C_days=C, method=m, **r))
            pd.DataFrame(rows).to_csv(fn + '.tmp', index=False); os.replace(fn + '.tmp', fn); print('done', fn, flush=True)
print('ALL DONE', flush=True)
