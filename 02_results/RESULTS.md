# WATER OS: ETc forecast model comparison, results summary (25 Nov 2026)

Exploratory, retrospective, NOT operational skill. Target = formula-computed ETc (Kc x ET0), not measured irrigation need. Data = NASA POWER reanalysis, 4 points sharing about 3 temperature cells, 9 test seasons per crop in the validity rounds (see README_VALIDITY.md for the season split). Nothing here uses allocation, new data, or any model beyond those listed.

## 1. Primary results (forward-chained SVR, RF, and the earlier models), MAE
Day 1 is mm/day, weekly is mm per 7-day total (sum of days t+1 to t+7); sizes are not comparable across horizons. Same rows for every model, 9 test seasons. Lower is better. Rankings are per crop and per horizon only.

| Model (fitted form) | Wheat day 1 | Rice day 1 | Wheat week | Rice week |
|---|---|---|---|---|
| SVR RBF, persistence/climatology residual, forward-chained tuning (primary) | 0.3048 | 0.3959 | 1.6197 | 2.0363 |
| Random Forest, same residual forms, forward-chained tuning | 0.3173 | 0.4221 | 1.7210 | 2.1931 |
| SVR, leave-one-past-season-out tuning (earlier protocol, sensitivity) | 0.3023 | 0.3947 | 1.5814 | 2.0622 |
| LightGBM, residual on persistence | 0.3144 | 0.4220 | 1.7781 | 2.4022 |
| LightGBM, residual on climatology | 0.3287 | 0.4274 | 1.7138 | 2.1728 |
| Ridge with climatology features | 0.3271 | 0.4282 | 1.7455 | 2.0999 |
| Ridge, residual on persistence | 0.3372 | 0.4357 | 2.0205 | 2.5238 |
| Damped climatology anomaly (rule, no ML) | 0.3275 | 0.4439 | 1.7489 | 2.2223 |
| Persistence (today = tomorrow, rule) | 0.3671 | 0.4990 | 2.7245 | 3.8349 |
| Smoothed seasonal climatology (rule) | 0.3979 | 0.5297 | 1.9185 | 2.3382 |

Fitted-form notes: "residual on persistence" predicts tomorrow's change from today's ETc; "residual on climatology" predicts the anomaly from a leave-one-season-out smoothed climatology; "with climatology features" is a linear model on those features. The first 2 test seasons of each crop for the forward runs: the first season uses the declared default settings (no valid forward inner fold); later seasons are tuned.

## 2. SVR forward-chained vs the closest models (9 seasons, unadjusted exact sign-flip p; smallest possible p = 0.0039)
| Cell | SVR forward vs | Gain | 95% interval over 9 seasons | Seasons won | Unadjusted p |
|---|---|---|---|---|---|
| wheat h1 | damped | 6.9% | 3.7 to 10.1% | 8/9 | 0.008 |
| wheat h1 | ridge_clim | 6.8% | 3.7 to 9.9% | 9/9 | 0.004 |
| wheat h1 | lgbm_residual | 3.0% | 0.2 to 5.9% | 7/9 | 0.035 |
| wheat h1 | lgbm_clim | 7.3% | 3.6 to 11.0% | 8/9 | 0.008 |
| wheat week | damped | 7.4% | 0.1 to 14.7% | 8/9 | 0.027 |
| wheat week | ridge_clim | 7.2% | 0.6 to 13.8% | 7/9 | 0.016 |
| wheat week | lgbm_residual | 8.9% | 4.5 to 13.3% | 9/9 | 0.004 |
| wheat week | lgbm_clim | 5.5% | 1.1 to 9.9% | 8/9 | 0.020 |
| rice h1 | damped | 10.8% | 7.3 to 14.3% | 9/9 | 0.004 |
| rice h1 | ridge_clim | 7.6% | 0.4 to 14.7% | 9/9 | 0.004 |
| rice h1 | lgbm_residual | 6.2% | 3.3 to 9.1% | 9/9 | 0.004 |
| rice h1 | lgbm_clim | 7.4% | 3.9 to 10.8% | 9/9 | 0.004 |
| rice week | damped | 8.4% | 1.9 to 14.8% | 8/9 | 0.020 |
| rice week | ridge_clim | 3.0% | -2.0 to 8.0% | 7/9 | 0.211 |
| rice week | lgbm_residual | 15.2% | 9.4 to 21.1% | 9/9 | 0.004 |
| rice week | lgbm_clim | 6.3% | 2.5 to 10.1% | 8/9 | 0.012 |

Not settled: rice weekly SVR vs ridge_clim (3.0%, interval includes zero, 7/9, p 0.21). A gap of about 1 to 3% is not equivalence and a non-significant result is not "no effect". The earlier leave-one-past-season-out SVR gave slightly different numbers (table 1 row 3), both are reported and the better of the two must not be picked.

## 3. Random Forest
RF is about the same as LightGBM in every cell (wheat day 1 0.9% worse, rice day 1 tie, weekly 0.4 to 0.9% worse than LightGBM-on-climatology) and worse than SVR (4.1% wheat day 1, 6.6% rice day 1, 6.3% wheat week, 7.7% rice week; RF won 0/9, 0/9, 2/9, 1/9 seasons). RF vs ridge_clim: wheat day 1 3.0% better (7/9, interval -0.8 to 6.8, p 0.11, not settled); rice day 1 1.4% (tie); wheat week 1.4% (tie); rice week 4.4% worse (2/9, p 0.17, not settled). Details: out/rffwd_tests.csv (columns labelled rf_), out/rffwd_mae.csv.

## 4. Extra diagnostics from existing predictions (no new fitting)
| Cell | Model | MAE | RMSE | Bias | 95th pct abs error | MAE excl. first 2 test seasons |
|---|---|---|---|---|---|---|
| wheat h1 | svr | 0.3048 | 0.4646 | +0.0121 | 1.0120 | 0.3042 |
| wheat h1 | rf | 0.3173 | 0.4840 | +0.0257 | 1.0624 | 0.3157 |
| wheat h1 | lgbm_best | 0.3144 | 0.4767 | +0.0231 | 1.0313 | 0.3129 |
| wheat h1 | ridge_clim | 0.3271 | 0.4980 | +0.0261 | 1.0682 | 0.3275 |
| wheat week | svr | 1.6197 | 2.3641 | +0.1026 | 5.1270 | 1.5661 |
| wheat week | rf | 1.7210 | 2.4854 | +0.2316 | 5.3263 | 1.6448 |
| wheat week | lgbm_best | 1.7138 | 2.4760 | +0.2369 | 5.3061 | 1.6266 |
| wheat week | ridge_clim | 1.7455 | 2.4452 | +0.2599 | 5.1365 | 1.6690 |
| rice h1 | svr | 0.3959 | 0.5686 | -0.0186 | 1.0928 | 0.4031 |
| rice h1 | rf | 0.4221 | 0.6024 | -0.0038 | 1.2195 | 0.4298 |
| rice h1 | lgbm_best | 0.4220 | 0.5997 | -0.0039 | 1.2065 | 0.4335 |
| rice h1 | ridge_clim | 0.4282 | 0.6445 | -0.0117 | 1.1718 | 0.4190 |
| rice week | svr | 2.0363 | 2.7792 | -0.3003 | 5.7813 | 2.0143 |
| rice week | rf | 2.1931 | 3.0090 | -0.2481 | 6.3039 | 2.1748 |
| rice week | lgbm_best | 2.1728 | 2.9883 | -0.2573 | 6.3046 | 2.1507 |
| rice week | ridge_clim | 2.0999 | 2.8635 | -0.2001 | 6.0498 | 2.0693 |

SVR also has the lowest RMSE in every cell, so the ordering does not rest on MAE alone. Rice weekly: every model under-forecasts; SVR bias is -0.30 mm/week, the largest of the four shown, which matters for a water budget. Source: out/extra_rmse_bias.csv.

## 5. What the results support and what they do not
May: in this retrospective formula-ETc test, SVR had the lowest MAE and RMSE in all four crop and horizon cells, with day-1 wins against LightGBM in 7/9 wheat seasons and 9/9 rice seasons, plus 9/9 wins against ridge_clim in both crops; its rice weekly lead was weaker and not settled. The day-1 gain of ML over persistence (14 to 15%) is real at h1 and not a Kc artifact there, but is secondary to the comparison with damped and ridge_clim.
May not: coverage guarantees or conditional coverage; that the nonlinear kernel explains SVR; operational skill, real irrigation need, or spatial generalization (4 points, 1 reanalysis product); SVR skill at h2 to h7 or SVR intervals; a decision-relevant gain (absolute gains are small: wheat day 1 about 0.022 mm/day, about 0.9% of need, rice about 0.4%, wheat weekly about 0.7%); the blanket statement "ML beats climatology": for rice weekly, LightGBM-residual (2.402) and ridge-residual (2.524) are worse than climatology (2.338). Round-2 and round-3 sentences such as "no gain after day 1", "weekly tie" and "ridge_clim matches LightGBM" apply to the LightGBM and Ridge families only; SVR is 5 to 7% better on wheat weekly.

## 9. Files
README_FINAL.md (this file); README_VALIDITY.md (round 1 and 2), README_ROUND3.md (round 3), README_SVR.md and README_SVR_FWD.md, README_RF.md; code: validity_svr.py, validity_svr_fwd.py, validity_rf_fwd.py, svr_analysis*.py, rf_analysis_fwd.py, run_*.sh, validity_round3.py and earlier; out/: svr_* (earlier protocol), svrfwd_* (forward), rffwd_* (RF), extra_rmse_bias.csv, round-3 tables. The round-2 prediction pickle used by the analysis scripts is val_preds_r2_w3.pkl.
