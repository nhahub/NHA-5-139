# 01_code: how to run

Layout expected (this is how the Drive folder is laid out):

    01_Core_Project/
      01_code/     scripts and notebooks
      data/        archive_daily.parquet (input)
      work/        created on first run (outputs)

Every notebook has a Setup cell. It sets `BASE_DIR` (Drive folder on Colab, otherwise the parent of `01_code`) and creates `DATA_DIR` and `WORK_DIR`. Open a notebook from `01_code` and run all cells. The scripts do the same through two optional environment variables, `WATEROS_DATA_DIR` (default `data`) and `WATEROS_WORK_DIR` (default `work`), and are run from inside `01_code`.

## Run order

Each step needs the output of the earlier ones.

| # | Notebook / script | Needs | Writes | Time (1 CPU core) |
|---|---|---|---|---|
| 1 | broad_eval | data/archive_daily.parquet | data/out | 1 min |
| 2 | explain_uncertainty | data | work/explain_out | 10 s |
| 3 | validity_phase_round1 | data/out | work/val_out, work/val_preds.pkl | 20 s |
| 4 | validity_phase | data/out | work/val_out, work/val_preds_r2_w3.pkl | 30 s |
| 5 | validity_svr | validity_phase | work/val_out | 14 min |
| 6 | validity_rf_fwd | validity_phase | work/val_out | 5 min |
| 7 | validity_svr_fwd | validity_phase | work/val_out | 11 min |
| 8 | validity_part2 | steps 2, 3 | work/val_out | 1 min |
| 9 | validity_part3_intervals | steps 2, 3 | work/val_out | 10 s |
| 10 | validity_round3 | steps 2, 4 | work/val_out | 10 s |
| 11 to 15 | svr_analysis, svr_analysis_fwd, rf_analysis_fwd, svr_control_l1, svr_control_poly | steps 4 to 7 | work/val_out | 10 s each |

`run_svr.sh`, `run_rf_fwd.sh` and `run_svr_fwd.sh` loop the matching script over crops and tasks.

`data_build/build_archive.py` rebuilds `archive_daily.parquet` from the NASA POWER files; it is only needed if the parquet is missing.

Tables in `work/` match `02_results/tables`. The only column that changes between runs is `secs` (timing) in the `*_chosen.csv` files.
