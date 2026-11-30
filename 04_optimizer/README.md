# 04_optimizer

Seven standalone notebooks, one per optimizer experiment (rolling-horizon LP on wheat and rice, robust variant, fairness weight, MILP rotation, DP check, stochastic programming), the result tables they read, and a 9-slide optimizer section.

Each notebook runs on its own. The saved-result sections read the CSV files in this folder. The live re-run cells also need the project input files (zone_daily_forcing.parquet, zones.csv, and the two *_zone_demand_forecast.parquet files), which are not in this folder. Mount the project Drive or upload them next to the notebook.

All results are simulated relative yield on one weather season with declared assumptions. They are not real tons or real savings.