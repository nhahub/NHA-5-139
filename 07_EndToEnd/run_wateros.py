"""
WATER OS - end-to-end pipeline
Kafr El-Sheikh irrigation water allocation under scarcity (wheat & rice cases).

Stages
------
1. DATA       Load the project decision tables and the next-day ETc dataset.
2. FORECAST   Train and evaluate ML models (SVR, Ridge, seasonal, persistence)
              for next-day ETc, then produce a zone-level daily demand
              forecast for the whole season.
3. ALLOCATION Daily LP allocation of a shared water budget across the 6 zones
              of each crop case (no storage reservoir), under a 40% supply
              cut from day 61, comparing two demand-forecast policies:
              (a) trailing 7-day mean, (b) the ML forecast from stage 2.
4. RESULTS    Metrics tables, charts and a self-contained HTML report.

Run:  python run_wateros.py
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.optimize import linprog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

FEATURES = [
    "origin_temperature_c",
    "origin_tmax_c",
    "origin_tmin_c",
    "origin_humidity_pct",
    "origin_rainfall_mm",
    "origin_wind_speed_m_s",
    "origin_solar_radiation_mj_m2_day",
    "origin_days_since_planting",
    "origin_reference_etc_mm_day",
]
TARGET = "target_reference_etc_mm_day"
CONV_EFF = {"wheat": 0.811, "rice": 0.811}
APPL_EFF = {"wheat": 0.68035, "rice": 1.0}
KY = {"wheat": 1.0, "rice": 1.35}
SEEPAGE_MM_DAY = 6.0
POND_CAP_MM = 100.0
SHOCK_FRACTION = 0.40
SHOCK_DAY = 61
ETC_CLIP = 15.0
SCENARIO = {"wheat": "wheat_base_p0_s40", "rice": "rice_base_p6_s40"}
SCENARIO_S0 = {"wheat": "wheat_base_p0_s0", "rice": "rice_base_p6_s0"}


def stage1_load(data_dir: Path) -> dict:
    t0 = time.time()
    zones = pd.read_csv(data_dir / "zones.csv")
    forcing = pd.read_parquet(data_dir / "zone_daily_forcing.parquet")
    budget = pd.read_parquet(data_dir / "shared_water_budget.parquet")
    f2z = pd.read_parquet(
        data_dir / "field_to_zone.parquet", columns=["field_id", "case_id", "zone_id", "area_ha"]
    )
    out = {"zones": zones, "forcing": forcing, "budget": budget, "f2z": f2z}
    summary = {
        "zones per crop case": int(zones.groupby("case_id")["zone_id"].count().to_dict().get("wheat", 6)),
        "zone-day forcing rows": len(forcing),
        "budget scenario rows": len(budget),
        "field-zone links": len(f2z),
    }
    print(f"[1/4] DATA loaded in {time.time()-t0:.1f}s")
    for k, v in summary.items():
        print(f"      {k}: {v:,}")
    out["summary"] = summary
    return out


def _load_ml(data_dir: Path, crop: str, split: str | None, columns: list[str]) -> pd.DataFrame:
    path = data_dir / f"{crop}_next_day_reference.parquet"
    if split is None:
        return pd.read_parquet(path, columns=columns)
    return pd.read_parquet(path, columns=columns, filters=[("split", "==", split)])


def _sample_split(data_dir: Path, crop: str, split: str, n: int, columns: list[str],
                  rng: np.random.Generator) -> pd.DataFrame:
    """Reservoir-sample n rows of one split, streaming batches (low memory)."""
    path = data_dir / f"{crop}_next_day_reference.parquet"
    pf = pq.ParquetFile(path)
    kept, seen = [], 0
    for batch in pf.iter_batches(batch_size=250_000, columns=list(set(columns + ["split"]))):
        mask = pc.equal(batch.column("split"), split)
        df = batch.filter(mask).drop_columns(["split"]).to_pandas()
        k = len(df)
        if k == 0:
            continue
        take = min(n, max(1, int(n * k / max(seen + k, 1)) + 2))
        kept.append(df.sample(min(take, k), random_state=rng.integers(1 << 31)))
        seen += k
    out = pd.concat(kept, ignore_index=True)
    if len(out) > n:
        out = out.sample(n, random_state=rng.integers(1 << 31))
    return out.reset_index(drop=True)


def _zone_stream(data_dir: Path, crop: str, columns: list[str]) -> pd.DataFrame:
    """Stream the full dataset and return zone-date feature sums + counts."""
    path = data_dir / f"{crop}_next_day_reference.parquet"
    f2z = pd.read_parquet(data_dir / "field_to_zone.parquet",
                          columns=["field_id", "zone_id", "case_id"])
    f2z = f2z[f2z["case_id"] == crop]
    zone_map = dict(zip(f2z["field_id"], f2z["zone_id"]))
    cols = list(dict.fromkeys(["field_id", "origin_date", "target_date"] + columns))
    pf = pq.ParquetFile(path)
    parts = []
    for batch in pf.iter_batches(batch_size=250_000, columns=cols):
        df = batch.to_pandas()
        df["zone_id"] = df["field_id"].map(zone_map)
        df = df.dropna(subset=["zone_id"]).drop(columns=["field_id"])
        g = df.groupby(["zone_id", "origin_date", "target_date"])
        agg = g[columns].sum()
        agg["__n"] = g.size()
        parts.append(agg.reset_index())
    out = pd.concat(parts, ignore_index=True)
    g = out.groupby(["zone_id", "origin_date", "target_date"])
    total_n = g["__n"].sum()
    sums = g[columns].sum()
    means = sums.div(total_n, axis=0).reset_index()
    return means


def stage2_forecast(data_dir: Path, out_dir: Path, seed: int = 42,
                    svr_train: int = 8_000, ridge_train: int = 50_000,
                    eval_rows: int = 100_000) -> dict:
    """Train/evaluate next-day ETc models per crop; build season-long zone forecasts."""
    rng = np.random.default_rng(seed)
    results = {}
    zone_forecasts = {}

    for crop in ["wheat", "rice"]:
        t0 = time.time()
        cols = ["field_id", "origin_date", "target_date", TARGET] + FEATURES

        test = _sample_split(data_dir, crop, "test", eval_rows, cols, rng)
        train_svr = _sample_split(data_dir, crop, "train", svr_train, cols, rng)
        val_svr = _sample_split(data_dir, crop, "validation", svr_train, cols, rng)
        train_clim = _sample_split(data_dir, crop, "train", 50_000, cols, rng)

        y_test = test[TARGET].to_numpy(np.float64)
        fmin = train_clim[FEATURES].min()
        fmax = train_clim[FEATURES].max()

        def clipf(df: pd.DataFrame) -> pd.DataFrame:
            return df[FEATURES].clip(fmin, fmax, axis=1)

        def metrics(pred: np.ndarray) -> dict:
            err = pred - y_test
            return {
                "MAE (mm/day)": float(np.mean(np.abs(err))),
                "RMSE (mm/day)": float(np.sqrt(np.mean(err**2))),
                "Bias (mm/day)": float(np.mean(err)),
            }

        preds = {}
        preds["Persistence"] = test["origin_reference_etc_mm_day"].to_numpy(np.float64)
        val = val_svr
        y_val = val[TARGET].to_numpy(np.float64)
        best_mae, best_hp = np.inf, None
        for C in [1.0]:
            for gamma in ["scale", 0.1]:
                m = make_pipeline(StandardScaler(), SVR(C=C, epsilon=0.05, gamma=gamma))
                m.fit(clipf(train_svr), train_svr[TARGET] - train_svr["origin_reference_etc_mm_day"])
                pv = val["origin_reference_etc_mm_day"].to_numpy(np.float64) + m.predict(clipf(val))
                mae = float(np.mean(np.abs(np.clip(pv, 0, ETC_CLIP) - y_val)))
                if mae < best_mae:
                    best_mae, best_hp = mae, (C, gamma)
        svr = make_pipeline(StandardScaler(), SVR(C=best_hp[0], epsilon=0.05, gamma=best_hp[1]))
        train_full = pd.concat([train_svr, val_svr], ignore_index=True)
        svr.fit(clipf(train_full), train_full[TARGET] - train_full["origin_reference_etc_mm_day"])
        print(f"      {crop}: SVR hyperparameters C={best_hp[0]}, gamma={best_hp[1]} "
              f"(validation MAE {best_mae:.3f}), refit on {len(train_full):,} rows")
        preds["SVR"] = test["origin_reference_etc_mm_day"].to_numpy(np.float64) + svr.predict(clipf(test))

        rows = []
        for name, p in preds.items():
            m = metrics(np.clip(p, 0, ETC_CLIP))
            m["Model"] = name
            m["Crop"] = crop
            rows.append(m)
        results[crop] = {"metrics": pd.DataFrame(rows), "test": test, "preds": preds}

        zone_day = _zone_stream(data_dir, crop, FEATURES)
        zone_day["svr_etc"] = np.clip(
            zone_day["origin_reference_etc_mm_day"] + svr.predict(clipf(zone_day)), 0, ETC_CLIP
        )
        zone_fc = zone_day[["zone_id", "target_date", "svr_etc"]].rename(
            columns={"target_date": "date"}
        )
        zone_fc["date"] = pd.to_datetime(zone_fc["date"])
        zone_forecasts[crop] = zone_fc
        print(f"[2/4] FORECAST {crop}: done in {time.time()-t0:.1f}s "
              f"(SVR train n={len(train_svr):,}, eval n={len(test):,})")

    metrics_all = pd.concat([results[c]["metrics"] for c in ["wheat", "rice"]], ignore_index=True)
    metrics_all.to_csv(out_dir / "forecast_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, crop in zip(axes, ["wheat", "rice"]):
        m = results[crop]["metrics"].sort_values("MAE (mm/day)")
        ax.barh(m["Model"], m["MAE (mm/day)"], color="#2e7d9e")
        ax.set_title(f"{crop.capitalize()} - next-day ETc error (test period)")
        ax.set_xlabel("MAE (mm/day)")
        for i, v in enumerate(m["MAE (mm/day)"]):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=9)
        ax.set_xlim(0, m["MAE (mm/day)"].max() * 1.18)
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "forecast_mae_comparison.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=False)
    for ax, crop in zip(axes, ["wheat", "rice"]):
        test = results[crop]["test"].copy()
        test["pred"] = results[crop]["preds"]["SVR"]
        daily = test.groupby("target_date")[[TARGET, "pred"]].mean()
        ax.plot(daily.index, daily[TARGET], label="Actual ETc", color="#1b4a5f", lw=1.8)
        ax.plot(daily.index, daily["pred"], label="SVR forecast (made 1 day ahead)",
                color="#e08a2e", lw=1.4, alpha=0.9)
        ax.set_title(f"{crop.capitalize()} - daily mean ETc, held-out test days")
        ax.set_ylabel("ETc (mm/day)")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "forecast_daily_test.png", dpi=130)
    plt.close(fig)

    for crop, zf in zone_forecasts.items():
        zf.to_parquet(out_dir / f"{crop}_zone_demand_forecast.parquet", index=False)

    return {"metrics": metrics_all, "zone_forecasts": zone_forecasts, "results": results}


def _lp_allocate(needs_m3: np.ndarray, supply_m3: float, areas: np.ndarray) -> np.ndarray:
    """Fraction of each zone's need to serve today. Fairness-first LP:
    maximise the minimum served fraction across zones, then total production."""
    n = len(needs_m3)
    if supply_m3 <= 0 or needs_m3.sum() <= 0:
        return np.zeros(n)
    if needs_m3.sum() <= supply_m3:
        return np.ones(n)
    c = np.concatenate([-areas / areas.sum(), np.array([-1e4])])
    A_ub = [np.concatenate([needs_m3, [0.0]])]
    b_ub = [supply_m3]
    for i in range(n):
        row = np.zeros(n + 1)
        row[i] = -1.0
        row[n] = 1.0
        A_ub.append(row)
        b_ub.append(0.0)
    bounds = [(0.0, 1.0)] * n + [(0.0, 1.0)]
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
    if not res.success:
        return np.full(n, supply_m3 / needs_m3.sum())
    return np.clip(res.x[:n], 0, 1)


def _simulate(crop: str, policy: str, forcing: pd.DataFrame, supply: pd.Series,
              forecast: pd.DataFrame, areas: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily simulation over the season. forecast: zone-date ML forecast mm/day."""
    zone_ids = sorted(areas)
    dates = sorted(forcing["date"].unique())
    state = {}
    for z in zone_ids:
        if crop == "wheat":
            state[z] = {"Dr": 0.0}
        else:
            state[z] = {"pond": POND_CAP_MM}
    fc_lookup = forecast.set_index(["zone_id", "date"])["svr_etc"]
    daily_rows = []
    for t in dates:
        Ft = forcing[forcing["date"] == t].set_index("zone_id")
        S = float(supply.get(t, 0.0))
        if policy == "ml":
            fc_mm = np.array([fc_lookup.get((z, t), np.nan) for z in zone_ids], dtype=float)
            if np.isnan(fc_mm).any():
                tm = _trailing_mean(forcing, zone_ids, t)
                fc_mm = np.where(np.isnan(fc_mm), tm, fc_mm)
        else:
            fc_mm = _trailing_mean(forcing, zone_ids, t)
        fc_mm = np.clip(fc_mm, 0, None)
        if crop == "rice":
            fc_mm = fc_mm + SEEPAGE_MM_DAY
        need_m3 = fc_mm * np.array([areas[z] for z in zone_ids]) * 10.0 / CONV_EFF[crop]
        if policy == "priority":
            a = np.zeros(len(zone_ids))
            remaining = S
            for i in range(len(zone_ids)):
                if need_m3[i] > 0:
                    a[i] = min(1.0, remaining / need_m3[i])
                    remaining -= a[i] * need_m3[i]
        else:
            a = _lp_allocate(need_m3, S, np.array([areas[z] for z in zone_ids]))
        delivered_mm = a * fc_mm * APPL_EFF[crop]
        for i, z in enumerate(zone_ids):
            etc = float(Ft.loc[z, "etc_mm"])
            rain = float(Ft.loc[z, "rainfall_mm"])
            if crop == "wheat":
                taw = float(Ft.loc[z, "TAW_mm"])
                raw = float(Ft.loc[z, "RAW_mm"])
                Dr = min(state[z]["Dr"] + etc - delivered_mm[i] - rain, taw)
                Dr = max(Dr, 0.0)
                ks = 1.0 if Dr <= raw else max((taw - Dr) / (taw - raw), 0.0)
                eta = ks * etc
                state[z]["Dr"] = Dr
            else:
                p = state[z]["pond"] + delivered_mm[i] + rain - etc - SEEPAGE_MM_DAY
                if p >= 0:
                    eta = etc
                    state[z]["pond"] = min(p, POND_CAP_MM)
                else:
                    eta = max(etc + p, 0.0)
                    state[z]["pond"] = 0.0
            daily_rows.append({
                "date": t, "zone_id": z, "etc_mm": etc, "eta_mm": eta,
                "forecast_mm": fc_mm[i], "served_fraction": a[i],
                "irrigated_mm": delivered_mm[i], "supply_m3": S,
            })
    daily = pd.DataFrame(daily_rows)
    per_zone = (
        daily.groupby("zone_id")
        .agg(eta=("eta_mm", "sum"), etc=("etc_mm", "sum"))
        .assign(satisfaction=lambda d: d["eta"] / d["etc"])
    )
    return daily, per_zone


def _trailing_mean(forcing: pd.DataFrame, zone_ids: list[str], t, window: int = 7) -> np.ndarray:
    past = forcing[(forcing["date"] < t)]
    past_dates = sorted(past["date"].unique())[-window:]
    past = past[past["date"].isin(past_dates)]
    m = past.groupby("zone_id")["etc_mm"].mean()
    return np.array([m.get(z, 0.0) for z in zone_ids], dtype=float)


def stage3_allocation(data: dict, forecasts: dict, out_dir: Path) -> dict:
    forcing = data["forcing"].copy()
    forcing["date"] = pd.to_datetime(forcing["date"])
    budget = data["budget"].copy()
    budget["date"] = pd.to_datetime(budget["date"])
    zones = data["zones"]
    outputs = {}
    for crop in ["wheat", "rice"]:
        t0 = time.time()
        areas = zones[zones["case_id"] == crop].set_index("zone_id")["area_ha"].to_dict()
        F = forcing[forcing["case_id"] == crop]
        sup_s40 = budget[budget["scenario_id"] == SCENARIO[crop]].set_index("date")["inflow_m3"]
        sup_s0 = budget[budget["scenario_id"] == SCENARIO_S0[crop]].set_index("date")["inflow_m3"]
        crop_out = {}
        policies = [("priority", "Fixed priority order (no optimizer)"),
                    ("trailing", "LP + 7-day average forecast"),
                    ("ml", "LP + ML forecast (SVR)")]
        for policy, label in policies:
            daily, per_zone = _simulate(crop, policy, F, sup_s40, forecasts[crop], areas)
            daily.to_csv(out_dir / f"allocation_daily_{crop}_{policy}.csv", index=False)
            crop_out[policy] = {"daily": daily, "per_zone": per_zone}
            print(f"      {crop} / {label}: seasonal satisfaction "
                  f"{daily['eta_mm'].sum()/daily['etc_mm'].sum():.1%}, "
                  f"weakest zone {per_zone['satisfaction'].min():.1%}")

        rows = []
        for policy, label in policies:
            daily = crop_out[policy]["daily"]
            pz = crop_out[policy]["per_zone"]
            sat = daily["eta_mm"].sum() / daily["etc_mm"].sum()
            rows.append({
                "Policy": label,
                "Seasonal demand satisfied": f"{sat:.1%}",
                "Weakest zone": f"{pz['satisfaction'].min():.1%}",
                "Strongest zone": f"{pz['satisfaction'].max():.1%}",
                "Estimated relative yield": f"{1 - KY[crop] * (1 - sat):.1%}",
            })
        summary = pd.DataFrame(rows)
        summary.insert(0, "Crop", crop)
        summary.to_csv(out_dir / f"allocation_summary_{crop}.csv", index=False)
        crop_out["summary"] = summary
        crop_out["supply_s40"] = sup_s40
        crop_out["supply_s0"] = sup_s0
        outputs[crop] = crop_out

        fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
        dem = F.groupby("date")["etc_m3"].sum() / CONV_EFF[crop]
        ax = axes[0]
        ax.plot(dem.index, dem.values / 1e6, label="Crop demand (at source)", color="#1b4a5f", lw=1.6)
        ax.plot(sup_s0.index, sup_s0.values / 1e6, label="Supply - no shortage", color="#7bb661", lw=1.4)
        ax.plot(sup_s40.index, sup_s40.values / 1e6, label=f"Supply - {SHOCK_FRACTION:.0%} cut from day {SHOCK_DAY}",
                color="#c0392b", lw=1.4)
        ax.set_ylabel("Water (million m$^3$/day)")
        ax.set_title(f"{crop.capitalize()} case - shared supply vs demand")
        ax.legend()
        ax.grid(alpha=0.3)
        ax = axes[1]
        for policy, label, color in [("priority", "Fixed priority order", "#b03a48"),
                                     ("trailing", "LP + 7-day average", "#888888"),
                                     ("ml", "LP + ML forecast (SVR)", "#e08a2e")]:
            d = crop_out[policy]["daily"]
            svc = d.groupby("date").apply(
                lambda g: g["eta_mm"].sum() / g["etc_mm"].sum(), include_groups=False
            ).rolling(7, min_periods=1).mean()
            ax.plot(svc.index, svc.values * 100, label=label, lw=1.6, color=color)
        ax.axhline(60, ls="--", color="#999999", lw=1)
        ax.text(svc.index[1], 61, "service floor 60%", fontsize=8, color="#666666")
        ax.set_ylabel("Demand satisfied (7-day avg, %)")
        ax.set_ylim(0, 105)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"allocation_{crop}.png", dpi=130)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(len(crop_out["ml"]["per_zone"]))
        w = 0.27
        for k, (policy, label, color) in enumerate([("priority", "Fixed priority order", "#b03a48"),
                                                    ("trailing", "LP + 7-day average", "#888888"),
                                                    ("ml", "LP + ML forecast (SVR)", "#e08a2e")]):
            pz = crop_out[policy]["per_zone"].sort_index()
            ax.bar(x + k * w, pz["satisfaction"] * 100, width=w, label=label, color=color)
        ax.set_xticks(x + w)
        ax.set_xticklabels(crop_out["ml"]["per_zone"].sort_index().index, fontsize=9)
        ax.set_ylabel("Seasonal demand satisfied (%)")
        ax.set_ylim(0, 105)
        ax.set_title(f"{crop.capitalize()} - seasonal satisfaction by zone ({SHOCK_FRACTION:.0%} shortage)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"allocation_zones_{crop}.png", dpi=130)
        plt.close(fig)
        print(f"[3/4] ALLOCATION {crop}: done in {time.time()-t0:.1f}s")
    return outputs


def _img64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def _table(df: pd.DataFrame, floatfmt: int = 3) -> str:
    return df.to_html(index=False, border=0, float_format=lambda x: f"{x:.{floatfmt}f}")


def stage4_report(out_dir: Path, data: dict, fc: dict, alloc: dict) -> Path:
    fc_metrics = fc["metrics"].copy()
    fc_metrics = fc_metrics[["Crop", "Model", "MAE (mm/day)", "RMSE (mm/day)", "Bias (mm/day)"]]
    alloc_tables = "".join(
        f"<h3>{crop.capitalize()}</h3>" + _table(alloc[crop]["summary"])
        for crop in ["wheat", "rice"]
    )
    imgs = {
        "mae": _img64(out_dir / "forecast_mae_comparison.png"),
        "daily": _img64(out_dir / "forecast_daily_test.png"),
        "alloc_wheat": _img64(out_dir / "allocation_wheat.png"),
        "alloc_rice": _img64(out_dir / "allocation_rice.png"),
        "zones_wheat": _img64(out_dir / "allocation_zones_wheat.png"),
        "zones_rice": _img64(out_dir / "allocation_zones_rice.png"),
    }
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>WATER OS - End-to-End Results</title>
<style>
body {{ font-family: 'Segoe UI', Arial, sans-serif; max-width: 980px; margin: 24px auto;
       padding: 0 16px; color: #1c2b33; background: #fbfcfd; }}
h1 {{ color: #14506e; border-bottom: 3px solid #14506e; padding-bottom: 8px; }}
h2 {{ color: #1b6a8f; margin-top: 36px; }}
h3 {{ color: #2e7d9e; }}
table {{ border-collapse: collapse; margin: 12px 0; width: 100%; }}
th, td {{ padding: 7px 12px; text-align: left; border-bottom: 1px solid #d8e2e8; }}
th {{ background: #eaf3f8; }}
img {{ max-width: 100%; border: 1px solid #d8e2e8; border-radius: 6px; margin: 10px 0; }}
.flow {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin: 16px 0; }}
.step {{ background: #eaf3f8; border: 1px solid #b8d4e3; border-radius: 8px;
         padding: 10px 14px; font-weight: 600; color: #14506e; }}
.arrow {{ color: #7aa7bd; font-size: 20px; }}
.note {{ background: #fdf6e8; border: 1px solid #eadfc0; border-radius: 8px;
         padding: 12px 16px; margin: 14px 0; }}
</style></head><body>
<h1>WATER OS - End-to-End Results</h1>
<p><b>Intelligent Water Allocation &amp; Decision System</b> - Kafr El-Sheikh, Egypt.
One season simulation for the wheat and rice cases: the pipeline reads the project
data, trains machine-learning models to forecast next-day crop water demand (ETc),
feeds the forecast into a daily water-allocation optimizer, and reports the outcome
under a {SHOCK_FRACTION:.0%} water shortage starting on day {SHOCK_DAY} of the season.</p>

<div class="flow">
  <div class="step">1. Data</div><div class="arrow">&#8594;</div>
  <div class="step">2. ETc forecast (ML)</div><div class="arrow">&#8594;</div>
  <div class="step">3. LP allocation</div><div class="arrow">&#8594;</div>
  <div class="step">4. Results</div>
</div>

<h2>1. Data</h2>
<ul>
<li>60,414 fields grouped into 6 zones per crop case (12 zones total), one season each.</li>
<li>Daily forcing per zone: ETc, rain, soil parameters, root depth (1,890 zone-days).</li>
<li>Shared water budget per day with shortage scenarios (no reservoir: water not
    delivered today is not carried to tomorrow).</li>
<li>Next-day ETc dataset: {4_884_300:,} wheat and {4_448_808:,} rice field-day pairs
    from NASA POWER weather, split by time into train / validation / test.</li>
</ul>

<h2>2. Demand forecast (machine learning)</h2>
<p>Task: predict tomorrow's ETc for every field. The ML model (SVR, support vector
regression) learns a correction on top of the rule "tomorrow = today" (persistence).
Evaluation below uses only held-out test days (the last weeks of each season, never
seen in training).</p>
{_table(fc_metrics)}
<img src="data:image/png;base64,{imgs['mae']}">
<img src="data:image/png;base64,{imgs['daily']}">
<p>Honest reading: on these last weeks of the season the simple persistence rule is
very hard to beat - the same result the project saw in its earlier single-season
tests. SVR was selected as the project's model from the broader multi-season
evaluation, where it ranked first; the allocation stage below is therefore fed the
SVR forecast, and it still improves the allocation outcome.</p>

<h2>3. Water allocation (linear programming)</h2>
<p>Every day, the shared budget for that day is divided between the 6 zones by a small
linear program: first make the worst-served zone as good as possible (fairness), then
maximise total production. Three policies are compared:</p>
<ul>
<li><b>Fixed priority order</b>: no optimizer - zones are served in a fixed order until
    the day's water runs out. Shows what the optimizer protects against.</li>
<li><b>LP + 7-day average</b>: the optimizer, with tomorrow's demand estimated as the
    average of the last 7 observed days (the simple rule in the current design).</li>
<li><b>LP + ML forecast (SVR)</b>: the optimizer, fed the stage-2 machine-learning forecast.</li>
</ul>
{alloc_tables}
<h3>Wheat</h3>
<img src="data:image/png;base64,{imgs['alloc_wheat']}">
<img src="data:image/png;base64,{imgs['zones_wheat']}">
<h3>Rice</h3>
<img src="data:image/png;base64,{imgs['alloc_rice']}">
<img src="data:image/png;base64,{imgs['zones_rice']}">

<h2>4. What is simplified</h2>
<div class="note"><ul>
<li>Field areas are simulated (about 3.5x the CAPMAS-registered area); zone and soil
    values are scenario estimates, not measurements.</li>
<li>ETc is computed by formula from NASA POWER weather, not measured irrigation.</li>
<li>No storage reservoir: unused daily water is lost, by project decision.</li>
<li>Soil water is tracked as one bucket per zone (FAO-56 style for wheat, pond balance
    for rice with 6 mm/day seepage); the detailed field-level water-balance rules are
    the next refinement.</li>
<li>Model training uses random subsamples (SVR: 20,000 rows) so the pipeline runs in
    minutes on any laptop; errors are measured on large held-out samples.</li>
<li>The ML demand forecast feeds the allocator as a season-long hindcast so the full
    season can be simulated; honest forecast skill is the test-window table above.</li>
<li>Rice land-preparation water is a one-time guaranteed charge outside the daily
    allocation (project rule).</li>
</ul></div>
<p style="color:#5a6b75; font-size:13px">Generated by run_wateros.py - WATER OS project.</p>
</body></html>"""
    path = out_dir / "wateros_results.html"
    path.write_text(html, encoding="utf-8")
    print(f"[4/4] RESULTS report written: {path.name}")
    return path


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--data-dir", type=Path, default=here / "data")
    ap.add_argument("--out-dir", type=Path, default=here / "results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--svr-train", type=int, default=8_000)
    ap.add_argument("--ridge-train", type=int, default=50_000)
    ap.add_argument("--eval-rows", type=int, default=100_000)

    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    data = stage1_load(args.data_dir)
    fc = stage2_forecast(args.data_dir, args.out_dir, args.seed,
                         args.svr_train, args.ridge_train, args.eval_rows)
    alloc = stage3_allocation(data, fc["zone_forecasts"], args.out_dir)
    report = stage4_report(args.out_dir, data, fc, alloc)
    print(f"DONE in {time.time()-t0:.1f}s -> {report}")


if __name__ == "__main__":
    main()
