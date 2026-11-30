"""WATER OS - forecast comparison demo.
Reads the saved result tables in ./data, recomputes the key numbers and
writes report.html (opens in any browser). Needs: pandas, matplotlib.
Run:  python run_demo.py
"""
import base64, io, os, webbrowser
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
mae = pd.read_csv(os.path.join(D, "svrfwd_mae.csv"))
tests = pd.read_csv(os.path.join(D, "svrfwd_tests.csv"))
preds = {c: pd.read_csv(os.path.join(D, f"svrfwd_{c}_h1_preds.csv"), parse_dates=["date"])
         for c in ("wheat", "rice")}

NAMES = {"svr": "SVR", "persistence": "Persistence (tomorrow = today)", "clim_s3": "Seasonal average",
         "damped": "Damped seasonal anomaly", "ridge_clim": "Ridge + seasonal features",
         "ridge_residual": "Ridge (residual)", "lgbm_residual": "LightGBM (residual)",
         "lgbm_clim": "LightGBM (seasonal)"}
COL = {"wheat": "#c9a227", "rice": "#2e8b57"}

def png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=130, bbox_inches="tight"); plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

def fig_mae(crop, task, title, unit):
    d = mae[(mae.crop == crop) & (mae.task == task)].sort_values("MAE", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    colors = ["#1f4e79" if m == "svr" else "#b8b8b8" for m in d.model]
    ax.barh([NAMES[m] for m in d.model], d.MAE, color=colors)
    for i, v in enumerate(d.MAE): ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    ax.set_xlabel(f"MAE ({unit}), lower is better"); ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    return png(fig)

def fig_series(crop):
    p = preds[crop]; s = p[p.season == p.season.max()]
    loc = sorted(s.location.unique())[0]; s = s[s.location == loc].sort_values("date")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(s.date, s.y_chk, color="#444", lw=1.3, label="Actual ETc (formula)")
    ax.plot(s.date, s.svr, color="#1f4e79", lw=1.3, label="SVR forecast")
    ax.set_ylabel("ETc (mm/day)"); ax.set_title(f"{crop.title()}: next-day forecast, {loc}, season {s.season.iloc[0]}", fontsize=11)
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    return png(fig)

def season_table(crop):
    p = preds[crop].sort_values(["location", "date"]).copy()
    p["pers"] = p.groupby(["location", "season"]).y_chk.shift(1)
    p = p.dropna(subset=["pers"])
    p["e_svr"] = (p.svr - p.y_chk).abs(); p["e_pers"] = (p.pers - p.y_chk).abs()
    g = p.groupby("season")[["e_svr", "e_pers"]].mean()
    return g

def fig_seasons(crop):
    g = season_table(crop)
    fig, ax = plt.subplots(figsize=(7, 3.2)); x = range(len(g)); w = 0.38
    ax.bar([i - w/2 for i in x], g.e_pers, w, color="#b8b8b8", label="Persistence")
    ax.bar([i + w/2 for i in x], g.e_svr, w, color="#1f4e79", label="SVR")
    ax.set_xticks(list(x)); ax.set_xticklabels(g.index, fontsize=8)
    ax.set_ylabel("MAE (mm/day)"); ax.set_title(f"{crop.title()}: error per test season (next day)", fontsize=11)
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    wins = int((g.e_svr < g.e_pers).sum())
    return png(fig), wins, len(g)

def gains_html():
    t = tests.copy(); t["horizon"] = t.task.map({"h1": "Next day", "week": "7-day total"})
    t["ref"] = t.ref.map(lambda r: NAMES.get(r, r))
    rows = "".join(
        f"<tr><td>{r.crop.title()}</td><td>{r.horizon}</td><td>{r.ref}</td><td>{r.svr_gain_pct:.1f}%</td>"
        f"<td>{r.diff_t95_lo_pct:.1f} to {r.diff_t95_hi_pct:.1f}%</td><td>{int(r.wins)}/{int(r.n_seasons)}</td></tr>"
        for r in t.itertuples())
    return ("<table><tr><th>Crop</th><th>Horizon</th><th>SVR compared with</th><th>Error reduction</th>"
            "<th>95% interval</th><th>Seasons SVR won</th></tr>" + rows + "</table>")

best = mae[mae.model != "svr"].groupby(["crop", "task"]).MAE.min()
cards = ""
for crop in ("wheat", "rice"):
    for task, lab in (("h1", "Next day"), ("week", "7-day total")):
        s = mae[(mae.crop == crop) & (mae.task == task) & (mae.model == "svr")].MAE.iloc[0]
        cards += (f"<div class=card><b>{crop.title()} / {lab}</b><br>SVR error <b>{s:.3f}</b>"
                  f"<br><small>best other model {best[(crop, task)]:.3f}</small></div>")

secs = ""
for crop in ("wheat", "rice"):
    f, wins, n = fig_seasons(crop)
    secs += (f"<h2>{crop.title()}</h2><div class=row><img src='{fig_mae(crop,'h1','Next-day error by model','mm/day')}'>"
             f"<img src='{fig_mae(crop,'week','7-day total error by model','mm per week')}'></div>"
             f"<div class=row><img src='{fig_series(crop)}'><img src='{f}'></div>"
             f"<p>SVR beat the persistence rule in {wins} of {n} test seasons (recomputed live from the saved predictions).</p>")

html = f"""<!doctype html><html><head><meta charset=utf-8><title>WATER OS - ETc forecast comparison</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:24px auto;color:#222;padding:0 16px}}
h1{{color:#1f4e79;margin-bottom:0}} .sub{{color:#666;margin-top:4px}}
.cards{{display:flex;gap:12px;flex-wrap:wrap}} .card{{background:#eef3f8;border-radius:8px;padding:12px 16px;min-width:190px}}
.row{{display:flex;gap:12px;flex-wrap:wrap}} img{{max-width:540px;width:100%}}
table{{border-collapse:collapse;font-size:13px}} td,th{{border:1px solid #ddd;padding:4px 8px;text-align:left}} th{{background:#eef3f8}}
.note{{background:#fff6e0;border-left:4px solid #c9a227;padding:10px 16px;margin-top:20px}}</style></head><body>
<h1>WATER OS: forecast comparison</h1>
<p class=sub>Irrigation demand (crop ETc) forecasting, Kafr El-Sheikh, wheat and rice. Models: SVR, Random Forest/LightGBM, Ridge, and simple baselines.</p>
<h2>Summary (lower error is better)</h2><div class=cards>{cards}</div>
{secs}
<h2>SVR gain over each baseline</h2>{gains_html()}
<div class=note><b>What this shows and does not show.</b><br>
Exploratory, retrospective test on formula-computed ETc (Kc x ET0) from NASA POWER weather at 4 Delta points, 9 test seasons per crop, each tested using earlier seasons only.
SVR had the lowest error in all four cases, but the gain over a good seasonal baseline is small, and for rice weekly total it is not settled (3.0%, interval includes zero).
It is not field-measured irrigation need and not proof of operational skill. The allocation step is a separate piece and is still being developed.</div>
</body></html>"""
out = os.path.join(HERE, "report.html")
open(out, "w", encoding="utf-8").write(html)
print("Done:", out)
try: webbrowser.open("file://" + out)
except Exception: pass
