# WATER OS - End-to-End Pipeline

Intelligent Water Allocation & Decision System - Kafr El-Sheikh, Egypt.

This package runs the whole project in one go: it reads the data, trains the
machine-learning demand forecast, feeds it into the daily water-allocation
optimizer, and writes out the results (tables, charts and an HTML report).

## Run it in 3 steps

1. Install the requirements:
   `pip install -r requirements.txt`
2. Run the pipeline:
   `python run_wateros.py`
   (or open `WATER_OS_EndToEnd.ipynb` in Jupyter / VS Code / Colab and run all cells)
3. Open the results:
   `results/wateros_results.html` in any browser.

A full run takes about 1-3 minutes on a normal laptop.

## What each stage does

1. **Data** - loads the project tables: 60,414 fields in 12 zones (6 per crop),
   daily weather/ETc forcing, the shared daily water budget with shortage
   scenarios, and the next-day ETc dataset (about 9.3 million field-days,
   wheat + rice, from NASA POWER weather).
2. **Forecast (ML)** - trains an SVR model to predict tomorrow's ETc as a
   correction on top of "tomorrow = today". Settings are picked on the
   validation period; the error table and charts are measured only on held-out
   test days. The trained model then produces a zone-level daily demand
   forecast for the whole season.
3. **Allocation (LP)** - every day, a small linear program splits that day's
   shared water budget between the 6 zones of each crop: first it protects the
   weakest zone (fairness), then it maximises total production. There is no
   reservoir - water not delivered today is lost. Three policies are compared
   under a 40% supply cut from day 61: fixed priority order (no optimizer),
   LP with a 7-day-average demand estimate, and LP with the ML forecast.
4. **Results** - writes metrics tables (CSV), charts (PNG) and a single
   self-contained report (`results/wateros_results.html`).

## What is simplified

- Field areas are simulated (about 3.5x the CAPMAS-registered area); zone and
  soil values are scenario estimates, not measurements.
- ETc is computed by formula from NASA POWER weather, not measured irrigation.
- Soil water is tracked as one bucket per zone (FAO-56 style for wheat, pond
  balance for rice with 6 mm/day seepage). The detailed field-level water
  balance rules are the next refinement.
- Training uses random subsamples so the pipeline runs in minutes; errors are
  measured on large held-out samples.
- The ML demand forecast feeds the allocator as a season-long hindcast so the
  full season can be simulated; honest forecast skill is the test-window table.
- Rice land-preparation water is a one-time guaranteed charge outside the
  daily allocation (project rule).

## Files

- `run_wateros.py` - the pipeline (all four stages).
- `WATER_OS_EndToEnd.ipynb` - the same pipeline as a notebook.
- `data/` - the project data the pipeline reads (copies; originals untouched).
- `results/` - everything the run produces (report, charts, tables, forecasts).

Note: the zip `WATER_OS_EndToEnd.zip` contains the code, small data files and the
verified results. The two large ETc datasets are in the `data/` folder next to it
on Drive - download them into `data/` before running.

## Arabic assistant (Gemini) - `assistant/`

Ask questions in Egyptian Arabic about the results. Code computes every number; Gemini only words the answer.

- `assistant/facts.py` builds the facts pack from `results/*.csv` plus the documented model-comparison and stress-test results.
- `assistant/qa.py` sends Gemini only those facts and the question, then checks every number in the answer against the facts. If a check fails, the generated answer is dropped and the recorded facts are shown instead.
- Run: set `GEMINI_API_KEY` (free Google AI Studio key, separate from the Gemini Pro subscription; on the free tier Google may use inputs) and run `python assistant/ask.py "your question" gemini`. Offline tests: `cd assistant && python -m unittest test_qa -v`. Evaluation: `python run_eval.py gemini`.
- Never put the key in a file or in chat.

Limits: the check does not prove an explanation is right in meaning, only that numbers match the facts (and not a number attached to the wrong policy: one real answer once placed the fixed-priority 93.1% under the LP line). Answers vary between runs. Results: `assistant/outputs/eval_gemini.json` (12 of 14 on the Nov 28 run; one miss was a conservative rejection, one a stricter test than needed). Small sample: a trial, not a final evaluation.

## English assistant - `assistant_en/`

Same assistant in English: `assistant_en/` has the same files as `assistant/` with English facts, prompt and checks. Run `python assistant_en/ask.py "your question" gemini`, or `cd assistant_en && python -m unittest test_qa -v` for the offline tests and `python run_eval.py mock` for the evaluation.
