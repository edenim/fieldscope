# FieldScope — Automated Field Failure Scoping & Root Cause Analysis

An end-to-end reliability analytics pipeline and interactive dashboard inspired by enterprise hyperscale storage quality operations. Built on **~4.98M rows of real-world Backblaze Drive Stats telemetry** (358,790 drives, 215 actual field failures), **FieldScope** replaces slow manual queries and high-overkill rule-based screening with sub-10ms DuckDB scoping and leakage-free 7-day failure prediction.

## Key Outcomes
- **Sub-10ms Affected Population Scoping:** Ingested 4.98M daily logs into DuckDB; dynamic fleet queries execute in **7.8 ms**.
- **71.8% Reduction in Over-kill (Inspection Volume):** Compared to a naive rule (`SMART > 0`), which flags 25,205 drives (7.08%) to capture 76 failures (76.77% recall), the ML **Top 2% risk tier** flags only **7,116 drives** while capturing **70 failures (70.71% recall, 3.26x precision gain)**.
- **Vendor Schema Audit:** Identified systematic vendor telemetry gaps (`smart_187_raw` / `smart_188_raw` are 100% null for Toshiba/HGST and 99.8% null for WDC vs. 0.1% for Seagate), preventing vendor-bias leakage during modeling.
- **Root Cause Insights (SHAP):** Beyond power-on hours (`smart_9_raw_max`) and sector errors (`smart_197_raw`, `smart_5_raw`), **temperature delta rate** (`smart_194_raw_delta_rate`) ranked Top 5 despite static temperature showing no univariate significance (*p* = 0.128).

## Architecture
1. **`src/ingest.py`** — DuckDB ETL pipeline ingesting multi-schema daily CSVs (`union_by_name=true`) into a structured table.
2. **`src/analytics.py`** — Annualized Failure Rate (AFR), Mann-Whitney U significance tests, and latency-benchmarked population scoping.
3. **`src/train_model.py`** — Strict time-split 7-day forecasting (`2026-07-01~07` features → `2026-07-08~14` target), 5-fold stratified CV (OOF ROC-AUC: **0.8986**), SHAP feature attribution, and vendor missingness audit.
4. **`app/main.py`** — 3-tab Streamlit dashboard (SPC/AFR Monitoring, Interactive Population Scoping + CSV Export, Model Evaluation & Schema Audit).

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/ingest.py
python src/analytics.py
python src/train_model.py
streamlit run app/main.py
