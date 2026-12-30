# FieldScope — Automated Field Failure Scoping & Root Cause Analysis

[![Live Dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fieldscope-ebehnfckctj7liyhzjesj6.streamlit.app)

An end-to-end reliability analytics pipeline and interactive dashboard inspired by enterprise hyperscale storage quality operations. Built on **~4.98M rows of real-world Backblaze Drive Stats telemetry** (358,790 drives, 215 actual field failures), **FieldScope** replaces slow manual queries and high-overkill rule-based screening with **sub-10ms DuckDB scoping** and **leakage-free 7-day failure prediction**.

---

## Key Outcomes

- **Sub-10ms Affected Population Scoping:** Ingested **4,978,906** daily logs into DuckDB; dynamic fleet queries execute in **7.8 ms**.
- **71.8% Reduction in Over-kill (Inspection Volume):** Compared to a naive rule (`SMART > 0`), which flags 25,205 drives (7.08%) to capture 76 failures (76.77% recall), the ML **Top 2% risk tier** flags only **7,116 drives** while capturing **70 failures (70.71% recall, 3.26x precision gain)**.
- **Vendor Schema Audit:** Identified systematic vendor telemetry gaps (`smart_187_raw` / `smart_188_raw` are 100% null for Toshiba/HGST and 99.8% null for WDC vs. 0.1% for Seagate), preventing vendor-bias leakage during modeling.
- **Root Cause Insights (SHAP):** Beyond power-on hours (`smart_9_raw_max`) and sector errors (`smart_197_raw`, `smart_5_raw`), **temperature delta rate** (`smart_194_raw_delta_rate`) ranked Top 5 despite static temperature showing no univariate significance (*p* = 0.128).

---

## Model Evaluation: Naive Rule vs. ML (OOF, 5-Fold Stratified CV)

Strict time-split design to prevent data leakage:
- **Feature Window:** `2026-07-01 ~ 2026-07-07` (latest value, max, and delta/day slope per drive)
- **Target Window:** `2026-07-08 ~ 2026-07-14` (actual field failure in the next 7 days)
- **Evaluated Fleet:** **355,821 drives** | **99 failures** (0.0278%) | **ROC-AUC: 0.8986** | **PR-AUC: 0.0381**

| Strategy | Flagged Drives | Flagged (%) | Captured Failures | Recall (%) | Precision (%) |
|---|---:|---:|---:|---:|---:|
| Naive Rule (`SMART > 0`) | 25,205 | 7.08% | 76 | 76.77% | 0.302% |
| **ML Top 1%** | **3,558** | **1.00%** | **60** | **60.61%** | **1.686%** |
| **ML Top 2%** | **7,116** | **2.00%** | **70** | **70.71%** | **0.984%** |
| ML Same Budget (25,205) | 25,205 | 7.08% | 78 | 78.79% | 0.309% |
| ML Top 5% | 17,791 | 5.00% | 73 | 73.74% | 0.410% |

---

## Vendor-Level SMART Telemetry Missingness Audit (%)

| Vendor | Active Drives | `smart_5` | `smart_9` | `smart_187` | `smart_188` | `smart_194` | `smart_197` | `smart_198` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Toshiba | 125,054 | 0.0% | 0.0% | **100.0%** | **100.0%** | 0.0% | 4.6% | 0.0% |
| Seagate | 111,158 | 0.0% | 0.0% | 0.1% | 0.1% | 0.0% | 0.0% | 0.0% |
| WDC | 91,591 | 0.0% | 0.0% | **99.8%** | **99.8%** | 0.0% | 0.2% | 0.2% |
| HGST | 25,305 | 0.0% | 0.0% | **100.0%** | **100.0%** | 0.0% | 0.0% | 0.0% |
| Other | 3,758 | 60.5% | 11.4% | 77.3% | 81.5% | 11.6% | 66.9% | 64.6% |

> **Engineering Takeaway:** Naive `dropna()` or zero-imputation causes models to learn *vendor identity* rather than *failure physics*. Explicit vendor indicators and missing-value-aware tree splits prevent this bias.

---

## Architecture

```text
Backblaze Daily CSVs (4.98M rows, Q3 2026)
        │
        ▼
  src/ingest.py         ──► DuckDB OLAP Store (data/processed/fieldscope.duckdb)
        │
        ├──► src/analytics.py    ──► AFR, Mann-Whitney U Tests, 7.8ms Scoping Benchmark
        │
        └──► src/train_model.py  ──► Time-Split Features + HistGBM + SHAP + Vendor Audit
                                            │
                                            ▼
                                     app/main.py (Streamlit Dashboard)
                                     ├── Monitoring Overview (SPC p-Chart / AFR)
                                     ├── Affected Population Scoping (+ CSV Export)
                                     └── Model Evaluation & Root Cause (XAI/Audit)
```

---

## Project Structure

```text
fieldscope/
├── app/
│   └── main.py              # 3-tab interactive Streamlit dashboard
├── src/
│   ├── ingest.py            # DuckDB ETL pipeline (union_by_name=true)
│   ├── analytics.py         # AFR, Mann-Whitney U tests, scoping latency
│   └── train_model.py       # Leakage-free 7-day forecasting & SHAP audit
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Place Backblaze daily CSV files in data/raw/
python src/ingest.py
python src/analytics.py
python src/train_model.py
streamlit run app/main.py
```

---

*Data source: [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) (Q3 2026 sample).*