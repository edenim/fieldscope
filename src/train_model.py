import json
from pathlib import Path
from datetime import timedelta

import duckdb
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier

DB_PATH = "data/processed/fieldscope.duckdb"
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SMART_COLS = [
    "smart_5_raw",
    "smart_9_raw",
    "smart_187_raw",
    "smart_188_raw",
    "smart_194_raw",
    "smart_197_raw",
    "smart_198_raw",
]
VENDOR_LIST = ["Seagate", "Toshiba", "HGST", "WDC"]

VENDOR_CASE_SQL = """
    CASE
        WHEN UPPER(model) LIKE 'ST%' THEN 'Seagate'
        WHEN UPPER(model) LIKE 'TOSHIBA%' THEN 'Toshiba'
        WHEN UPPER(model) LIKE 'HGST%' THEN 'HGST'
        WHEN UPPER(model) LIKE 'WDC%' THEN 'WDC'
        ELSE 'Other'
    END
"""


def audit_vendor_missingness(con, latest_date):
    """제조사별 SMART 지표 결측률(%) 감사"""
    null_exprs = ",\n".join(
        [f"ROUND(AVG(CASE WHEN {c} IS NULL THEN 100.0 ELSE 0.0 END), 1) AS {c}_null_pct" for c in SMART_COLS]
    )
    query = f"""
        SELECT
            {VENDOR_CASE_SQL} AS vendor,
            COUNT(*) AS active_drives,
            {null_exprs}
        FROM drive_logs
        WHERE log_date = DATE '{latest_date}'
        GROUP BY vendor
        ORDER BY active_drives DESC;
    """
    return con.execute(query).df()


def build_window_features(con, start_date, end_date):
    """관측 기간 내 살아있는 드라이브의 최신값·초기값·최댓값 집계 (Leakage 방지)"""
    agg_exprs = []
    for c in SMART_COLS:
        agg_exprs.append(f"ARG_MAX({c}, log_date) FILTER (WHERE {c} IS NOT NULL) AS {c}_last")
        agg_exprs.append(f"ARG_MIN({c}, log_date) FILTER (WHERE {c} IS NOT NULL) AS {c}_first")
        agg_exprs.append(f"MAX({c}) AS {c}_max")
    agg_sql = ",\n            ".join(agg_exprs)

    query = f"""
        SELECT
            serial_number,
            ARG_MAX(model, log_date) AS model,
            {VENDOR_CASE_SQL.replace('model', 'ARG_MAX(model, log_date)')} AS vendor,
            ARG_MAX(capacity_bytes, log_date) AS capacity_bytes,
            DATE_DIFF('day', MIN(log_date), MAX(log_date)) AS span_days,
            {agg_sql}
        FROM drive_logs
        WHERE log_date BETWEEN DATE '{start_date}' AND DATE '{end_date}'
        GROUP BY serial_number
        HAVING MAX(failure) = 0;
    """
    df = con.execute(query).df()

    # 일평균 변화율(delta_per_day) 및 메타 피처 생성
    span = df["span_days"].replace(0, np.nan).astype(float)
    feature_cols = []
    for c in SMART_COLS:
        df[f"{c}_last"] = pd.to_numeric(df[f"{c}_last"], errors="coerce")
        df[f"{c}_first"] = pd.to_numeric(df[f"{c}_first"], errors="coerce")
        df[f"{c}_max"] = pd.to_numeric(df[f"{c}_max"], errors="coerce")
        df[f"{c}_delta_rate"] = (df[f"{c}_last"] - df[f"{c}_first"]) / span
        feature_cols.extend([f"{c}_last", f"{c}_max", f"{c}_delta_rate"])

    df["capacity_tb"] = pd.to_numeric(df["capacity_bytes"], errors="coerce") / (1024 ** 4)
    feature_cols.append("capacity_tb")

    for v in VENDOR_LIST:
        col_name = f"vendor_{v}"
        df[col_name] = (df["vendor"] == v).astype(float)
        feature_cols.append(col_name)

    # 단순 룰(Naive Rule) 플래그
    df["naive_flag"] = (
        (df["smart_5_raw_last"].fillna(0) > 0)
        | (df["smart_187_raw_last"].fillna(0) > 0)
        | (df["smart_197_raw_last"].fillna(0) > 0)
        | (df["smart_198_raw_last"].fillna(0) > 0)
    ).astype(int)

    return df, feature_cols


def attach_future_labels(con, df, target_start, target_end):
    """향후 7일 내 실제 필드 불량 여부(y=1) 라벨 결합"""
    failures = con.execute(f"""
        SELECT serial_number, 1 AS y
        FROM drive_logs
        WHERE log_date BETWEEN DATE '{target_start}' AND DATE '{target_end}'
          AND failure = 1
        GROUP BY serial_number;
    """).df()
    merged = df.merge(failures, on="serial_number", how="left")
    merged["y"] = merged["y"].fillna(0).astype(int)
    return merged


def evaluate_budget_table(y_true, oof_prob, naive_flag):
    total_n = len(y_true)
    total_pos = int(y_true.sum())
    naive_n = int(naive_flag.sum())
    naive_tp = int(y_true[naive_flag == 1].sum())

    rows = [
        {
            "strategy": "Naive Rule (SMART > 0)",
            "flagged_drives": naive_n,
            "flagged_pct": round(naive_n * 100.0 / total_n, 2),
            "captured_failures": naive_tp,
            "recall_pct": round(naive_tp * 100.0 / total_pos, 2) if total_pos else 0.0,
            "precision_pct": round(naive_tp * 100.0 / naive_n, 3) if naive_n else 0.0,
        }
    ]

    budgets = [("ML Top 1%", int(total_n * 0.01)),
               ("ML Top 2%", int(total_n * 0.02)),
               (f"ML Same Budget ({naive_n:,})", naive_n),
               ("ML Top 5%", int(total_n * 0.05))]

    order = np.argsort(-oof_prob)
    for name, k in budgets:
        k = max(1, min(total_n, k))
        tp = int(y_true[order[:k]].sum())
        rows.append({
            "strategy": name,
            "flagged_drives": k,
            "flagged_pct": round(k * 100.0 / total_n, 2),
            "captured_failures": tp,
            "recall_pct": round(tp * 100.0 / total_pos, 2) if total_pos else 0.0,
            "precision_pct": round(tp * 100.0 / k, 3),
        })

    return pd.DataFrame(rows)


def main():
    con = duckdb.connect(DB_PATH, read_only=True)
    min_date, max_date = con.execute("SELECT MIN(log_date), MAX(log_date) FROM drive_logs;").fetchone()
    min_date, max_date = pd.to_datetime(min_date).date(), pd.to_datetime(max_date).date()

    # 시간 분할: 후반 7일을 예측 타깃 구간, 그 직전 구간을 피처 관측 구간으로 설정
    target_end = max_date
    target_start = max_date - timedelta(days=6)
    feat_end = target_start - timedelta(days=1)
    feat_start = max(min_date, feat_end - timedelta(days=6))

    print("=== 1. 제조사별 SMART 센서 결측률(%) 감사 ===")
    miss_df = audit_vendor_missingness(con, max_date)
    print(miss_df.to_string(index=False))
    miss_df.to_parquet(OUT_DIR / "vendor_missingness.parquet", index=False)

    print(f"\n=== 2. 누수 방지 7일 사전 경보 데이터셋 ===")
    print(f"피처 관측 기간: {feat_start} ~ {feat_end}")
    print(f"불량 예측 구간: {target_start} ~ {target_end}")

    train_df, feature_cols = build_window_features(con, feat_start, feat_end)
    train_df = attach_future_labels(con, train_df, target_start, target_end)

    X = train_df[feature_cols].astype(float)
    y = train_df["y"].values
    print(f"학습 대상 드라이브: {len(train_df):,}대 | 향후 7일 내 실제 불량: {y.sum()}건 ({y.mean()*100:.4f}%)")

    # 5-Fold Stratified Cross-Validation (드라이브 단위 분리)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_prob = np.zeros(len(train_df))
    models = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=15,
        max_depth=4,
        min_samples_leaf=50,
        l2_regularization=5.0,
        random_state=42 + fold,
)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        oof_prob[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
        models.append(model)

    roc_auc = roc_auc_score(y, oof_prob)
    pr_auc = average_precision_score(y, oof_prob)

    print(f"\n=== 3. Naive Rule vs LightGBM 성능 비교 (OOF) ===")
    print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")
    eval_tbl = evaluate_budget_table(y, oof_prob, train_df["naive_flag"].values)
    print(eval_tbl.to_string(index=False))

    # SHAP Feature Importance (불량 전체 + 정상 샘플 2,000건 빠른 계산)
    rng = np.random.default_rng(42)
    pos_idx = np.where(y == 1)[0]
    neg_idx = rng.choice(np.where(y == 0)[0], size=min(2000, (y == 0).sum()), replace=False)
    sample_idx = np.concatenate([pos_idx, neg_idx])

    explainer = shap.TreeExplainer(models[0])
    shap_vals = explainer.shap_values(X.iloc[sample_idx])
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    elif getattr(shap_vals, "ndim", 2) == 3:
        shap_vals = shap_vals[:, :, 1]

    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": np.abs(shap_vals).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).head(10)

    print("\n=== 4. SHAP 핵심 불량 영향 인자 Top 10 ===")
    print(imp_df.to_string(index=False))

    # 최신 관측 구간(target_start ~ target_end) 기준 다음 7일 위험도 스코어링
    latest_df, _ = build_window_features(con, target_start, target_end)
    X_latest = latest_df[feature_cols].astype(float)
    latest_df["risk_prob"] = np.mean([m.predict_proba(X_latest)[:, 1] for m in models], axis=0)
    latest_df.to_parquet(OUT_DIR / "latest_risk_scores.parquet", index=False)

    # 모델 및 메타데이터 저장 (대시보드 연동용)
    joblib.dump({"models": models, "feature_cols": feature_cols}, OUT_DIR / "lgb_bundle.joblib")
    imp_df.to_parquet(OUT_DIR / "shap_importance.parquet", index=False)
    eval_tbl.to_parquet(OUT_DIR / "eval_comparison.parquet", index=False)

    meta = {
        "feat_window": f"{feat_start} ~ {feat_end}",
        "target_window": f"{target_start} ~ {target_end}",
        "n_drives_eval": int(len(train_df)),
        "n_failures_eval": int(y.sum()),
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "latest_active_drives": int(len(latest_df)),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    con.close()
    print(f"\n저장 완료! ({OUT_DIR}/latest_risk_scores.parquet 등)")


if __name__ == "__main__":
    main()