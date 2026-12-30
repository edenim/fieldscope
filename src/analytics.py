import time
import duckdb
import pandas as pd
from scipy.stats import mannwhitneyu

DB_PATH = "data/processed/fieldscope.duckdb"
SMART_COLS = [
    "smart_5_raw",    # Reallocated Sectors Count
    "smart_9_raw",    # Power-On Hours
    "smart_187_raw",  # Reported Uncorrectable Errors
    "smart_188_raw",  # Command Timeout
    "smart_194_raw",  # Temperature
    "smart_197_raw",  # Current Pending Sector Count
    "smart_198_raw",  # Uncorrectable Sector Count
]


def get_connection():
    return duckdb.connect(DB_PATH, read_only=True)


def run_afr_analysis(con):
    """모델별 Drive-Days 기반 연간 불량률(AFR) 산출"""
    query = """
        SELECT
            model,
            COUNT(DISTINCT serial_number) AS unique_drives,
            COUNT(*) AS drive_days,
            SUM(failure) AS failures,
            ROUND((SUM(failure) * 1.0 / COUNT(*)) * 365 * 100, 2) AS afr_pct
        FROM drive_logs
        GROUP BY model
        HAVING COUNT(DISTINCT serial_number) >= 1000 AND SUM(failure) > 0
        ORDER BY afr_pct DESC
        LIMIT 10;
    """
    return con.execute(query).df()


def run_smart_root_cause_test(con):
    """불량 발생 당일 데이터 vs 최신일 정상 드라이브의 SMART 지표 비모수 검정"""
    cols_sql = ", ".join(SMART_COLS)

    failed_df = con.execute(f"""
        SELECT {cols_sql}
        FROM drive_logs
        WHERE failure = 1;
    """).df()

    healthy_df = con.execute(f"""
        SELECT {cols_sql}
        FROM drive_logs
        WHERE log_date = (SELECT MAX(log_date) FROM drive_logs)
          AND failure = 0;
    """).df()

    results = []
    for col in SMART_COLS:
        f_vals = failed_df[col].dropna()
        h_vals = healthy_df[col].dropna()

        if len(f_vals) == 0 or len(h_vals) == 0:
            continue

        _, p_val = mannwhitneyu(f_vals, h_vals, alternative="two-sided")
        results.append({
            "metric": col,
            "failed_nonzero_pct": round((f_vals > 0).mean() * 100, 2),
            "healthy_nonzero_pct": round((h_vals > 0).mean() * 100, 2),
            "failed_median": round(f_vals.median(), 1),
            "healthy_median": round(h_vals.median(), 1),
            "p_value": f"{p_val:.2e}",
        })

    return pd.DataFrame(results)


def run_population_scoping(con):
    """최신 운영 물량 중 고위험 SMART 징후를 보이는 잠재 위험군(Affected Population) 추적"""
    start = time.perf_counter()
    query = """
        WITH latest AS (
            SELECT *
            FROM drive_logs
            WHERE log_date = (SELECT MAX(log_date) FROM drive_logs)
              AND failure = 0
        )
        SELECT
            model,
            COUNT(*) AS total_active,
            SUM(CASE
                WHEN COALESCE(smart_5_raw, 0) > 0
                  OR COALESCE(smart_187_raw, 0) > 0
                  OR COALESCE(smart_197_raw, 0) > 0
                  OR COALESCE(smart_198_raw, 0) > 0
                THEN 1 ELSE 0
            END) AS at_risk_drives
        FROM latest
        GROUP BY model
        HAVING at_risk_drives > 0
        ORDER BY at_risk_drives DESC
        LIMIT 10;
    """
    df = con.execute(query).df()
    elapsed_ms = (time.perf_counter() - start) * 1000
    df["at_risk_pct"] = (df["at_risk_drives"] * 100.0 / df["total_active"]).round(2)
    return df, elapsed_ms


if __name__ == "__main__":
    con = get_connection()

    print("=== 1. 모델별 연간 불량률 (AFR %) 상위 10개 (1,000대 이상 운영 모델) ===")
    print(run_afr_analysis(con).to_string(index=False))

    print("\n=== 2. 불량군 vs 정상군 SMART 지표 통계 검정 (Mann-Whitney U) ===")
    print(run_smart_root_cause_test(con).to_string(index=False))

    print("\n=== 3. 잠재 위험 물량(Affected Population) 추적 결과 ===")
    scoped_df, ms = run_population_scoping(con)
    print(f"쿼리 응답 속도: {ms:.1f} ms")
    print(scoped_df.to_string(index=False))

    con.close()