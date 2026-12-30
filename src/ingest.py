import duckdb
from pathlib import Path

RAW_DIR = Path("data/raw")
DB_PATH = Path("data/processed/fieldscope.duckdb")

def ingest_raw_data():
    csv_pattern = str(RAW_DIR / "*.csv")
    con = duckdb.connect(str(DB_PATH))

    print("1. CSV 파일들을 DuckDB로 적재 중...")
    con.execute(f"""
        CREATE OR REPLACE TABLE drive_logs AS
        SELECT
            CAST(date AS DATE) AS log_date,
            serial_number,
            model,
            CAST(capacity_bytes AS BIGINT) AS capacity_bytes,
            CAST(failure AS INTEGER) AS failure,
            CAST(smart_5_raw AS DOUBLE) AS smart_5_raw,     -- Reallocated Sectors Count
            CAST(smart_9_raw AS DOUBLE) AS smart_9_raw,     -- Power-On Hours
            CAST(smart_187_raw AS DOUBLE) AS smart_187_raw, -- Reported Uncorrectable Errors
            CAST(smart_188_raw AS DOUBLE) AS smart_188_raw, -- Command Timeout
            CAST(smart_194_raw AS DOUBLE) AS smart_194_raw, -- Temperature
            CAST(smart_197_raw AS DOUBLE) AS smart_197_raw, -- Current Pending Sector Count
            CAST(smart_198_raw AS DOUBLE) AS smart_198_raw  -- Uncorrectable Sector Count
        FROM read_csv_auto('{csv_pattern}', union_by_name=true, ignore_errors=true);
    """)

    print("\n2. 기본 적재 현황 확인:")
    summary = con.execute("""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT serial_number) AS unique_drives,
            MIN(log_date) AS start_date,
            MAX(log_date) AS end_date,
            SUM(failure) AS total_failures
        FROM drive_logs;
    """).df()
    print(summary.to_string(index=False))

    print("\n3. 불량 발생 상위 10개 모델:")
    top_models = con.execute("""
        SELECT
            model,
            COUNT(DISTINCT serial_number) AS drive_count,
            SUM(failure) AS failures,
            ROUND(SUM(failure) * 100.0 / COUNT(DISTINCT serial_number), 4) AS failure_rate_pct
        FROM drive_logs
        GROUP BY model
        HAVING SUM(failure) > 0
        ORDER BY failures DESC
        LIMIT 10;
    """).df()
    print(top_models.to_string(index=False))

    con.close()
    print(f"\n완료! DB 저장 위치: {DB_PATH}")

if __name__ == "__main__":
    ingest_raw_data()