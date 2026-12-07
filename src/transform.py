import os
import duckdb

PROC_DIR = "data/processed"
DB_PATH = os.path.join(PROC_DIR, "rossmann.duckdb")

conn = duckdb.connect(DB_PATH)

conn.execute("""
    CREATE OR REPLACE TABLE clean_train AS 
    SELECT 
        t.*,
        CAST(t.Date AS DATE) AS dt,
        EXTRACT(YEAR FROM CAST(t.Date AS DATE)) AS year,
        EXTRACT(MONTH FROM CAST(t.Date AS DATE)) AS month,
        EXTRACT(DAY FROM CAST(t.Date AS DATE)) AS day,
        EXTRACT(DAYOFWEEK FROM CAST(t.Date AS DATE)) AS day_of_week,
        s.*
    FROM raw_train t
    LEFT JOIN raw_store s ON t.Store = s.Store
""")

conn.execute("""
    CREATE OR REPLACE TABLE clean_test AS 
    SELECT 
        t.*,
        CAST(t.Date AS DATE) AS dt,
        EXTRACT(YEAR FROM CAST(t.Date AS DATE)) AS year,
        EXTRACT(MONTH FROM CAST(t.Date AS DATE)) AS month,
        EXTRACT(DAY FROM CAST(t.Date AS DATE)) AS day,
        EXTRACT(DAYOFWEEK FROM CAST(t.Date AS DATE)) AS day_of_week,
        s.*
    FROM raw_test t
    LEFT JOIN raw_store s ON t.Store = s.Store
""")

print(conn.execute("SHOW TABLES").fetchall())

conn.close()