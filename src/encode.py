import os
import duckdb

PROC_DIR = "data/processed"
DB_PATH = os.path.join(PROC_DIR, "rossmann.duckdb")

conn = duckdb.connect(DB_PATH)

conn.execute("""
    CREATE OR REPLACE TABLE clean_train AS 
    SELECT 
        *,
        CASE StoreType 
            WHEN 'a' THEN 1 
            WHEN 'b' THEN 2 
            WHEN 'c' THEN 3 
            WHEN 'd' THEN 4 
            ELSE 0 
        END AS StoreType_encoded,
        CASE Assortment 
            WHEN 'a' THEN 1 
            WHEN 'b' THEN 2 
            WHEN 'c' THEN 3 
            ELSE 0 
        END AS Assortment_encoded
    FROM clean_train
""")

conn.close()