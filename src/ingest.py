import os
import pandas as pd
import duckdb

RAW_PATH = "data/raw"
PROC_DIR = "data/processed"
DB_PATH = os.path.join(PROC_DIR, "rossmann.duckdb")

os.makedirs(PROC_DIR, exist_ok=True)

conn = duckdb.connect(DB_PATH)
store_df = pd.read_csv(os.path.join(RAW_PATH,"store.csv"))
conn.execute("CREATE OR REPLACE TABLE raw_store AS SELECT * FROM store_df")

train_df = pd.read_csv(os.path.join(RAW_PATH,"train.csv"))
conn.execute("CREATE OR REPLACE TABLE raw_train AS SELECT * FROM train_df")

test_df = pd.read_csv(os.path.join(RAW_PATH,"test.csv"))
conn.execute("CREATE OR REPLACE TABLE raw_test AS SELECT * FROM test_df")

conn.execute("SHOW TABLES")

conn.close()
