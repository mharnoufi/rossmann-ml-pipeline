import os
import duckdb
import pandas as pd

PROC_DIR = "data/processed"
DB_PATH = os.path.join(PROC_DIR, "rossmann.duckdb")

conn = duckdb.connect(DB_PATH)
df = conn.execute("SELECT * FROM clean_train").fetchdf()
conn.close()

missing_count = df.isnull().sum()
missing_pct = (df.isnull().mean() * 100).round(2)

summary = pd.DataFrame({
    'missing_count': missing_count,
    'missing_percentage': missing_pct
})

print(summary[summary['missing_count'] > 0])