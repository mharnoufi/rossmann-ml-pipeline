from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def rmspe(y_true, y_pred):
    mask = y_true > 0
    return np.sqrt(np.mean(((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2))


BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = PROCESSED_DIR / "clean_train.csv"

train = pd.read_csv(BASE_DIR / "data" / "raw" / "train.csv", low_memory=False)
store = pd.read_csv(BASE_DIR / "data" / "raw" / "store.csv", low_memory=False)

df = train.merge(store, on="Store", how="left")
df.to_csv(DATA_PATH, index=False)

df = pd.read_csv(DATA_PATH, low_memory=False)
df["dt"] = pd.to_datetime(df["Date"])
df = df.sort_values("dt").reset_index(drop=True)

df["year"] = df["dt"].dt.year
df["month"] = df["dt"].dt.month
df["day"] = df["dt"].dt.day
df["dayofyear"] = df["dt"].dt.dayofyear

if "Open" in df.columns:
    df = df[df["Open"] == 1].copy()
df = df[df["Sales"] > 0].copy()

cat_cols = [
    "Store",
    "DayOfWeek",
    "StateHoliday",
    "StoreType",
    "Assortment",
    "PromoInterval",
]

for col in cat_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).astype("category")

feature_cols = [
    "Store",
    "DayOfWeek",
    "Promo",
    "StateHoliday",
    "SchoolHoliday",
    "StoreType",
    "Assortment",
    "CompetitionDistance",
    "CompetitionOpenSinceMonth",
    "CompetitionOpenSinceYear",
    "Promo2",
    "Promo2SinceWeek",
    "Promo2SinceYear",
    "PromoInterval",
    "year",
    "month",
    "day",
    "dayofyear",
]

cutoff = df["dt"].max() - pd.Timedelta(days=46)
tr = df[df["dt"] < cutoff].copy()
va = df[df["dt"] >= cutoff].copy()

model = LGBMRegressor(
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=20,
    random_state=42,
    n_jobs=-1,
    force_row_wise=True,
)
model.fit(tr[feature_cols], tr["Sales"])
preds = model.predict(va[feature_cols])

print(f"MAE  : {mean_absolute_error(va['Sales'], preds):.2f}")
print(f"RMSE : {root_mean_squared_error(va['Sales'], preds):.2f}")
print(f"RMSPE: {rmspe(va['Sales'].to_numpy(), preds):.4f}")

joblib.dump(model, BASE_DIR / "model_lgbm_rossmann.joblib")