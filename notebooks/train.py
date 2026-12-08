#!/usr/bin/env python
# coding: utf-8

# In[22]:


import os
import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


# In[6]:


PROC_DIR = "data/processed"
DB_PATH = os.path.join("..", PROC_DIR, "rossmann.duckdb")
conn = duckdb.connect(DB_PATH)


# In[11]:


conn.execute("SHOW TABLES").fetchall()


# In[12]:


conn.execute("DESCRIBE clean_train").df()


# In[17]:


conn.execute("SELECT MIN(dt) AS min_dt, MAX(dt) AS max_dt, COUNT(*) AS nb_lignes FROM clean_train ").df()


# In[18]:


conn.execute("SELECT MIN(dt) AS min_dt, MAX(dt) AS max_dt, COUNT(*) AS nb_lignes FROM clean_test ").df()


# In[21]:


test_dates = conn.execute("SELECT MIN(dt) AS min_dt, MAX(dt) AS max_dt FROM clean_test").df()
test_min = pd.to_datetime(test_dates["min_dt"].iloc[0])
test_max = pd.to_datetime(test_dates["max_dt"].iloc[0])

test_duration = test_max - test_min

train_max_df = conn.execute("SELECT MAX(dt) AS max_dt FROM clean_train").df()
train_max = pd.to_datetime(train_max_df["max_dt"].iloc[0])
cutoff_date = train_max - test_duration
cutoff_date


# In[33]:


df = conn.execute("SELECT * FROM clean_train").df()
df["dt"] = pd.to_datetime(df["dt"])
train_df = df[df["dt"] < cutoff_date].copy()
val_df = df[df["dt"] >= cutoff_date].copy()

drop_cols = ["Sales", "Customers", "Date", "dt", "Store_1"]
cat_cols = ["Store", "DayOfWeek", "day_of_week", "StoreType", "Assortment", "StateHoliday", "PromoInterval"]


for col in cat_cols:
    if col in train_df.columns:
        train_df[col] = train_df[col].astype(str).astype("category")
        val_df[col] = val_df[col].astype(str).astype("category")

feature_cols = [c for c in train_df.columns if c not in drop_cols]

X_train = train_df[feature_cols]
y_train = train_df["Sales"]
X_val = val_df[feature_cols]
y_val = val_df["Sales"]


model = LGBMRegressor(random_state=42)
model.fit(X_train, y_train)

val_preds = model.predict(X_val)

print(f"MAE: {mean_absolute_error(y_val, val_preds):.2f}")
print(f"RMSE: {root_mean_squared_error(y_val, val_preds):.2f}")


# In[41]:


cutoff_max = df["dt"].max()
last_cutoff = cutoff_max - test_duration
cutoffs = sorted([
    last_cutoff - pd.Timedelta(days=90),
    last_cutoff - pd.Timedelta(days=45),
    last_cutoff,
    ])

for cutoff in cutoffs:
    val_end = min(cutoff + test_duration, cutoff_max)


# In[42]:


for cutoff in cutoffs:
    val_end = min(cutoff + test_duration, cutoff_max)

    tr = df[df["dt"] < cutoff].copy()
    va = df[(df["dt"] >= cutoff) & (df["dt"] <= val_end)].copy()


# In[50]:


results = []

for cutoff in cutoffs:
    val_end = min(cutoff + test_duration, cutoff_max)

    tr = df[df["dt"] < cutoff].copy()
    va = df[(df["dt"] >= cutoff) & (df["dt"] <= val_end)].copy()

    for col in cat_cols:
        if col in tr.columns:
            tr[col] = tr[col].astype(str).astype("category")
            va[col] = va[col].astype(str).astype("category")

    X_tr, y_tr = tr[feature_cols], tr["Sales"]
    X_va, y_va = va[feature_cols], va["Sales"]

    model_cv = LGBMRegressor(random_state=42, force_row_wise=True)
    model_cv.fit(X_tr, y_tr)
    preds_cv = model_cv.predict(X_va)

    results.append({
        "cutoff": cutoff.strftime("%Y-%m-%d"),
        "val_end": val_end.strftime("%Y-%m-%d"),
        "n_tr": len(tr),
        "n_va": len(va),
        "MAE": mean_absolute_error(y_va, preds_cv),
        "RMSE": root_mean_squared_error(y_va, preds_cv),
        "RMSPE": rmspe(y_va.to_numpy(), preds_cv),
    })

cv_df = pd.DataFrame(results)
print(cv_df.to_string(index=False))
print("\nMoyennes :")
print(cv_df[["MAE", "RMSE", "RMSPE"]].mean().round(4))


# In[51]:


from itertools import product
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

param_grid = {
    "learning_rate": [0.05, 0.1],
    "num_leaves": [31, 63],
    "min_child_samples": [20, 50],
}

keys = list(param_grid.keys())
grid_results = []

for values in product(*param_grid.values()):
    params = dict(zip(keys, values))
    fold_scores = []

    for cutoff in cutoffs:
        val_end = min(cutoff + test_duration, cutoff_max)
        tr = df[df["dt"] < cutoff].copy()
        va = df[(df["dt"] >= cutoff) & (df["dt"] <= val_end)].copy()

        for col in cat_cols:
            if col in tr.columns:
                tr[col] = tr[col].astype(str).astype("category")
                va[col] = va[col].astype(str).astype("category")

        model_gs = LGBMRegressor(
            random_state=42,
            force_row_wise=True,
            n_jobs=-1,
            **params,
        )
        model_gs.fit(tr[feature_cols], tr["Sales"])
        preds_gs = model_gs.predict(va[feature_cols])

        fold_scores.append({
            "MAE": mean_absolute_error(va["Sales"], preds_gs),
            "RMSE": root_mean_squared_error(va["Sales"], preds_gs),
            "RMSPE": rmspe(va["Sales"].to_numpy(), preds_gs),
        })

    scores_df = pd.DataFrame(fold_scores)
    grid_results.append({
        **params,
        "MAE_moy": scores_df["MAE"].mean(),
        "RMSE_moy": scores_df["RMSE"].mean(),
        "RMSPE_moy": scores_df["RMSPE"].mean(),
    })

grid_df = pd.DataFrame(grid_results).sort_values("RMSPE_moy")
print(grid_df.to_string(index=False))


# In[ ]:


get_ipython().system('jupyter nbconvert --to script train.ipynb')

