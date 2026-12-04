"""Step 1: train the spillover model exactly as in the notebook (Part 2).

    python ml/train_model.py

Reads ml/input/Final_Sprint_Dataset.csv and ml/input/Sprint.csv,
writes ml/output/best_model.joblib and prints the test results
(expected: F1 0.8295, average precision 0.7408, threshold 0.33).
"""
import os, joblib, numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "input", "Final_Sprint_Dataset.csv"))
sprints = pd.read_csv(os.path.join(HERE, "input", "Sprint.csv"))
sd = sprints[["ID", "End_Date"]].rename(columns={"ID": "sprint_id", "End_Date": "sprint_end"})
sd["sprint_end"] = pd.to_datetime(sd["sprint_end"], errors="coerce")
df = df.merge(sd, on="sprint_id", how="left", validate="many_to_one")
df["midpoint"] = pd.to_datetime(df["midpoint"])
df["status_at_midpoint"] = df["status_at_midpoint"].str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
df = df.sort_values("midpoint").reset_index(drop=True)

num = ["age_days", "sprint_duration_days", "days_since_change", "status_change_count", "reassignment_count", "priority_change_count"]
cat = ["status_at_midpoint"]
feat, target = num + cat, "spilled_over"

# hold out the largest project, chronological 70/15/15 split, no repeated issues
heldout = df["project_id"].value_counts().idxmax()
dev = df[df.project_id != heldout]
dates = dev["midpoint"].drop_duplicates().sort_values().reset_index(drop=True)
tc, vc = dates.iloc[int(len(dates) * .70)], dates.iloc[int(len(dates) * .85)]
tr = dev[(dev.midpoint < tc) & (dev.sprint_end < tc)]
va = dev[(dev.midpoint >= tc) & (dev.midpoint < vc) & (dev.sprint_end < vc)]
te = dev[dev.midpoint >= vc]
va = va[~va.issue_id.isin(tr.issue_id)]
te = te[~te.issue_id.isin(set(tr.issue_id) | set(va.issue_id))]

pre = ColumnTransformer([("numerical", StandardScaler(), num), ("categorical", OneHotEncoder(handle_unknown="ignore"), cat)])
model = Pipeline([("preprocessor", clone(pre)), ("classifier", XGBClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
    objective="binary:logistic", eval_metric="logloss", random_state=42, n_jobs=2))]).fit(tr[feat], tr[target])

vp = model.predict_proba(va[feat])[:, 1]
ths = np.arange(0.10, 0.91, 0.01)
thr = float(ths[np.argmax([f1_score(va[target], (vp >= t).astype(int), zero_division=0) for t in ths])])
p = model.predict_proba(te[feat])[:, 1]
pr = (p >= thr).astype(int)
print(f"train/val/test: {len(tr)}/{len(va)}/{len(te)}  threshold {thr:.2f}")
print(f"test F1 {f1_score(te[target], pr):.4f}  AP {average_precision_score(te[target], p):.4f}  "
      f"precision {precision_score(te[target], pr):.4f}  recall {recall_score(te[target], pr):.4f}")

os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
joblib.dump({"model": model, "model_name": "XGBoost", "threshold": thr, "features": feat},
            os.path.join(HERE, "output", "best_model.joblib"))
print("Saved ml/output/best_model.joblib")
