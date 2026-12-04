"""Score a Jira sprint export with the Group 8 XGBoost spillover model.

Usage:
    python ml/score_jira_export.py samples/jira_export.csv \
        --midpoint 2026-11-30 --sprint-days 14

Writes <input>_scored.csv (every task with risk_probability, top_risk_factors)
and delay_report.csv (only tasks predicted to be delayed). Import either file
into the SprintSense app; it uses the model's scores as they are.
"""
import argparse
import os
import joblib
import numpy as np
import pandas as pd

DONE = {"done", "closed", "complete", "completed", "released"}


def find(df, *names):
    low = {c.strip().lower(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    return None


def parse_dates(col):
    """Jira's export format (30/Nov/26 9:15 AM) first, then ISO (2026-11-30 09:15)."""
    jira = pd.to_datetime(col, format="%d/%b/%y %I:%M %p", errors="coerce")
    return jira.fillna(pd.to_datetime(col[jira.isna()], format="mixed", errors="coerce"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "best_model.joblib"))
    ap.add_argument("--midpoint", help="Prediction time, YYYY-MM-DD or 'YYYY-MM-DD HH:MM:SS' (default: latest Updated date)")
    ap.add_argument("--sprint-days", type=float, default=14)
    a = ap.parse_args()

    bundle = joblib.load(a.model)
    model, threshold = bundle["model"], float(bundle["threshold"])

    df = pd.read_csv(a.csv)
    c_type = find(df, "issue type")
    c_status = find(df, "status")
    c_created = find(df, "created")
    c_updated = find(df, "updated")
    if c_type:
        df = df[~df[c_type].str.lower().isin(["epic", "sub-task", "subtask"])]
    df = df[~df[c_status].str.strip().str.lower().isin(DONE)].copy()

    created = parse_dates(df[c_created])
    updated = parse_dates(df[c_updated])
    if a.midpoint:
        midpoint = pd.Timestamp(a.midpoint)
        if len(a.midpoint) <= 10:  # date only: use the end of that working day
            midpoint += pd.Timedelta(hours=18)
    else:
        midpoint = updated.max().normalize() + pd.Timedelta(hours=18)

    # Same 7 features the model was trained on (notebook section 6).
    X = pd.DataFrame({
        "age_days": (midpoint - created).dt.total_seconds().clip(lower=0) / 86400,
        "sprint_duration_days": a.sprint_days,
        "days_since_change": (midpoint - updated).dt.total_seconds().clip(lower=0) / 86400,
        # Change counts need Jira's changelog; use exported columns if present, else 0.
        "status_change_count": df[find(df, "status changes")] if find(df, "status changes") else 0,
        "reassignment_count": df[find(df, "reassignments")] if find(df, "reassignments") else 0,
        "priority_change_count": df[find(df, "priority changes")] if find(df, "priority changes") else 0,
        "status_at_midpoint": df[c_status].str.lower().str.strip().str.replace(r"\s+", " ", regex=True),
    }, index=df.index)[bundle["features"]]

    df["risk_probability"] = model.predict_proba(X)[:, 1].round(4)
    df["predicted_delayed"] = np.where(df["risk_probability"] >= threshold, "Yes", "No")

    # Top 3 SHAP reasons per task, as in notebook section 19.
    try:
        import shap
        pre, clf = model.named_steps["preprocessor"], model.named_steps["classifier"]
        Xt = pre.transform(X)
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
        sv = shap.TreeExplainer(clf)(Xt).values
        names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
        reasons = []
        for i, row in enumerate(sv):
            agg = {}
            for v, n in zip(row, names):
                f = "status_at_midpoint" if n.startswith("status_at_midpoint_") else n
                agg[f] = agg.get(f, 0) + v
            top = [f for f, v in sorted(agg.items(), key=lambda t: -t[1]) if v > 0][:3]
            reasons.append("; ".join(f"{f.replace('_', ' ')} = {X.iloc[i][f] if isinstance(X.iloc[i][f], str) else round(float(X.iloc[i][f]), 1)}" for f in top))
        df["top_risk_factors"] = reasons
    except Exception as e:  # SHAP is optional
        print("SHAP explanations skipped:", e)

    out = a.csv.rsplit(".", 1)[0] + "_scored.csv"
    df.sort_values("risk_probability", ascending=False).to_csv(out, index=False)
    late = df[df["predicted_delayed"] == "Yes"].sort_values("risk_probability", ascending=False)
    late.to_csv("delay_report.csv", index=False)
    print(f"Scored {len(df)} open tasks at threshold {threshold:.2f}: {len(late)} predicted to be delayed.")
    print(f"Wrote {out} and delay_report.csv")


if __name__ == "__main__":
    main()
