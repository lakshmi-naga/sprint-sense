"""Step 2: convert the trained model and the dataset into the JSON files the web app uses.

    python ml/export_for_web.py

Writes data/model.json (the model's trees, so the browser can score tasks)
and data/tawos.json (the sample workspace: sprints and tasks).
Then run `python build.py` to rebuild the app.

Note: the pipeline hands XGBoost a sparse matrix, so zeros count as "missing".
The browser code (app/app.js, function engine) does the same.
"""
import json, os, joblib, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
b = joblib.load(os.path.join(HERE, "output", "best_model.joblib"))
m = b["model"]
pre, clf = m.named_steps["preprocessor"], m.named_steps["classifier"]
sc, oh = pre.named_transformers_["numerical"], pre.named_transformers_["categorical"]
booster = clf.get_booster()
base = float(json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"].strip("[]"))

trees = []
for dump in booster.get_dump(dump_format="json", with_stats=True):
    nodes = {}
    def walk(n):  # store each node; internal nodes get the cover-weighted mean of their leaves
        if "leaf" in n:
            nodes[n["nodeid"]] = [-1, 0, 0, 0, 0, n["leaf"]]
            return n["leaf"], n["cover"]
        vals = [walk(c) for c in n["children"]]
        cov = sum(c for _, c in vals)
        v = sum(a * c for a, c in vals) / cov
        nodes[n["nodeid"]] = [int(n["split"][1:]), n["split_condition"], n["yes"], n["no"], n["missing"], v]
        return v, cov
    walk(json.loads(dump))
    trees.append([[*nodes[i][:5], round(nodes[i][5], 7)] if i in nodes else [-1, 0, 0, 0, 0, 0] for i in range(max(nodes) + 1)])

model_json = {"num": b["features"][:6], "mean": list(map(float, sc.mean_)), "scale": list(map(float, sc.scale_)),
              "cats": list(oh.categories_[0]), "base_margin": float(np.log(base / (1 - base))), "trees": trees}
json.dump(model_json, open(os.path.join(ROOT, "data", "model.json"), "w"), separators=(",", ":"))

d = pd.read_csv(os.path.join(HERE, "input", "Final_Sprint_Dataset.csv"))
sp = pd.read_csv(os.path.join(HERE, "input", "Sprint.csv")).set_index("ID")
d["status_at_midpoint"] = d["status_at_midpoint"].str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
statuses = sorted(d.status_at_midpoint.unique()); si = {s: i for i, s in enumerate(statuses)}
sids = sorted(d.sprint_id.unique()); sx = {s: i for i, s in enumerate(sids)}
mid = d.groupby("sprint_id").midpoint.first()
sprints = [[int(s), int(sp.loc[s, "Project_ID"]), str(sp.loc[s, "Name"]).strip(), str(sp.loc[s, "Start_Date"])[:16],
            str(sp.loc[s, "End_Date"])[:16], str(mid[s])[:16]] for s in sids]
tasks = [[int(r.issue_id), sx[r.sprint_id], round(r.age_days, 4), round(r.sprint_duration_days, 4), round(r.days_since_change, 4),
          int(r.status_change_count), int(r.reassignment_count), int(r.priority_change_count), si[r.status_at_midpoint], int(r.spilled_over)]
         for r in d.itertuples()]
json.dump({"statuses": statuses, "sprints": sprints, "tasks": tasks}, open(os.path.join(ROOT, "data", "tawos.json"), "w"), separators=(",", ":"))
print(f"Wrote data/model.json ({len(trees)} trees) and data/tawos.json ({len(sprints)} sprints, {len(tasks)} tasks)")
