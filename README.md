# SprintSense

A web app that helps project managers spot sprint tasks likely to finish late, see why, plan actions and share a status report.


## Dashboard
https://sprint-sense.netlify.app/

SprintSense turns our XGBoost model into a tool a project manager can use without any data-science skills. The PM exports the current sprint from Jira as a CSV file and drops it into SprintSense. The app matches the Jira columns automatically and asks for the sprint start date, end date and the date to analyse "as of". It then calculates the same seven inputs the model was trained on and scores every open task, all inside the browser. Each task gets a probability of finishing late and a risk level: Likely late (70% or more), Watch (50–69%) or On track (under 50%). The Overview shows a sprint forecast, the riskiest tasks with reasons in plain words and a suggested next step, and short insights about bottlenecks and stale work. From there the PM can add follow-ups to an action plan, check the Board and Team views, and download a status report for stakeholders. No data is uploaded to any server.

## Original Data Source

The original data was obtained from the [TAWOS dataset](https://github.com/SOLAR-group/TAWOS).

The prepared dataset (Final_Sprint_Dataset.csv) and Sprint.csv are available in the ml/input/ folder.

Due to their large file sizes, Issue.csv and Change_Log.csv are not included in this repository.

To reproduce the full data preparation process:

1. Download the original TAWOS database from the official repository.
2. Import the database into MySQL.
3. Export the Issue, Sprint and Change_Log tables as CSV files.
4. Place the CSV files in the input location specified in the combined Jupyter notebook.
5. Run the data preparation and modelling sections of the notebook.


See GUIDE.md for what every screen does and how the model is used.

## Run it

**Quickest:** double-click `dist/sprintsense.html`. It opens in any browser, works offline, and includes the sample workspace.

**As a website** (for hosting, e.g. GitHub Pages or Netlify): upload the contents of `dist/web/`.
To try that version locally:
```
cd dist/web
python -m http.server 8000
```
then open http://localhost:8000

## Folder layout
```
app/
  index.template.html   page layout and styles
  app.js                all app logic (screens, import, risk engine, reports)
data/
  model.json            trained model in browser format (made by ml/export_for_web.py)
  tawos.json            sample workspace data (made by ml/export_for_web.py)
  example_jira_export.csv  "Try an example file" on the import page
ml/
  input/                Final_Sprint_Dataset.csv, Sprint.csv
  train_model.py        step 1: trains the model (same code as the notebook)
  export_for_web.py     step 2: writes data/model.json and data/tawos.json
  score_jira_export.py  optional: score a Jira CSV in Python
samples/                Jira-format CSVs to import into the app
build.py                step 3: builds dist/ from app/ and data/
dist/                   built app (ready to use)
```

## Rebuild from scratch
```
pip install -r requirements.txt
python ml/train_model.py      # expect: test F1 0.8295, AP 0.7408, threshold 0.33
python ml/export_for_web.py
python build.py
```
After editing `app/app.js` or `app/index.template.html`, only `python build.py` is needed.

## How the app uses the model
`ml/export_for_web.py` converts the XGBoost trees to JSON; `engine()` in `app/app.js` evaluates them in the browser and gives the same scores as Python
(checked on all 14,854 records). Risk levels: Likely late ≥ 70%, Watch 50–70%, On track < 50%. The reasons shown per task come from each feature's
contribution along the tree paths, translated into plain language.

## Notes
- Imported sprints are stored in the browser (localStorage) only.
- A standard Jira CSV has no change history, so status changes, reassignments and priority changes count as 0 unless those columns are included.
- The sample workspace is the public TAWOS Jira dataset; it has no task titles, owners or project names.
