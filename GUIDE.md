# SprintSense: guide for the team

SprintSense is an early-warning app for sprints. It answers three questions for a project manager:
1. Will my sprint finish on time?
2. Which tasks are in danger, and why?
3. What should I do about it, and how do I tell others?

Open it by double-clicking `dist/sprintsense.html` (works offline in any browser).

## Risk labels
Each unfinished task gets a risk %: the model's estimated chance it finishes after the sprint end.

| Label | Risk % | Action |
|---|---|---|
| Likely late (high risk) | 70% or more | Act today |
| Watch (medium risk) | 50–69% | Ask at stand-up |
| On track (low risk) | under 50% | No action |
| Done | – | Not scored |

Sprint status uses the forecast (expected share of open tasks finishing on time):
On track ≥ 50%, At risk 30–50%, Off track < 30%.

## Screens
- **Workspace menu:** "Sample: open-source teams" = our TAWOS data (35 projects, 2,116 sprints). "My projects" = sprints you import.
- **Portfolio:** all projects. On-time rate all-time, a mini chart of the last 12 sprints, status over the last 5 sprints.
- **Project:** bar chart and list of one project's sprints. Click a bar or row to open a sprint.
- **Sprint › Overview:** forecast ring, open / likely late / watch / not-updated counts, "Needs attention" list (reason + next step + Plan button), insights, risk by workflow stage, workload.
- **Sprint › Tasks:** full task list with filters and sorting. Click a task for details (reasons, next step, add to plan).
- **Sprint › Board:** Kanban board with risk on every card (red edge = likely late).
- **Sprint › Team:** workload and risk per person.
- **Sprint › Status report:** ready-made report (status, key risks, agreed actions). Copy or download.
- **Action plan:** follow-ups with owner and due date; tick off when done; export as CSV.
- **Import sprint:** upload a CSV from Jira, Azure DevOps or a spreadsheet → match columns → enter sprint dates → Analyse. Data stays in your browser.
- **Recent:** shortcuts to sprints you opened. **Help:** export instructions and how risk is estimated.

## How our model is used
**Training (notebook, reproduced by `ml/train_model.py`):**
- Project 4 kept aside to test on an unseen team.
- The rest split by date, not randomly: training = sprints before 20 Nov 2017 (7,689 records), validation = Nov 2017 – Apr 2019 (2,274), test = after 21 Apr 2019 (2,312).
- No task appears in two parts. Results on test: F1 0.8295, average precision 0.7408.
- Notebook threshold: 0.33, chosen on validation for best F1.

**In the app:**
- The same trained XGBoost model (200 trees) is exported to `data/model.json` by `ml/export_for_web.py` and run in the browser. Its scores match Python on all 14,854 records.
- For each task the app builds the same 7 inputs: status, age, days since last update, sprint length, and the number of status, owner and priority changes (0 if not in the file).
- The app does not retrain and does not use 0.33. At 0.33 about 98% of tasks are flagged, so the app shows three levels (0.70 / 0.50) instead.
- Reasons come from which inputs pushed the score up most along the tree paths, turned into plain sentences. Suggested next steps are simple rules.

**Which sample sprints are genuine predictions:**
- Sprints after April 2019, and all of Project 4, were never seen in training. Use these to compare "forecast vs actual result" in a demo (e.g. Project 12, 2019 Sprint 18).
- Sprints before Nov 2017 were training data, so their predictions are too optimistic.

## Limitations
- Many false alarms: the tool supports the PM's judgement and doesn't replace it.
- "Late" = resolved after the sprint end date (a proxy).
- A standard Jira CSV has no change history, so three inputs are 0 unless added.
- Trained on open-source teams up to 2020; needs testing on newer, company data.
- No ticket text or personal data is used; scores rate tasks, not people.
