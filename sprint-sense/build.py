"""Build SprintSense from the source in app/ and data/.

    python build.py

Creates:
  dist/sprintsense.html   single file, open it by double-clicking (data embedded)
  dist/web/               index.html + data/ for hosting on any web server
"""
import os, shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
rd = lambda *p: open(os.path.join(ROOT, *p), encoding="utf-8").read()

template = rd("app", "index.template.html")
app = rd("app", "app.js")
example = rd("data", "example_jira_export.csv").strip()
head = '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"></head><body>\n'
page = template.replace("__EXAMPLE__", example).replace("__APP__", app)

os.makedirs(os.path.join(ROOT, "dist", "web", "data"), exist_ok=True)
# hosted version: loads data/*.json
open(os.path.join(ROOT, "dist", "web", "index.html"), "w", encoding="utf-8").write(head + page + "\n</body></html>\n")
for f in ("model.json", "tawos.json"):
    shutil.copy(os.path.join(ROOT, "data", f), os.path.join(ROOT, "dist", "web", "data", f))
# standalone version: data embedded so it works from file://
inline = ('<script type="application/json" id="inline-model">' + rd("data", "model.json") + "</script>\n"
          '<script type="application/json" id="inline-sample">' + rd("data", "tawos.json") + "</script>\n")
open(os.path.join(ROOT, "dist", "sprintsense.html"), "w", encoding="utf-8").write(head + inline + page + "\n</body></html>\n")
print("Built dist/sprintsense.html and dist/web/")
