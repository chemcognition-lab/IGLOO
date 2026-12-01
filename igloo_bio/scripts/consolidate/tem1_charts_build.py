"""Inline the chart JSON into the template and write the standalone chart page.

Example:
    python3 scripts/consolidate/tem1_charts_build.py
"""
import json
import os
import sys

TPL = "scripts/consolidate/tem1_charts_template.html"
DATA = "results/consolidated/tem1/tem1_viz_data.json"
OUT = "results/consolidated/tem1/tem1_charts.html"
TOKEN = "/*__DATA__*/"

tpl = open(TPL).read()
if TOKEN not in tpl:
    sys.exit(f"{TPL}: placeholder {TOKEN} not found")
raw = open(DATA).read()
json.loads(raw)  # fail loudly on malformed data rather than shipping a blank page
# </script> inside the payload would end the block early; nothing else needs escaping
safe = raw.replace("</", "<\\/")
html = tpl.replace(TOKEN, safe)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write(html)
print(f"wrote {OUT}  ({os.path.getsize(OUT)/1024:.0f} KB)")
