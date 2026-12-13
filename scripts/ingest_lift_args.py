"""Arguments d'ingestion d'une vidéo, relus dans son ingest.summary.json (squat).

Usage : python scripts/ingest_lift_args.py <video_id>  → « --sex … --weight-class … --division … --meet … --broadcast … »
"""
import json
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s = json.loads((ROOT / "data" / "annotations" / "videos" / sys.argv[1] / "ingest.summary.json").read_text())
sex, wc, div = s["category"].split(" ", 2)
args = ["--sex", sex, "--weight-class", wc, "--division", div, "--meet", s["meet"]]
if s.get("broadcast") and s["broadcast"] != "chemnitz2025":
    args += ["--broadcast", s["broadcast"]]
print(" ".join(shlex.quote(a) for a in args))
