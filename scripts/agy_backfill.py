"""Complète les moments clés Antigravity des clips restés sans réponse (quota Google atteint).

Boucle : pour chaque vidéo (Reno d'abord, angle de profil), relance `agy_bench annotate`, qui ne
retraite que les clips sans réponse. Si le quota est encore atteint, attend la remise à zéro
annoncée par agy (« Resets in 2h6m17s ») + 5 min, puis recommence. S'arrête quand tout est
annoté ou après --max-hours. Écrit logs/agy_backfill.done à la fin.

Ne touche jamais aux verdicts. Usage : .venv-mlx/bin/python scripts/agy_backfill.py
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "data" / "annotations" / "videos"
LOG = ROOT / "logs" / "agy_backfill.log"
DONE = ROOT / "logs" / "agy_backfill.done"
PRIORITY = ["9ukzMorOT9g"]  # Reno, profil fixe


def note(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def missing(d: Path) -> tuple[int, int]:
    """(clips sans réponse, dont refus par quota)."""
    import pandas as pd
    n = len(pd.read_csv(d / "squats.csv"))
    raw = d / "agy_raw"
    miss, quota = 0, 0
    for c in pd.read_csv(d / "squats.csv").clip_id:
        f = raw / f"{c}.json"
        j = json.loads(f.read_text()) if f.exists() else {}
        if not j.get("answer"):
            miss += 1
            quota += "quota" in (j.get("stderr") or "").lower()
    return miss, quota if n else 0


def reset_seconds(d: Path) -> int | None:
    best = None
    for f in (d / "agy_raw").glob("*.json"):
        m = re.search(r"Resets in (?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", f.read_text())
        if m and any(m.groups()):
            s = int(m[1] or 0) * 3600 + int(m[2] or 0) * 60 + int(m[3] or 0)
            age = time.time() - f.stat().st_mtime
            s = max(0, int(s - age))
            best = s if best is None else min(best, s)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=20)
    ap.add_argument("--model", default="gemini-4-neon-medium", help="modèle agy (voir `agy models`)")
    a = ap.parse_args()
    t_end = time.time() + a.max_hours * 3600
    DONE.unlink(missing_ok=True)
    prev_total, stalls = None, 0
    while time.time() < t_end:
        dirs = [d for d in VIDEOS.iterdir() if (d / "squats.csv").exists()]
        dirs.sort(key=lambda d: (d.name not in PRIORITY, d.name))
        todo = [(d, *missing(d)) for d in dirs]
        todo = [t for t in todo if t[1] > 0]
        if not todo:
            note("tous les clips ont leurs moments agy")
            DONE.write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
            return 0
        total = sum(t[1] for t in todo)
        # Échecs hors quota (503 « no capacity », réponse invalide) : on ne boucle pas sans fin.
        if prev_total is not None and total >= prev_total:
            stalls += 1
            if stalls >= 3:
                note(f"arrêt : {total} clips toujours en échec après 3 passes sans progrès")
                DONE.write_text(f"stalled {total}\n")
                return 1
            note(f"pas de progrès : pause 10 min ({stalls}/3)")
            time.sleep(600)
        else:
            stalls = 0
        prev_total = total
        note(f"{total} clips sans moments dans {len(todo)} vidéos (modèle {a.model})")
        wait = None
        for d, miss, _ in todo:
            note(f"annotate {d.name} ({miss} clips)")
            with open(ROOT / "logs" / f"agy_annotate_{d.name}.log", "a") as fh:
                subprocess.run([sys.executable, "-m", "src.agy_bench", "annotate", "--squats",
                                str(d / "squats.csv"), "--jobs", "3", "--model", a.model], cwd=ROOT, stdin=subprocess.DEVNULL,
                               stdout=fh, stderr=subprocess.STDOUT)
            miss2, quota = missing(d)
            note(f"  {d.name} : reste {miss2} (quota {quota})")
            if quota:
                wait = reset_seconds(d)
                break
        if wait is not None:
            wait = (wait or 3600) + 300
            note(f"quota atteint : pause {wait // 60} min")
            time.sleep(wait)
    note("arrêt : durée maximale atteinte")
    DONE.write_text("timeout\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
