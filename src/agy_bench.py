"""Benchmark : Antigravity (CLI `agy`, modèles Gemini) peut-il pré-annoter les moments clés d'un squat ?

Pour chaque clip revu à la main (30 clips, 24 s chacun), on extrait localement des images à 2 i/s,
regroupées en planches de 12 vignettes avec l'instant écrit sur chaque vignette. Seules ces planches
sont envoyées à l'agent, dans un dossier temporaire isolé (rien d'autre du projet ne sort).
L'agent rend en JSON : début de la descente, point bas, fin du mouvement, et une description.
On compare ensuite aux horodatages de la revue manuelle (t_move_start, t_bottom, t_move_end).

L'agent ne pose AUCUN verdict : les labels restent ceux des arbitres.

Usage (venv .venv-mlx) :
    python -m src.agy_bench run [--only CLIP_ID ...] [--model gemini-4-neon-medium] [--jobs 3]
    python -m src.agy_bench score
    python -m src.agy_bench annotate --squats data/annotations/videos/<id>/squats.csv
        → écrit <id>/moments_agy.csv (t_move_start, t_bottom, t_move_end en temps vidéo absolu,
          essai_termine, description) ; squats.csv n'est pas modifié.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"
CLIPS = ROOT / "data" / "clips"
OUT = ROOT / "data" / "predictions" / "agy_bench"
AGY = Path.home() / ".gemini" / "bin" / "agy"

FPS = 2.0
TILE_W = 320
GRID = (4, 3)  # colonnes, lignes → 12 vignettes par planche

SCHEMA = {
    "type": "object",
    "properties": {
        "t_move_start": {"type": ["number", "null"]},
        "t_bottom": {"type": ["number", "null"]},
        "t_move_end": {"type": ["number", "null"]},
        "essai_termine": {"type": "boolean"},
        "description": {"type": "string"},
    },
    "required": ["t_move_start", "t_bottom", "t_move_end", "essai_termine", "description"],
}

PROMPT = """Les fichiers sheet_1.jpg à sheet_{n}.jpg de ce dossier sont des planches d'images tirées \
d'une vidéo de squat de compétition de force athlétique (IPF), {dur:.0f} s en tout, à raison de 2 images \
par seconde. Chaque vignette porte en jaune l'instant en secondes depuis le début de la vidéo ; on lit \
les vignettes de gauche à droite puis de haut en bas, et les planches dans l'ordre.

Ouvre et regarde toutes les planches, puis donne, en secondes depuis le début de la vidéo :
- t_move_start : l'instant où l'athlète, debout avec la barre, commence à descendre ;
- t_bottom : le point le plus bas de la descente ;
- t_move_end : l'instant où l'athlète est revenu debout, genoux verrouillés ; si l'essai échoue \
(pas de remontée, barre reprise par les suiveurs), l'instant où le mouvement s'arrête ;
- essai_termine : true si l'athlète remonte complètement seul ;
- description : une ou deux phrases factuelles sur ce qui se passe.
Ne juge pas la validité de l'essai. Ne modifie aucun fichier et n'exécute aucune commande."""


def clips_table() -> pd.DataFrame:
    df = pd.read_csv(ANN / "squats_v0.csv")
    df = df[df.review_status == "validated"].copy()
    for c in ("t_move_start", "t_bottom", "t_move_end"):
        df[f"ref_{c}"] = df[c] - df.t_start
    df["dur"] = df.t_end - df.t_start
    return df.reset_index(drop=True)


def make_sheets(clip: Path, dst: Path) -> tuple[int, float]:
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps
    times = np.arange(0, dur - 1e-6, 1 / FPS)
    tiles = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, f = cap.read()
        if not ok:
            break
        im = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        im = im.resize((TILE_W, int(im.height * TILE_W / im.width)))
        d = ImageDraw.Draw(im)
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
        except OSError:
            font = ImageFont.load_default()
        label = f"t={t:.1f}s"
        d.rectangle([4, 4, 4 + 11 * len(label) + 8, 32], fill=(0, 0, 0))
        d.text((8, 6), label, fill=(255, 220, 0), font=font)
        tiles.append(im)
    cap.release()
    cols, rows = GRID
    per = cols * rows
    th = tiles[0].height
    k = 0
    for s in range(0, len(tiles), per):
        sheet = Image.new("RGB", (cols * TILE_W, rows * th), (40, 40, 40))
        for j, im in enumerate(tiles[s:s + per]):
            sheet.paste(im, ((j % cols) * TILE_W, (j // cols) * th))
        k += 1
        sheet.save(dst / f"sheet_{k}.jpg", quality=85)
    return k, dur


def run_one(r, model: str, timeout: int, out_dir: Path = OUT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / f"{r.clip_id}.json"
    with tempfile.TemporaryDirectory(prefix="agy_") as tmp:
        tmp = Path(tmp)
        n, dur = make_sheets(CLIPS / f"{r.clip_id}.mp4", tmp)
        (tmp / "schema.json").write_text(json.dumps(SCHEMA))
        cmd = [str(AGY), "-p", PROMPT.format(n=n, dur=dur), "--model", model, "--mode", "plan",
               "--output-format", "json", "--json-schema", "schema.json",
               "--print-timeout", f"{timeout}s"]
        t = time.time()
        try:
            p = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=timeout + 60)
            raw, err = p.stdout, p.stderr[-2000:]
        except subprocess.TimeoutExpired:
            raw, err = "", "timeout"
        rec = {"clip_id": r.clip_id, "model": model, "seconds": round(time.time() - t, 1), "n_sheets": n,
               "stderr": err}
        try:
            j = json.loads(raw)
            rec["agy"] = j
            ans = j.get("structured_output") or j.get("result") or j.get("response")
            if isinstance(ans, str) and ans.strip():
                ans = json.loads(ans[ans.find("{"): ans.rfind("}") + 1])
            rec["answer"] = ans if isinstance(ans, dict) else None
        except Exception as e:  # noqa: BLE001
            rec["agy_raw"] = raw[-4000:]
            rec["answer"] = None
            rec["parse_error"] = repr(e)
    res_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2))
    a = rec.get("answer") or {}
    if "ref_t_move_start" in r:
        print(f"  {r.clip_id}  {rec['seconds']:>5} s  start={a.get('t_move_start')} (ref {r.ref_t_move_start:.1f})  "
              f"bottom={a.get('t_bottom')} (ref {r.ref_t_bottom:.1f})  end={a.get('t_move_end')} "
              f"(ref {r.ref_t_move_end:.1f})", flush=True)
    else:
        print(f"  {r.clip_id}  {rec['seconds']:>5} s  start={a.get('t_move_start')} bottom={a.get('t_bottom')} "
              f"end={a.get('t_move_end')} termine={a.get('essai_termine')}", flush=True)
    return rec


def annotate(squats: Path, model: str, jobs: int, timeout: int) -> None:
    """Pré-annotation des moments clés pour des clips non revus (le verdict n'est jamais touché)."""
    df = pd.read_csv(squats)
    raw_dir = squats.parent / "agy_raw"
    todo = [r for _, r in df.iterrows() if not (raw_dir / f"{r.clip_id}.json").exists()
            or not json.loads((raw_dir / f"{r.clip_id}.json").read_text()).get("answer")]
    print(f"{len(todo)}/{len(df)} clips → agy ({model}), {jobs} en parallèle", flush=True)
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(lambda r: run_one(r, model, timeout, raw_dir), todo))
    rows = []
    for _, r in df.iterrows():
        f = raw_dir / f"{r.clip_id}.json"
        rec = json.loads(f.read_text()) if f.exists() else {}
        a = rec.get("answer") or {}
        row = {"clip_id": r.clip_id, "source": f"agy/{rec.get('model', model)}"}  # modèle réellement utilisé
        for c in ("t_move_start", "t_bottom", "t_move_end"):
            v = a.get(c)
            row[c] = None if v is None else round(float(r.t_start) + float(v), 3)
        row["essai_termine"] = a.get("essai_termine")
        row["description"] = a.get("description")
        # Incohérence à revoir en priorité : essai décrit comme non terminé alors que les lumières
        # sont majoritairement blanches, ou l'inverse sur un refus unanime.
        lights = str(r.get("lights", ""))
        row["flag"] = bool((a.get("essai_termine") is False and lights.count("W") >= 2) or not a)
        rows.append(row)
    out = squats.parent / "moments_agy.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"→ {out} ({sum(1 for x in rows if x['t_bottom'] is not None)}/{len(rows)} annotés)")


def run(only: list[str] | None, model: str, jobs: int, timeout: int, force: bool) -> None:
    df = clips_table()
    if only:
        df = df[df.clip_id.isin(only)]
    todo = [r for _, r in df.iterrows() if force or not (OUT / f"{r.clip_id}.json").exists()
            or not json.loads((OUT / f"{r.clip_id}.json").read_text()).get("answer")]
    print(f"{len(todo)} clips → agy ({model}), {jobs} en parallèle", flush=True)
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(lambda r: run_one(r, model, timeout), todo))


def score() -> None:
    df = clips_table()
    rows = []
    for _, r in df.iterrows():
        f = OUT / f"{r.clip_id}.json"
        if not f.exists():
            continue
        rec = json.loads(f.read_text())
        a = rec.get("answer") or {}
        u = (rec.get("agy") or {}).get("usage", {})
        row = {"clip_id": r.clip_id, "result": r.result, "lights": r.lights, "seconds": rec["seconds"],
               "tokens": u.get("total_tokens"), "valid": bool(a)}
        for c in ("t_move_start", "t_bottom", "t_move_end"):
            v = a.get(c)
            row[f"pred_{c}"] = v
            row[f"err_{c}"] = None if v is None else round(float(v) - float(r[f"ref_{c}"]), 2)
        row["essai_termine"] = a.get("essai_termine")
        row["description"] = a.get("description")
        rows.append(row)
    p = pd.DataFrame(rows)
    p.to_csv(OUT.parent / "agy_bench.csv", index=False)
    summ = {"n": int(len(p)), "valid": int(p.valid.sum()) if len(p) else 0,
            "median_seconds_per_clip": float(p.seconds.median()) if len(p) else None,
            "median_tokens_per_clip": float(p.tokens.median()) if p.tokens.notna().any() else None}
    for c in ("t_move_start", "t_bottom", "t_move_end"):
        e = p[f"err_{c}"].dropna().abs()
        summ[c] = {"n": int(len(e)), "mae_s": round(float(e.mean()), 2) if len(e) else None,
                   "median_abs_s": round(float(e.median()), 2) if len(e) else None,
                   "within_0.5s": round(float((e <= 0.5).mean()), 3) if len(e) else None,
                   "within_1s": round(float((e <= 1.0).mean()), 3) if len(e) else None}
    (OUT.parent / "agy_bench.summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2))
    print(json.dumps(summ, ensure_ascii=False, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "score", "annotate"])
    ap.add_argument("--squats", type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--model", default="gemini-4-neon-medium")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "annotate":
        annotate(a.squats, a.model, a.jobs, a.timeout)
        return 0
    if a.cmd == "run":
        run(a.only, a.model, a.jobs, a.timeout, a.force)
    score()
    return 0


if __name__ == "__main__":
    sys.exit(main())
