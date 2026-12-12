"""Moments clés d'un squat par des sous-agents Claude (Sonnet), à la place d'Antigravity/Gemini.

Même principe qu'`agy_bench` : des planches d'images horodatées (2 i/s sur tout le clip), puis une
planche « zoom » plus dense autour du mouvement. L'agent regarde les planches et écrit un JSON :
t_move_start, t_bottom, t_move_end (secondes depuis le début du clip), essai_termine, description.
L'agent ne pose AUCUN verdict : les labels restent ceux des arbitres.

Usage (venv .venv-mlx) :
    python -m src.claude_moments todo                       # clips sans moments agy, et banc v0
    python -m src.claude_moments sheets CLIP_ID             # planches 2 i/s du clip entier
    python -m src.claude_moments zoom CLIP_ID T0 T1 [--fps 6]   # planche dense entre T0 et T1 (s)
    python -m src.claude_moments score                      # banc sur les 30 clips revus (squats_v0)
    python -m src.claude_moments collect --squats data/annotations/videos/<id>/squats.csv
        → <id>/moments_claude.csv (même format que moments_agy.csv, temps vidéo absolu)

Réponses : banc → data/predictions/claude_bench/<clip>.json ;
            annotation → data/annotations/videos/<vidéo>/claude_raw/<clip>.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"
CLIPS = ROOT / "data" / "clips"
SHEETS = ROOT / "data" / "frames" / "claude_moments"
BENCH = ROOT / "data" / "predictions" / "claude_bench"
TILE_W = 320
GRID = (4, 3)


def _tiles(clip: Path, times: np.ndarray):
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, f = cap.read()
        if not ok:
            break
        im = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        im = im.resize((TILE_W, int(im.height * TILE_W / im.width)))
        d = ImageDraw.Draw(im)
        label = f"t={t:.2f}s"
        d.rectangle([4, 4, 4 + 11 * len(label) + 8, 32], fill=(0, 0, 0))
        d.text((8, 6), label, fill=(255, 220, 0), font=font)
        out.append(im)
    cap.release()
    return out


def _save(tiles, dst: Path, prefix: str) -> list[Path]:
    from PIL import Image
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob(f"{prefix}_*.jpg"):
        old.unlink()
    cols, rows = GRID
    per, th, paths = cols * rows, tiles[0].height, []
    for k, s in enumerate(range(0, len(tiles), per), 1):
        sheet = Image.new("RGB", (cols * TILE_W, rows * th), (40, 40, 40))
        for j, im in enumerate(tiles[s:s + per]):
            sheet.paste(im, ((j % cols) * TILE_W, (j // cols) * th))
        p = dst / f"{prefix}_{k}.jpg"
        sheet.save(p, quality=85)
        paths.append(p)
    return paths


def duration(clip_id: str) -> float:
    import cv2
    cap = cv2.VideoCapture(str(CLIPS / f"{clip_id}.mp4"))
    d = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return d


def sheets(clip_id: str) -> None:
    dur = duration(clip_id)
    paths = _save(_tiles(CLIPS / f"{clip_id}.mp4", np.arange(0, dur - 1e-6, 0.5)), SHEETS / clip_id, "sheet")
    print(f"clip {clip_id} : {dur:.1f} s, 2 images/s, {len(paths)} planches (gauche→droite, haut→bas) :")
    for p in paths:
        print(p)


def zoom(clip_id: str, t0: float, t1: float, fps: float) -> None:
    dur = duration(clip_id)
    t0, t1 = max(0.0, t0), min(dur - 0.05, t1)
    times = np.arange(t0, t1 + 1e-6, 1 / fps)[:36]   # 3 planches au plus
    paths = _save(_tiles(CLIPS / f"{clip_id}.mp4", times), SHEETS / clip_id, "zoom")
    print(f"zoom {clip_id} : {times[0]:.2f} → {times[-1]:.2f} s, {fps:g} images/s, {len(paths)} planches :")
    for p in paths:
        print(p)


def bench_table() -> pd.DataFrame:
    df = pd.read_csv(ANN / "squats_v0.csv")
    df = df[df.review_status == "validated"].copy()
    for c in ("t_move_start", "t_bottom", "t_move_end"):
        df[f"ref_{c}"] = df[c] - df.t_start
    return df.reset_index(drop=True)


def missing_agy() -> list[tuple[str, Path]]:
    out = []
    for d in sorted((ANN / "videos").iterdir()):
        if not (d / "squats.csv").exists():
            continue
        for c in pd.read_csv(d / "squats.csv").clip_id:
            f = d / "agy_raw" / f"{c}.json"
            j = json.loads(f.read_text()) if f.exists() else {}
            if not j.get("answer"):
                out.append((c, d / "claude_raw" / f"{c}.json"))
    return out


def todo() -> None:
    b = bench_table()
    done_b = [c for c in b.clip_id if (BENCH / f"{c}.json").exists()]
    m = missing_agy()
    done_m = [c for c, f in m if f.exists()]
    print(f"banc v0 : {len(done_b)}/{len(b)} faits ; sans moments agy : {len(done_m)}/{len(m)} faits")
    for c, f in m:
        if not f.exists():
            print(f"  à faire {c} → {f.relative_to(ROOT)}")


def score(bench: Path = BENCH) -> None:
    df = bench_table()
    rows = []
    for _, r in df.iterrows():
        f = bench / f"{r.clip_id}.json"
        if not f.exists():
            continue
        a = json.loads(f.read_text())
        row = {"clip_id": r.clip_id, "result": r.result, "lights": r.lights, "valid": a.get("t_bottom") is not None}
        for c in ("t_move_start", "t_bottom", "t_move_end"):
            v = a.get(c)
            row[f"pred_{c}"] = v
            row[f"err_{c}"] = None if v is None else round(float(v) - float(r[f"ref_{c}"]), 2)
        row["essai_termine"] = a.get("essai_termine")
        row["description"] = a.get("description")
        rows.append(row)
    p = pd.DataFrame(rows)
    p.to_csv(bench.parent / f"{bench.name}.csv", index=False)
    summ = {"modele": "claude sonnet 5.5 (sous-agent)", "n": int(len(p)), "valid": int(p.valid.sum()) if len(p) else 0}
    for c in ("t_move_start", "t_bottom", "t_move_end"):
        e = p[f"err_{c}"].dropna().abs() if len(p) else pd.Series(dtype=float)
        summ[c] = {"n": int(len(e)), "mae_s": round(float(e.mean()), 2) if len(e) else None,
                   "median_abs_s": round(float(e.median()), 2) if len(e) else None,
                   "within_0.5s": round(float((e <= 0.5).mean()), 3) if len(e) else None,
                   "within_1s": round(float((e <= 1.0).mean()), 3) if len(e) else None}
    agy = BENCH.parent / "agy_bench.summary.json"
    if agy.exists():
        summ["agy_pour_comparaison"] = json.loads(agy.read_text())
    (bench.parent / f"{bench.name}.summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in summ.items() if k != "agy_pour_comparaison"}, ensure_ascii=False, indent=1))


def collect(squats: Path, raw_name: str = "claude_raw") -> None:
    df = pd.read_csv(squats)
    raw = squats.parent / raw_name
    rows = []
    for _, r in df.iterrows():
        f = raw / f"{r.clip_id}.json"
        if not f.exists():
            continue
        a = json.loads(f.read_text())
        row = {"clip_id": r.clip_id, "source": a.get("source", "claude/sonnet-5.5")}
        for c in ("t_move_start", "t_bottom", "t_move_end"):
            v = a.get(c)
            row[c] = None if v is None else round(float(r.t_start) + float(v), 3)
        row["essai_termine"] = a.get("essai_termine")
        row["description"] = a.get("description")
        lights = str(r.get("lights", ""))
        # mouvement trop court pour un squat (≥ 2,57 s sur les 30 clips revus à la main) : à revoir
        short = None not in (a.get("t_move_start"), a.get("t_move_end")) and a["t_move_end"] - a["t_move_start"] < 2.0
        # point bas placé en fin de blocage (essai « grindé ») : descente > 2,5 s et > 2,5 × la remontée.
        # 4 cas vus le 9 déc. 2026 (EfFKTdSTrMc 066, mYEfLA5VBYE 030, 7_90qt_-zOE 022 et 058),
        # tous faux à l'image : le vrai point bas est 3 à 5 s plus tôt.
        late_bottom = None not in (a.get("t_move_start"), a.get("t_bottom"), a.get("t_move_end")) and (
            (de := a["t_bottom"] - a["t_move_start"]) > 2.5 and de > 2.5 * (a["t_move_end"] - a["t_bottom"]))
        row["flag"] = bool((a.get("essai_termine") is False and lights.count("W") >= 2)
                           or a.get("t_bottom") is None or short or late_bottom
                           or float(r.t_end) - float(r.t_start) < 20.0)   # clip tronqué (fin de vidéo)
        rows.append(row)
    # Rejets à la main après contrôle sur planches (moments faux que les règles n'attrapent pas) :
    # <vidéo>/moments_rejets.csv, colonnes clip_id, motif. Absent = aucun rejet.
    rej_path = squats.parent / "moments_rejets.csv"
    if rej_path.exists():
        rej = set(pd.read_csv(rej_path).clip_id)
        for row in rows:
            if row["clip_id"] in rej:
                row["flag"] = True
        print(f"  {len(rej)} rejet(s) à la main lus dans {rej_path.name}")
    out = squats.parent / "moments_claude.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"→ {out} ({len(rows)} clips)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("todo")
    s = sub.add_parser("sheets"); s.add_argument("clip_id")
    z = sub.add_parser("zoom"); z.add_argument("clip_id"); z.add_argument("t0", type=float); z.add_argument("t1", type=float)
    z.add_argument("--fps", type=float, default=6.0)
    sc = sub.add_parser("score"); sc.add_argument("--dir", type=Path, default=BENCH)
    c = sub.add_parser("collect"); c.add_argument("--squats", type=Path, required=True)
    c.add_argument("--raw", default="claude_raw", help="dossier des réponses (claude_raw_v2 : consigne v2)")
    a = p.parse_args(argv)
    if a.cmd == "todo":
        todo()
    elif a.cmd == "sheets":
        sheets(a.clip_id)
    elif a.cmd == "zoom":
        zoom(a.clip_id, a.t0, a.t1, a.fps)
    elif a.cmd == "score":
        score(a.dir)
    else:
        collect(a.squats, a.raw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
