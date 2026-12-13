"""Développé couché et soulevé de terre : pose 2D, choix de l'athlète, moments clés et variables.

Pendant du couple `src.pose_extract` + `src.pose_features` (squat), avec deux différences :

- **Pas de moments clés annotés.** Au squat, le segment « mouvement » venait d'Antigravity ou de
  Claude (et des erreurs de « point bas tardif » ont dû être corrigées à la main). Ici la pose
  couvre tout le clip (24 s avant les lumières, 10 images/s) et les moments sont tirés du
  squelette (`moments`), d'après la trajectoire des poignets (la barre).
- **Détecteur et pose sur le GPU** (`src.fast_det`, CoreML MLProgram en float32) : boîtes
  identiques au CPU, points à 0,3 % de la hauteur au plus (60 images, 3 retransmissions).

Sortie de `extract` : data/features/pose_lift/<clip_id>.npz, même format que `src.pose_extract`
(t, bbox, kpts, conf, hist, det_frame, size, fps), 6 personnes max par image.

Usage (venv .venv-mlx) :
    python -m src.lift_pose extract --shard 0/3            # tous les clips bench + deadlift ingérés
    python -m src.lift_pose extract --watch logs/queue_lifts_ingest.done   # reprend jusqu'à la fin de l'ingestion
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "data" / "annotations" / "videos"
CLIPS = ROOT / "data" / "clips"
POSE = ROOT / "data" / "features" / "pose_lift"
TARGET_FPS = 10.0
MAX_P = 6
DET_EVERY = 2


def all_clips(lifts=("bench", "deadlift")) -> pd.DataFrame:
    rows = []
    for lift in lifts:
        for f in sorted(VIDEOS.glob(f"*/{lift}/lifts.csv")):
            df = pd.read_csv(f, usecols=["clip_id", "t_start", "t_end"])
            df["lift"] = lift
            rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["clip_id", "t_start", "t_end", "lift"])


def extract(args) -> int:
    import cv2
    import src.pose_extract as pe
    from src.fast_det import FastYOLOX, coreml_pose
    if args.threads:
        pe.limit_threads(args.threads)
    pe.MAX_P, pe.DET_EVERY = MAX_P, DET_EVERY
    from rtmlib import RTMPose
    from rtmlib.tools.solution.body import Body
    m = Body.MODE["balanced"]
    det = FastYOLOX()
    pose = coreml_pose(RTMPose(m["pose"], model_input_size=m["pose_input_size"], backend="onnxruntime", device="cpu"))
    POSE.mkdir(parents=True, exist_ok=True)
    (POSE / "meta.json").write_text(json.dumps(
        {"det": m["det"] + " (sans NMS, CoreML ; NMS refaite à l'identique, src/fast_det.py)",
         "pose": m["pose"] + " (CoreML MLProgram CPU+GPU)",
         "segment": "clip entier (24 s avant les lumières)", "target_fps": TARGET_FPS,
         "max_persons": MAX_P, "det_every": DET_EVERY}, indent=2))
    k, n = map(int, args.shard.split("/"))
    done_flag = Path(args.watch) if args.watch else None
    while True:
        df = all_clips()
        df = df.iloc[k::n]
        todo = [r for r in df.itertuples() if not (POSE / f"{r.clip_id}.npz").exists()]
        for i, r in enumerate(todo):
            dst = POSE / f"{r.clip_id}.npz"
            if dst.exists():
                continue
            t0 = time.time()
            path = CLIPS / f"{r.clip_id}.mp4"
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()
            stride = max(1, int(round(fps / TARGET_FPS)))
            res = pe.run_clip(path, 0.0, float(r.t_end - r.t_start) + 1.0, det, pose, stride)
            np.savez_compressed(dst, **res)
            print(f"[{i + 1:>4}/{len(todo)}] {r.clip_id} {len(res['t'])} images {time.time() - t0:.1f} s", flush=True)
        if done_flag is None or (done_flag.exists() and not todo):
            break
        if not todo:
            time.sleep(60)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--shard", default="0/1")
    e.add_argument("--threads", type=int, default=3)
    e.add_argument("--watch", help="fichier de fin de l'ingestion : tant qu'il n'existe pas, on attend les nouveaux clips")
    a = p.parse_args(argv)
    if a.cmd == "extract":
        return extract(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
