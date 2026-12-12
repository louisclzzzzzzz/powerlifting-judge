"""Baseline « squelette », étape 1 : pose 2D de toutes les personnes, image par image.

Même segment que les baselines V-JEPA et VLM (« movement », marge 0,5 s avant / 1,0 s après,
cf. `src.vjepa_probe.clips_table`), mais lu dans le clip source 720p pour garder la précision
des points. Détecteur YOLOX-m + RTMPose-m (body7, 17 points COCO) via rtmlib / onnxruntime.

On garde TOUTES les personnes détectées (athlète, suiveurs, arbitres) : le choix de l'athlète
se fait plus tard (`src.pose_features`), pour pouvoir le corriger sans relancer la pose.
On garde aussi une signature d'histogramme par image, pour repérer les coupes de caméra.

Sortie : data/features/pose/<clip_id>.npz (ignoré par git)
    t      [T]            temps (s) relatif au début du clip source
    bbox   [T, P, 5]      x1 y1 x2 y2 présent (NaN si absent) ; hors images de détection,
                          boîtes de la dernière détection élargies de 10 %
    det_frame [T]         image où le détecteur a tourné (1 sur 3, + chaque coupe)
    kpts   [T, P, 17, 2]  pixels
    conf   [T, P, 17]
    hist   [T, 48]        histogramme HSV normalisé (coupes)
    size   [2]            largeur, hauteur

Usage (venv .venv-mlx) :
    python -m src.pose_extract --dataset squats_v1.csv
    python -m src.pose_extract --dataset squats_v1.csv --only CNDv4MzYW7c_sq_017
    for k in 0 1 2 3; do python -m src.pose_extract --shard $k/4 --threads 4 & done; wait
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "data" / "clips"
OUT = ROOT / "data" / "features" / "pose"
MAX_P = 8          # personnes gardées par image (les plus grandes)
DET_EVERY = 3      # détecteur 1 image sur 3 (le plus cher) ; pose à chaque image


def limit_threads(n: int) -> None:
    """rtmlib ne passe pas d'options de session : on limite les threads d'onnxruntime pour
    lancer plusieurs processus en parallèle (meilleur débit total qu'un seul processus)."""
    import onnxruntime as ort
    base = ort.InferenceSession

    def session(*a, **k):
        so = ort.SessionOptions()
        so.intra_op_num_threads = n
        so.inter_op_num_threads = 1
        return base(*a, sess_options=so, **k)
    ort.InferenceSession = session


def expand(boxes: np.ndarray, w: int, h: int, f: float = 1.1) -> np.ndarray:
    c = (boxes[:, :2] + boxes[:, 2:4]) / 2
    s = (boxes[:, 2:4] - boxes[:, :2]) * f / 2
    out = np.concatenate([c - s, c + s], 1)
    return np.clip(out, 0, [w, h, w, h]).astype(np.float32)


def load_models(mode: str = "balanced"):
    from rtmlib import YOLOX, RTMPose
    from rtmlib.tools.solution.body import Body
    m = Body.MODE[mode]
    det = YOLOX(m["det"], model_input_size=m["det_input_size"], backend="onnxruntime", device="cpu")
    pose = RTMPose(m["pose"], model_input_size=m["pose_input_size"], backend="onnxruntime", device="cpu")
    return det, pose, m


def frame_hist(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2HSV)
    h = np.concatenate([cv2.calcHist([hsv], [c], None, [16], [0, 256 if c else 180]).ravel()
                        for c in range(3)])
    return (h / h.sum()).astype(np.float32)


def run_clip(path: Path, a: float, b: float, det, pose, stride: int = 1) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, a * 1000)
    T = []
    B, K, C, H, D = [], [], [], [], []
    w = h = None
    last = np.zeros((0, 4), np.float32)
    i = 0
    while True:
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        ok, img = cap.read()
        if not ok or t > b:
            break
        for _ in range(stride - 1):
            cap.grab()
        h, w = img.shape[:2]
        hist = frame_hist(img)
        # détection 1 image (lue) sur DET_EVERY, et aussi à chaque coupe de caméra
        cut = bool(H) and 0.5 * np.abs(hist - H[-1]).sum() > 0.35
        is_det = i % DET_EVERY == 0 or cut
        if is_det:
            last = np.asarray(det(img), dtype=np.float32).reshape(-1, 4)
            boxes = last
        else:
            boxes = expand(last, w, h) if len(last) else last
        i += 1
        bb = np.full((MAX_P, 5), np.nan, np.float32)
        kk = np.full((MAX_P, 17, 2), np.nan, np.float32)
        cc = np.full((MAX_P, 17), np.nan, np.float32)
        if len(boxes):
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            boxes = boxes[np.argsort(-area)][:MAX_P]
            kp, sc = pose(img, bboxes=boxes)
            n = len(boxes)
            bb[:n, :4] = boxes
            bb[:n, 4] = 1.0
            kk[:n], cc[:n] = kp, sc
        T.append(t), B.append(bb), K.append(kk), C.append(cc), H.append(hist), D.append(is_det)
    cap.release()
    return {"t": np.asarray(T, np.float32), "bbox": np.stack(B), "kpts": np.stack(K),
            "conf": np.stack(C), "hist": np.stack(H), "det_frame": np.asarray(D),
            "size": np.array([w, h]), "fps": fps}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="squats_v1.csv")
    p.add_argument("--only", nargs="*")
    p.add_argument("--force", action="store_true")
    p.add_argument("--mode", default="balanced", choices=["balanced", "performance", "lightweight"])
    p.add_argument("--shard", default="0/1", help="k/n : ne traite qu'un clip sur n (parallélisme)")
    p.add_argument("--threads", type=int, default=0, help="threads onnxruntime par processus (0 = défaut)")
    p.add_argument("--stride", type=int, default=2, help="1 image sur n (2 → 15 i/s sur une source 30 i/s)")
    args = p.parse_args(argv)
    if args.threads:
        limit_threads(args.threads)
    k, n = map(int, args.shard.split("/"))

    import src.vjepa_probe as vp
    vp.DATASET = args.dataset
    df = vp.clips_table()
    if args.only:
        df = df[df.clip_id.isin(args.only)]
    df = df.iloc[k::n]
    det, pose, m = load_models(args.mode)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "meta.json").write_text(json.dumps(
        {"det": m["det"], "pose": m["pose"], "segment": "movement, pad 0.5 s / 1.0 s (clips_table)",
         "input": "data/clips/<clip_id>.mp4 (source 720p)", "max_persons": MAX_P,
         "stride": args.stride, "det_every": DET_EVERY}, indent=2))
    for i, r in enumerate(df.itertuples()):
        dst = OUT / f"{r.clip_id}.npz"
        if dst.exists() and not args.force:
            continue
        t0 = time.time()
        res = run_clip(CLIPS / f"{r.clip_id}.mp4", r.seg_start_s, r.seg_end_s, det, pose, args.stride)
        np.savez_compressed(dst, **res)
        print(f"[{i + 1:>3}/{len(df)}] {r.clip_id} {len(res['t'])} images "
              f"{time.time() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
