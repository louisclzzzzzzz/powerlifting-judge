"""Test « recadrage sur l'athlète » : même segment « movement » que la baseline V-JEPA
(data/clips/vlm_inputs, 480p), recadré en carré autour de l'athlète puis réduit à 256×256.

L'idée : en plein cadre, V-JEPA voit surtout le décor, le plateau, les suiveurs et l'angle de
caméra, d'où la mauvaise généralisation d'une diffusion à l'autre. Recadré, l'athlète occupe
toute l'image quel que soit l'angle.

Par clip :
  1. détection des personnes (YOLOX-m) + pose (RTMPose-m) une image sur 6, et à chaque coupe
     de caméra (histogramme) ;
  2. choix de l'athlète : `src.pose_features.athlete_scores` (prise de barre, position centrale
     entre les suiveurs, épaules les plus basses) + bonus de continuité (IoU avec l'image
     précédente, remis à zéro à chaque coupe) ;
  3. un carré FIXE par plan de caméra : côté 1,3 × 90e centile de max(largeur, hauteur) de la
     boîte (athlète debout), centré horizontalement sur la médiane, ancré aux pieds (médiane du
     bas de boîte + 10 %). Fixe pour que la descente reste visible (un cadre qui suit la boîte
     zoome au point bas). Bords noirs si on sort de l'image.

Sorties (ignorées par git) :
    data/clips/vlm_inputs_crop/<même nom que vlm_inputs>.mp4   256×256
    data/features/crop/<clip_id>.npz   boxes [T,4] carrés utilisés, ok [T], cuts [T]

Usage (venv .venv-mlx) :
    for k in 0 1 2 3 4; do python -m src.vjepa_crop --shard $k/5 --threads 3 & done; wait
    python -m src.vjepa_crop --only CNDv4MzYW7c_sq_017 --sheet   # planche de contrôle
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_VID = ROOT / "data" / "clips" / "vlm_inputs_crop"
OUT_BOX = ROOT / "data" / "features" / "crop"
SIDE = 256
DET_EVERY = 6      # cadre fixe par plan : pas besoin d'une détection dense
CUT_THR = 0.12     # coupes réelles ≈ 0,27-0,29 ; même plan < 0,03
MARGIN = 1.3


def crop_path(src: Path) -> Path:
    return OUT_VID / src.name


def read_all(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    cap.release()
    return fr, fps


def hist(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2HSV)
    h = np.concatenate([cv2.calcHist([hsv], [c], None, [16], [0, 256 if c else 180]).ravel() for c in range(3)])
    return h / h.sum()


def iou1(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a [4], b [P,4] → [P]"""
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
    return inter / (ar(a) + ar(b) - inter + 1e-6)


def athlete_boxes(frames, det, pose) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from src.pose_features import athlete_scores
    T = len(frames)
    H = np.stack([hist(f) for f in frames])
    cuts = np.zeros(T, bool)
    cuts[1:] = 0.5 * np.abs(np.diff(H, axis=0)).sum(1) > CUT_THR
    raw = np.full((T, 4), np.nan)
    prev = None
    for t in range(T):
        if cuts[t]:
            prev = None
        if not (t % DET_EVERY == 0 or cuts[t]):
            continue
        boxes = np.asarray(det(frames[t]), dtype=np.float32).reshape(-1, 4)
        if not len(boxes):
            continue
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        boxes = boxes[np.argsort(-area)][:8]
        kp, sc = pose(frames[t], bboxes=boxes)
        bb = np.concatenate([boxes, np.ones((len(boxes), 1), np.float32)], 1)
        s = athlete_scores(bb, kp, sc)
        if prev is not None:
            s = s + 2.0 * iou1(prev, boxes)
        j = int(np.argmax(s))
        if not np.isfinite(s[j]):
            continue
        raw[t] = boxes[j]
        prev = boxes[j]
    # interpolation + lissage par plan
    shot = np.cumsum(cuts)
    out = np.full((T, 4), np.nan)
    for sid in np.unique(shot):
        idx = np.flatnonzero(shot == sid)
        r = raw[idx]
        have = ~np.isnan(r[:, 0])
        if not have.any():
            continue
        # cadre FIXE sur tout le plan : un cadre qui suit la boîte zoomerait au point bas et
        # effacerait la descente. Taille = grande boîte (athlète debout), ancré aux pieds.
        r = r[have]
        sz = np.percentile(np.maximum(r[:, 2] - r[:, 0], r[:, 3] - r[:, 1]), 90) * MARGIN
        cx = np.median((r[:, 0] + r[:, 2]) / 2)
        foot = np.median(r[:, 3])
        y2 = foot + 0.10 * sz
        out[idx] = [cx - sz / 2, y2 - sz, cx + sz / 2, y2]
    ok = ~np.isnan(out[:, 0])
    return out, ok, cuts


def crop_frame(img: np.ndarray, box: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if np.isnan(box[0]):
        # pas d'athlète : carré central de la hauteur
        s = min(h, w); x0 = (w - s) // 2
        return cv2.resize(img[:, x0:x0 + s], (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = box.round().astype(int)
    side = max(x2 - x1, 2)
    canvas = np.zeros((side, side, 3), np.uint8)
    sx1, sy1, sx2, sy2 = max(x1, 0), max(y1, 0), min(x1 + side, w), min(y1 + side, h)
    if sx2 > sx1 and sy2 > sy1:
        canvas[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = img[sy1:sy2, sx1:sx2]
    return cv2.resize(canvas, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def write_mp4(frames: list[np.ndarray], fps: float, dst: Path) -> None:
    tmp = dst.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{SIDE}x{SIDE}",
           "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "fast",
           "-pix_fmt", "yuv420p", str(tmp)]
    subprocess.run(cmd, input=np.stack(frames).tobytes(), check=True)
    tmp.rename(dst)


def sheet(ids: list[str], dst: Path) -> None:
    """Planche : 6 images par clip, plein cadre avec le carré en vert + la version recadrée."""
    import src.vjepa_probe as vp
    from src.vlm_zeroshot import cut_input
    vp.DATASET = "squats_v1.csv"
    df = vp.clips_table().set_index("clip_id")
    rows = []
    for cid in ids:
        r = df.loc[cid]
        src = cut_input(cid, "movement", r.seg_start_s, r.seg_end_s, 480)
        fr, _ = read_all(src)
        cr, _ = read_all(crop_path(src))
        z = np.load(OUT_BOX / f"{cid}.npz")
        idx = np.linspace(0, len(fr) - 1, 6).round().astype(int)
        top, bot = [], []
        for i in idx:
            f = fr[i].copy()
            b = z["boxes"][i]
            if not np.isnan(b[0]):
                cv2.rectangle(f, tuple(b[:2].astype(int)), tuple(b[2:].astype(int)), (0, 255, 0), 3)
            f = cv2.resize(f, (int(f.shape[1] * SIDE / f.shape[0]), SIDE))
            top.append(f); bot.append(cr[min(i, len(cr) - 1)])
        row_top = np.concatenate(top, 1)
        row_bot = np.concatenate(bot, 1)
        wmax = max(row_top.shape[1], row_bot.shape[1])
        pad = lambda a: np.pad(a, ((0, 0), (0, wmax - a.shape[1]), (0, 0)))
        lab = np.zeros((28, wmax, 3), np.uint8)
        cv2.putText(lab, f"{cid}  {r.broadcast}  {r.result}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        rows.append(np.concatenate([lab, pad(row_top), pad(row_bot)], 0))
    wmax = max(r.shape[1] for r in rows)
    img = np.concatenate([np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0))) for r in rows], 0)
    cv2.imwrite(str(dst), img)
    print(dst)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="squats_v1.csv")
    p.add_argument("--only", nargs="*")
    p.add_argument("--force", action="store_true")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--sheet", action="store_true", help="planche de contrôle des clips --only")
    a = p.parse_args(argv)
    if a.sheet:
        sheet(a.only, ROOT / "logs" / "crop_sheet.jpg")
        return 0
    if a.threads:
        from src.pose_extract import limit_threads
        limit_threads(a.threads)
    from rtmlib import YOLOX, RTMPose
    from rtmlib.tools.solution.body import Body
    import src.vjepa_probe as vp
    from src.vlm_zeroshot import cut_input
    m = Body.MODE["balanced"]
    det = YOLOX(m["det"], model_input_size=m["det_input_size"], backend="onnxruntime", device="cpu")
    pose = RTMPose(m["pose"], model_input_size=m["pose_input_size"], backend="onnxruntime", device="cpu")
    vp.DATASET = a.dataset
    df = vp.clips_table()
    if a.only:
        df = df[df.clip_id.isin(a.only)]
    k, n = map(int, a.shard.split("/"))
    df = df.iloc[k::n]
    OUT_VID.mkdir(parents=True, exist_ok=True)
    OUT_BOX.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(df.itertuples()):
        src = cut_input(r.clip_id, "movement", r.seg_start_s, r.seg_end_s, 480)
        dst = crop_path(src)
        if dst.exists() and not a.force:
            continue
        t0 = time.time()
        fr, fps = read_all(src)
        boxes, ok, cuts = athlete_boxes(fr, det, pose)
        write_mp4([crop_frame(f, b) for f, b in zip(fr, boxes)], fps, dst)
        np.savez_compressed(OUT_BOX / f"{r.clip_id}.npz", boxes=boxes.astype(np.float32), ok=ok, cuts=cuts)
        print(f"[{i + 1:>3}/{len(df)}] {r.clip_id} {len(fr)} images, athlète {ok.mean():.0%}, "
              f"{int(cuts.sum())} coupes, {time.time() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
