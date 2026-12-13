"""Étape 7 — Découpage des clips, de ~25 s avant les lumières jusqu'à 1 s avant.

Pour chaque verdict aligné (data/annotations/aligned.csv) :
  t_end   = t_verdict - gap_before_lights_s        (le panneau des lumières n'est jamais visible)
  t_start = t_verdict - pre_s, repoussé si besoin après le panneau du verdict précédent et
            après le dernier volet « IPF » (transition de replay) de la fenêtre.

Ré-encodage ffmpeg (libx264) pour des bornes exactes à la frame, sans son par défaut.
Le manifeste data/annotations/clips.csv (versionné) décrit chaque clip. Les fichiers vidéo
restent dans data/clips/, qui est ignoré par git.

Contrôles (--verify, actif par défaut) :
  - première et dernière frame du clip == frames source à t_start et t_end (écart en frames) ;
  - aucun panneau de verdict et aucun volet de replay dans le clip.

Deux versions :
  - « context » (défaut) : ~24 s avant les lumières, découpe automatique (étape 7) ;
  - « movement » : réduite au mouvement, de t_move_start à t_move_end (marqués à la revue,
    étape 9, dans squats_v0.csv), avec une petite marge, sans jamais dépasser le clip context.
    Sortie : data/clips/movement/ et data/annotations/clips_movement.csv.

Usage :
    python -m src.make_clips                 # tous les clips
    python -m src.make_clips --segment movement   # clips réduits au mouvement (après la revue)
    python -m src.make_clips --only 1 29     # quelques det_id
    python -m src.make_clips --pre 20        # surcharge de configs/clips.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from src.detect_verdicts import DEFAULT_CFG as OVERLAY_CFG
from src.detect_verdicts import DEFAULT_VIDEO, ROOT, fmt_t, iter_crops
from src.detect_verdicts import make_classifier as Classifier

DEFAULT_CFG = ROOT / "configs" / "clips.yaml"
ANN = ROOT / "data" / "annotations"
CLIPS_DIR = ROOT / "data" / "clips"
FRAMES_DIR = ROOT / "data" / "frames" / "clips"


# --------------------------------------------------------------------------- vidéo

def probe(path: Path, count: bool = False) -> dict:
    """Métadonnées vidéo ; `count` décode tout le flux pour compter les frames (clips seulement)."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0"] + (["-count_frames"] if count else [])
    cmd += ["-show_entries", "stream=nb_read_frames,r_frame_rate,width,height,start_time:format=duration",
            "-of", "json", str(path)]
    j = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    s = j["streams"][0]
    num, den = map(int, s["r_frame_rate"].split("/"))
    return {"frames": int(s["nb_read_frames"]) if count else None, "fps": num / den,
            "start_time": float(s.get("start_time", 0) or 0), "duration": float(j["format"]["duration"]),
            "width": s["width"], "height": s["height"]}


def source_frame(cap: cv2.VideoCapture, k: int) -> np.ndarray:
    """Frame n° k de la source, lue par OpenCV (référence indépendante de ffmpeg)."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, f = cap.read()
    if not ok:
        raise RuntimeError(f"frame source {k} illisible")
    return f


def last_frame(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n - 1)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"dernière frame illisible : {path}")
    return f


def wipe_frac(frame_small: np.ndarray, w: dict) -> float:
    hsv = cv2.cvtColor(frame_small, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] >= w["hue"][0]) & (hsv[..., 0] <= w["hue"][1]) & (hsv[..., 1] >= w["min_sat"])
         & (hsv[..., 2] >= w["val"][0]) & (hsv[..., 2] <= w["val"][1]))
    return float(m.mean())


def rule_hint(c: dict) -> str:
    return max(c, key=c.get)


def find_wipes(video: Path, t0: float, t1: float, w: dict) -> list[tuple[float, float]]:
    """Intervalles [début, fin] des volets « IPF » dans [t0, t1]."""
    W, H = w["size"]
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-i", str(video), "-t", f"{t1 - t0:.3f}",
           "-vf", f"fps={w['fps']},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (W * H * 3)
    hits = [t0 + i / w["fps"] for i in range(n)
            if wipe_frac(np.frombuffer(raw[i * W * H * 3:(i + 1) * W * H * 3], np.uint8).reshape(H, W, 3), w)
            >= w["min_frac"]]
    runs: list[list[float]] = []
    for t in hits:
        if runs and t - runs[-1][1] <= 1.0:
            runs[-1][1] = t
        else:
            runs.append([t, t])
    step = 1 / w["fps"]
    return [(a - step / 2, b + step / 2) for a, b in runs]   # bornes à ±½ pas d'échantillonnage


# --------------------------------------------------------------------------- découpe

def cut(video: Path, out: Path, k0: int, n: int, fps: float, enc: dict) -> list[str]:
    """Frames source k0 .. k0+n-1. Le seek vise le milieu entre deux frames (k0 - ½) / fps :
    la frame retenue ne dépend donc pas de l'arrondi des timecodes."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{(k0 - 0.5) / fps:.4f}", "-i", str(video),
           "-frames:v", str(n), "-map", "0:v:0"]
    if enc.get("audio"):
        cmd += ["-map", "0:a:0?", "-c:a", "aac", "-b:a", "128k"]
    else:
        cmd += ["-an"]
    cmd += ["-c:v", enc["vcodec"], "-crf", str(enc["crf"]), "-preset", enc["preset"],
            "-pix_fmt", enc["pix_fmt"], "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    return cmd


def frame_offset(clip_frame: np.ndarray, cap: cv2.VideoCapture, k: int, r: int = 2) -> tuple[int, float]:
    """Décalage (en frames) entre une frame du clip et la frame source k (± r)."""
    errs = {d: float(np.mean((source_frame(cap, k + d).astype(np.float32) - clip_frame.astype(np.float32)) ** 2))
            for d in range(-r, r + 1) if k + d >= 0}
    d = min(errs, key=errs.get)
    # Frames dupliquées dans la source (image fixe) : si la frame attendue fait aussi bien, pas de décalage
    if d != 0 and errs[0] <= errs[d] * 1.05 + 0.5:
        d = 0
    return d, errs[d]


def verify(clip: Path, src: cv2.VideoCapture, k0: int, n: int,
           clf: Classifier, ocfg: dict, wcfg: dict) -> tuple[dict, list[str]]:
    notes = []
    info = probe(clip, count=True)
    cap = cv2.VideoCapture(str(clip))
    ok, first = cap.read()
    cap.release()
    last = last_frame(clip)
    d0, _ = frame_offset(first, src, k0)
    d1, _ = frame_offset(last, src, k0 + n - 1)
    if d0 or d1:
        notes.append(f"bornes décalées de {d0:+d} / {d1:+d} frame(s)")
    if info["frames"] != n:
        notes.append(f"{info['frames']} frames au lieu de {n}")
    panel = [t for t, img in iter_crops(clip, ocfg["crop_xywh"], 0, None, 2) if clf.read(img).present]
    if panel:
        notes.append(f"panneau de verdict visible dans le clip à {', '.join(f'{t:.1f}s' for t in panel[:3])}")
    wipes = find_wipes(clip, 0, info["duration"], wcfg)
    if wipes:
        notes.append(f"volet de replay dans le clip à {', '.join(f'{a:.1f}s' for a, _ in wipes)}")
    res = {"n_frames": info["frames"], "duration_s": round(info["frames"] / info["fps"], 3),
           "first_frame_offset": d0, "last_frame_offset": d1, "panel_frames": len(panel), "wipes_in_clip": len(wipes)}
    return res, notes


def contact_row(clip: Path, label: str, n: int = 6, tw: int = 200) -> np.ndarray:
    cap = cv2.VideoCapture(str(clip))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tiles = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(int(k * (total - 1) / (n - 1)), total - 1))
        ok, f = cap.read()
        f = cv2.resize(f, (tw, int(f.shape[0] * tw / f.shape[1])))
        tiles.append(f)
    cap.release()
    row = np.hstack(tiles)
    bar = np.zeros((20, row.shape[1], 3), np.uint8)
    cv2.putText(bar, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return np.vstack([bar, row])


# --------------------------------------------------------------------------- main

def main_movement(args, cfg: dict) -> int:
    """Clips réduits au mouvement, à partir des moments clés marqués à la revue."""
    mv, enc = cfg["movement"], cfg["encode"]
    rows = pd.read_csv(args.squats, dtype=str, keep_default_na=False)
    num = lambda v: float(v) if re.fullmatch(r"-?\d+(\.\d+)?", v or "") else None  # noqa: E731
    ready = rows[[num(a) is not None and num(b) is not None for a, b in zip(rows.t_move_start, rows.t_move_end)]]
    if args.only:
        ready = ready[ready.clip_id.str[-3:].astype(int).isin(args.only)]
    skipped = len(rows) - len(ready)
    meta = probe(args.video)
    fps = meta["fps"]
    src = cv2.VideoCapture(str(args.video))
    ocfg = yaml.safe_load(args.overlay.read_text())
    clf = Classifier(ocfg)
    out_dir = CLIPS_DIR / "movement"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for r in ready.itertuples():
        a = max(float(r.t_start), float(r.t_move_start) - mv["pad_before_s"])
        b = min(float(r.t_end), float(r.t_move_end) + mv["pad_after_s"])
        k0, k1 = math.ceil(a * fps - 1e-6), math.ceil(b * fps - 1e-6)
        out = out_dir / f"{r.clip_id}.mp4"
        cut(args.video, out, k0, k1 - k0, fps, enc)
        res, notes = verify(out, src, k0, k1 - k0, clf, ocfg, cfg["wipe"])
        tb = num(r.t_bottom)
        out_rows.append({"clip_id": r.clip_id, "source_url": r.source_url, "t_start": round(k0 / fps, 4),
                         "t_end": round(k1 / fps, 4), "t_move_start": r.t_move_start, "t_bottom": r.t_bottom,
                         "t_move_end": r.t_move_end,
                         "bottom_offset_s": round(tb - k0 / fps, 4) if tb is not None else "",
                         "file": str(out.relative_to(ROOT)), **res, "notes": " ; ".join(notes)})
        print(f"{r.clip_id}  {fmt_t(k0 / fps)} → {fmt_t(k1 / fps)}  ({(k1 - k0) / fps:4.1f} s)"
              + (f"  [{' ; '.join(notes)}]" if notes else ""))
    if out_rows and not args.only:
        pd.DataFrame(out_rows).to_csv(ANN / "clips_movement.csv", index=False)
        print(f"→ data/annotations/clips_movement.csv ({len(out_rows)} clips)")
    if skipped:
        print(f"{skipped} clip(s) sans t_move_start / t_move_end numériques : ignorés (non revus ou « inconnu »)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    p.add_argument("--config", type=Path, default=DEFAULT_CFG)
    p.add_argument("--overlay", type=Path, default=OVERLAY_CFG, help="ROI du panneau de lumières de la retransmission")
    p.add_argument("--aligned", type=Path, default=ANN / "aligned.csv")
    p.add_argument("--verdicts", type=Path, default=ANN / "verdicts_detected.csv")
    p.add_argument("--out", type=Path, default=ANN / "clips.csv")
    p.add_argument("--pre", type=float, help="durée avant les lumières (s), surcharge la config")
    p.add_argument("--gap", type=float, help="écart avant les lumières (s), surcharge la config")
    p.add_argument("--only", type=int, nargs="*", help="det_id à traiter")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--segment", choices=["context", "movement"], default="context")
    p.add_argument("--prefix", default="sq", help="mouvement dans clip_id : sq, bp (bench), dl (deadlift)")
    p.add_argument("--preset", help="preset x264, surcharge encode.preset de la config (bench/deadlift : veryfast)")
    p.add_argument("--squats", type=Path, default=ANN / "squats_v0.csv",
                   help="source des moments clés pour --segment movement")
    args = p.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    if args.preset:
        cfg["encode"]["preset"] = args.preset   # noté dans clips.provenance.json (config)
    if args.segment == "movement":
        return main_movement(args, cfg)
    pre = args.pre if args.pre is not None else cfg["pre_s"]
    gap = args.gap if args.gap is not None else cfg["gap_before_lights_s"]
    margin, wcfg, enc = cfg["margin_s"], cfg["wipe"], cfg["encode"]
    ocfg = yaml.safe_load(args.overlay.read_text())
    clf = Classifier(ocfg)
    meta = probe(args.video)
    fps = meta["fps"]
    if abs(meta["start_time"]) > 1e-6:
        sys.exit(f"start_time={meta['start_time']} ≠ 0 : la conversion temps → n° de frame serait décalée")
    src = cv2.VideoCapture(str(args.video))
    video_id = args.video.stem

    aligned = pd.read_csv(args.aligned)
    aligned = aligned[aligned.det_id.notna()].sort_values("t_verdict")
    verdicts = pd.read_csv(args.verdicts).set_index("det_id")
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    rows, sheet = [], []
    prev_offset = None
    for a in aligned.itertuples():
        det = int(a.det_id)
        t_v = float(a.t_verdict)
        t_end = t_v - gap
        candidates = {"pre": t_v - pre}
        if prev_offset is not None:
            candidates["apres_panneau_precedent"] = prev_offset + margin
        prev_offset = float(verdicts.loc[det, "t_offset"])
        if args.only and det not in args.only:
            continue
        lo = max(candidates.values())
        if t_end - lo < 2.0:
            # verdict collé au panneau précédent (double détection ou panneau resté affiché) :
            # pas de fenêtre exploitable avant le verdict, l'essai est écarté.
            print(f"  det {det} : fenêtre {t_end - lo:.2f} s avant le verdict ({rule_hint(candidates)}), écarté",
                  flush=True)
            continue
        wipes = find_wipes(args.video, max(lo, 0.0), t_end, wcfg)
        if wipes:
            candidates["apres_volet_replay"] = wipes[-1][1] + margin
        rule = max(candidates, key=candidates.get)
        # Grille des frames : 1re frame à t ≥ début voulu ; fin exclusive (dernière frame < t_end)
        k0 = math.ceil(candidates[rule] * fps - 1e-6)
        k1 = math.ceil(t_end * fps - 1e-6)
        n = k1 - k0
        t_start, t_end = k0 / fps, k1 / fps
        notes = []
        if rule != "pre":
            notes.append(f"début repoussé de {t_start - (t_v - pre):.1f} s ({rule.replace('_', ' ')})")
        if t_end - t_start < cfg["min_duration_s"]:
            notes.append(f"clip court ({t_end - t_start:.1f} s)")

        clip_id = f"{video_id}_{args.prefix}_{det:03d}"
        out = CLIPS_DIR / f"{clip_id}.mp4"
        cmd = cut(args.video, out, k0, n, fps, enc)
        row = {"clip_id": clip_id, "det_id": det, "source_url": a.source_url, "video_id": video_id,
               "athlete": a.athlete, "attempt": int(a.attempt) if not pd.isna(a.attempt) else None,
               "t_start": round(t_start, 4), "t_end": round(t_end, 4), "t_verdict": t_v,
               "frame_start": k0, "n_frames_expected": n,
               "t_start_hms": fmt_t(t_start), "t_end_hms": fmt_t(t_end), "start_rule": rule,
               "file": str(out.relative_to(ROOT))}
        if not args.no_verify:
            res, vnotes = verify(out, src, k0, n, clf, ocfg, wcfg)
            row.update(res)
            notes += vnotes
        row["notes"] = " ; ".join(notes)
        rows.append(row)
        print(f"{clip_id}  {fmt_t(t_start)} → {fmt_t(t_end)}  ({t_end - t_start:4.1f} s, {rule})"
              + (f"  [{row['notes']}]" if notes else ""))
        sheet.append(contact_row(out, f"{clip_id}  {a.athlete} #{row['attempt']}  {fmt_t(t_start)}-{fmt_t(t_end)}"))

    df = pd.DataFrame(rows)
    if not args.only:
        df.to_csv(args.out, index=False)
        prov = {"video": video_id, "source_meta": meta, "config": cfg, "pre_s": pre, "gap_before_lights_s": gap,
                "ffmpeg_template": " ".join(["ffmpeg", "-y", "-ss", "<(frame_start-0.5)/fps>", "-i", "<video>",
                                             "-frames:v", "<n>"] + cmd[cmd.index("-map"):-1] + ["<out>"]),
                "ffmpeg_version": subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split("\n")[0]}
        args.out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n")
        print(f"→ {args.out.relative_to(ROOT)} ({len(df)} clips, {df.t_end.sub(df.t_start).sum() / 60:.1f} min)")
    for k in range(0, len(sheet), 10):
        cv2.imwrite(str(FRAMES_DIR / f"contact_{k // 10}.jpg"), np.vstack(sheet[k:k + 10]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
