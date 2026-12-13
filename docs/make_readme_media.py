"""Animations du README : squelette de l'athlète et courbe suivie en direct, pour les trois mouvements.

Sorties (docs/media/) :
  - squat.gif, bench.gif, deadlift.gif : même athlète (Reno 2026, IzxiCh9mlXI), essais valides ;
  - refus_profondeur.gif : refus « NOT DEEP ENOUGH » filmé de profil (9ukzMorOT9g_sq_061).
Clips courts, basse définition, extraits de retransmissions publiques (crédits dans le README).

Usage (venv .venv-mlx, depuis pl-judge/) :
    .venv-mlx/bin/python docs/make_readme_media.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

os.environ.setdefault("PL_GROUP_FILTER", "1")   # choix de l'athlète corrigé (12 déc.)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import lift_features as LF  # noqa: E402
from src import pose_features as PF  # noqa: E402

OUT = ROOT / "docs" / "media"
OUT.mkdir(parents=True, exist_ok=True)
ANN = ROOT / "data" / "annotations"
FPS = 12
W, H, HC = 480, 300, 120          # largeur, hauteur de la vidéo, hauteur de la courbe
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
         (12, 14), (14, 16)]
ORANGE, GRIS, BLEU, ROUGE = (40, 170, 245), (190, 190, 190), (140, 93, 43), (91, 73, 209)
MOTS = {"squat": "point bas", "bench": "poitrine", "deadlift": "verrouillage"}

ITEMS = [
    ("squat", "IzxiCh9mlXI_sq_040", "Squat", "VALIDE (3 blanches)"),
    ("bench", "IzxiCh9mlXI_bp_039", "Developpe couche", "VALIDE (3 blanches)"),
    ("deadlift", "IzxiCh9mlXI_dl_039", "Souleve de terre", "VALIDE (3 blanches)"),
    ("squat", "9ukzMorOT9g_sq_061", "Squat, vue de profil", "REFUS : profondeur (2 rouges)"),
]


def moments(cid, lift):
    f = ANN / ("squats_v7.csv" if lift == "squat" else f"{lift}_v1_moments.csv")
    r = pd.read_csv(f).set_index("clip_id").loc[cid]
    return r.t_move_start - r.t_start, r.t_bottom - r.t_start, r.t_move_end - r.t_start


def decode(cid, t0, t1):
    """Images du clip entre t0 et t1, à FPS images/s (ffmpeg, positionnement exact)."""
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}",
                        "-i", str(ROOT / "data" / "clips" / f"{cid}.mp4"), "-vf", f"fps={FPS}",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], check=True, capture_output=True).stdout
    fr = np.frombuffer(p, np.uint8).reshape(-1, 720, 1280, 3)
    return fr, t0 + np.arange(len(fr)) / FPS


def pose(cid, lift):
    """Temps, points de toutes les personnes, indice de l'athlète et signal suivi (normalisé)."""
    if lift == "squat":
        z, sel, cuts, A = PF.prepare(cid)
        s = PF.series(z, sel, A)
        sig = PF.smooth((s["knee"][:, 1] - s["hip"][:, 1]) / np.nanmedian(s["shin"]), 5)
        lab, seuil = "hanche au-dessus du genou", 0.0
    else:
        z, sel, cuts, kp, cf = LF.track(dict(np.load(LF.POSE / f"{cid}.npz")), lift)
        mid = lambda a, b: np.nanmean(np.stack([kp[:, a], kp[:, b]]), 0)
        wri, sho = mid(9, 10), mid(5, 6)
        if lift == "bench":
            sig = (sho[:, 1] - wri[:, 1]) / np.nanmedian(np.linalg.norm(kp[:, 5] - kp[:, 9], axis=-1))
            lab = "barre au-dessus des epaules"
        else:
            sig = (mid(15, 16)[:, 1] - wri[:, 1]) / np.nanmedian(np.linalg.norm(kp[:, 11] - kp[:, 15], axis=-1))
            lab = "barre au-dessus des chevilles"
        sig, seuil = PF.smooth(sig, 3), None
    return z, sel, sig, lab, seuil


def skel(im, kp, cf, color, th):
    for a, b in EDGES:
        if cf[a] > 0.3 and cf[b] > 0.3 and np.isfinite(kp[[a, b]]).all():
            cv2.line(im, tuple(np.int32(kp[a])), tuple(np.int32(kp[b])), color, th, cv2.LINE_AA)
    for k in range(5, 17):
        if cf[k] > 0.3 and np.isfinite(kp[k]).all():
            cv2.circle(im, tuple(np.int32(kp[k])), th + 1, color, -1, cv2.LINE_AA)


def render(lift, cid, titre, verdict):
    t0, tb, t1 = moments(cid, lift)
    z, sel, sig, lab, seuil = pose(cid, lift)
    tp = z["t"].astype(float)
    a, b = max(tp[0], t0 - 1.0), min(tp[-1], t1 + 1.0)
    frames, tf = decode(cid, a, b)
    # cadre fixe 16:10 autour de l'athlète (médiane de ses boîtes sur la fenêtre)
    ok = (sel >= 0) & (tp >= a) & (tp <= b)
    bb = np.array([z["bbox"][k, sel[k]] for k in np.where(ok)[0]])
    cx, cy = np.nanmedian((bb[:, 0] + bb[:, 2]) / 2), np.nanmedian((bb[:, 1] + bb[:, 3]) / 2)
    hh = min(720, 2.0 * np.nanpercentile(bb[:, 3] - bb[:, 1], 90))
    ww = hh * W / H
    x0 = int(np.clip(cx - ww / 2, 0, 1280 - ww)); y0 = int(np.clip(cy - hh * 0.5, 0, 720 - hh))
    sc = W / ww
    # courbe : axes
    m = (tp >= a) & (tp <= b) & np.isfinite(sig)
    lo, hi = np.nanmin(sig[m]), np.nanmax(sig[m])
    if seuil is not None:
        lo, hi = min(lo, seuil), max(hi, seuil)
    lo, hi = lo - 0.1 * (hi - lo), hi + 0.15 * (hi - lo)
    X = lambda t: int(12 + (t - a) / (b - a) * (W - 24))
    Y = lambda v: int(HC - 14 - (v - lo) / (hi - lo) * (HC - 30))
    out = []
    for im, t in zip(frames, tf):
        k = int(np.argmin(np.abs(tp - t)))
        im = (im.astype(np.float32) * 0.62).astype(np.uint8)
        for p in range(z["bbox"].shape[1]):
            if p != sel[k] and z["bbox"][k, p, 4] > 0.3:
                skel(im, z["kpts"][k, p], z["conf"][k, p], GRIS, 2)
        if sel[k] >= 0:
            skel(im, z["kpts"][k, sel[k]], z["conf"][k, sel[k]], ORANGE, 4)
        v = cv2.resize(im[y0:y0 + int(hh), x0:x0 + int(ww)], (W, H), interpolation=cv2.INTER_AREA)
        cv2.rectangle(v, (0, 0), (W, 26), (30, 30, 30), -1)
        cv2.putText(v, titre, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        # panneau courbe
        c = np.full((HC, W, 3), 255, np.uint8)
        cv2.rectangle(c, (X(t0), 4), (X(t1), HC - 14), (200, 235, 250), -1)
        if seuil is not None and lo < seuil < hi:
            cv2.line(c, (12, Y(seuil)), (W - 12, Y(seuil)), (120, 120, 120), 1, cv2.LINE_AA)
            cv2.putText(c, "hanche = genou", (W - 120, Y(seuil) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1, cv2.LINE_AA)
        for tm, nm in ((t0, "debut"), (tb, MOTS[lift]), (t1, "fin")):
            if t >= tm:
                cv2.line(c, (X(tm), 4), (X(tm), HC - 14), ROUGE, 1, cv2.LINE_AA)
                cv2.putText(c, nm, (X(tm) + 3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, ROUGE, 1, cv2.LINE_AA)
        mm = m & (tp <= t)
        pts = np.array([[X(tt), Y(vv)] for tt, vv in zip(tp[mm], sig[mm])], np.int32)
        if len(pts) > 1:
            cv2.polylines(c, [pts], False, BLEU, 2, cv2.LINE_AA)
            cv2.circle(c, tuple(pts[-1]), 4, BLEU, -1, cv2.LINE_AA)
        cv2.putText(c, lab, (12, HC - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
        out.append(np.vstack([v, c]))
    # fin : verdict des arbitres, tenu 1,5 s
    last = out[-1].copy()
    col = (60, 160, 60) if verdict.startswith("VALIDE") else (60, 60, 210)
    cv2.rectangle(last, (0, H - 34), (W, H), col, -1)
    cv2.putText(last, "Arbitres : " + verdict, (10, H - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    out += [last] * int(1.5 * FPS)
    # GIF via ffmpeg (palette optimisée)
    tmp = OUT / f"_{cid}.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H + HC))
    for f in out:
        vw.write(f)
    vw.release()
    name = {"IzxiCh9mlXI_sq_040": "squat", "IzxiCh9mlXI_bp_039": "bench", "IzxiCh9mlXI_dl_039": "deadlift"}.get(cid, "refus_profondeur")
    gif = OUT / f"{name}.gif"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp), "-vf",
                    "split[s0][s1];[s0]palettegen=max_colors=128:stats_mode=full[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    "-loop", "0", str(gif)], check=True)
    tmp.unlink()
    print(f"{gif.relative_to(ROOT)} : {len(out)} images, {gif.stat().st_size / 1e6:.1f} Mo")


if __name__ == "__main__":
    for it in ITEMS:
        render(*it)
