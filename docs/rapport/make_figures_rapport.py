"""Figures du rapport exécutif (docs/rapport/rapport.tex).

Panneaux d'images tirés des clips (pose déjà calculée) ; les flèches et légendes sont posées
en TikZ dans le .tex. Graphique des résultats à partir des fichiers de prédictions.

Usage (venv .venv-mlx, depuis pl-judge/) :
    .venv-mlx/bin/python docs/rapport/make_figures_rapport.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

os.environ.setdefault("PL_GROUP_FILTER", "1")   # choix de l'athlète corrigé (12 déc.)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import lift_features as LF  # noqa: E402
from src import pose_features as PF  # noqa: E402

OUT = ROOT / "docs" / "rapport" / "fig"
OUT.mkdir(parents=True, exist_ok=True)
PRED = ROOT / "data" / "predictions"
ANN = ROOT / "data" / "annotations"

VIDEO = "IzxiCh9mlXI"           # Reno 2026, même athlète sur les trois mouvements
CLIPS = {"squat": f"{VIDEO}_sq_040", "bench": f"{VIDEO}_bp_039", "deadlift": f"{VIDEO}_dl_039"}
VERDICT = (f"{VIDEO}", 327.4 + 2.0)   # refus « YELLOW CARD » (sq_005), 2 s après les lumières

EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
         (12, 14), (14, 16)]
ATH = (40, 200, 255)      # BGR : orange
OTHER = (200, 200, 200)
BOX = (255, 170, 60)      # bleu clair


def frame(cid: str, t: float) -> np.ndarray:
    """Image à l'instant t (s) du clip ; ffmpeg pour un positionnement exact (OpenCV saute aux images clés)."""
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(ROOT / "data" / "clips" / f"{cid}.mp4"),
                          "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"], check=True, capture_output=True).stdout
    im = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)
    assert im is not None, (cid, t)
    return im


def draw_skel(im, kp, cf, color, thick=3, thr=0.3):
    for a, b in EDGES:
        if cf[a] > thr and cf[b] > thr:
            cv2.line(im, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]), color, thick, cv2.LINE_AA)
    for k in range(5, 17):
        if cf[k] > thr:
            cv2.circle(im, tuple(int(v) for v in kp[k]), thick + 1, color, -1, cv2.LINE_AA)


def save(im, name, q=92):
    cv2.imwrite(str(OUT / name), im, [cv2.IMWRITE_JPEG_QUALITY, q])


def moments(cid: str, lift: str) -> tuple[float, float, float]:
    if lift == "squat":
        r = pd.read_csv(ANN / "squats_v7.csv").set_index("clip_id").loc[cid]
    else:
        r = pd.read_csv(ANN / f"{lift}_v1_moments.csv").set_index("clip_id").loc[cid]
    return r.t_move_start - r.t_start, r.t_bottom - r.t_start, r.t_move_end - r.t_start


# --------------------------------------------------------------------------- vérité terrain

def fig_verdict() -> None:
    vid, t = VERDICT
    tmp = OUT / "verdict_frame.jpg"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t:.2f}", "-i", str(ROOT / "data" / "raw" / f"{vid}.mp4"),
                    "-frames:v", "1", "-q:v", "2", str(tmp)], check=True)
    im = cv2.imread(str(tmp))
    # zooms : badge de verdict et ligne de l'athlète appelée dans le tableau
    save(cv2.resize(im[22:140, 22:218], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), "verdict_badge.jpg")
    save(cv2.resize(im[200:275, 22:280], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), "verdict_tableau.jpg")


# --------------------------------------------------------------------------- chaîne image (squat)

def fig_chaine_squat() -> None:
    cid = CLIPS["squat"]
    z, sel, cuts, A = PF.prepare(cid)
    t = z["t"].astype(float)
    t0, tb, t1 = moments(cid, "squat")
    i = int(np.argmin(np.abs(t - tb)))
    raw = frame(cid, t[i])
    save(raw, "sq_a_brute.jpg")
    # (b) détection de toutes les personnes (YOLOX) + squelettes (RTMPose)
    det = raw.copy()
    for p in range(z["bbox"].shape[1]):
        bb = z["bbox"][i, p]
        if not bb[4] > 0.3:
            continue
        cv2.rectangle(det, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), BOX, 3, cv2.LINE_AA)
        draw_skel(det, z["kpts"][i, p], z["conf"][i, p], (255, 255, 255), 2)
    save(det, "sq_b_detection.jpg")
    # (c) athlète choisie (Viterbi), les autres en gris
    ch = (raw * 0.55).astype(np.uint8)
    for p in range(z["bbox"].shape[1]):
        if z["bbox"][i, p, 4] > 0.3 and p != sel[i]:
            draw_skel(ch, z["kpts"][i, p], z["conf"][i, p], OTHER, 2)
    draw_skel(ch, z["kpts"][i, sel[i]], z["conf"][i, sel[i]], ATH, 4)
    bb = z["bbox"][i, sel[i]]
    cv2.rectangle(ch, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), ATH, 3, cv2.LINE_AA)
    save(ch, "sq_c_athlete.jpg")
    # (d) courbe : hauteur de hanche par rapport au genou, en longueurs de tibia
    s = PF.series(z, sel, A)
    depth = (s["knee"][:, 1] - s["hip"][:, 1]) / np.nanmedian(s["shin"])
    curve(t, PF.smooth(depth, 5), (t0, tb, t1), "Hanche au-dessus du genou\n(longueurs de tibia)", "sq_d_courbe.pdf",
          seuil=0.0, seuil_lab="hanche = genou")
    # (e) entrée de V-JEPA : segment du mouvement, recadré sur l'athlète

    # carré centré sur l'athlète : boîte suivie par recouvrement (IoU) depuis le point bas
    def iou(u, v):
        w = max(0, min(u[2], v[2]) - max(u[0], v[0])); h = max(0, min(u[3], v[3]) - max(u[1], v[1]))
        return w * h / ((u[2] - u[0]) * (u[3] - u[1]) + (v[2] - v[0]) * (v[3] - v[1]) - w * h + 1e-9)
    box = {i: z["bbox"][i, sel[i], :4]}
    for rng in (range(i + 1, len(t)), range(i - 1, -1, -1)):
        prev = box[i]
        for k in rng:
            cand = [bb[:4] for bb in z["bbox"][k] if bb[4] > 0.3]
            if cand:
                best = max(cand, key=lambda c: iou(c, prev))
                if iou(best, prev) > 0.3:
                    prev = best
            box[k] = prev
    side = 1.25 * max(bx[3] - bx[1] for bx in box.values())
    tiles = []
    for tt in np.linspace(t0, t1, 6):
        im = frame(cid, tt)
        b = box[int(np.argmin(np.abs(t - tt)))]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        x0 = int(np.clip(cx - side / 2, 0, im.shape[1] - side))
        y0 = int(np.clip(cy - side / 2, 0, im.shape[0] - side))
        c = im[y0:y0 + int(side), x0:x0 + int(side)]
        tiles.append(cv2.resize(c, (256, 256)))
    gap = np.full((256, 8, 3), 255, np.uint8)
    strip = tiles[0]
    for tl in tiles[1:]:
        strip = np.hstack([strip, gap, tl])
    save(strip, "sq_e_segment.jpg")


def curve(t, y, mom, ylab, name, seuil=None, seuil_lab=None, lw=2.2):
    t0, tb, t1 = mom
    fig, ax = plt.subplots(figsize=(4.2, 2.2))
    ax.axvspan(t0, t1, color="#f6c85f", alpha=0.25, lw=0)
    ax.plot(t, y, color="#2b5d8c", lw=lw)
    for x, lab in ((t0, "début"), (tb, "point bas" if "sq" in name else ("poitrine" if "bp" in name else "verrouillage")),
                   (t1, "fin")):
        ax.axvline(x, color="#d1495b", lw=1.1, ls="--")
        ax.text(x, 1.02, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color="#d1495b")
    if seuil is not None:
        ax.axhline(seuil, color="#555", lw=0.8, ls=":")
        ax.text(t[0] if t1 - t[0] < 8 else t0 - 3, seuil, f" {seuil_lab}", fontsize=7, va="bottom", color="#555")
    ax.set_xlim(max(t[0], t0 - 3), min(t[-1], t1 + 1.5))
    ax.set_xlabel("temps (s)", fontsize=8)
    ax.set_ylabel(ylab, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)


# --------------------------------------------------------------------------- bench et deadlift

def fig_lift(lift: str) -> None:
    cid = CLIPS[lift]
    z, sel, cuts, kp, cf = LF.track(dict(np.load(LF.POSE / f"{cid}.npz")), lift)
    t = z["t"].astype(float)
    t0, tb, t1 = moments(cid, lift)
    i = int(np.argmin(np.abs(t - tb)))
    im = frame(cid, t[i])
    ch = (im * 0.55).astype(np.uint8)
    for p in range(z["bbox"].shape[1]):
        if z["bbox"][i, p, 4] > 0.3 and p != sel[i]:
            draw_skel(ch, z["kpts"][i, p], z["conf"][i, p], OTHER, 2)
    if sel[i] >= 0:
        draw_skel(ch, z["kpts"][i, sel[i]], z["conf"][i, sel[i]], ATH, 4)
        bb = z["bbox"][i, sel[i]]
        cv2.rectangle(ch, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), ATH, 3, cv2.LINE_AA)
    pre = "bp" if lift == "bench" else "dl"
    save(ch, f"{pre}_athlete.jpg")
    mid = lambda a, b: np.nanmean(np.stack([kp[:, a], kp[:, b]]), 0)
    wri, sho = mid(9, 10), mid(5, 6)
    if lift == "bench":
        arm = np.nanmedian(np.linalg.norm(kp[:, 5] - kp[:, 9], axis=-1))
        h = (sho[:, 1] - wri[:, 1]) / arm
        lab = "Barre au-dessus des épaules\n(longueurs de bras)"
    else:
        ank = mid(15, 16)
        leg = np.nanmedian(np.linalg.norm(kp[:, 11] - kp[:, 15], axis=-1))
        h = (ank[:, 1] - wri[:, 1]) / leg
        lab = "Barre au-dessus des chevilles\n(longueurs de jambe)"
    curve(t, PF.smooth(h, 3), (t0, tb, t1), lab, f"{pre}_courbe.pdf")


# --------------------------------------------------------------------------- résultats

def fig_resultats() -> None:
    sq = json.load(open(PRED / "lift_eval__squat.summary.json"))["resultats"]
    rows = {}
    for kind in ("athlete", "broadcast"):
        rows[("squat", kind)] = {
            "essai": sq["base_attempt|tous"]["auc"], "contexte": sq[f"p_contexte_{kind}|tous"]["auc"],
            "squelette": sq[f"p_squelette+contexte_{kind}|tous"]["auc"], "vjepa": sq[f"p_vjepa_vitl_{kind}|tous"]["auc"],
            "fusion": sq[f"p_fusion_vitl_{kind}|tous"]["auc"]}
        for lift in ("bench", "deadlift"):
            r = pd.read_csv(PRED / f"lift_eval__{lift}.csv")
            r = r[r.population == "tous"].set_index("score").auc
            rows[(lift, kind)] = {"essai": r["base_attempt"], "contexte": r[f"p_contexte_logreg_{kind}"],
                                  "squelette": r[f"p_squelette+contexte_gbt_{kind}"], "vjepa": r[f"p_vjepa_{kind}"],
                                  "fusion": r[f"p_fusion_{kind}"]}
    (OUT / "resultats.json").write_text(json.dumps({f"{a}|{b}": v for (a, b), v in rows.items()}, indent=1))
    series = [("contexte", "Contexte seul (n° d'essai, charge)", "#bdbdbd"),
              ("squelette", "Squelette + contexte", "#2b5d8c"),
              ("vjepa", "V-JEPA 2 + sonde", "#e15759"),
              ("fusion", "Fusion (juge complet)", "#7b4e9e")]
    lifts = [("squat", "Squat"), ("bench", "Développé couché"), ("deadlift", "Soulevé de terre")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0), sharey=True)
    for ax, (kind, title) in zip(axes, (("athlete", "Athlète jamais vue"), ("broadcast", "Compétition jamais vue"))):
        w = 0.19
        for li, (lift, _) in enumerate(lifts):
            for si, (key, lab, col) in enumerate(series):
                v = rows[(lift, kind)][key]
                x = li + (si - 1.5) * w
                ax.bar(x, v, w * 0.92, color=col, label=lab if li == 0 else None)
                ax.text(x, v + 0.008, f"{v:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=6.5)
        ax.axhline(0.5, color="#999", lw=0.8, ls="--")
        ax.text(-0.45, 0.505, "hasard", fontsize=7, color="#777", ha="left", va="bottom")
        ax.set_xticks(range(3))
        ax.set_xticklabels([l for _, l in lifts], fontsize=8.5)
        ax.set_ylim(0.45, 0.95)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("AUC (refus contre valides)", fontsize=8.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(OUT / "resultats.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig_verdict()
    fig_chaine_squat()
    fig_lift("bench")
    fig_lift("deadlift")
    fig_resultats()
    print("→", OUT)
