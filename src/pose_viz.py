"""Visualisations de la baseline squelette : vidéos annotées et galerie des vues de caméra.

Chaque vidéo (1280 × 780, H.264) montre :
  - à gauche, l'athlète recadré : squelette (vert), autres personnes (gris), centre de hanche
    (orange) et de genou (bleu) avec leurs lignes horizontales et l'écart « profondeur », l'angle
    du genou (arc jaune), l'angle de la cuisse sous l'horizontale, la vitesse de la hanche
    (flèche), et l'état des trois règles, mis à jour image par image ;
  - en haut à droite, l'image entière (position de la caméra) avec le cadre du recadrage ;
  - en bas à droite, les courbes qui se tracent en direct : hauteur de hanche, profondeur, angle
    du genou, vitesse verticale de la hanche, avec les seuils des règles.

Usage (venv .venv-mlx) :
    python -m src.pose_viz clips --clips CNDv4MzYW7c_sq_005 ...   # → data/frames/pose_viz/<clip>.mp4 + _bas.jpg
    python -m src.pose_viz views                                   # → data/frames/pose_viz/vue_<video>.jpg
    python -m src.pose_viz html                                    # → data/frames/pose_viz/index.html
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src import pose_features as pf
from src.pose_features import LAN, LHI, LKN, RAN, RHI, RKN, EDGES, KP_THR, LOCK_DEG

ROOT = pf.ROOT
OUT = ROOT / "data" / "frames" / "pose_viz"
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

W, H = 1280, 780          # vidéo
HEAD = 60                 # bandeau du haut
CROP = 720                # athlète recadré
RW = W - CROP             # colonne de droite
THUMB_H = 315
PLOT_H = H - HEAD - THUMB_H

# couleurs BGR (cv2)
GREEN, ORANGE, BLUE, YELLOW = (70, 200, 70), (0, 140, 255), (255, 130, 30), (0, 215, 255)
GREY, RED, WHITE = (160, 160, 160), (60, 60, 230), (255, 255, 255)

VIEWS = {"chemnitz2025": "Chemnitz 2025 · face (gros plans)",
         "druskininkai2026": "Druskininkai 2026 · oblique avant gauche",
         "reno2026": "Reno 2026 (Masters) · trois-quarts arrière fixe"}

THR = {"depth": 0.0, "recovery": 0.85, "knee_end": 150.0, "vmin": -0.5}


def features_table() -> pd.DataFrame:
    fs = [pd.read_csv(p) for p in [pf.FEATS, pf.feats_path("squats_reno_side.csv")] if p.exists()]
    return pd.concat(fs).drop_duplicates("clip_id").set_index("clip_id")


def fr(v: float, d: int = 2, sign: bool = True) -> str:
    """Nombre à la française (virgule, vrai signe moins)."""
    if v is None or not np.isfinite(v):
        return "—"
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace("-", "−").replace(".", ",")


def official(row) -> str:
    if row is None:
        return ""
    notes = row.get("notes") if isinstance(row.get("notes"), str) else ""
    badge = notes.split(";")[0].replace("badge :", "").strip() if "badge" in notes else ""
    verdict = "VALIDE" if row["result"] == "good" else "REFUSÉ"
    why = {"profondeur_insuffisante": "profondeur", "autre_faute_ou_essai_non_termine": "essai non terminé",
           "essai_non_termine": "essai non terminé", "aide_suiveurs": "aide des suiveurs",
           "verrouillage_ou_remontee": "verrouillage / remontée", "unknown": "motif inconnu (jury)"}
    reason = " + ".join(why.get(r.split("/")[-1], r.split("/")[-1].replace("_", " "))
                        for r in str(row["reason"]).split("|") if r != "none")
    extra = f"badge « {badge} »" if badge else f"lumières {row['lights']}, cartons {row['cards']}"
    return f"Décision officielle : {verdict}" + (f" ({reason})" if reason else "") + f"   ·   {extra}"


# --------------------------------------------------------------------------- calculs

def analyse(cid: str, bc: str):
    z, sel, cuts, A = pf.prepare(cid, bc)
    F, s = pf.clip_features(z, sel, cuts, A)
    if "h" not in s:
        raise RuntimeError(f"{cid} : athlète introuvable")
    h, ka, v, ib = s["h"], s["ka"], s["v"], s["ib"]
    h_stand = np.nanpercentile(h[: max(ib, 1)], 90) if ib > 0 else np.nanmax(h)
    descent = max(h_stand - h[ib], 1e-3)
    rec = (h[ib:] - h[ib]) / descent
    lock = np.where((ka[ib:] >= LOCK_DEG) & (rec >= 0.5))[0]
    reach = np.where(rec >= 0.9)[0]
    first = lock if len(lock) else reach
    ae = ib + (int(first[0]) if len(first) else len(rec) - 1)
    asc = v[ib: ae + 1]
    a0 = ib + int(np.argmax(asc > 0.3)) if (asc > 0.3).any() else None
    # angle de cuisse sous l'horizontale, série lissée (comme dans clip_features)
    ta = pf.smooth(np.degrees(np.arcsin(np.clip((s["hip"][:, 1] - s["knee"][:, 1]) / s["thigh"], -1, 1))))
    # jambe la plus sûre pour dessiner les angles
    c = s["cf"]
    leg = (LHI, LKN, LAN) if np.nanmean(c[:, [LHI, LKN, LAN]]) >= np.nanmean(c[:, [RHI, RKN, RAN]]) else (RHI, RKN, RAN)
    return z, sel, cuts, F, s, dict(descent=descent, ae=ae, a0=a0, ta=ta, leg=leg)


def live_state(i: int, F: dict, s: dict, x: dict) -> dict:
    """Valeurs des règles connues à l'image i (rien n'est lu dans le futur)."""
    ib = s["ib"]
    st = {"dm": s["dm"][i], "ta": x["ta"][i], "ka": s["ka"][i], "v": s["v"][i], "h": s["h"][i]}
    if i >= ib:
        st["depth"] = F["depth_max"] if i >= ib + 5 else np.nanmax(s["dm"][max(ib - 5, 0): i + 1])
        st["rec"] = np.nanmax((s["h"][ib: i + 1] - s["h"][ib]) / x["descent"])
        st["knee_end"] = np.nanmax(s["ka"][ib: i + 1])
        if x["a0"] is not None and i >= x["a0"]:
            w = s["v"][x["a0"]: min(i, x["ae"]) + 1]
            st["vmin"] = np.nanmin(w) if np.isfinite(w).any() else np.nan
    return st


# --------------------------------------------------------------------------- dessin

def read_frames(cid: str, t: np.ndarray, fps: float):
    """Images du clip aux instants t (lecture séquentielle)."""
    cap = cv2.VideoCapture(str(ROOT / "data" / "clips" / f"{cid}.mp4"))
    want = np.round(t * fps).astype(int)
    k, j, img = -1, 0, None
    while j < len(want):
        while k < want[j]:
            ok, im = cap.read()
            if not ok:
                cap.release()
                return
            k += 1
            img = im
        yield j, img.copy()
        j += 1
    cap.release()


def crop_box(z, sel, size) -> tuple[int, int, int]:
    """Carré fixe autour de l'athlète sur tout le clip (pas de tremblement)."""
    ok = sel >= 0
    b = z["bbox"][np.where(ok)[0], sel[ok], :4]
    cx, cy = np.median((b[:, 0] + b[:, 2]) / 2), np.median((b[:, 1] + b[:, 3]) / 2)
    half = 0.62 * np.percentile(b[:, 3] - b[:, 1], 90)
    half = min(half, size[1] / 2)
    x0 = int(np.clip(cx - half, 0, size[0] - 2 * half))
    y0 = int(np.clip(cy - half, 0, size[1] - 2 * half))
    return x0, y0, int(2 * half)


def draw_people(img, z, sel, i, scale: float):
    lw = max(2, int(round(3 * scale)))
    for p in range(z["bbox"].shape[1]):
        if np.isnan(z["bbox"][i, p, 0]) or p == sel[i]:
            continue
        k, c = z["kpts"][i, p], z["conf"][i, p]
        for a, b in EDGES:
            if c[a] > KP_THR and c[b] > KP_THR:
                cv2.line(img, tuple(k[a].astype(int)), tuple(k[b].astype(int)), GREY, max(1, lw // 2), cv2.LINE_AA)
    if sel[i] < 0:
        return
    k, c = z["kpts"][i, sel[i]], z["conf"][i, sel[i]]
    for a, b in EDGES:
        if c[a] > KP_THR and c[b] > KP_THR:
            cv2.line(img, tuple(k[a].astype(int)), tuple(k[b].astype(int)), GREEN, lw, cv2.LINE_AA)
    for j in range(5, 17):
        if c[j] > KP_THR:
            cv2.circle(img, tuple(k[j].astype(int)), lw + 1, WHITE, -1, cv2.LINE_AA)


def annotate(img, z, sel, i, s, x, st, scale: float, texts: list):
    """Lignes de hanche / genou, angles, flèche de vitesse. Textes ajoutés à `texts` en coordonnées
    de l'image source : (x, y, texte, couleur BGR, taille, ancre)."""
    if sel[i] < 0:
        return
    k, c = z["kpts"][i, sel[i]], z["conf"][i, sel[i]]
    lw = max(2, int(round(2.5 * scale)))
    need = [LHI, RHI, LKN, RKN]
    if min(c[need]) < KP_THR:
        return
    hip, knee = k[[LHI, RHI]].mean(0), k[[LKN, RKN]].mean(0)
    xs = k[need, 0]
    x0, x1 = xs.min() - 70 * scale, xs.max() + 70 * scale
    # lignes horizontales hanche / genou + écart
    cv2.line(img, (int(x0), int(hip[1])), (int(x1), int(hip[1])), ORANGE, lw, cv2.LINE_AA)
    cv2.line(img, (int(x0), int(knee[1])), (int(x1), int(knee[1])), BLUE, lw, cv2.LINE_AA)
    cv2.circle(img, tuple(hip.astype(int)), int(6 * scale) + 2, ORANGE, -1, cv2.LINE_AA)
    cv2.circle(img, tuple(knee.astype(int)), int(6 * scale) + 2, BLUE, -1, cv2.LINE_AA)
    bx = int(x1)
    under = st["dm"] > 0
    cv2.line(img, (bx, int(hip[1])), (bx, int(knee[1])), GREEN if under else RED, lw + 1, cv2.LINE_AA)
    texts.append((x1 + 10 * scale, (hip[1] + knee[1]) / 2, f"profondeur {fr(st['dm'])}", GREEN if under else RED, 20, "lm"))
    # angle du genou sur la jambe la plus sûre
    a, b, cc = x["leg"]
    if min(c[[a, b, cc]]) > KP_THR:
        H_, K_, A_ = k[a], k[b], k[cc]
        u, w = H_ - K_, A_ - K_
        r = int(0.35 * min(np.linalg.norm(u), np.linalg.norm(w)))
        if r > 4:
            t1, t2 = np.degrees(np.arctan2(u[1], u[0])), np.degrees(np.arctan2(w[1], w[0]))
            d = (t2 - t1 + 540) % 360 - 180
            cv2.ellipse(img, tuple(K_.astype(int)), (r, r), 0, t1, t1 + d, YELLOW, lw, cv2.LINE_AA)
            mid = np.radians(t1 + d / 2)
            pos = K_ - 1.9 * r * np.array([np.cos(mid), np.sin(mid)])   # côté opposé à l'arc
            texts.append((pos[0], pos[1], f"genou {fr(st['ka'], 0, False)}°", YELLOW, 20, "mm"))
        # angle de cuisse : horizontale pointillée depuis le genou vers la hanche
        L = np.linalg.norm(u)
        sgn = 1 if u[0] >= 0 else -1
        for q in range(0, int(L), int(10 * scale) + 4):
            p0 = K_ + np.array([sgn * q, 0]); p1 = K_ + np.array([sgn * min(q + 6 * scale + 2, L), 0])
            cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), WHITE, max(1, lw - 1), cv2.LINE_AA)
        texts.append((H_[0] + sgn * 14 * scale, H_[1] - 24 * scale, f"cuisse {fr(st['ta'], 0)}° / horiz.", WHITE, 18,
                      "lm" if sgn > 0 else "rm"))
    # vitesse de la hanche : flèche verticale (vers le haut = la hanche monte)
    v = st["v"]
    if np.isfinite(v):
        ib = s["ib"]
        bad = i > ib and v < THR["vmin"] and x["a0"] is not None and x["a0"] <= i <= x["ae"]
        L = float(np.clip(v, -3, 3)) * 80 * scale
        p0 = (int(x0 - 25 * scale), int(hip[1]))
        p1 = (p0[0], int(hip[1] - L))
        if abs(L) > 3:
            cv2.arrowedLine(img, p0, p1, RED if bad else WHITE, lw + 1, cv2.LINE_AA, tipLength=0.3)
        texts.append((p0[0] - 10 * scale, hip[1], f"v {fr(v, 1)}", RED if bad else WHITE, 18, "rm"))


def put_texts(canvas: np.ndarray, items: list) -> np.ndarray:
    """Textes Unicode (accents, °, −) avec PIL, contour sombre pour la lisibilité."""
    im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(im)
    cache = {}
    for x, y, txt, col, size, anchor, *rest in items:
        bold = rest[0] if rest else False
        key = (size, bold)
        if key not in cache:
            cache[key] = ImageFont.truetype(FONT_B if bold else FONT, size)
        rgb = (col[2], col[1], col[0])
        dr.text((x, y), txt, font=cache[key], fill=rgb, anchor=anchor, stroke_width=3 if rgb != (40, 40, 40) else 0,
                stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


class Plots:
    """Fond matplotlib dessiné une fois ; la partie déjà parcourue est retracée en couleur."""

    def __init__(self, t, s, x, cuts):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.t = t
        ib = s["ib"]
        self.series = [
            ("hauteur de hanche (tibias)", s["h"], (30, 30, 30), [], None),
            ("profondeur : y hanche − y genou (tibias)", s["dm"], (0, 120, 230), [(0.0, "seuil 0 : hanche = genou")], (0, None)),
            ("angle du genou (°)", s["ka"], (0, 170, 200), [(150.0, "150° fin minimale"), (LOCK_DEG, "165° verrouillé")], None),
            ("vitesse verticale hanche (tibias/s)", s["v"], (160, 60, 120), [(THR["vmin"], "−0,5 : redescente")], None),
        ]
        fig, axs = plt.subplots(4, 1, figsize=(RW / 100, PLOT_H / 100), dpi=100, sharex=True)
        fig.subplots_adjust(left=0.1, right=0.985, top=0.97, bottom=0.08, hspace=0.42)
        for ax, (name, y, col, lines, shade) in zip(axs, self.series):
            ax.plot(t, y, color="#d0d0d0", lw=1.5)
            for val, lab in lines:
                ax.axhline(val, color="#c0392b", lw=0.9, ls="--")
                ax.text(t[-1], val, lab, color="#c0392b", fontsize=6.5, ha="right", va="bottom")
            if shade is not None:
                lo, hi = ax.get_ylim()
                ax.axhspan(0, max(hi, 0.05), color="#2ecc71", alpha=0.08)
            ax.axvline(t[ib], color="#888", lw=0.8, ls=":")
            for c_ in np.where(cuts)[0]:
                ax.axvline(t[c_], color="#aaa", lw=3, alpha=0.4)
            ax.set_title(name, fontsize=8, loc="left", pad=2)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25)
        axs[-1].set_xlabel("temps (s)  ·  pointillé = point bas", fontsize=7, labelpad=1)
        fig.canvas.draw()
        self.bg = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR)
        hpx = self.bg.shape[0]
        self.px = []
        for ax, (_, y, *_r) in zip(axs, self.series):
            p = ax.transData.transform(np.c_[t, np.nan_to_num(y, nan=0.0)])
            p[:, 1] = hpx - p[:, 1]
            p[~np.isfinite(y)] = np.nan
            self.px.append(p)
        plt.close(fig)

    def frame(self, i: int) -> np.ndarray:
        img = self.bg.copy()
        for (name, y, col, *_r), p in zip(self.series, self.px):
            seg = []
            for q in p[: i + 1]:
                if np.isfinite(q).all():
                    seg.append(q)
                elif len(seg) > 1:
                    cv2.polylines(img, [np.array(seg, np.int32)], False, col, 2, cv2.LINE_AA)
                    seg = []
                else:
                    seg = []
            if len(seg) > 1:
                cv2.polylines(img, [np.array(seg, np.int32)], False, col, 2, cv2.LINE_AA)
            if np.isfinite(p[i]).all():
                cv2.circle(img, tuple(p[i].astype(int)), 4, col, -1, cv2.LINE_AA)
        return img


def rule_lines(st: dict, done: bool) -> list[tuple[str, tuple, str]]:
    """(texte, couleur, statut) pour chaque règle, d'après les valeurs connues."""
    out = []
    if "depth" in st:
        ok = st["depth"] >= THR["depth"]
        out.append((f"Profondeur max au point bas : {fr(st['depth'])}  (refus si < 0)", GREEN if ok else RED,
                    "OK" if ok else "REFUS"))
    else:
        out.append(("Profondeur : en attente du point bas", GREY, "…"))
    if "rec" in st:
        ok = st["rec"] >= THR["recovery"] and st["knee_end"] >= THR["knee_end"]
        col = GREEN if ok else (RED if done else YELLOW)
        out.append((f"Remontée : {fr(100 * st['rec'], 0, False)} % regagné, genou {fr(st['knee_end'], 0, False)}°"
                    f"  (≥ 85 % et ≥ 150°)", col, "OK" if ok else ("REFUS" if done else "…")))
    else:
        out.append(("Remontée : en attente", GREY, "…"))
    if "vmin" in st and np.isfinite(st["vmin"]):
        ok = st["vmin"] >= THR["vmin"]
        out.append((f"Redescente : vitesse min en remontée {fr(st['vmin'])}  (refus si < −0,5)", GREEN if ok else RED,
                    "OK" if ok else "REFUS"))
    else:
        out.append(("Redescente : en attente de la remontée", GREY, "…"))
    return out


def compose(cid, i, img, z, sel, s, x, F, plots, box, row, bc, done=False) -> np.ndarray:
    size = (img.shape[1], img.shape[0])
    st = live_state(i, F, s, x)
    full = img.copy()
    draw_people(full, z, sel, i, scale=box[2] / CROP * 1.6)
    texts_src: list = []
    annotate(full, z, sel, i, s, x, st, scale=box[2] / CROP * 1.6, texts=texts_src)
    canvas = np.full((H, W, 3), 245, np.uint8)
    x0, y0, side = box
    crop = cv2.resize(full[y0: y0 + side, x0: x0 + side], (CROP, CROP), interpolation=cv2.INTER_AREA)
    canvas[HEAD: HEAD + CROP, :CROP] = crop
    f = CROP / side
    texts = [(HEAD * 0 + (tx - x0) * f, HEAD + (ty - y0) * f, txt, col, size_, anc)
             for tx, ty, txt, col, size_, anc in texts_src if 0 <= (tx - x0) * f <= CROP and 0 <= (ty - y0) * f <= CROP]
    # image entière : position de la caméra
    th = cv2.resize(full, (RW, THUMB_H), interpolation=cv2.INTER_AREA)
    sx, sy = RW / size[0], THUMB_H / size[1]
    cv2.rectangle(th, (int(x0 * sx), int(y0 * sy)), (int((x0 + side) * sx), int((y0 + side) * sy)), WHITE, 2)
    canvas[HEAD: HEAD + THUMB_H, CROP:] = th
    canvas[HEAD + THUMB_H:, CROP:] = plots.frame(i)
    texts.append((CROP + 10, HEAD + 12, "image entière (cadre blanc = zoom à gauche)", WHITE, 15, "la"))
    # règles en bas du recadrage
    rl = rule_lines(st, done)
    yb = HEAD + CROP - 22 * len(rl) - 16
    cv2.rectangle(canvas, (0, yb - 10), (CROP, HEAD + CROP), (25, 25, 25), -1)
    for j, (txt, col, stt) in enumerate(rl):
        texts.append((14, yb + 22 * j + 2, stt, col, 17, "la", True))
        texts.append((80, yb + 22 * j + 2, txt, WHITE, 16, "la"))
    t = s["t"]
    texts.append((CROP - 12, yb - 18, f"t = {fr(t[i] - t[0], 2, False)} s", WHITE, 18, "rb"))
    # bandeau
    texts.append((14, 8, f"{VIEWS.get(bc, bc)}   ·   {cid}", (40, 40, 40), 20, "la", True))
    texts.append((14, 34, official(row), (40, 40, 40), 16, "la"))
    if done:
        rules = [n for n in ["depth", "not_finished", "downward"] if row is not None and row[f"rule_{n}"]]
        lab = {"depth": "profondeur", "not_finished": "non terminé", "downward": "redescente"}
        msg = "Règles géométriques : " + ("REFUS (" + ", ".join(lab[r] for r in rules) + ")" if rules else "VALIDE")
        cv2.rectangle(canvas, (0, HEAD), (CROP, HEAD + 44), (25, 25, 25), -1)
        texts.append((CROP / 2, HEAD + 22, msg, RED if rules else GREEN, 22, "mm", True))
    return put_texts(canvas, texts)


# --------------------------------------------------------------------------- commandes

def render_clip(cid: str, feats: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    row = feats.loc[cid] if cid in feats.index else None
    bc = row["broadcast"] if row is not None else None
    z, sel, cuts, F, s, x = analyse(cid, bc)
    t = s["t"]
    fps_src = float(z["fps"])
    fps = 1.0 / float(np.median(np.diff(t)))
    size = tuple(int(v) for v in z["size"])
    box = crop_box(z, sel, size)
    plots = Plots(t - t[0], s, x, cuts)
    out = OUT / f"{cid}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W}x{H}", "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "medium",
                           "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)
    last = None
    for i, img in read_frames(cid, t, fps_src):
        fr_ = compose(cid, i, img, z, sel, s, x, F, plots, box, row, bc)
        ff.stdin.write(fr_.tobytes())
        if i == s["ib"]:
            cv2.imwrite(str(OUT / f"{cid}_bas.jpg"), fr_, [cv2.IMWRITE_JPEG_QUALITY, 88])
        last = (i, img)
    if last is not None:   # 2 s figées sur le verdict
        endf = compose(cid, last[0], last[1], z, sel, s, x, F, plots, box, row, bc, done=True)
        for _ in range(int(2 * fps)):
            ff.stdin.write(endf.tobytes())
        cv2.imwrite(str(OUT / f"{cid}_fin.jpg"), endf, [cv2.IMWRITE_JPEG_QUALITY, 88])
    ff.stdin.close()
    ff.wait()
    print(f"{cid} → {out.relative_to(ROOT)}")


def render_view(cid: str, feats: pd.DataFrame) -> None:
    """Image entière au point bas, toutes les personnes, annotations de l'athlète."""
    OUT.mkdir(parents=True, exist_ok=True)
    row = feats.loc[cid]
    z, sel, cuts, F, s, x = analyse(cid, row["broadcast"])
    ib = s["ib"]
    img = next(im for j, im in read_frames(cid, s["t"][: ib + 1], float(z["fps"])) if j == ib)
    st = live_state(ib, F, s, x)
    sc = (z["bbox"][ib, sel[ib], 3] - z["bbox"][ib, sel[ib], 1]) / 450 if sel[ib] >= 0 else 1.0
    draw_people(img, z, sel, ib, scale=max(sc, 0.8))
    texts: list = []
    annotate(img, z, sel, ib, s, x, st, scale=max(sc, 0.8), texts=texts)
    img = put_texts(img, texts)
    cv2.imwrite(str(OUT / f"vue_{row['video_id']}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"vue {row['video_id']} ({cid}) → vue_{row['video_id']}.jpg")


def pick_views(feats: pd.DataFrame) -> dict[str, str]:
    """Un bon essai bien suivi par vidéo source."""
    f = feats[(feats.result == "good") & (feats.track_frac > 0.9) & (feats.knee_angle_min < 115)
              & (feats.n_cuts == 0)]
    return {vid: g.sort_values("conf_legs", ascending=False).index[0] for vid, g in f.groupby("video_id")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["clips", "views", "html"])
    ap.add_argument("--clips", nargs="*", default=[])
    a = ap.parse_args(argv)
    feats = features_table()
    from src import pose_viz_html as ph
    if a.cmd == "clips":
        for c in a.clips or [c for v in ph.CLIPS.values() for c, _ in v]:
            render_clip(c, feats)
    elif a.cmd == "html":
        print(ph.build(OUT, feats, VIEWS).relative_to(ROOT))
    else:
        v = pick_views(feats)
        (OUT / "views.json").parent.mkdir(parents=True, exist_ok=True)
        (OUT / "views.json").write_text(json.dumps(v, indent=1))
        for c in v.values():
            render_view(c, feats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
