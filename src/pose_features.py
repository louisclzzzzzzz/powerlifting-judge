"""Baseline « squelette », étape 2 : choix de l'athlète, variables géométriques, règles, sonde.

Entrée : data/features/pose/<clip_id>.npz (`src.pose_extract`).

1. Choix de l'athlète (`athlete_track`) : à chaque image, chaque personne reçoit un score
   « athlète » :
     - prise de barre : les deux poignets à hauteur d'épaules et plus écartés que les épaules ;
     - centralité : l'athlète est au milieu du groupe (suiveurs latéraux aux extrémités de la barre) ;
     - premier plan : les pieds plus bas dans l'image que les suiveurs arrière ;
     - épaules basses : l'athlète porte la barre, les suiveurs gardent les épaules au-dessus.
   Puis un Viterbi choisit une personne par image en pénalisant les sauts (déplacement des
   points du tronc d'une image à l'autre), sauf aux coupes de caméra.
   Mouvement de caméra (`camera_motion`) : recalage ORB de l'arrière-plan entre images
   consécutives (personnes et bas de l'image masqués). Il compense zoom et panoramique, et
   signale les coupes que l'histogramme rate (plans multicaméra de couleurs proches).
2. Variables (`clip_features`), dans le repère fixe de chaque plan (y vers le bas), normalisées par la longueur du tibia S (genou → cheville, peu raccourci de face comme de profil ;
   médiane glissante sur ~1 s, car la réalisation zoome pendant le mouvement) :
     depth_max          max_t (y_hanche − y_genou) / S. > 0 : centre de hanche sous le centre du genou.
     thigh_ratio_min    min_t longueur apparente cuisse / tibia (de face : ≈ 0 quand la cuisse est
                        horizontale, car elle pointe vers la caméra).
     knee_angle_min     angle hanche-genou-cheville minimal (2D, degrés).
     descent            (h_debout − h_bas) / S, h = hauteur de la hanche au-dessus des chevilles.
     recovery           fraction de la descente regagnée après le point bas (1 = remonté).
     knee_ext_end       angle du genou maximal après le point bas.
     ascent_time        temps du point bas au verrouillage (genou ≥ 165°, ≥ 50 % regagné ; repli :
                        90 % de la hauteur de départ ; durée restante si jamais atteint).
     v_up_max, v_down_max  vitesses max de remontée / descente (S/s).
     v_min_ascent       vitesse la plus négative pendant la remontée (< 0 : la hanche redescend).
     n_stalls           nombre d'arrêts (vitesse ~0) pendant la remontée.
     others_near_end    fraction des images de fin où un poignet d'une autre personne est près
                        des épaules de l'athlète (suiveurs qui reprennent la barre).
     qualité : track_frac, conf_legs, n_cuts.
3. Règles déterministes, seuils fixés a priori (pas appris) :
     profondeur  : depth_max < 0
     non terminé : recovery < 0,85 ou knee_ext_end < 150°
     remontée    : v_min_ascent < −0,5 S/s
4. Sonde : régression logistique sur les variables, mêmes plis que V-JEPA
   (leave-one-athlete-out, leave-one-broadcast-out), mêmes métriques.

Usage (venv .venv-mlx) :
    python -m src.pose_features features            # → data/features/pose_features.csv
    python -m src.pose_features evaluate            # → data/predictions/pose_*.{csv,summary.json}
    python -m src.pose_features render --clips A B  # → data/frames/pose/<clip>.jpg (+ .mp4)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POSE = ROOT / "data" / "features" / "pose"
FEATS = ROOT / "data" / "features" / "pose_features.csv"   # squats_v1.csv


def feats_path(dataset: str) -> Path:
    g = "__g" if os.environ.get("PL_GROUP_FILTER") == "1" else ""   # choix d'athlète corrigé (12 déc.)
    if dataset == "squats_v1.csv" and not g:
        return FEATS
    return FEATS.with_name(f"pose_features__{Path(dataset).stem}{g}.csv")


def run_name(dataset: str) -> str:
    return "pose_baseline" if dataset == "squats_v1.csv" else f"pose_baseline__{Path(dataset).stem}"
PRED = ROOT / "data" / "predictions"
FRAMES = ROOT / "data" / "frames" / "pose"
CAM = ROOT / "data" / "features" / "pose_cam"
MIN_INL = 15       # moins de points d'arrière-plan appariés → coupe de caméra
# incrustations fixes à l'écran propres à une retransmission (fractions x0, y0, x1, y1), masquées
# pour le recalage de caméra en plus du haut et du bas de l'image
OVERLAYS = {"reno2026": [(0.0, 0.0, 0.18, 1.0)]}   # colonne de scores à gauche

NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHI, RHI, LKN, RKN, LAN, RAN = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
         (11, 13), (13, 15), (12, 14), (14, 16)]
CUT_THR = 0.35
KP_THR = 0.3
LOCK_DEG = 165.0   # genou « verrouillé »

RULES = {"depth": ("depth_max", "<", 0.0),
         "not_finished_recovery": ("recovery", "<", 0.85),
         "not_finished_knee": ("knee_ext_end", "<", 150.0),
         "downward": ("v_min_ascent", "<", -0.5)}
MODEL_FEATURES = ["depth_max", "thigh_ratio_min", "knee_angle_min", "descent", "recovery",
                  "knee_ext_end", "ascent_time", "v_up_max", "v_down_max", "v_min_ascent",
                  "n_stalls", "others_near_end"]


# --------------------------------------------------------------------------- choix de l'athlète

def cuts_of(hist: np.ndarray) -> np.ndarray:
    d = np.zeros(len(hist), bool)
    d[1:] = 0.5 * np.abs(np.diff(hist, axis=0)).sum(1) > CUT_THR
    return d


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a [P,4], b [Q,4] → [P,Q]"""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-6)


GROUP_FILTER = os.environ.get("PL_GROUP_FILTER") == "1"
IMG_W = [1280.0]   # largeur de l'image, fixée par athlete_track (z["size"])


def athlete_scores(bb: np.ndarray, kp: np.ndarray, cf: np.ndarray) -> np.ndarray:
    """Score « athlète » de chaque personne d'une image. bb [P,5], kp [P,17,2], cf [P,17]."""
    valid = ~np.isnan(bb[:, 0])
    s = np.full(len(bb), -np.inf)
    if not valid.any():
        return s
    v = np.where(valid)[0]
    b = bb[v]
    g = b
    if GROUP_FILTER:
        # le « groupe » (athlète + suiveurs) sert de repère pour « central » : on en écarte les
        # silhouettes coupées par le bord gauche ou droit (personne en bord d'image à Reno, officiel
        # assis au premier plan à Commonwealth) et les petites (public, arbitres au loin), qui
        # décalaient le centre vers un suiveur (révision du 12 déc.)
        W = IMG_W[0]
        hgt = b[:, 3] - b[:, 1]
        edge = (b[:, 0] <= 0.01 * W) | (b[:, 2] >= 0.99 * W)     # coupée par le bord gauche ou droit
        inside = ~edge if (~edge).any() else np.ones(len(b), bool)
        keep = inside & (hgt >= 0.6 * np.nanmax(hgt[inside]))
        if keep.sum() >= 1:
            g = b[keep]
    x_mid = (np.nanmin(g[:, 0]) + np.nanmax(g[:, 2])) / 2
    group_w = max(np.nanmax(g[:, 2]) - np.nanmin(g[:, 0]), 1.0)
    bottom_med = np.median(g[:, 3])
    sho_all = []
    for p in v:
        if min(cf[p, LSH], cf[p, RSH]) > KP_THR:
            sho_all.append((kp[p, LSH, 1] + kp[p, RSH, 1]) / 2)
    sho_med = np.median(sho_all) if sho_all else np.nan
    for j, p in enumerate(v):
        k, c = kp[p], cf[p]
        sh_y = (k[LSH, 1] + k[RSH, 1]) / 2
        hi_y = (k[LHI, 1] + k[RHI, 1]) / 2
        torso = max(abs(hi_y - sh_y), 10.0)
        cx = (k[LSH, 0] + k[RSH, 0] + k[LHI, 0] + k[RHI, 0]) / 4
        grip = 0.0
        if min(c[LWR], c[RWR], c[LSH], c[RSH]) > KP_THR:
            dy = (abs(k[LWR, 1] - k[LSH, 1]) + abs(k[RWR, 1] - k[RSH, 1])) / 2 / torso
            wide = abs(k[LWR, 0] - k[RWR, 0]) > 1.1 * abs(k[LSH, 0] - k[RSH, 0])
            grip = float(np.exp(-(dy / 0.35) ** 2)) * (1.0 if wide else 0.4)
        central = 1 - 2 * abs(cx - x_mid) / group_w            # 1 au centre, 0 au bord
        front = (b[j, 3] - bottom_med) / max(b[j, 3] - b[j, 1], 1.0)  # > 0 : devant la médiane
        # l'athlète porte la barre sur le dos ; les suiveurs gardent les épaules au-dessus pour la
        # rattraper (ex. suiveur arrière resté debout au point bas, Reno) → épaules les plus basses
        low = (sh_y - sho_med) / torso if np.isfinite(sho_med) and min(c[LSH], c[RSH]) > KP_THR else 0.0
        # la prise de barre seule trompe : à Reno le suiveur latéral tient le bout de la barre à
        # hauteur d'épaules. La position centrale (entre les suiveurs latéraux) pèse davantage.
        s[p] = (0.7 * grip + 2.0 * central + 1.0 * np.clip(front, -0.5, 0.5) + 1.5 * np.clip(low, -1, 1)
                + 0.3 * c[[LHI, RHI, LKN, RKN]].mean())
    return s


TORSO = [LSH, RSH, LHI, RHI]


def continuity(b0, k0, c0, b1, k1, c1) -> np.ndarray:
    """Coût de passage personne p (image t−1) → q (image t), [P, Q], ≤ 0.

    Les boîtes de l'athlète et du suiveur arrière se recouvrent presque entièrement : l'IoU ne
    les distingue pas. On mesure donc le déplacement des points du tronc (épaules, hanches),
    normalisé par la hauteur de la boîte : ~0 pour la même personne, ≥ 0,1 pour un saut.
    Repli sur l'IoU si le tronc n'est pas visible."""
    P = len(b0)
    out = np.full((P, P), -6.0)
    a = np.nan_to_num(b0[:, :4], nan=-1e4)
    b = np.nan_to_num(b1[:, :4], nan=-1e4)
    io = iou(a, b)
    for p in range(P):
        if np.isnan(b0[p, 0]):
            continue
        hp = max(b0[p, 3] - b0[p, 1], 10.0)
        for q in range(P):
            if np.isnan(b1[q, 0]):
                continue
            m = (c0[p, TORSO] > KP_THR) & (c1[q, TORSO] > KP_THR)
            if m.sum() >= 2:
                d = np.linalg.norm(k0[p, TORSO][m] - k1[q, TORSO][m], axis=1).mean() / hp
                out[p, q] = -min(d / 0.04, 6.0)            # 0,04 × hauteur ≈ 15 px pour 400 px
            else:
                out[p, q] = 3.0 * io[p, q] - 3.0
    return out


def athlete_track(z, cuts: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Indice de la personne athlète à chaque image (−1 si personne) et coupes de caméra."""
    bb, kp, cf = z["bbox"], z["kpts"], z["conf"]
    T, P = bb.shape[:2]
    IMG_W[0] = float(z["size"][0])
    if cuts is None:
        cuts = cuts_of(z["hist"])
    unary = np.stack([athlete_scores(bb[t], kp[t], cf[t]) for t in range(T)])  # T P
    score = unary[0].copy()
    back = np.zeros((T, P), int)
    for t in range(1, T):
        if cuts[t] or not np.isfinite(score).any():
            back[t] = int(np.argmax(score))
            score = unary[t] + (np.max(score) if np.isfinite(score).any() else 0)
            continue
        pair = continuity(bb[t - 1], kp[t - 1], cf[t - 1], bb[t], kp[t], cf[t])
        tot = score[:, None] + pair
        back[t] = np.argmax(tot, 0)
        score = tot[back[t], np.arange(P)] + unary[t]
    sel = np.zeros(T, int)
    sel[-1] = int(np.argmax(score))
    for t in range(T - 1, 0, -1):
        sel[t - 1] = back[t, sel[t]]
    sel[~np.isfinite(unary[np.arange(T), sel])] = -1
    return sel, cuts


# --------------------------------------------------------------------------- variables

def smooth(x: np.ndarray, w: int = 5) -> np.ndarray:
    """Interpolation des trous puis moyenne glissante centrée."""
    x = x.astype(float).copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x
    x[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], x[ok])
    k = np.ones(w) / w
    return np.convolve(np.pad(x, w // 2, mode="edge"), k, mode="valid")


def rolling_median(x: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(x).rolling(w, center=True, min_periods=1).median().values


def angle(a, b, c) -> np.ndarray:
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def camera_motion(cid: str, z, broadcast: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mouvement de caméra image à image (zoom, panoramique) par recalage de l'arrière-plan.

    ORB sur l'image réduite à 640 px, en masquant les personnes (boîtes élargies de 10 %), le
    bas et le haut de l'image (incrustations et logos fixes à l'écran) ; similitude estimée par RANSAC entre images
    consécutives et chaînée. A[i] envoie les pixels de l'image i dans le repère de la première
    image du plan ; remis à l'identité à chaque coupe. inl[i] = nombre d'appariements retenus
    (0 pour la première image ; faible → coupe). Résultat mis en cache dans data/features/pose_cam/.
    """
    import cv2
    f = CAM / f"{cid}.npz"
    if f.exists():
        c = np.load(f)
        return c["A"], c["inl"]
    t = z["t"].astype(float)
    T = len(t)
    cap = cv2.VideoCapture(str(ROOT / "data" / "clips" / f"{cid}.mp4"))
    cap.set(cv2.CAP_PROP_POS_MSEC, (t[0] - 0.05) * 1000)
    G = [None] * T
    j = 0
    while j < T:
        ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        ok, img = cap.read()
        if not ok or ts > t[-1] + 0.02:
            break
        while j < T and t[j] < ts - 0.017:
            j += 1
        if j < T and abs(ts - t[j]) < 0.017:
            G[j] = cv2.cvtColor(cv2.resize(img, (640, 360)), cv2.COLOR_BGR2GRAY)
            j += 1
    cap.release()
    sc = 640 / float(z["size"][0])
    Sm = np.diag([sc, sc, 1.0])
    orb = cv2.ORB_create(1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    A = np.tile(np.eye(3), (T, 1, 1))
    inl = np.zeros(T)
    prev = None
    for i in range(T):
        if G[i] is None:
            A[i] = A[i - 1] if i else A[i]
            inl[i] = MIN_INL if i else 0      # image non relue : on garde la transformation
            continue
        m = np.full((360, 640), 255, np.uint8)
        m[int(360 * 0.8):] = 0       # bandeaux du bas
        m[:int(360 * 0.18)] = 0      # logos incrustés en haut (fixes à l'écran : ils imposeraient
                                     # une caméra immobile au recalage)
        for x0, y0, x1, y1 in OVERLAYS.get(broadcast, []):
            m[int(360 * y0):int(360 * y1), int(640 * x0):int(640 * x1)] = 0
        for b in z["bbox"][i]:
            if np.isnan(b[0]):
                continue
            x1, y1, x2, y2 = b[:4] * sc
            w, h = x2 - x1, y2 - y1
            m[max(int(y1 - .1 * h), 0):int(y2 + .1 * h), max(int(x1 - .1 * w), 0):int(x2 + .1 * w)] = 0
        kp, des = orb.detectAndCompute(G[i], m)
        if prev is not None and des is not None and prev[1] is not None:
            mt = bf.match(des, prev[1])
            if len(mt) >= 8:
                p1 = np.float32([kp[x.queryIdx].pt for x in mt])
                p0 = np.float32([prev[0][x.trainIdx].pt for x in mt])
                M, ok_ = cv2.estimateAffinePartial2D(p1, p0, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if M is not None:
                    inl[i] = ok_.sum()
                    if inl[i] >= MIN_INL:
                        A[i] = A[i - 1] @ np.linalg.inv(Sm) @ np.vstack([M, [0, 0, 1]]) @ Sm
        prev = (kp, des)
    CAM.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, A=A, inl=inl)
    return A, inl


def prepare(cid: str, broadcast: str | None = None):
    """Pose + mouvement de caméra + coupes + choix de l'athlète pour un clip."""
    z = dict(np.load(POSE / f"{cid}.npz"))
    A, inl = camera_motion(cid, z, broadcast)
    cuts = cuts_of(z["hist"])
    cuts[1:] |= inl[1:] < MIN_INL
    # chaque plan a son propre repère : on remet la transformation à l'identité aux coupes
    Ar = A.copy()
    for i in np.where(cuts)[0]:
        inv = np.linalg.inv(A[i])
        k = i
        while k < len(A) and (k == i or not cuts[k]):
            Ar[k] = inv @ A[k]
            k += 1
    sel, _ = athlete_track(z, cuts)
    # transition (volet, fondu) : plusieurs images de suite sans arrière-plan commun → pose sans
    # objet ; on les exclut et on ne garde qu'une coupe, à la première image stable qui suit.
    trans = np.zeros(len(inl), bool)
    trans[1:] = inl[1:] < MIN_INL
    run = trans & (np.roll(trans, 1) | np.roll(trans, -1))
    sel[run] = -1
    cuts = cuts & ~run
    cuts[1:] |= run[:-1] & ~run[1:]
    return z, sel, cuts, Ar


def despike(kp: np.ndarray, boxes: np.ndarray, ok: np.ndarray, w: int = 9) -> np.ndarray:
    """Filtre de Hampel sur chaque coordonnée de chaque point : une valeur qui s'écarte de la
    médiane glissante (w images) de plus de max(4 × MAD, 4 % de la hauteur de l'athlète) est
    mise à NaN (puis interpolée par `smooth`). Supprime les quelques images où le modèle de
    pose mélange l'athlète et le suiveur arrière, dont les boîtes se superposent."""
    H = np.nanmedian((boxes[:, 3] - boxes[:, 1])[ok]) if ok.any() else np.nan
    if not np.isfinite(H):
        return kp
    out = kp.copy()
    for j in range(kp.shape[1]):
        for d in range(2):
            x = pd.Series(kp[:, j, d])
            med = x.rolling(w, center=True, min_periods=3).median()
            mad = (x - med).abs().rolling(w, center=True, min_periods=3).median()
            bad = (x - med).abs() > np.maximum(4 * 1.4826 * mad, 0.04 * H)
            out[bad.values, j, :] = np.nan
    return out


# Contrôle des longueurs de segments (expérimental, PL_BONE_CHECK=1) : voir bone_check.
BONE_CHECK = os.environ.get("PL_BONE_CHECK") == "1"
BONE_MAX = 1.25    # projeté > 1,25 × longueur de référence → points mélangés avec une autre personne


def bone_check(kp: np.ndarray) -> np.ndarray:
    """Une projection 2D ne peut pas allonger un segment : une cuisse ou un tibia nettement plus
    long que sa longueur de référence (75e centile du clip) signale une image où le modèle de pose
    a pris la hanche ou le genou d'une autre personne (suiveur arrière, plus grand, au point bas).
    On met à NaN le point du haut du segment (hanche pour la cuisse, genou et cheville pour le
    tibia), interpolé ensuite comme les pics du filtre de Hampel."""
    out = kp.copy()
    for top, bot, drop in [(LHI, LKN, [LHI]), (RHI, RKN, [RHI]),
                           (LKN, LAN, [LKN, LAN]), (RKN, RAN, [RKN, RAN])]:
        L = np.linalg.norm(kp[:, top] - kp[:, bot], axis=-1)
        if np.isfinite(L).sum() < 10:
            continue
        bad = L > BONE_MAX * np.nanpercentile(L, 75)
        out[np.ix_(bad, drop)] = np.nan
    return out


def series(z, sel: np.ndarray, A: np.ndarray | None = None) -> dict:
    """Séries temporelles de l'athlète (NaN quand absente ou points peu sûrs)."""
    T = len(sel)
    kp = np.full((T, 17, 2), np.nan)
    cf = np.zeros((T, 17))
    ok = sel >= 0
    kp[ok] = z["kpts"][np.where(ok)[0], sel[ok]]
    cf[ok] = z["conf"][np.where(ok)[0], sel[ok]]
    kp[cf < KP_THR] = np.nan
    kp = despike(kp, z["bbox"][np.arange(T), np.maximum(sel, 0)], ok)
    if BONE_CHECK:
        kp = bone_check(kp)
    if A is not None:   # repère fixe du plan (caméra compensée)
        kp = np.einsum("tij,tkj->tki", A[:, :2, :2], kp) + A[:, None, :2, 2]
    mid = lambda a, b: np.nanmean(np.stack([kp[:, a], kp[:, b]]), 0)
    hip, knee, ank, sho = mid(LHI, RHI), mid(LKN, RKN), mid(LAN, RAN), mid(LSH, RSH)
    shin = np.nanmean(np.stack([np.linalg.norm(kp[:, LKN] - kp[:, LAN], axis=-1),
                                np.linalg.norm(kp[:, RKN] - kp[:, RAN], axis=-1)]), 0)
    thigh = np.nanmean(np.stack([np.linalg.norm(kp[:, LHI] - kp[:, LKN], axis=-1),
                                 np.linalg.norm(kp[:, RHI] - kp[:, RKN], axis=-1)]), 0)
    kang = np.nanmean(np.stack([angle(kp[:, LHI], kp[:, LKN], kp[:, LAN]),
                                angle(kp[:, RHI], kp[:, RKN], kp[:, RAN])]), 0)
    return {"kp": kp, "cf": cf, "hip": hip, "knee": knee, "ank": ank, "sho": sho,
            "shin": shin, "thigh": thigh, "kang": kang}


def clip_features(z, sel: np.ndarray, cuts: np.ndarray, A: np.ndarray | None = None) -> tuple[dict, dict]:
    t = z["t"].astype(float)
    s = series(z, sel, A)
    S = np.nanmedian(s["shin"])
    out = {"n_frames": len(t), "n_cuts": int(cuts.sum()), "track_frac": float((sel >= 0).mean())}
    legs = s["cf"][:, [LHI, RHI, LKN, RKN, LAN, RAN]]
    out["conf_legs"] = float(legs[sel >= 0].mean()) if (sel >= 0).any() else 0.0
    if not np.isfinite(S) or S < 5:
        return out, {"t": t, "S": np.nan, **s}
    # échelle unique par plan (entre deux coupes) : tibia « debout » = 80e centile de sa longueur
    # apparente. Pas d'échelle image par image : de face le tibia se raccourcit au point bas et la
    # détection genou/cheville saute d'une image à l'autre, ce qui créait de fausses redescentes.
    # (Caméra fixe à Chemnitz : recalage ORB de l'arrière-plan → échelle 1,00 sur tout le clip.)
    seg = np.cumsum(cuts)
    Sf = np.full(len(t), S)
    for k in np.unique(seg):
        m = seg == k
        if np.isfinite(s["shin"][m]).sum() >= 3:
            Sf[m] = np.nanpercentile(s["shin"][m], 80)
    # hauteur de la hanche au-dessus des chevilles (y image vers le bas) → invariante au panoramique
    h = smooth((s["ank"][:, 1] - s["hip"][:, 1]) / Sf)
    dm = smooth((s["hip"][:, 1] - s["knee"][:, 1]) / Sf)
    tr = smooth(s["thigh"] / Sf)
    # angle de la cuisse sous l'horizontale (degrés, > 0 : hanche sous le genou), sans échelle ;
    # n'a de sens que de profil (de face la cuisse est raccourcie)
    ta = smooth(np.degrees(np.arcsin(np.clip((s["hip"][:, 1] - s["knee"][:, 1]) / s["thigh"], -1, 1))))
    ka = smooth(s["kang"])
    dt = np.gradient(t)
    v = np.gradient(h) / np.where(dt > 0, dt, np.nan)
    v[cuts] = np.nan
    v = smooth(v, 3)
    ib = int(np.nanargmin(h))
    h_stand = np.nanpercentile(h[: max(ib, 1)], 90) if ib > 0 else np.nanmax(h)
    descent = h_stand - h[ib]
    after = slice(ib, len(h))
    rec_series = (h[after] - h[ib]) / max(descent, 1e-3)
    recovery = float(np.nanmax(rec_series))
    # fin de remontée = verrouillage (définition IPF) : genou ≥ LOCK_DEG après le point bas, avec
    # au moins la moitié de la descente regagnée. Repli : 90 % de la hauteur de départ.
    # (Une fenêtre « 90 % de hauteur » seule débordait sur la remise au rack, cf. 1wQjFCpjhyQ_sq_062.)
    lock = np.where((ka[after] >= LOCK_DEG) & (rec_series >= 0.5))[0]
    reach = np.where(rec_series >= 0.9)[0]
    first = lock if len(lock) else reach
    ascent_end = ib + (int(first[0]) if len(first) else len(rec_series) - 1)
    asc = v[ib:ascent_end + 1]
    asc_on = asc[np.argmax(asc > 0.3):] if (asc > 0.3).any() else asc[:0]   # après le départ de la remontée
    stall = (asc_on < 0.15) & np.isfinite(asc_on)
    n_stalls = int(((~stall[:-1]) & stall[1:]).sum()) if len(asc_on) > 1 else 0
    # suiveurs : poignets des autres personnes près des épaules de l'athlète
    near = np.zeros(len(t), bool)
    for i in range(len(t)):
        if sel[i] < 0 or not np.isfinite(s["sho"][i]).all():
            continue
        others = [p for p in range(z["bbox"].shape[1]) if p != sel[i] and not np.isnan(z["bbox"][i, p, 0])]
        for p in others:
            for w_ in (LWR, RWR):
                if z["conf"][i, p, w_] > KP_THR and np.linalg.norm(z["kpts"][i, p, w_] - s["sho"][i]) < 0.6 * S:
                    near[i] = True
    n_end = max(len(t) // 4, 1)
    out.update({
        "S_px": float(S), "t_bottom": float(t[ib]), "depth_max": float(np.nanmax(dm[max(ib - 5, 0): ib + 6])),
        "depth_max_any": float(np.nanmax(dm)),
        "thigh_angle_max": float(np.nanmax(ta[max(ib - 5, 0): ib + 6])), "thigh_ratio_min": float(np.nanmin(tr[max(ib - 5, 0): ib + 6])),
        "knee_angle_min": float(np.nanmin(ka)), "descent": float(descent), "recovery": recovery,
        "knee_ext_end": float(np.nanmax(ka[ib:])) if np.isfinite(ka[ib:]).any() else np.nan,
        "ascent_time": float(t[ascent_end] - t[ib]), "reached_top": bool(len(reach)), "locked": bool(len(lock)),
        "v_up_max": float(np.nanmax(v[ib:])) if np.isfinite(v[ib:]).any() else np.nan,
        "v_down_max": float(-np.nanmin(v[:ib + 1])) if np.isfinite(v[:ib + 1]).any() else np.nan,
        "v_min_ascent": float(np.nanmin(asc_on)) if np.isfinite(asc_on).any() else 0.0,
        "n_stalls": n_stalls, "others_near_end": float(near[-n_end:].mean() - near[:n_end].mean()),
    })
    return out, {"t": t, "S": S, "Sf": Sf, "h": h, "dm": dm, "tr": tr, "ka": ka, "v": v, "ib": ib, **s}


def apply_rules(f: pd.DataFrame) -> pd.DataFrame:
    r = pd.DataFrame(index=f.index)
    for name, (col, op, thr) in RULES.items():
        x = f[col]
        r[f"rule_{name}"] = (x < thr) if op == "<" else (x > thr)
        r.loc[x.isna(), f"rule_{name}"] = False
    r["rule_not_finished"] = r.rule_not_finished_recovery | r.rule_not_finished_knee
    r["rule_no_lift"] = r.rule_depth | r.rule_not_finished | r.rule_downward
    return r


# --------------------------------------------------------------------------- commandes

def _features_one(args: tuple[str, str]) -> dict:
    cid, broadcast = args
    z, sel, cuts, A = prepare(cid, broadcast)
    feats, _ = clip_features(z, sel, cuts, A)
    return {"clip_id": cid, **feats}


def build_features(dataset: str) -> pd.DataFrame:
    import src.vjepa_probe as vp
    vp.DATASET = dataset
    df = vp.clips_table()
    from multiprocessing import Pool
    ids = [(c, b) for c, b in zip(df.clip_id, df.broadcast) if (POSE / f"{c}.npz").exists()]
    with Pool(8) as pool:
        rows = pool.map(_features_one, ids)
    keep = ["clip_id", "athlete", "broadcast", "video_id", "result", "lights", "cards", "reason",
            "lights_majority", "notes"]
    out = df[[c for c in keep if c in df.columns]].merge(pd.DataFrame(rows), on="clip_id")
    out = pd.concat([out, apply_rules(out)], axis=1)
    out["n_red_cards"] = out.cards.fillna("").astype(str).str.count("R")
    # Reno : pas de cartons, mais le badge écrit le motif (« NOT DEEP ENOUGH », « YELLOW CARD »),
    # y compris pour un arbitre minoritaire sur un essai valide. Nombre d'arbitres « profondeur »
    # ≈ nombre de lumières rouges quand le badge cite la profondeur (surestimé si motifs mêlés).
    notes = out.get("notes", pd.Series("", index=out.index)).fillna("").astype(str)
    badge_depth = notes.str.contains("NOT DEEP ENOUGH")
    out["n_depth_refs"] = np.where(badge_depth, out.lights.fillna("").astype(str).str.count("R"), out.n_red_cards)
    out["depth_flag"] = (out.n_depth_refs >= 1).astype(int)
    out["yellow_majority"] = (out.cards.fillna("").astype(str).str.count("Y") >= 2) | (
        notes.str.contains("YELLOW CARD") & (out.result == "no_lift"))
    fp = feats_path(dataset)
    fp.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(fp, index=False)
    print(f"{len(out)} clips → {fp.relative_to(ROOT)}")
    return out


def evaluate(dataset: str = "squats_v1.csv") -> None:
    from sklearn.metrics import roc_auc_score
    from src.vjepa_probe import cv_scores, score
    f = pd.read_csv(feats_path(dataset))
    run = run_name(dataset)
    y = (f.result == "no_lift").astype(int).values
    res = []
    # règles : pas d'apprentissage, donc pas de plis
    for col in ["rule_depth", "rule_not_finished", "rule_downward", "rule_no_lift"]:
        p = f[col].astype(float).values
        res.append({"cv": "none", "features": col, "C": None, **score(y, p)})
    X = f[MODEL_FEATURES].astype(float)
    X = X.fillna(X.median()).values
    oof = f[["clip_id", "athlete", "broadcast", "result", "cards", "reason"]].copy()
    for cv in ["athlete", "broadcast"]:
        groups = f[cv].values
        if len(set(groups)) < 2:
            continue
        for C in [0.01, 0.1, 1.0]:
            p = cv_scores(X, y, groups, C)
            res.append({"cv": cv, "features": "pose_logreg", "C": C, **score(y, p)})
            oof[f"p_{cv}_C{C:g}"] = p.round(3)
        # V-JEPA 2 sur exactement les mêmes clips (prédictions hors pli déjà calculées)
        for model in ["vitl", "vitl-diving48", "vitl-crop"]:
            vf = PRED / f"vjepa2_probe__{model}__{Path(dataset).stem}__cv-{cv}.oof.csv"
            if not vf.exists():
                continue
            v = f[["clip_id"]].merge(pd.read_csv(vf), on="clip_id", how="left")
            for col in [c for c in v.columns if c.startswith("p_official__mean__")]:
                if v[col].notna().all():
                    res.append({"cv": cv, "features": f"vjepa2_{model}_{col.split('__')[1]}", "C": float(col.split("__C")[-1]),
                                **score(y, v[col].values)})
            # combinaison simple : moyenne des probabilités pose + V-JEPA (même C = 0,1)
            col = "p_official__mean__C0.1"
            if col in v and v[col].notna().all():
                pm = (oof[f"p_{cv}_C0.1"].values + v[col].values) / 2
                res.append({"cv": cv, "features": f"mean(pose, vjepa2_{model})", "C": 0.1, **score(y, pm)})
                # fusion : variables squelette + logit V-JEPA (hors pli) dans une même régression,
                # mêmes plis. Léger biais optimiste : le logit d'un clip d'entraînement vient d'un
                # modèle qui a pu voir le clip de test.
                pv = np.clip(v[col].values, 1e-4, 1 - 1e-4)
                Xs = np.c_[X, np.log(pv / (1 - pv))]
                for C in [0.01, 0.1, 1.0]:
                    res.append({"cv": cv, "features": f"stack(pose + logit vjepa2_{model})", "C": C,
                                **score(y, cv_scores(Xs, y, groups, C))})
    res = pd.DataFrame(res)
    # profondeur : la variable seule face aux cartons rouges (0 à 3 arbitres)
    depth = {}
    for b in [None, *sorted(f.broadcast.unique())]:
        m = f.broadcast == b if b else np.ones(len(f), bool)
        g = f[m]
        red = g.depth_flag.astype(int)
        both = 0 < red.sum() < len(g)
        auc = lambda x: round(float(roc_auc_score(red, x)), 3) if both else None
        depth[b or "all"] = {
            "n": int(len(g)), "n_with_depth_flag": int(red.sum()),
            "auc_depth_max_vs_depth_flag": auc(-g.depth_max.fillna(0)),
            "auc_thigh_angle_vs_depth_flag": auc(-g.thigh_angle_max.fillna(0)),
            "auc_thigh_ratio_vs_depth_flag": auc(g.thigh_ratio_min.fillna(1)),
            "spearman_depth_max_vs_n_depth_refs": round(float(g.depth_max.corr(g.n_depth_refs, method="spearman")), 3),
        }
    # « non terminé » : rappel de la règle sur les refus à carton jaune majoritaire
    yellow = f.yellow_majority.astype(bool)
    finished = {"n_yellow_majority": int(yellow.sum()),
                "rule_not_finished_recall_on_yellow": round(float(f.rule_not_finished[yellow].mean()), 3) if yellow.any() else None,
                "rule_not_finished_rate_on_good": round(float(f.rule_not_finished[f.result == "good"].mean()), 3)}
    PRED.mkdir(parents=True, exist_ok=True)
    res.to_csv(PRED / f"{run}.csv", index=False)
    oof.to_csv(PRED / f"{run}.oof.csv", index=False)
    summary = {"run": run, "dataset": dataset, "pose": json.loads((POSE / "meta.json").read_text()),
               "n_clips": len(f), "class_balance_official": f.result.value_counts().to_dict(),
               "rules": {k: list(v) for k, v in RULES.items()}, "features": MODEL_FEATURES,
               "results": res.to_dict("records"), "depth_vs_red_cards": depth, "not_finished": finished,
               "pose_quality": {"track_frac_median": float(f.track_frac.median()),
                                "conf_legs_median": float(f.conf_legs.median())}}
    (PRED / f"{run}.summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(res.to_string(index=False))
    print(json.dumps({"depth_vs_red_cards": depth, "not_finished": finished}, indent=1, ensure_ascii=False))


def render(clip_ids: list[str], video: bool, dataset: str = "squats_v1.csv") -> None:
    """Planche par clip : 4 images clés avec le squelette de l'athlète (vert) et des autres
    (gris), plus les courbes hauteur de hanche / profondeur / vitesse."""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FRAMES.mkdir(parents=True, exist_ok=True)
    fp = feats_path(dataset)
    feats = pd.read_csv(fp).set_index("clip_id") if fp.exists() else None
    for cid in clip_ids:
        bc = feats.loc[cid, "broadcast"] if feats is not None and cid in feats.index else None
        z, sel, cuts, A = prepare(cid, bc)
        F, s = clip_features(z, sel, cuts, A)
        t = s["t"]
        cap = cv2.VideoCapture(str(ROOT / "data" / "clips" / f"{cid}.mp4"))

        def draw(i):
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t[i]) * 1000)
            ok, img = cap.read()
            for p in range(z["bbox"].shape[1]):
                if np.isnan(z["bbox"][i, p, 0]):
                    continue
                me = p == sel[i]
                col, th = ((60, 220, 60), 4) if me else ((150, 150, 150), 1)
                k, c = z["kpts"][i, p], z["conf"][i, p]
                for a, b in EDGES:
                    if c[a] > KP_THR and c[b] > KP_THR:
                        cv2.line(img, tuple(k[a].astype(int)), tuple(k[b].astype(int)), col, th)
                if me:
                    for j in (LHI, RHI):
                        cv2.circle(img, tuple(k[j].astype(int)), 7, (0, 140, 255), -1)
                    for j in (LKN, RKN):
                        cv2.circle(img, tuple(k[j].astype(int)), 7, (255, 80, 0), -1)
                    if c[LHI] > KP_THR and c[RHI] > KP_THR and c[LKN] > KP_THR and c[RKN] > KP_THR:
                        hy = int((k[LHI, 1] + k[RHI, 1]) / 2); ky = int((k[LKN, 1] + k[RKN, 1]) / 2)
                        x0, x1 = int(min(k[[LHI, RHI, LKN, RKN], 0]) - 60), int(max(k[[LHI, RHI, LKN, RKN], 0]) + 60)
                        cv2.line(img, (x0, hy), (x1, hy), (0, 140, 255), 2)
                        cv2.line(img, (x0, ky), (x1, ky), (255, 80, 0), 2)
            return img if ok else None

        if "h" not in s:
            print(f"{cid} : athlète introuvable")
            continue
        ib = s["ib"]
        idx = [0, max(ib // 2, 0), ib, min(len(t) - 1, ib + (len(t) - ib) * 2 // 3)]
        ims = [draw(i) for i in idx]
        H, W = ims[0].shape[:2]
        crop = []
        for i, im in zip(idx, ims):
            # recadrage autour de l'athlète
            if sel[i] >= 0:
                x1, y1, x2, y2 = z["bbox"][i, sel[i], :4]
                cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 0.75
                a0, a1 = int(max(cx - half, 0)), int(min(cx + half, W))
                b0, b1 = int(max(cy - half, 0)), int(min(cy + half, H))
                im = im[b0:b1, a0:a1]
            crop.append(cv2.cvtColor(cv2.resize(im, (360, 360)), cv2.COLOR_BGR2RGB))
        row = feats.loc[cid] if feats is not None and cid in feats.index else None
        fig = plt.figure(figsize=(14, 6.4))
        titles = ["début", "descente", "point bas (auto)", "fin"]
        for j in range(4):
            ax = fig.add_subplot(2, 4, j + 1)
            ax.imshow(crop[j]); ax.axis("off"); ax.set_title(f"{titles[j]}  t={t[idx[j]]:.2f}s", fontsize=9)
        ax = fig.add_subplot(2, 2, 3)
        ax.plot(t, s["h"], label="hauteur hanche / tibia", color="k")
        ax.plot(t, s["dm"], label="profondeur : (y_hanche − y_genou) / tibia", color="tab:orange")
        ax.plot(t, s["tr"], label="cuisse apparente / tibia", color="tab:purple", ls="--")
        ax.axhline(0, color="tab:orange", lw=0.8, ls=":")
        ax.axvline(t[ib], color="r", lw=0.8)
        for c_ in np.where(cuts)[0]:
            ax.axvline(t[c_], color="gray", lw=2, alpha=.4)
        ax.legend(fontsize=7, loc="upper right"); ax.set_xlabel("s"); ax.grid(alpha=.3)
        ax = fig.add_subplot(2, 2, 4)
        ax.plot(t, s["v"], color="tab:blue", label="vitesse verticale hanche (tibia/s)")
        ax.axhline(0, color="k", lw=0.6); ax.axvline(t[ib], color="r", lw=0.8)
        ax.legend(fontsize=7); ax.set_xlabel("s"); ax.grid(alpha=.3)
        if row is not None:
            rules = [n for n in ["depth", "not_finished", "downward"] if row[f"rule_{n}"]]
            verdict = "REFUS (" + ", ".join(rules) + ")" if rules else "VALIDE"
            badge = str(row.get("notes", "")).split(";")[0] if isinstance(row.get("notes"), str) and "badge" in row.get("notes") else ""
            cards = badge if badge else f"cartons {row.cards}"
            head = (f"{cid}   officiel : {row.result}   lumières {row.lights}   {cards}   "
                    f"motif {row.reason}\nrègles géométriques : {verdict}   |   depth_max={row.depth_max:+.2f}  "
                    f"angle cuisse={row.thigh_angle_max:+.0f}°  "
                    f"cuisse/tibia min={row.thigh_ratio_min:.2f}  genou min={row.knee_angle_min:.0f}°  "
                    f"recovery={row.recovery:.2f}  genou fin={row.knee_ext_end:.0f}°  v_min montée={row.v_min_ascent:+.2f}")
        else:
            head = cid
        fig.suptitle(head, fontsize=9, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(FRAMES / f"{cid}.jpg", dpi=90)
        plt.close(fig)
        if video:
            out = cv2.VideoWriter(str(FRAMES / f"{cid}.mp4"), cv2.VideoWriter_fourcc(*"avc1"), 15, (W // 2, H // 2))
            for i in range(0, len(t), 2):
                im = draw(i)
                if im is None:
                    break
                cv2.putText(im, f"{t[i]:.2f}s  prof={s['dm'][i]:+.2f}  h={s['h'][i]:.2f}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
                out.write(cv2.resize(im, (W // 2, H // 2)))
            out.release()
        cap.release()
        print(f"{cid} → {(FRAMES / cid).relative_to(ROOT)}.jpg")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("features"); a.add_argument("--dataset", default="squats_v1.csv")
    e = sub.add_parser("evaluate"); e.add_argument("--dataset", default="squats_v1.csv")
    r = sub.add_parser("render"); r.add_argument("--clips", nargs="+", required=True)
    r.add_argument("--dataset", default="squats_v1.csv")
    r.add_argument("--video", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "features":
        build_features(args.dataset)
    elif args.cmd == "evaluate":
        evaluate(args.dataset)
    else:
        render(args.clips, args.video, args.dataset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
