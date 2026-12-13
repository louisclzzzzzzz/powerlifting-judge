"""Développé couché et soulevé de terre : choix de l'athlète, moments clés et variables du squelette.

Entrée : data/features/pose_lift/<clip_id>.npz (`src.lift_pose extract`, clip entier à 10 i/s).

1. Choix de l'athlète (Viterbi, même coût de continuité que le squat, `pose_features.continuity`) :
   - bench : la personne **allongée** (axe épaules → hanches loin de la verticale ; les suiveurs
     et arbitres sont debout), un peu aidée par les poignets au-dessus des épaules ;
   - deadlift : la personne **centrale** (les chargeurs sont aux bouts de la barre), bras tendus et
     poignets sous les épaules (elle tient la barre).
2. Moments clés, tirés de la trajectoire des poignets (la barre), sans annotation :
   - bench : barre = hauteur des poignets au-dessus des épaules, en longueurs de bras. On garde le
     dernier cycle haut → bas → haut net du clip. t_move_start = début de la descente,
     t_bottom = point bas, t_move_end = verrouillage (90 % de la hauteur de départ) ;
   - deadlift : barre = hauteur des poignets au-dessus des chevilles, en longueurs de jambe. Dernier
     décollage net : t_move_start = décollage, t_bottom = verrouillage (sommet), t_move_end =
     retour de la barre au sol (ou fin du clip).
   Les instants sont écrits en secondes de la vidéo source (comme au squat), pour réutiliser le
   segment « mouvement » des autres modules.
3. Variables (préfixe `bp_` ou `dl_`), voir `bench_features` et `deadlift_features`.
4. Évaluation (`evaluate`) : régression logistique, CV par athlète (10 plis groupés) et par
   retransmission, bases n° d'essai et charge relative ; AUC par motif de refus (cartons).

Usage (venv .venv-mlx) :
    python -m src.lift_features features --lift bench      # → data/features/lift_features__bench.csv
    python -m src.lift_features evaluate --lift bench      # → data/predictions/lift_eval__bench.*
    python -m src.lift_features sheet --lift bench --clips <clip_id> ...   # planche de contrôle
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.pose_features import (KP_THR, LAN, LEL, LHI, LKN, LSH, LWR, NOSE, RAN, REL, RHI, RKN, RSH, RWR,
                               angle, continuity, cuts_of, despike, smooth)

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"
POSE = ROOT / "data" / "features" / "pose_lift"
FEAT = ROOT / "data" / "features"
PRED = ROOT / "data" / "predictions"
FRAMES = ROOT / "data" / "frames" / "lift_pose"
DATASETS = {"bench": "bench_v1.csv", "deadlift": "deadlift_v1.csv"}
LOCK_DEG = 165.0
# Fenêtre d'analyse : les WINDOW[lift] dernières secondes du clip. Le clip finit 1 s avant les lumières,
# et au squat (moments annotés) le mouvement commence au plus 11 s avant la fin du clip dans 99 %
# des essais. Avant, le clip montre souvent l'entrée de l'athlète debout, le chargement ou l'essai
# précédent : un faux « cycle » ou un chargeur suivi à la place de l'athlète (deadlift).
# Au bench, la personne allongée est assez typique pour prendre tout le clip : au Commonwealth,
# les lumières arrivent tard et l'essai tombait avant les 14 dernières secondes (cycle trouvé
# 38 % → 56 % avec le clip entier, 13 déc.).
WINDOW = {"bench": 23.5, "deadlift": 14.0}
BENCH_NULL = 1.5        # score « athlète » minimal au bench (None : pas d'état « personne »)


# --------------------------------------------------------------------------- choix de l'athlète

def _mid(k, a, b):
    return (k[..., a, :] + k[..., b, :]) / 2


def unary_bench(bb, kp, cf) -> np.ndarray:
    valid = ~np.isnan(bb[:, 0])
    s = np.full(len(bb), -np.inf)
    if not valid.any():
        return s
    area = (bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])
    amax = np.nanmax(area[valid])
    for p in np.where(valid)[0]:
        k, c = kp[p], cf[p]
        s[p] = 0.3 * area[p] / amax
        if min(c[LSH], c[RSH], c[LHI], c[RHI]) < KP_THR:
            continue
        v = _mid(k, LHI, RHI) - _mid(k, LSH, RSH)
        vert = v[1] / (np.linalg.norm(v) + 1e-6)          # +1 : hanches sous les épaules (debout)
        lying = float(np.clip((0.7 - vert) / 0.7, 0, 1))
        up = 0.0
        if min(c[LWR], c[RWR]) > KP_THR:
            arm = np.linalg.norm(k[LSH] - k[LEL]) + np.linalg.norm(k[LEL] - k[LWR]) + 1e-6
            up = float(np.clip((_mid(k, LSH, RSH)[1] - _mid(k, LWR, RWR)[1]) / arm, 0, 1))
        s[p] += 2.5 * lying + 0.5 * up + 0.3 * c[[LSH, RSH, LEL, REL, LWR, RWR]].mean()
    return s


def unary_deadlift(bb, kp, cf, img_w: float) -> np.ndarray:
    valid = ~np.isnan(bb[:, 0])
    s = np.full(len(bb), -np.inf)
    if not valid.any():
        return s
    v = np.where(valid)[0]
    b = bb[v]
    hgt = b[:, 3] - b[:, 1]
    edge = (b[:, 0] <= 0.01 * img_w) | (b[:, 2] >= 0.99 * img_w)   # silhouettes coupées (cf. squat, 12 déc.)
    inside = ~edge if (~edge).any() else np.ones(len(b), bool)
    keep = inside & (hgt >= 0.6 * np.nanmax(hgt[inside]))
    g = b[keep] if keep.any() else b
    x_mid = (np.nanmin(g[:, 0]) + np.nanmax(g[:, 2])) / 2
    group_w = max(np.nanmax(g[:, 2]) - np.nanmin(g[:, 0]), 1.0)
    bottom_med = np.median(g[:, 3])
    for j, p in enumerate(v):
        k, c = kp[p], cf[p]
        cx = (b[j, 0] + b[j, 2]) / 2
        central = 1 - 2 * abs(cx - x_mid) / group_w
        front = (b[j, 3] - bottom_med) / max(hgt[j], 1.0)
        hold = bent = 0.0
        legs = [(h_, k_, a_) for h_, k_, a_ in ((LHI, LKN, LAN), (RHI, RKN, RAN)) if min(c[h_], c[k_], c[a_]) > KP_THR]
        if legs:
            # penché sur la barre : hanches basses par rapport à la longueur des jambes. Seule
            # l'athlète se penche pendant l'essai (les chargeurs attendent debout).
            leg = np.mean([np.linalg.norm(k[h_] - k[k_]) + np.linalg.norm(k[k_] - k[a_]) for h_, k_, a_ in legs]) + 1e-6
            # hauteur verticale du tronc (hanches − épaules) en longueurs de jambe : ~0,65 debout,
            # < 0,3 penché, de profil comme de face (le tronc se raccourcit vers la caméra). La
            # hauteur des hanches seule ne marche pas de face (cuisse vers la caméra : 0,89 au départ).
            shs = [x for x in (LSH, RSH) if c[x] > KP_THR]
            if shs:
                tv = (np.mean([k[h_, 1] for h_, _, _ in legs]) - np.mean([k[x, 1] for x in shs])) / leg
                bent = float(np.clip((0.45 - tv) / 0.2, 0, 1))
        # bras tendus, poignets sous les épaules : côtés visibles seulement (de profil, le bras
        # éloigné est souvent caché)
        sides = [(sh_, el_, wr_) for sh_, el_, wr_ in ((LSH, LEL, LWR), (RSH, REL, RWR))
                 if min(c[sh_], c[el_], c[wr_]) > KP_THR]
        hips = [h_ for h_ in (LHI, RHI) if c[h_] > KP_THR]
        if sides and hips:
            shm = np.mean([k[x[0]] for x in sides], 0)
            torso = max(np.linalg.norm(shm - np.mean([k[h_] for h_ in hips], 0)), 10.0)
            ea = np.mean([angle(k[x[0]], k[x[1]], k[x[2]]) for x in sides])
            straight = np.clip((ea - 120) / 40, 0, 1)
            hang = np.clip((np.mean([k[x[2], 1] for x in sides]) - shm[1]) / torso / 0.8, 0, 1)
            together = (np.clip(1 - abs(k[LWR, 1] - k[RWR, 1]) / (0.4 * torso), 0, 1)
                        if len(sides) == 2 else 1.0)              # même barre
            hold = float(straight * hang * together)
        s[p] = (1.0 * hold + 3.0 * bent * hold + 0.7 * central + 0.5 * np.clip(front, -0.5, 0.5) + 0.3 * hgt[j] / np.nanmax(hgt)
                + 0.3 * c[[LHI, RHI, LKN, RKN]].mean())
    return s


def viterbi(z, unary: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Même recherche que `pose_features.athlete_track`, avec un score « athlète » donné."""
    bb, kp, cf = z["bbox"], z["kpts"], z["conf"]
    T, P = unary.shape
    score = unary[0].copy()
    back = np.zeros((T, P), int)
    for t in range(1, T):
        if cuts[t] or not np.isfinite(score).any():
            back[t] = int(np.argmax(score))
            score = unary[t] + (np.max(score) if np.isfinite(score).any() else 0)
            continue
        tot = score[:, None] + continuity(bb[t - 1], kp[t - 1], cf[t - 1], bb[t], kp[t], cf[t])
        back[t] = np.argmax(tot, 0)
        score = tot[back[t], np.arange(P)] + unary[t]
    sel = np.zeros(T, int)
    sel[-1] = int(np.argmax(score))
    for t in range(T - 1, 0, -1):
        sel[t - 1] = back[t, sel[t]]
    sel[~np.isfinite(unary[np.arange(T), sel])] = -1
    return sel


def track(z, lift: str):
    # on ne garde que la fenêtre de fin de clip (WINDOW)
    t_all = z["t"].astype(float)
    keep = t_all >= t_all[-1] - WINDOW[lift]
    z = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(t_all) else v) for k, v in z.items()}
    cuts = cuts_of(z["hist"])
    T = len(z["t"])
    if lift == "bench":
        unary = np.stack([unary_bench(z["bbox"][t], z["kpts"][t], z["conf"][t]) for t in range(T)])
    else:
        w = float(z["size"][0])
        unary = np.stack([unary_deadlift(z["bbox"][t], z["kpts"][t], z["conf"][t], w) for t in range(T)])
    sel = viterbi(z, unary, cuts)
    if lift == "bench" and BENCH_NULL is not None:
        # athlète masquée (pareur devant) : Viterbi prend alors quelqu'un d'autre. Un score
        # < 1,5 veut dire « personne d'allongé » (athlète ~2,9, pareur penché ~1,3) → image ignorée.
        # Seulement dans les plans où l'athlète est vue allongée (score ≥ 2,3 ailleurs dans le
        # plan) : de face (depuis les pieds), l'athlète allongée paraît « debout » à l'image.
        ok_ = sel >= 0
        us = np.full(T, np.nan)
        us[ok_] = unary[np.where(ok_)[0], sel[ok_]]
        seg = np.cumsum(cuts)
        for k in np.unique(seg):
            m = seg == k
            if np.nanmax(np.r_[us[m], -np.inf]) >= 2.3:
                sel[m & (us < BENCH_NULL)] = -1
    kp = np.full((T, 17, 2), np.nan)
    cf = np.zeros((T, 17))
    ok = sel >= 0
    kp[ok] = z["kpts"][np.where(ok)[0], sel[ok]]
    cf[ok] = z["conf"][np.where(ok)[0], sel[ok]]
    kp[cf < KP_THR] = np.nan
    kp = despike(kp, z["bbox"][np.arange(T), np.maximum(sel, 0)], ok)
    return z, sel, cuts, kp, cf


# --------------------------------------------------------------------------- outils

def per_shot(x: np.ndarray, cuts: np.ndarray, q: float = 80) -> np.ndarray:
    """Échelle par plan : centile q de x entre deux coupes (zoom de la réalisation)."""
    seg = np.cumsum(cuts)
    out = np.full(len(x), np.nanpercentile(x, q) if np.isfinite(x).any() else np.nan)
    for k in np.unique(seg):
        m = seg == k
        if np.isfinite(x[m]).sum() >= 3:
            out[m] = np.nanpercentile(x[m], q)
    return out


def nanmid(kp, a, b):
    return np.nanmean(np.stack([kp[:, a], kp[:, b]]), 0)


def seglen(kp, a, b):
    return np.linalg.norm(kp[:, a] - kp[:, b], axis=-1)


def velocity(x: np.ndarray, t: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    dt = np.gradient(t)
    v = np.gradient(x) / np.where(dt > 0, dt, np.nan)
    v[cuts] = np.nan
    v[np.roll(cuts, -1)] = np.nan
    return smooth(v, 3)


def last_cycle(x: np.ndarray, valid: np.ndarray, kind: str, min_prom: float):
    """Dernier creux (kind="min") ou sommet (kind="max") net de x parmi les images valides."""
    from scipy.signal import find_peaks
    y = np.where(valid, x, np.nan)
    if np.isfinite(y).sum() < 10:
        return None
    yi = pd.Series(y).interpolate(limit_direction="both").values
    sig = -yi if kind == "min" else yi
    rng = np.nanpercentile(y, 95) - np.nanpercentile(y, 5)
    peaks, prop = find_peaks(sig, prominence=max(min_prom, 0.35 * rng))
    peaks = [p for p in peaks if valid[p]]
    if not peaks:
        return None
    return int(peaks[-1])


def others_near(z, sel, pts: np.ndarray, radius: np.ndarray, frames: np.ndarray) -> float:
    """Part des images `frames` où un poignet d'une autre personne est à moins de `radius` des points `pts`."""
    if not len(frames):
        return np.nan
    hit = 0
    for i in frames:
        if sel[i] < 0 or not np.isfinite(pts[i]).all() or not np.isfinite(radius[i]):
            continue
        for p in range(z["bbox"].shape[1]):
            if p == sel[i] or np.isnan(z["bbox"][i, p, 0]):
                continue
            if any(z["conf"][i, p, w] > KP_THR and np.linalg.norm(z["kpts"][i, p, w] - pts[i]) < radius[i]
                   for w in (LWR, RWR)):
                hit += 1
                break
    return hit / len(frames)


# --------------------------------------------------------------------------- développé couché

def bench_features(z, sel, cuts, kp, cf) -> tuple[dict, dict]:
    t = z["t"].astype(float)
    T = len(t)
    sho, wr, hip = nanmid(kp, LSH, RSH), nanmid(kp, LWR, RWR), nanmid(kp, LHI, RHI)
    arm_raw = np.nanmean(np.stack([seglen(kp, LSH, LEL) + seglen(kp, LEL, LWR),
                                   seglen(kp, RSH, REL) + seglen(kp, REL, RWR)]), 0)
    A = per_shot(arm_raw, cuts)
    torso = np.linalg.norm(hip - sho, axis=-1)
    vert = (hip[:, 1] - sho[:, 1]) / (torso + 1e-6)
    lying = (vert < 0.5) & np.isfinite(vert)
    h = smooth((sho[:, 1] - wr[:, 1]) / A)                       # barre au-dessus des épaules
    ea = smooth(np.nanmean(np.stack([angle(kp[:, LSH], kp[:, LEL], kp[:, LWR]),
                                     angle(kp[:, RSH], kp[:, REL], kp[:, RWR])]), 0))
    hl = smooth((kp[:, LSH, 1] - kp[:, LWR, 1]) / A)
    hr = smooth((kp[:, RSH, 1] - kp[:, RWR, 1]) / A)
    g = smooth((sho[:, 1] - hip[:, 1]) / A)                      # hanches par rapport aux épaules
    nose = smooth((sho[:, 1] - kp[:, NOSE, 1]) / A)
    ank = nanmid(kp, LAN, RAN)
    out = {"bp_track_frac": float((sel >= 0).mean()), "bp_lying_frac": float(lying.mean()),
           "bp_n_cuts": int(cuts.sum()),
           "bp_conf_arms": float(cf[:, [LSH, RSH, LEL, REL, LWR, RWR]][sel >= 0].mean()) if (sel >= 0).any() else 0.0}
    valid = lying & np.isfinite(h)
    ib = last_cycle(h, valid, "min", 0.15)
    if ib is None:
        out["bp_found"] = 0
        return out, {"t": t, "h": h, "ea": ea}
    win0 = (t >= t[ib] - 6.0) & (np.arange(T) <= ib) & valid
    i_top0 = int(np.where(win0)[0][np.nanargmax(h[win0])]) if win0.any() else 0
    h_top0, h_b = h[i_top0], h[ib]
    D = max(h_top0 - h_b, 1e-3)
    v = velocity(h, t, cuts) / D                                  # descentes de barre par seconde
    # début de la descente : dernière image avant le point bas encore à 90 % de la hauteur de départ
    pre = np.where((np.arange(T) < ib) & (np.arange(T) >= i_top0) & (h >= h_b + 0.9 * D))[0]
    i_start = int(pre[-1]) if len(pre) else i_top0
    after = (np.arange(T) > ib) & (t <= t[ib] + 8.0) & valid
    rec = (h - h_b) / D
    reach = np.where(after & (rec >= 0.9))[0]
    i_end = int(reach[0]) if len(reach) else (int(np.where(after)[0][np.nanargmax(h[after])]) if after.any() else ib)
    recovery = float(np.nanmax(rec[after])) if after.any() else 0.0
    # arrêt sur la poitrine : images autour du point bas où la barre reste à moins de 12 % de la
    # course du point bas. Courbe peu lissée (3 images) : le lissage sur 5 images (0,5 s)
    # transformait un palier de 0,5 s en « V » (pause à 0 pour presque tous les essais, 13 déc.).
    h3 = smooth((sho[:, 1] - wr[:, 1]) / A, 3)
    j0 = max(ib - 5, 0)
    jb = j0 + int(np.nanargmin(h3[j0:ib + 6])) if np.isfinite(h3[j0:ib + 6]).any() else ib
    rec3 = (h3 - h3[jb]) / D
    still = np.abs(rec3) < 0.12
    a = b = jb
    while a - 1 >= 0 and still[a - 1] and not cuts[a]:
        a -= 1
    while b + 1 < T and still[b + 1] and not cuts[b + 1]:
        b += 1
    pause = float(t[b] - t[a])
    sink = float(rec3[a] - np.nanmin(rec3[a:b + 1]))                     # enfoncement pendant l'arrêt
    press = np.arange(b, i_end + 1)
    pv = v[press]
    pv_on = pv[np.argmax(pv > 0.3):] if (pv > 0.3).any() else pv[:0]
    stall = (pv_on < 0.1) & np.isfinite(pv_on)
    pause_med = np.nanmedian(g[a:b + 1]) if np.isfinite(g[a:b + 1]).any() else np.nan
    nose_med = np.nanmedian(nose[a:b + 1]) if np.isfinite(nose[a:b + 1]).any() else np.nan
    lock_win = (np.arange(T) >= i_end) & (t <= t[i_end] + 1.5)
    ea_end = float(np.nanmax(ea[lock_win])) if np.isfinite(ea[lock_win]).any() else np.nan
    ea_start = float(np.nanmax(ea[i_top0:i_start + 1])) if np.isfinite(ea[i_top0:i_start + 1]).any() else np.nan
    asym = np.abs(hl - hr)
    radius = 0.35 * A
    out.update({
        "bp_found": 1, "bp_D": float(D), "bp_pause_s": pause, "bp_sink": sink,
        "bp_descent_s": float(t[ib] - t[i_start]), "bp_press_s": float(t[i_end] - t[b]),
        "bp_recovery": recovery, "bp_v_down_max": float(-np.nanmin(v[i_start:ib + 1])) if np.isfinite(v[i_start:ib + 1]).any() else np.nan,
        "bp_v_up_max": float(np.nanmax(pv)) if np.isfinite(pv).any() else np.nan,
        "bp_v_min_press": float(np.nanmin(pv_on)) if np.isfinite(pv_on).any() else 0.0,
        "bp_n_stalls": int(((~stall[:-1]) & stall[1:]).sum()) if len(pv_on) > 1 else 0,
        "bp_elbow_bottom": float(np.nanmin(ea[max(ib - 3, 0): ib + 4])) if np.isfinite(ea[max(ib - 3, 0): ib + 4]).any() else np.nan,
        "bp_elbow_end": ea_end, "bp_elbow_deficit": (ea_start - ea_end) if np.isfinite(ea_start) and np.isfinite(ea_end) else np.nan,
        "bp_asym_end": float(np.nanmean(asym[lock_win])) / D if np.isfinite(asym[lock_win]).any() else np.nan,
        "bp_asym_press": float(np.nanmax(asym[press])) / D if np.isfinite(asym[press]).any() else np.nan,
        "bp_hip_rise": float(np.nanmax(g[press]) - pause_med) if np.isfinite(g[press]).any() and np.isfinite(pause_med) else np.nan,
        "bp_head_rise": float(np.nanmax(nose[press]) - nose_med) if np.isfinite(nose[press]).any() and np.isfinite(nose_med) else np.nan,
        "bp_feet_move": float(np.nanmax(np.linalg.norm(ank[i_start:i_end + 1] - np.nanmedian(ank[i_start:i_end + 1], 0), axis=-1) / A[i_start:i_end + 1]))
        if np.isfinite(ank[i_start:i_end + 1]).all(axis=1).any() else np.nan,
        "bp_others_near_press": others_near(z, sel, wr, radius, press),
        "bp_others_near_pause": others_near(z, sel, wr, radius, np.arange(a, b + 1)),
        "bp_end_margin_s": float(t[-1] - t[i_end]),
        "t_rel_start": float(t[i_start]), "t_rel_bottom": float(t[ib]), "t_rel_end": float(t[i_end]),
    })
    return out, {"t": t, "h": h, "ea": ea, "v": v, "ib": ib, "i_start": i_start, "i_end": i_end, "a": a, "b": b, "g": g}


# --------------------------------------------------------------------------- soulevé de terre

def deadlift_features(z, sel, cuts, kp, cf) -> tuple[dict, dict]:
    t = z["t"].astype(float)
    T = len(t)
    sho, wr, hip, knee, ank = (nanmid(kp, LSH, RSH), nanmid(kp, LWR, RWR), nanmid(kp, LHI, RHI),
                               nanmid(kp, LKN, RKN), nanmid(kp, LAN, RAN))
    leg_raw = np.nanmean(np.stack([seglen(kp, LHI, LKN) + seglen(kp, LKN, LAN),
                                   seglen(kp, RHI, RKN) + seglen(kp, RKN, RAN)]), 0)
    L = per_shot(leg_raw, cuts)
    bh = smooth((ank[:, 1] - wr[:, 1]) / L)                      # barre au-dessus des chevilles
    hh = smooth((ank[:, 1] - hip[:, 1]) / L)                     # hanches au-dessus des chevilles
    ka = smooth(np.nanmean(np.stack([angle(kp[:, LHI], kp[:, LKN], kp[:, LAN]),
                                     angle(kp[:, RHI], kp[:, RKN], kp[:, RAN])]), 0))
    ha = smooth(np.nanmean(np.stack([angle(kp[:, LSH], kp[:, LHI], kp[:, LKN]),
                                     angle(kp[:, RSH], kp[:, RHI], kp[:, RKN])]), 0))
    trunk = hip - sho
    lean = smooth(np.degrees(np.arctan2(np.abs(trunk[:, 0]), trunk[:, 1])))   # 0° = tronc vertical
    out = {"dl_track_frac": float((sel >= 0).mean()), "dl_n_cuts": int(cuts.sum()),
           "dl_conf_legs": float(cf[:, [LHI, RHI, LKN, RKN, LAN, RAN]][sel >= 0].mean()) if (sel >= 0).any() else 0.0}
    valid = np.isfinite(bh)
    it = last_cycle(bh, valid, "max", 0.25)
    if it is None:
        out["dl_found"] = 0
        return out, {"t": t, "bh": bh}
    win0 = (t >= t[it] - 8.0) & (np.arange(T) <= it) & valid
    i_low = int(np.where(win0)[0][np.nanargmin(bh[win0])])
    b0, btop = bh[i_low], bh[it]
    R = max(btop - b0, 1e-3)
    rel = (bh - b0) / R
    v = velocity(bh, t, cuts) / R
    # décollage : dernière image avant le sommet encore à moins de 10 % de la montée
    pre = np.where((np.arange(T) >= i_low) & (np.arange(T) < it) & (rel <= 0.1))[0]
    i_off = int(pre[-1]) if len(pre) else i_low
    up = np.where((np.arange(T) > i_off) & (np.arange(T) <= it) & (rel >= 0.95))[0]
    i_lock = int(up[0]) if len(up) else it
    # tenue au sommet, puis redescente
    top = (np.arange(T) >= i_lock) & (rel >= 0.9)
    j = i_lock
    while j + 1 < T and (rel[j + 1] >= 0.9 or not np.isfinite(rel[j + 1])):
        j += 1
    i_down = j
    floor = np.where((np.arange(T) > i_down) & (rel <= 0.15))[0]
    i_floor = int(floor[0]) if len(floor) else T - 1
    asc = np.arange(i_off, i_lock + 1)
    av = v[asc]
    av_on = av[np.argmax(av > 0.3):] if (av > 0.3).any() else av[:0]
    stall = (av_on < 0.1) & np.isfinite(av_on)
    # genou qui se replie pendant la montée, une fois la barre au-dessus des genoux (appui, rampe)
    kn_rel = smooth((ank[:, 1] - knee[:, 1]) / L)
    above = asc[bh[asc] > kn_rel[asc]] if np.isfinite(kn_rel[asc]).any() else asc[:0]
    rebend = 0.0
    if len(above) > 2 and np.isfinite(ka[above]).sum() > 2:
        k_ = ka[above]
        rebend = float(np.nanmax(np.maximum.accumulate(np.nan_to_num(k_, nan=-1e9)) - np.nan_to_num(k_, nan=1e9)).clip(0))
    lockw = np.arange(i_lock, min(i_down + 1, i_lock + 16))
    stand = np.nanpercentile(hh, 95) if np.isfinite(hh).any() else np.nan
    out.update({
        "dl_found": 1, "dl_rise": float(R), "dl_bar_top": float(btop),
        "dl_ascent_s": float(t[i_lock] - t[i_off]), "dl_hold_s": float(t[i_down] - t[i_lock]),
        "dl_lower_s": float(t[i_floor] - t[i_down]),
        "dl_v_up_max": float(np.nanmax(av)) if np.isfinite(av).any() else np.nan,
        "dl_v_min_ascent": float(np.nanmin(av_on)) if np.isfinite(av_on).any() else 0.0,
        "dl_n_stalls": int(((~stall[:-1]) & stall[1:]).sum()) if len(av_on) > 1 else 0,
        "dl_v_down_max": float(-np.nanmin(v[i_down:i_floor + 1])) if np.isfinite(v[i_down:i_floor + 1]).any() else np.nan,
        "dl_knee_top": float(np.nanmax(ka[lockw])) if np.isfinite(ka[lockw]).any() else np.nan,
        "dl_hip_top": float(np.nanmax(ha[lockw])) if np.isfinite(ha[lockw]).any() else np.nan,
        "dl_lean_top": float(np.nanmin(lean[lockw])) if np.isfinite(lean[lockw]).any() else np.nan,
        "dl_hip_height_top": float(np.nanmax(hh[lockw]) / stand) if np.isfinite(hh[lockw]).any() and stand > 0 else np.nan,
        "dl_knee_start": float(np.nanmin(ka[max(i_off - 2, 0): i_off + 3])) if np.isfinite(ka[max(i_off - 2, 0): i_off + 3]).any() else np.nan,
        "dl_knee_rebend": rebend,
        "dl_feet_move": float(np.nanmax(np.linalg.norm(ank[i_off:i_lock + 1] - np.nanmedian(ank[i_off:i_lock + 1], 0), axis=-1) / L[i_off:i_lock + 1]))
        if np.isfinite(ank[i_off:i_lock + 1]).all(axis=1).any() else np.nan,
        "dl_end_margin_s": float(t[-1] - t[i_lock]),
        "t_rel_start": float(t[i_off]), "t_rel_bottom": float(t[i_lock]), "t_rel_end": float(t[i_floor]),
    })
    return out, {"t": t, "bh": bh, "v": v, "ka": ka, "ha": ha, "it": it, "i_off": i_off, "i_lock": i_lock,
                 "i_down": i_down, "i_floor": i_floor}


def clip_features(cid: str, lift: str) -> dict:
    z, sel, cuts, kp, cf = track(dict(np.load(POSE / f"{cid}.npz")), lift)
    f, _ = (bench_features if lift == "bench" else deadlift_features)(z, sel, cuts, kp, cf)
    return {"clip_id": cid, **f}


def _one(a):
    try:
        return clip_features(*a)
    except Exception as e:   # un clip illisible ne doit pas arrêter le calcul
        return {"clip_id": a[0], "error": repr(e)[:200]}


def build_features(lift: str, workers: int = 6) -> pd.DataFrame:
    from multiprocessing import Pool
    df = pd.read_csv(ANN / DATASETS[lift])
    ids = [(c, lift) for c in df.clip_id if (POSE / f"{c}.npz").exists()]
    with Pool(workers) as pool:
        rows = pool.map(_one, ids, chunksize=4)
    f = pd.DataFrame(rows)
    out = df.merge(f, on="clip_id")
    # moments en secondes de la vidéo source (même convention que squats_v*.csv)
    for k in ("start", "bottom", "end"):
        out[f"t_move_{k}" if k != "bottom" else "t_bottom"] = out.t_start + out[f"t_rel_{k}"]
    fp = FEAT / f"lift_features__{lift}.csv"
    out.to_csv(fp, index=False)
    found = out[f"{'bp' if lift == 'bench' else 'dl'}_found"].fillna(0)
    print(f"{len(out)} clips ({len(df) - len(out)} sans pose) → {fp.relative_to(ROOT)} ; cycle trouvé {found.mean():.0%}"
          + (f" ; erreurs {out.error.notna().sum()}" if "error" in out else ""))
    return out


# --------------------------------------------------------------------------- planche de contrôle

def sheet(lift: str, clips: list[str], out: Path) -> None:
    """Une ligne par clip : 4 images (départ, point bas / sommet, fin, +1 s) avec le squelette choisi,
    et la courbe de la barre."""
    import cv2
    from src.pose_features import EDGES
    rows = []
    for cid in clips:
        z, sel, cuts, kp, cf = track(dict(np.load(POSE / f"{cid}.npz")), lift)
        f, s = (bench_features if lift == "bench" else deadlift_features)(z, sel, cuts, kp, cf)
        t = s["t"]
        if lift == "bench":
            idx = [s.get("i_start"), s.get("ib"), s.get("i_end")]
            curve = s["h"]
        else:
            idx = [s.get("i_off"), s.get("i_lock"), s.get("i_floor")]
            curve = s["bh"]
        idx = [i for i in idx if i is not None] or [0, len(t) // 2, len(t) - 1]
        idx.append(min(idx[-1] + 10, len(t) - 1))
        cap = cv2.VideoCapture(str(ROOT / "data" / "clips" / f"{cid}.mp4"))
        tiles = []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_MSEC, t[i] * 1000)
            ok, img = cap.read()
            if not ok:
                img = np.zeros((720, 1280, 3), np.uint8)
            for p in range(z["bbox"].shape[1]):
                if np.isnan(z["bbox"][i, p, 0]):
                    continue
                col = (0, 255, 0) if p == sel[i] else (120, 120, 120)
                for a_, b_ in EDGES:
                    if min(z["conf"][i, p, a_], z["conf"][i, p, b_]) > KP_THR:
                        cv2.line(img, tuple(int(x) for x in z["kpts"][i, p, a_]), tuple(int(x) for x in z["kpts"][i, p, b_]),
                                 col, 3 if p == sel[i] else 1)
            img = cv2.resize(img, (384, 216))
            cv2.putText(img, f"{t[i]:.1f}s", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            tiles.append(img)
        cap.release()
        plot = np.full((216, 384, 3), 255, np.uint8)
        y = curve
        if np.isfinite(y).any():
            lo, hi = np.nanmin(y), np.nanmax(y)
            pts = [(int(5 + 374 * (tt - t[0]) / max(t[-1] - t[0], 1e-3)), int(200 - 180 * (yy - lo) / max(hi - lo, 1e-3)))
                   for tt, yy in zip(t, y) if np.isfinite(yy)]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                cv2.line(plot, p0, p1, (200, 0, 0), 2)
            for i in idx[:3]:
                x = int(5 + 374 * (t[i] - t[0]) / max(t[-1] - t[0], 1e-3))
                cv2.line(plot, (x, 0), (x, 215), (0, 0, 255), 1)
        keys = [k for k in f if k.startswith(("bp_", "dl_")) and k not in ("bp_found", "dl_found")][:8]
        txt = f"{cid}  " + "  ".join(f"{k[3:]}={f[k]:.2f}" for k in keys if isinstance(f.get(k), float))
        bar = np.zeros((22, 384 * 5, 3), np.uint8)
        cv2.putText(bar, txt[:230], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        rows.append(np.vstack([bar, np.hstack(tiles + [plot])]))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows))
    print(f"→ {out}")


# --------------------------------------------------------------------------- moments pour V-JEPA

def export_moments(lift: str) -> Path:
    """Jeu `<lift>_v1_moments.csv` pour `src.vjepa_probe --dataset` : moments du squelette
    (début et fin du mouvement), sinon fenêtre fixe [fin du clip − 9 s ; fin − 1 s]. La source
    est notée (`moments_source`) : la sonde compare aussi « durée du segment seule »."""
    f = pd.read_csv(FEAT / f"lift_features__{lift}.csv")
    df = pd.read_csv(ANN / DATASETS[lift])
    m = df.merge(f[["clip_id", "t_move_start", "t_bottom", "t_move_end"]], on="clip_id", how="left",
                 suffixes=("_old", ""))
    m = m.drop(columns=[c for c in m.columns if c.endswith("_old")])
    ok = m.t_move_start.notna() & m.t_move_end.notna() & (m.t_move_end - m.t_move_start).between(0.5, 12)
    m["moments_source"] = np.where(ok, "squelette", "fenetre_fixe")
    m.loc[~ok, "t_move_start"] = m.t_end[~ok] - 9.0
    m.loc[~ok, "t_move_end"] = m.t_end[~ok] - 2.0      # + 1 s de marge dans vjepa_probe
    m.loc[~ok, "t_bottom"] = np.nan
    m = m[m.clip_id.isin(f.clip_id)]
    out = ANN / f"{lift}_v1_moments.csv"
    m.to_csv(out, index=False)
    print(f"{len(m)} essais → {out.relative_to(ROOT)} ; {m.moments_source.value_counts().to_dict()}")
    return out


# --------------------------------------------------------------------------- évaluation

MOTIFS = {"bench": {"rouge": "poitrine_non_touchee", "bleu": "redescente_ou_bras_non_verrouilles",
                    "jaune": "autre_faute_ou_essai_non_termine"},
          "deadlift": {"rouge": "verrouillage_final", "bleu": "redescente_ou_appui_cuisses",
                       "jaune": "autre_faute_ou_essai_non_termine"}}
QUALITY = ("track_frac", "lying_frac", "n_cuts", "conf_arms", "conf_legs", "found", "end_margin_s")


def skeleton_columns(f: pd.DataFrame, lift: str) -> list[str]:
    pre = "bp_" if lift == "bench" else "dl_"
    return [c for c in f.columns if c.startswith(pre) and f[c].dtype != object]


def context(f: pd.DataFrame) -> pd.DataFrame:
    """Contexte connu avant l'essai : n° d'essai, charge relative au 1er essai, saut de charge,
    échec de l'essai précédent (décision déjà rendue)."""
    d = f[["video_id", "athlete", "attempt", "load_kg", "result"]].copy()
    key = d.video_id + "|" + d.athlete
    first = d[d.attempt == 1].set_index(key[d.attempt == 1]).load_kg
    d["rel_load"] = d.load_kg / key.map(first)
    prev = {(k, a): (l, r) for k, a, l, r in zip(key, d.attempt, d.load_kg, d.result)}
    d["jump_kg"] = [l - prev[(k, a - 1)][0] if (k, a - 1) in prev else np.nan for k, a, l in zip(key, d.attempt, d.load_kg)]
    d["prev_failed"] = [float(prev[(k, a - 1)][1] == "no_lift") if (k, a - 1) in prev else np.nan
                        for k, a in zip(key, d.attempt)]
    return d[["attempt", "rel_load", "jump_kg", "prev_failed"]].astype(float)


def cv_predict(X: np.ndarray, y: np.ndarray, groups: np.ndarray, train_mask: np.ndarray, kind: str,
               model: str = "logreg", C: float = 0.1, seed: int = 0) -> np.ndarray:
    """Prédictions hors pli. kind = athlete (10 plis groupés) ou broadcast (une retransmission
    laissée dehors). Les essais `train_mask` = False (décisions inversées) ne servent qu'au test."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    split = (GroupKFold(n_splits=10, shuffle=True, random_state=seed) if kind == "athlete" else LeaveOneGroupOut())
    p = np.full(len(y), np.nan)
    for tr, te in split.split(X, y, groups):
        tr = tr[train_mask[tr]]
        if len(set(y[tr])) < 2:
            p[te] = y[tr].mean()
            continue
        if model == "logreg":
            clf = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
        else:
            clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                 class_weight="balanced", random_state=seed)
        clf.fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return p


def auc_ci(y, p, groups, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """AUC et IC à 95 % par bootstrap sur les athlètes (groupes)."""
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(p)
    y, p, groups = y[ok], p[ok], groups[ok]
    if len(set(y)) < 2:
        return np.nan, np.nan, np.nan
    auc = roc_auc_score(y, p)
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    bs = []
    for _ in range(n_boot):
        sel = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if len(set(y[sel])) == 2:
            bs.append(roc_auc_score(y[sel], p[sel]))
    return float(auc), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def auc_diff_ci(y, p1, p2, groups, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Écart d'AUC p1 − p2 sur les mêmes essais, IC à 95 % par bootstrap apparié sur les athlètes."""
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(p1) & np.isfinite(p2)
    y, p1, p2, groups = y[ok], p1[ok], p2[ok], groups[ok]
    d = roc_auc_score(y, p1) - roc_auc_score(y, p2)
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    bs = []
    for _ in range(n_boot):
        sel = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if len(set(y[sel])) == 2:
            bs.append(roc_auc_score(y[sel], p1[sel]) - roc_auc_score(y[sel], p2[sel]))
    return float(d), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def populations(f: pd.DataFrame, lift: str) -> dict[str, np.ndarray]:
    """Masques des populations d'évaluation : tous, et valides + refus d'un seul motif."""
    good = (f.result == "good").values
    nl = (f.result == "no_lift").values
    reason = f.reason.fillna("").astype(str)
    pops = {"tous": good | nl}
    for color, motif in MOTIFS[lift].items():
        pops[color] = good | (nl & reason.str.contains(motif).values)
    pops["jaune_seul"] = good | (nl & (reason == MOTIFS[lift]["jaune"]).values)
    pops["rouge_ou_bleu"] = good | (nl & reason.str.contains(f"{MOTIFS[lift]['rouge']}|{MOTIFS[lift]['bleu']}").values)
    # essais que le squelette voit terminés (barre revenue bras tendus / athlète debout) : retire
    # les échecs francs (barre bloquée), qui dominent l'AUC globale (leçon du squat). Sélection
    # sur une variable du squelette : appliquée de la même façon aux valides et aux refus.
    if lift == "bench":
        done = (f.bp_found.fillna(0) == 1) & (f.bp_recovery.fillna(0) >= 0.9)
    else:
        done = (f.dl_found.fillna(0) == 1) & (f.dl_hip_height_top.fillna(0) >= 0.9)
    pops["termine_squelette"] = (good | nl) & done.values
    return pops


def referee_ceiling(f: pd.DataFrame) -> dict:
    """Un arbitre seul contre la décision officielle (précision équilibrée), et la majorité."""
    from sklearn.metrics import balanced_accuracy_score
    d = f[f.lights.astype(str).str.len() == 3]
    y = (d.result == "no_lift").astype(int).values
    single = [balanced_accuracy_score(y, (d.lights.str[i] == "R").astype(int)) for i in range(3)]
    maj = balanced_accuracy_score(y, (d.lights.str.count("R") >= 2).astype(int))
    return {"arbitre_seul_ba": round(float(np.mean(single)), 3), "majorite_ba": round(float(maj), 3),
            "non_unanimes": round(float(((d.lights.str.count("R") % 3) != 0).mean()), 3)}


def evaluate(lift: str) -> None:
    from sklearn.metrics import balanced_accuracy_score
    f = pd.read_csv(FEAT / f"lift_features__{lift}.csv")
    f = f[f.result.isin(["good", "no_lift"])].reset_index(drop=True)
    y = (f.result == "no_lift").astype(int).values
    train_mask = ~f.reversed.fillna(False).astype(bool).values
    ctx = context(f)
    skel = skeleton_columns(f, lift)
    sets = {"contexte": ctx.values, "squelette": f[skel].values.astype(float),
            "squelette+contexte": np.hstack([f[skel].values.astype(float), ctx.values])}
    oof = f[["clip_id", "video_id", "broadcast", "athlete", "attempt", "result", "lights", "reason", "reversed"]].copy()
    oof["base_attempt"] = f.attempt.astype(float)
    oof["base_rel_load"] = ctx.rel_load.fillna(1.0)
    # sonde V-JEPA 2 (src.vjepa_probe --dataset <lift>_v1_moments.csv), si elle a tourné : même
    # population, plis différents (une athlète / une retransmission laissée dehors), C = 0,1
    for kind in ("athlete", "broadcast"):
        fp = PRED / f"vjepa2_probe__vitl__{lift}_v1_moments__cv-{kind}.oof.csv"
        if fp.exists():
            vo = pd.read_csv(fp)
            col = "p_official__mean__C0.1"
            oof[f"p_vjepa_{kind}"] = oof.clip_id.map(dict(zip(vo.clip_id, vo[col])))
    for name, X in sets.items():
        for kind in ("athlete", "broadcast"):
            groups = (f.athlete if kind == "athlete" else f.broadcast).astype(str).values
            for model in (["logreg", "gbt"] if name != "contexte" else ["logreg"]):
                oof[f"p_{name}_{model}_{kind}"] = cv_predict(X, y, groups, train_mask, kind, model)
    # fusion simple : moyenne des rangs (squelette + contexte, arbres) et V-JEPA
    for kind in ("athlete", "broadcast"):
        if f"p_vjepa_{kind}" in oof:
            r1 = oof[f"p_squelette+contexte_gbt_{kind}"].rank(pct=True)
            r2 = oof[f"p_vjepa_{kind}"].rank(pct=True)
            oof[f"p_fusion_{kind}"] = (r1 + r2) / 2
    pops = populations(f, lift)
    rows = []
    groups = f.athlete.astype(str).values
    for col in [c for c in oof.columns if c.startswith(("p_", "base_"))]:
        p = oof[col].values.astype(float)
        for pop, m in pops.items():
            if m.sum() < 10 or y[m].sum() < 5 or (1 - y[m]).sum() < 5:
                continue
            auc, lo, hi = auc_ci(y[m], p[m], groups[m], n_boot=500)
            r = {"score": col, "population": pop, "n": int(m.sum()), "n_refus": int(y[m].sum()),
                 "auc": round(auc, 3), "ic95": f"[{lo:.2f} ; {hi:.2f}]"}
            if col.startswith("p_") and not col.startswith("p_fusion"):
                mm = m & np.isfinite(p)
                r["ba"] = round(float(balanced_accuracy_score(y[mm], (p[mm] >= 0.5).astype(int))), 3)
            rows.append(r)
    # variables seules (sens fixé par le signe de la corrélation sur tout le jeu : indicatif)
    single = []
    for c in skel:
        x = f[c].astype(float)
        for pop, m in pops.items():
            mm = m & x.notna().values
            if mm.sum() < 30 or len(set(y[mm])) < 2:
                continue
            from sklearn.metrics import roc_auc_score
            a = roc_auc_score(y[mm], x[mm])
            single.append({"variable": c, "population": pop, "n": int(mm.sum()), "auc_brute": round(float(a), 3),
                           "auc": round(float(max(a, 1 - a)), 3), "sens": "+" if a >= 0.5 else "-"})
    # gains appariés : ce que le squelette (ou V-JEPA) ajoute au contexte, mêmes essais et mêmes plis
    gains = []
    for kind in ("athlete", "broadcast"):
        ref = f"p_contexte_logreg_{kind}"
        for col in (f"p_squelette+contexte_gbt_{kind}", f"p_squelette+contexte_logreg_{kind}",
                    f"p_vjepa_{kind}", f"p_fusion_{kind}"):
            if col not in oof:
                continue
            for pop in ("tous", "jaune", "termine_squelette"):
                m = pops[pop]
                if y[m].sum() < 5:
                    continue
                d, lo, hi = auc_diff_ci(y[m], oof[col].values[m].astype(float), oof[ref].values[m].astype(float),
                                        groups[m])
                gains.append({"score": col, "reference": ref, "population": pop, "ecart_auc": round(d, 3),
                              "ic95": f"[{lo:+.3f} ; {hi:+.3f}]"})
    pd.DataFrame(gains).to_csv(PRED / f"lift_eval__{lift}.gains.csv", index=False)
    # par retransmission (modèle « squelette + contexte », CV par athlète)
    from sklearn.metrics import roc_auc_score
    per_bc = {}
    for bc, g in oof.groupby("broadcast"):
        yy = (g.result == "no_lift").astype(int).values
        if yy.sum() >= 3 and (1 - yy).sum() >= 3:
            per_bc[bc] = {"n": len(g), "n_refus": int(yy.sum()),
                          **{k: round(float(roc_auc_score(yy, g[c])), 3) for k, c in
                             (("auc_essai", "base_attempt"), ("auc_squelette", "p_squelette_logreg_athlete"),
                              ("auc_squelette_contexte", "p_squelette+contexte_logreg_athlete"))}}
    res = pd.DataFrame(rows)
    PRED.mkdir(parents=True, exist_ok=True)
    res.to_csv(PRED / f"lift_eval__{lift}.csv", index=False)
    pd.DataFrame(single).sort_values(["population", "auc"], ascending=[True, False]).to_csv(
        PRED / f"lift_eval__{lift}.variables.csv", index=False)
    oof.to_csv(PRED / f"lift_eval__{lift}.oof.csv", index=False)
    summ = {"lift": lift, "n": int(len(f)), "n_refus": int(y.sum()), "n_inverses": int((~train_mask).sum()),
            "athletes": int(f.athlete.nunique()), "retransmissions": f.broadcast.value_counts().to_dict(),
            "motifs": f[f.result == "no_lift"].reason.value_counts().to_dict(),
            "cycle_trouve": float(f[f"{'bp' if lift == 'bench' else 'dl'}_found"].fillna(0).mean()),
            "termine_squelette": int(pops["termine_squelette"].sum()),
            "refus_termine_squelette": int(y[pops["termine_squelette"]].sum()),
            "plafond_arbitres": referee_ceiling(f), "par_retransmission": per_bc, "variables_squelette": skel}
    (PRED / f"lift_eval__{lift}.summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False, default=str))
    show = res[res.population.isin(["tous", "jaune", "rouge", "bleu", "rouge_ou_bleu", "termine_squelette"])]
    print(json.dumps(summ["plafond_arbitres"]), "| refus", summ["n_refus"], "/", summ["n"], "| motifs", summ["motifs"])
    print(show.pivot_table(index="score", columns="population", values="auc").round(3).to_string())


def figure(out: Path) -> None:
    """AUC (IC à 95 %) par mouvement et par population, CV par athlète et par retransmission."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scores = [("base_attempt", "base_attempt", "N° d'essai seul", "#9aa0a6"),
              ("p_contexte_logreg_{k}", "p_contexte_logreg_{k}", "Contexte (essai, charge)", "#c4a35a"),
              ("p_squelette_gbt_{k}", "p_squelette_gbt_{k}", "Squelette", "#4e79a7"),
              ("p_squelette+contexte_gbt_{k}", "p_squelette+contexte_gbt_{k}", "Squelette + contexte", "#2b5d8c"),
              ("p_vjepa_{k}", "p_vjepa_{k}", "V-JEPA 2 + sonde", "#e15759"),
              ("p_fusion_{k}", "p_fusion_{k}", "Fusion (rangs)", "#7b4e9e")]
    pops = [("tous", "Tous les refus"), ("jaune", "Refus jaunes"), ("termine_squelette", "Essais terminés")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True)
    for i, lift in enumerate(("bench", "deadlift")):
        fp = PRED / f"lift_eval__{lift}.csv"
        if not fp.exists():
            continue
        r = pd.read_csv(fp)
        for j, kind in enumerate(("athlete", "broadcast")):
            ax = axes[i, j]
            w = 0.13
            for si, (col, _, lab, colr) in enumerate(scores):
                col = col.format(k=kind)
                for pi, (pop, _) in enumerate(pops):
                    q = r[(r.score == col) & (r.population == pop)]
                    if q.empty:
                        continue
                    lo, hi = [float(x) for x in q.ic95.iloc[0].strip("[]").split(";")]
                    a = float(q.auc.iloc[0])
                    ax.bar(pi + (si - 2.5) * w, a, w, color=colr, label=lab if pi == 0 else None)
                    ax.errorbar(pi + (si - 2.5) * w, a, yerr=[[a - lo], [hi - a]], color="#333", lw=0.8, capsize=1.5)
            ax.axhline(0.5, color="#999", lw=0.8, ls="--")
            ax.set_xticks(range(len(pops)))
            labs = []
            for pop, lab in pops:
                q = r[(r.score == "base_attempt") & (r.population == pop)]
                labs.append(f"{lab}\n({int(q.n_refus.iloc[0])} refus / {int(q.n.iloc[0])})" if not q.empty else lab)
            ax.set_xticklabels(labs, fontsize=9)
            ax.set_ylim(0.3, 1.0)
            ax.set_title(f"{'Développé couché' if lift == 'bench' else 'Soulevé de terre'} — CV par "
                         f"{'athlète' if kind == 'athlete' else 'retransmission'}", fontsize=11)
            if j == 0:
                ax.set_ylabel("AUC (refus contre valides)")
            ax.spines[["top", "right"]].set_visible(False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"→ {out}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--lift", choices=list(DATASETS), required=True)
    f.add_argument("--workers", type=int, default=6)
    mo = sub.add_parser("moments")
    mo.add_argument("--lift", choices=list(DATASETS), required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--lift", choices=list(DATASETS), required=True)
    fg = sub.add_parser("figure")
    fg.add_argument("--out", type=Path, default=ROOT / "docs" / "figures" / "lift_auc.png")
    s = sub.add_parser("sheet")
    s.add_argument("--lift", choices=list(DATASETS), required=True)
    s.add_argument("--clips", nargs="+", required=True)
    s.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "features":
        build_features(a.lift, a.workers)
    elif a.cmd == "moments":
        export_moments(a.lift)
    elif a.cmd == "evaluate":
        evaluate(a.lift)
    elif a.cmd == "figure":
        figure(a.out)
    elif a.cmd == "sheet":
        sheet(a.lift, a.clips, a.out or FRAMES / f"sheet_{a.lift}.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
