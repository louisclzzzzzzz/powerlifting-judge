"""Étape 4 — Détection des verdicts (lumières + cartons) dans l'incrustation vidéo.

L'incrustation est un petit cadre noir, en bas à droite, avec 3 disques (un par arbitre :
blanc = valide, rouge = refus) et, sous chaque disque refusé, un petit point dont la
couleur indique le carton de motif (rouge / bleu / jaune). Le panneau n'apparaît
qu'après l'essai.

Sous-commandes :

  calibrate  Localise automatiquement le panneau sur quelques timestamps où il est visible,
             écrit la géométrie dans configs/overlay_roi.yaml (validated: false) et
             sauvegarde des images de debug dans data/frames/calibration/.

  scan       Parcourt la vidéo (~2 fps) en ne décodant que la ROI, détecte chaque
             apparition du panneau (front montant), classe lumières et cartons, et écrit
             data/annotations/verdicts_detected.csv + une vignette par détection dans
             data/frames/verdicts/.

Usage :
    python -m src.detect_verdicts calibrate --at 960.5 962 1021 1023
    python -m src.detect_verdicts scan --start 780 --end 3600
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT / "data" / "raw" / "CNDv4MzYW7c.mp4"
DEFAULT_CFG = ROOT / "configs" / "overlay_roi.yaml"

# Zone de recherche pour la calibration automatique (quart inférieur droit, 1280x720).
SEARCH_FRAC = (0.75, 0.80, 1.0, 1.0)  # x0, y0, x1, y1 en fraction de l'image


# =========================================================================== géométrie

def _components(mask: np.ndarray, min_area: int) -> list[dict]:
    n, _, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [
        {"x": int(s[0]), "y": int(s[1]), "w": int(s[2]), "h": int(s[3]), "area": int(s[4]),
         "cx": float(c[0]), "cy": float(c[1])}
        for s, c in zip(st[1:], cen[1:]) if s[4] >= min_area
    ]


def locate_panel(frame: np.ndarray) -> dict | None:
    """Trouve le panneau (rectangle sombre contenant 3 disques clairs alignés)."""
    H, W = frame.shape[:2]
    x0, y0 = int(SEARCH_FRAC[0] * W), int(SEARCH_FRAC[1] * H)
    region = frame[y0:, x0:]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    candidates = sorted(_components(gray < 40, 500), key=lambda c: -c["area"])
    for c in candidates:
        px, py, pw, ph = c["x"], c["y"], c["w"], c["h"]
        if not (1.8 < pw / ph < 6):  # > 3.5 possible si le décor sombre touche le panneau
            continue
        inner = region[py:py + ph, px:px + pw]
        blobs = [b for b in _components(inner.max(axis=2) > 170, 150)
                 if 0.8 < b["w"] / b["h"] < 1.25]
        if len(blobs) != 3:
            continue
        blobs.sort(key=lambda b: b["cx"])
        if np.ptp([b["cy"] for b in blobs]) > 3:
            continue
        # Bornes exactes du panneau : on part des disques et on suit le fond noir
        # (gauche/droite sur la ligne des centres, haut/bas entre les disques 1 et 2).
        dark = gray[py:py + ph, px:px + pw] < 40
        row = int(round(blobs[0]["cy"]))
        col = int(round((blobs[0]["cx"] + blobs[1]["cx"]) / 2))
        on = dark | (inner.max(axis=2) > 170)   # fond noir ou disque (les bords anti-aliasés sont tolérés)

        def walk(i: int, step: int, line: np.ndarray) -> int:
            def ahead(j):  # l'un des 3 pixels suivants est-il « panneau » ?
                idx = [j + step * d for d in (1, 2, 3) if 0 <= j + step * d < len(line)]
                return bool(idx) and bool(line[idx].any())
            while 0 <= i + step < len(line) and ahead(i):
                i += step
            return i

        left = walk(blobs[0]["x"], -1, on[row])
        right = walk(blobs[2]["x"] + blobs[2]["w"] - 1, +1, on[row])
        top = walk(row, -1, dark[:, col])
        bottom = walk(row, +1, dark[:, col])
        px, py, pw, ph = px + left, py + top, right - left + 1, bottom - top + 1
        inner = region[py:py + ph, px:px + pw]
        blobs = sorted([b for b in _components(inner.max(axis=2) > 170, 150)
                        if 0.8 < b["w"] / b["h"] < 1.25], key=lambda b: b["cx"])
        if len(blobs) != 3:
            continue
        lights = [[round(px + b["cx"] + x0, 1), round(py + b["cy"] + y0, 1)] for b in blobs]
        radius = round(float(np.mean([(b["w"] + b["h"]) / 4 for b in blobs])), 1)
        # Points de carton : petites taches saturées sous les disques, dans le panneau.
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        sat = (hsv[..., 1] > 100) & (hsv[..., 2] > 80)
        lower = np.zeros_like(sat)
        lower[int(blobs[0]["y"] + blobs[0]["h"]):, :] = True
        dots = [{"cx": round(px + d["cx"] + x0, 1), "cy": round(py + d["cy"] + y0, 1)}
                for d in _components(sat & lower, 6) if d["area"] < 80]
        return {"panel": [px + x0, py + y0, pw, ph], "lights": lights, "radius": radius, "dots": dots}
    return None


def build_config(found: list[tuple[float, dict]], video: Path) -> dict:
    """Agrège plusieurs localisations (médiane) en une configuration ROI."""
    panels = np.array([f["panel"] for _, f in found])
    lights = np.array([f["lights"] for _, f in found])
    radius = float(np.median([f["radius"] for _, f in found]))
    panel = [int(v) for v in np.median(panels, axis=0)]
    light_c = np.median(lights, axis=0)
    # Points de carton : on ne fixe que la bande horizontale où ils apparaissent. Leur
    # position en x varie selon la couleur (observé : rouge à gauche du disque, jaune à
    # droite), donc toute la bande est lue et chaque tache est rattachée au disque le plus proche.
    dots = [(d, f["lights"]) for _, f in found for d in f["dots"]]
    if not dots:
        raise SystemExit("Aucun point de carton vu : ajoute un timestamp avec au moins une lumière rouge.")
    dot_y = float(np.median([d["cy"] for d, _ in dots]))
    dx_obs = sorted(round(d["cx"] - min(ls, key=lambda l: abs(d["cx"] - l[0]))[0], 1) for d, ls in dots)
    spacing = float(np.mean(np.diff(light_c[:, 0])))
    margin = 6
    crop = [panel[0] - margin, panel[1] - margin, panel[2] + 2 * margin, panel[3] + 2 * margin]
    crop[2] += crop[2] % 2  # largeur/hauteur paires pour ffmpeg
    crop[3] += crop[3] % 2
    return {
        "video_id": video.stem,
        "frame_size": [1280, 720],
        "panel_xywh": panel,
        "crop_xywh": crop,
        "lights_center_xy": [[round(float(x), 1), round(float(y), 1)] for x, y in light_c],
        "light_radius_px": round(radius, 1),
        "card_band": {"y": round(dot_y, 1), "half_h": 4},
        "card_dot_dx_observed": dx_obs,
        # Emplacements des points sous chaque disque (dx en px par rapport au centre), mesurés
        # sur le scan exploratoire de toute la vidéo : rouge à gauche, bleu au centre, jaune à droite.
        # Mis à l'échelle par l'écartement des disques (35.3 px à Chemnitz 2025) pour les
        # retransmissions où le même panneau est affiché plus petit ou plus grand.
        "card_slots_dx": {k: round(v * spacing / 35.3, 1) for k, v in
                          {"red": -10.5, "blue": 1.0, "yellow": 12.5}.items()},
        "thresholds": {
            "panel_dark_v": 60,          # V max d'un pixel « noir » du fond du panneau
            "panel_dark_frac": 0.80,     # fraction mini de fond noir pour dire « panneau visible »
            "light_bright_v": 170,       # V mini d'une lumière allumée
            "white_max_sat": 70,         # S max d'une lumière blanche
            "red_min_sat": 120,          # S min d'une lumière rouge
            "dot_min_sat": 90,           # pixels du point : S et V minimum
            "dot_min_v": 70,
            "dot_min_pixels": 12,        # vrais points : 15-37 px ; débordement chroma du disque rouge : < 5 px
            "slot_tol_px": 3.5,          # écart max entre la position d'un point et l'emplacement de sa couleur
        },
        # Teintes OpenCV (0-179 ; borne 180 car la moyenne circulaire peut valoir 179.x).
        # Bornes larges, à resserrer après validation.
        "card_hues": {"red": [[0, 12], [165, 180]], "yellow": [[18, 40]], "blue": [[95, 135]]},
        "calibration": {
            "timestamps_s": [t for t, _ in found],
            "n_dot_samples": len(dots),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "validated": False,
    }


# =========================================================================== classification

@dataclass
class Reading:
    present: bool
    lights: str               # ex. "WRW" ; '?' = indéterminé
    cards: tuple = ()         # un jeton par arbitre : '-' (aucun point), 'R'/'B'/'Y', '?' ou '(RY)' si plusieurs
    card_dx: tuple = ()       # décalage x (px) de chaque point par rapport au centre du disque
    dark_frac: float = 0.0


def fmt_cards(tokens) -> str:
    return "".join(tokens)


def _disk_mask(shape, cx, cy, r) -> np.ndarray:
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2


class Classifier:
    """Lit le panneau dans une image recadrée sur `crop_xywh`."""

    def __init__(self, cfg: dict):
        self.cfg, self.th = cfg, cfg["thresholds"]
        cx0, cy0, cw, ch = cfg["crop_xywh"]
        shape = (ch, cw)
        px, py, pw, ph = cfg["panel_xywh"]
        r = cfg["light_radius_px"]
        self.light_x = [x - cx0 for x, _ in cfg["lights_center_xy"]]
        self.light_masks = [_disk_mask(shape, x - cx0, y - cy0, r * 0.65) for x, y in cfg["lights_center_xy"]]
        band_y, hh = cfg["card_band"]["y"] - cy0, cfg["card_band"]["half_h"]
        self.band = (int(round(band_y - hh)), int(round(band_y + hh)) + 1, px - cx0 + 1, px - cx0 + pw - 1)
        bg = np.zeros(shape, bool)
        bg[py - cy0 + 2:py - cy0 + ph - 2, px - cx0 + 2:px - cx0 + pw - 2] = True
        for x, y in cfg["lights_center_xy"]:
            bg &= ~_disk_mask(shape, x - cx0, y - cy0, r + 3)
        y0, y1, x0, x1 = self.band
        y1 = min(y1, py - cy0 + ph - 2)  # ne jamais lire le bord du panneau ni le décor
        self.band = (y0, y1, x0, x1)
        bg[y0:y1, x0:x1] = False
        self.bg_mask = bg
        # Pixels de la bande hors des disques (le bas d'un disque rouge touche les points).
        keep = np.ones(shape, bool)
        for x, y in cfg["lights_center_xy"]:
            keep &= ~_disk_mask(shape, x - cx0, y - cy0, r + 1.5)
        self.band_keep = keep[y0:y1, x0:x1]
        self.hues = cfg["card_hues"]
        self.slots = cfg["card_slots_dx"]

    def _light(self, hsv: np.ndarray, bgr: np.ndarray, m: np.ndarray) -> str:
        s, v = np.median(hsv[..., 1][m]), np.median(hsv[..., 2][m])
        b, g, r = (np.median(bgr[..., i][m]) for i in range(3))
        if v < self.th["light_bright_v"]:
            return "?"
        if s <= self.th["white_max_sat"]:
            return "W"
        if s >= self.th["red_min_sat"] and r > 1.8 * max(g, b):
            return "R"
        return "?"

    def _hue_name(self, hues: np.ndarray) -> str:
        # Moyenne circulaire (le rouge est à cheval sur 0/179).
        ang = hues.astype(float) * 2 * np.pi / 180
        hue = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180
        for name, ranges in self.hues.items():
            if any(lo <= hue <= hi for lo, hi in ranges):
                return name[0].upper()
        return "?"

    def _cards(self, hsv: np.ndarray) -> tuple[tuple, tuple]:
        y0, y1, x0, x1 = self.band
        band = hsv[y0:y1, x0:x1]
        sat = (band[..., 1] >= self.th["dot_min_sat"]) & (band[..., 2] >= self.th["dot_min_v"]) & self.band_keep
        n, lab, st, cen = cv2.connectedComponentsWithStats(sat.astype(np.uint8))
        per_ref: list[list[tuple[float, str]]] = [[], [], []]
        for j in range(1, n):
            if st[j, 4] < self.th["dot_min_pixels"]:
                continue
            cx = cen[j][0] + x0
            k = int(np.argmin([abs(cx - lx) for lx in self.light_x]))
            dx = cx - self.light_x[k]
            # Option `dot_max_abs_dx` (Commonwealth 2026, sans panneau noir) : un point coloré loin
            # du centre du disque vient du décor, pas d'un carton. Absente = comportement d'avant.
            if abs(dx) > self.th.get("dot_max_abs_dx", np.inf):
                continue
            color = self._hue_name(band[..., 0][lab == j])
            # Contrôle croisé couleur ↔ emplacement : en cas de désaccord, on ne tranche pas.
            # Si tous les emplacements sont identiques (carton centré, Malaga 2025), seule la
            # position est contrôlée : la couleur décide.
            if len(set(self.slots.values())) == 1:
                slot = next(iter(self.slots))
                mismatch = False
            else:
                slot = min(self.slots, key=lambda c: abs(dx - self.slots[c]))
                mismatch = slot[0].upper() != color
            if color != "?" and (mismatch or abs(dx - self.slots[slot]) > self.th["slot_tol_px"]):
                color = "?"
            per_ref[k].append((dx, color))
        tokens, dxs = [], []
        for dots in per_ref:
            dots.sort()
            colors = "".join(c for _, c in dots)
            tokens.append("-" if not colors else colors if len(colors) == 1 else f"({colors})")
            dxs.append(",".join(f"{dx:+.0f}" for dx, _ in dots) or "-")
        return tuple(tokens), tuple(dxs)

    def read(self, crop_bgr: np.ndarray) -> Reading:
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        dark_frac = float((hsv[..., 2][self.bg_mask] < self.th["panel_dark_v"]).mean())
        lights = "".join(self._light(hsv, crop_bgr, m) for m in self.light_masks)
        present = dark_frac >= self.th["panel_dark_frac"] and "?" not in lights
        cards, dxs = self._cards(hsv) if present else ((), ())
        return Reading(present, lights, cards, dxs, round(dark_frac, 3))


# =========================================================================== lecture vidéo

def iter_crops(video: Path, crop: list[int], start: float, end: float | None, fps: float):
    """Décode uniquement la ROI via ffmpeg ; renvoie (t, image BGR)."""
    x, y, w, h = crop
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(video)]
    if end is not None:
        cmd += ["-t", f"{end - start:.3f}"]
    cmd += ["-vf", f"fps={fps},crop={w}:{h}:{x}:{y}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size, i = w * h * 3, 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield start + i / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        finished = proc.poll() is not None
        if not finished:      # arrêt anticipé (ex. affinage) : on coupe ffmpeg sans bruit
            proc.kill()
        proc.stdout.close()
        err = proc.stderr.read().decode(errors="replace").strip()
        proc.stderr.close()
        proc.wait()
        if finished and proc.returncode != 0:
            print(f"[ffmpeg] {err}", file=sys.stderr)


def grab(video: Path, t: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Lecture impossible à t={t}s")
    return frame


def fmt_t(t: float) -> str:
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


class BadgeClassifier:
    """Variante pour les retransmissions où le verdict est un badge (Reno 2026, Masters) :
    3 grands disques (blanc + coche = valide, rouge + croix = refus) au-dessus d'une barre
    verte « GOOD LIFT » ou rouge « NO LIFT » puis le motif (« NOT DEEP ENOUGH »…).
    Pas de cartons : le motif est lu en clair dans la barre (voir `badge_texts`).
    Même interface que `Classifier` (config `kind: badge`)."""

    def __init__(self, cfg: dict):
        self.cfg, self.th = cfg, cfg["thresholds"]
        cx0, cy0, cw, ch = cfg["crop_xywh"]
        r = cfg["light_radius_px"]
        self.masks = [_disk_mask((ch, cw), x - cx0, y - cy0, r * 0.8) for x, y in cfg["lights_center_xy"]]
        bx0, by0, bx1, by1 = cfg["bar_xyxy"]
        self.bar = (by0 - cy0, by1 - cy0, bx0 - cx0, bx1 - cx0)

    def _red(self, hsv):
        h = hsv[..., 0]
        return ((h <= 10) | (h >= 170)) & (hsv[..., 1] >= self.th["red_min_sat"]) & (hsv[..., 2] >= self.th["red_min_v"])

    def _bar(self, hsv) -> tuple[str, float]:
        y0, y1, x0, x1 = self.bar
        b = hsv[y0:y1, x0:x1]
        green = ((b[..., 0] >= 55) & (b[..., 0] <= 95) & (b[..., 1] >= 150) & (b[..., 2] >= 90)).mean()
        red = self._red(b).mean()
        # Après « NO LIFT », la barre affiche le motif dans la couleur du carton : rouge
        # (« NOT DEEP ENOUGH »), jaune (« YELLOW CARD ») ou bleue (« BLUE CARD »).
        yellow = ((b[..., 0] >= 18) & (b[..., 0] <= 35) & (b[..., 1] >= 150) & (b[..., 2] >= 150)).mean()
        blue = ((b[..., 0] >= 95) & (b[..., 0] <= 125) & (b[..., 1] >= 150) & (b[..., 2] >= 150)).mean()
        if green >= self.th["bar_min_frac"]:
            return "good", float(green)
        for frac in (red, yellow, blue):
            if frac >= self.th["bar_min_frac"]:
                return "no_lift", float(frac)
        return "", float(max(green, red, yellow, blue))

    def read(self, crop_bgr: np.ndarray) -> Reading:
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        white = (hsv[..., 1] <= self.th["white_max_sat"]) & (hsv[..., 2] >= self.th["white_min_v"])
        red = self._red(hsv)
        lights = ""
        for m in self.masks:
            lights += ("W" if white[m].mean() >= self.th["disk_min_frac"] else
                       "R" if red[m].mean() >= self.th["disk_min_frac"] else "?")
        bar, frac = self._bar(hsv)
        present = "?" not in lights and bar != ""
        return Reading(present, lights, ("", "", "") if present else (), ("-", "-", "-") if present else (), round(frac, 3))

    def bar_image(self, crop_bgr: np.ndarray) -> np.ndarray:
        y0, y1, x0, x1 = self.bar
        return crop_bgr[y0:y1, x0:x1]


class FloatingClassifier(Classifier):
    """Variante sans panneau noir (config `kind: floating`, Commonwealth 2026) : 3 disques posés
    directement sur l'image (sol clair derrière), blancs ou rouges, et sous chaque disque rouge une
    petite pastille sombre avec un point de la couleur du carton. Hors verdict, seuls 3 contours pâles
    restent à l'écran.

    Présence = les 3 disques sont pleins : blanc très lumineux, peu saturé et uniforme (le sol clair
    est plus sombre et texturé), ou rouge saturé. Les cartons se lisent comme dans `Classifier`
    (bande `card_band`, points saturés hors des disques). `dark_frac` contient ici l'écart-type
    maximal de V dans les disques (contrôle d'uniformité)."""

    def _light(self, hsv: np.ndarray, bgr: np.ndarray, m: np.ndarray) -> str:
        s, v = np.median(hsv[..., 1][m]), np.median(hsv[..., 2][m])
        b, g, r = (np.median(bgr[..., i][m]) for i in range(3))
        if float(hsv[..., 2][m].std()) > self.th["max_v_std"]:
            return "?"
        if v >= self.th["white_min_v"] and s <= self.th["white_max_sat"]:
            return "W"
        if v >= self.th["red_min_v"] and s >= self.th["red_min_sat"] and r > 1.8 * max(g, b):
            return "R"
        return "?"

    def _cards(self, hsv: np.ndarray) -> tuple[tuple, tuple]:
        # Un arbitre peut montrer 2 cartons côte à côte (bleu + jaune, vu à 2476 s) : leurs points
        # se touchent, et touchent le bord rouge du disque. On cherche donc les points couleur par
        # couleur, puis on ne garde que ceux proches du centre du disque (`dot_max_abs_dx`).
        y0, y1, x0, x1 = self.band
        band = hsv[y0:y1, x0:x1]
        sat = (band[..., 1] >= self.th["dot_min_sat"]) & (band[..., 2] >= self.th["dot_min_v"]) & self.band_keep
        h = band[..., 0]
        per_ref: list[list[tuple[float, str]]] = [[], [], []]
        for name, ranges in self.hues.items():
            m = sat & np.any([(h >= lo) & (h <= hi) for lo, hi in ranges], axis=0)
            n, _, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            for j in range(1, n):
                if st[j, 4] < self.th["dot_min_pixels"]:
                    continue
                cx = cen[j][0] + x0
                k = int(np.argmin([abs(cx - lx) for lx in self.light_x]))
                dx = cx - self.light_x[k]
                if abs(dx) <= self.th["dot_max_abs_dx"]:
                    per_ref[k].append((dx, name[0].upper()))
        tokens, dxs = [], []
        for dots in per_ref:
            dots.sort()
            colors = "".join(c for _, c in dots)
            tokens.append("-" if not colors else colors if len(colors) == 1 else f"({colors})")
            dxs.append(",".join(f"{dx:+.0f}" for dx, _ in dots) or "-")
        return tuple(tokens), tuple(dxs)

    def read(self, crop_bgr: np.ndarray) -> Reading:
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        lights = "".join(self._light(hsv, crop_bgr, m) for m in self.light_masks)
        spread = max(float(hsv[..., 2][m].std()) for m in self.light_masks)
        present = "?" not in lights
        cards, dxs = self._cards(hsv) if present else ((), ())
        return Reading(present, lights, cards, dxs, round(spread, 1))


def make_classifier(cfg: dict):
    kind = cfg.get("kind")
    if kind == "badge":
        return BadgeClassifier(cfg)
    if kind == "floating":
        return FloatingClassifier(cfg)
    return Classifier(cfg)


def badge_texts(video: Path, cfg: dict, clf: "BadgeClassifier", t0: float, t1: float) -> str:
    """Lit le texte de la barre du badge (« GOOD LIFT », « NO LIFT », puis le motif) sur
    toute l'apparition ; renvoie les textes distincts, dans l'ordre, séparés par « / »."""
    import difflib
    from src.read_banners import tesseract  # import local : read_banners importe ce module
    seen: dict[str, int] = {}
    for _, crop in iter_crops(video, cfg["crop_xywh"], t0, t1 + 0.5, fps=2):
        bar = clf.bar_image(crop)
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        # Barre jaune : texte sombre sur fond clair → seuil d'Otsu ; sinon texte blanc.
        yellow = ((hsv[..., 0] >= 18) & (hsv[..., 0] <= 35) & (hsv[..., 1] >= 150)).mean() > 0.4
        txt = tesseract(bar, "otsu" if yellow else "white", psm=7,
                        whitelist="ABCDEFGHIJKLMNOPQRSTUVWXYZ ").strip()
        txt = " ".join(w for w in txt.split() if len(w) >= 2)
        if len(txt) < 5:
            continue
        # Les variantes d'OCR d'un même texte (« NOT OEEP ENOUGH ») sont ramenées à la plus proche
        # phrase connue, ou fusionnées avec une lecture déjà vue.
        known = cfg.get("badge_phrases", [])
        best = max(known, key=lambda k: difflib.SequenceMatcher(None, txt, k).ratio(), default=None)
        if best and difflib.SequenceMatcher(None, txt, best).ratio() >= 0.6:
            txt = best
        else:
            near = [k for k in seen if difflib.SequenceMatcher(None, txt, k).ratio() >= 0.75]
            txt = near[0] if near else txt
        seen[txt] = seen.get(txt, 0) + 1
    # Lectures isolées non reconnues : bruit d'OCR (transition) → écartées.
    return " / ".join(t for t, n in seen.items() if n >= 2 or t in cfg.get("badge_phrases", []))


# =========================================================================== debug

def zoom_annotated(crop: np.ndarray, cfg: dict, reading: Reading | None, label: str, k: int = 6) -> np.ndarray:
    cx0, cy0 = cfg["crop_xywh"][:2]
    img = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    px, py, pw, ph = cfg["panel_xywh"]
    cv2.rectangle(img, ((px - cx0) * k, (py - cy0) * k), ((px - cx0 + pw) * k, (py - cy0 + ph) * k), (0, 255, 0), 1)
    for (x, y) in cfg["lights_center_xy"]:
        cv2.circle(img, (int((x - cx0) * k), int((y - cy0) * k)), int(cfg["light_radius_px"] * 0.65 * k), (0, 200, 255), 1)
    if "card_band" in cfg:
        by, hh = cfg["card_band"]["y"] - cy0, cfg["card_band"]["half_h"]
        cv2.rectangle(img, ((px - cx0 + 1) * k, int((by - hh) * k)), ((px - cx0 + pw - 1) * k, int((by + hh + 1) * k)), (255, 0, 255), 1)
    text = label if reading is None else (f"{label}  lights={reading.lights} cards={fmt_cards(reading.cards) or '-'}"
                                          f" dx={'|'.join(reading.card_dx)} dark={reading.dark_frac}")
    bar = np.zeros((22, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return np.vstack([bar, img])


# =========================================================================== commandes

def cmd_calibrate(args) -> int:
    out_dir = ROOT / "data" / "frames" / "calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    found = []
    for t in args.at:
        frame = grab(args.video, t)
        loc = locate_panel(frame)
        print(f"t={fmt_t(t)} : {'panneau trouvé ' + json.dumps(loc) if loc else 'PAS de panneau'}")
        if loc:
            found.append((t, loc))
    if not found:
        raise SystemExit("Panneau introuvable sur tous les timestamps fournis.")
    cfg = build_config(found, args.video)

    clf = Classifier(cfg)
    x, y, w, h = cfg["crop_xywh"]
    tiles = []
    for t in args.at + (args.check or []):
        frame = grab(args.video, t)
        crop = frame[y:y + h, x:x + w]
        r = clf.read(crop)
        overview = frame.copy()
        cv2.rectangle(overview, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.imwrite(str(out_dir / f"overview_{t:07.1f}.jpg"), overview)
        tiles.append(zoom_annotated(crop, cfg, r, fmt_t(t)))
        print(f"  contrôle t={fmt_t(t)} → present={r.present} lights={r.lights} cards={fmt_cards(r.cards)} dx={'|'.join(r.card_dx)} dark={r.dark_frac}")
    cv2.imwrite(str(out_dir / "roi_zoom_grid.png"), np.vstack(tiles))

    header = ("# ROI du panneau de lumières — générée par `python -m src.detect_verdicts calibrate`.\n"
              "# Coordonnées en pixels dans l'image 1280x720. `validated` passe à true après revue manuelle.\n")
    args.config.write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print(f"→ {args.config} ; images : {out_dir.relative_to(ROOT)}/")
    return 0


def detect_events(readings: list[tuple[float, Reading]], min_frames: int, max_gap: int) -> list[list[tuple[float, Reading]]]:
    """Regroupe les lectures « panneau visible » en apparitions (tolère de petits trous)."""
    events, cur, gap = [], [], 0
    for t, r in readings:
        if r.present:
            cur.append((t, r)); gap = 0
        elif cur:
            gap += 1
            if gap > max_gap:
                events.append(cur); cur, gap = [], 0
    if cur:
        events.append(cur)
    return [e for e in events if len(e) >= min_frames]


def summarize(ev: list[tuple[float, Reading]]) -> dict:
    core = ev[1:-1] if len(ev) > 3 else ev  # ignore les frames de transition
    lights = Counter(r.lights for _, r in core)
    cards = Counter(r.cards for _, r in core)
    l_mode, l_n = lights.most_common(1)[0]
    c_mode, c_n = cards.most_common(1)[0]
    notes = []
    if len(lights) > 1:
        notes.append(f"lumières variables {dict(lights)}")
    if len(cards) > 1:
        notes.append("cartons variables " + str({fmt_cards(k): v for k, v in cards.items()}))
    dx_mode = Counter(r.card_dx for _, r in core if r.cards == c_mode).most_common(1)[0][0]
    # Cohérence : un point de carton seulement sous une lumière rouge.
    for i, (l, c) in enumerate(zip(l_mode, c_mode)):
        if c == "":       # badge sans cartons (Reno 2026) : rien à contrôler
            continue
        if l == "W" and c != "-":
            notes.append(f"arbitre {i + 1}: point '{c}' sous lumière blanche")
        if l == "R" and c == "-":
            notes.append(f"arbitre {i + 1}: lumière rouge sans point de carton détecté")
        if "?" in c:
            notes.append(f"arbitre {i + 1}: couleur de carton indéterminée")
        if c.startswith("("):
            notes.append(f"arbitre {i + 1}: plusieurs points {c}")
    n_red = l_mode.count("R")
    return {
        "t_onset": round(ev[0][0], 2), "t_offset": round(ev[-1][0], 2),
        "duration_s": round(ev[-1][0] - ev[0][0], 2), "n_frames": len(ev),
        "lights": l_mode, "lights_agreement": round(l_n / len(core), 2),
        "cards": fmt_cards(c_mode), "cards_agreement": round(c_n / len(core), 2),
        "card_dx": "|".join(dx_mode),
        "decision": "good" if n_red <= 1 else "no_lift",
        "notes": "; ".join(notes),
        "_mid": ev[len(ev) // 2][0],
    }


def refine_onset(video: Path, cfg: dict, clf: Classifier, t_coarse: float, step: float) -> float | None:
    """Affine le front montant à la frame près (30 fps).

    Le filtre `fps` de ffmpeg prend la frame source la plus proche : une lecture « à t »
    du scan grossier peut venir de t ± step/2. On cherche donc dans [t - step, t + step]
    (+ marge). Renvoie None si aucune frame visible n'est trouvée (cas signalé en note).
    """
    t0 = max(0.0, t_coarse - step - 0.1)
    for t, crop in iter_crops(video, cfg["crop_xywh"], t0, t_coarse + step + 0.1, fps=30):
        if clf.read(crop).present:
            return round(t, 3)
    return None


def cmd_scan(args) -> int:
    cfg = yaml.safe_load(args.config.read_text())
    if not cfg.get("validated"):
        print("[avertissement] ROI non validée (validated: false)", file=sys.stderr)
    clf = make_classifier(cfg)
    readings = []
    for t, crop in iter_crops(args.video, cfg["crop_xywh"], args.start, args.end, args.fps):
        readings.append((t, clf.read(crop)))
        if len(readings) % 1200 == 0:
            print(f"  … {fmt_t(t)}", file=sys.stderr)
    events = detect_events(readings, args.min_frames, args.max_gap)

    thumbs_dir = ROOT / "data" / "frames" / "verdicts" / args.video.stem
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, ev in enumerate(events, 1):
        s = summarize(ev)
        s["t_verdict"] = s["t_onset"]
        if args.refine:
            t_fine = refine_onset(args.video, cfg, clf, s["t_onset"], 1 / args.fps)
            if t_fine is None:
                s["notes"] = "; ".join(filter(None, [s["notes"], "affinage 30 fps échoué : t_verdict = scan grossier (±0,25 s)"]))
            else:
                s["t_verdict"] = t_fine
        if cfg.get("kind") == "badge":
            s["cards"], s["card_dx"] = "", ""
            s["badge_text"] = badge_texts(args.video, cfg, clf, s["t_onset"], s["t_offset"])
        mid = s.pop("_mid")
        x, y, w, h = cfg["crop_xywh"]
        crop = grab(args.video, mid)[y:y + h, x:x + w]
        thumb = thumbs_dir / f"verdict_{i:03d}_{s['t_verdict']:08.2f}.png"
        cv2.imwrite(str(thumb), zoom_annotated(crop, cfg, clf.read(crop), f"#{i} {fmt_t(s['t_verdict'])}", k=4))
        rows.append({"det_id": i, "t_verdict": s["t_verdict"], "t_verdict_hms": fmt_t(s["t_verdict"]),
                     **{k: v for k, v in s.items() if k != "t_verdict"},
                     "thumbnail": str(thumb.relative_to(ROOT))})

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    if args.dump_readings:
        pd.DataFrame([{"t": t, "present": r.present, "lights": r.lights, "cards": fmt_cards(r.cards),
                       "card_dx": "|".join(r.card_dx),
                       "dark_frac": r.dark_frac} for t, r in readings]).to_csv(args.dump_readings, index=False)
    print(f"{len(readings)} frames lues, {len(df)} apparitions → {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    p.add_argument("--config", type=Path, default=DEFAULT_CFG)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="localiser le panneau et écrire la ROI")
    c.add_argument("--at", type=float, nargs="+", required=True, help="timestamps (s) où le panneau est visible")
    c.add_argument("--check", type=float, nargs="*", help="timestamps supplémentaires à seulement classer")
    c.set_defaults(func=cmd_calibrate)

    s = sub.add_parser("scan", help="détecter les apparitions du panneau")
    s.add_argument("--start", type=float, default=0.0)
    s.add_argument("--end", type=float, default=None)
    s.add_argument("--fps", type=float, default=2.0)
    s.add_argument("--min-frames", type=int, default=2, help="nb mini de frames visibles pour valider une apparition")
    s.add_argument("--max-gap", type=int, default=1, help="trou toléré (en frames) dans une apparition")
    s.add_argument("--no-refine", dest="refine", action="store_false", help="ne pas affiner le front à 30 fps")
    s.add_argument("--out", type=Path, default=ROOT / "data" / "annotations" / "verdicts_detected.csv")
    s.add_argument("--dump-readings", type=Path, help="CSV optionnel de toutes les lectures frame par frame")
    s.set_defaults(func=cmd_scan)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
