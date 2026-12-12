"""Étape 6a, variante « tableau des scores » (retransmission IPF World Masters 2026, Reno).

Cette retransmission n'a pas de bandeau d'athlète en bas d'écran : une colonne à gauche liste
le classement, et l'athlète appelée est surlignée (ligne blanche, prénom + nom), avec juste
en dessous la ligne de ses essais :

    [1 🇲🇽 MARICELA CORTEZ 147.5]      <- ligne blanche : athlète en cours
    [147.5 vert][152.5 bleu][     ]     <- case verte = valide, chiffres rouges sur case sombre =
                                           refusé, case bleue = essai en cours, sombre vide = à venir

Pour chaque verdict détecté, on lit les frames des ~45 s qui précèdent et on vote, comme
src/read_banners.py, en produisant le même banners_ocr.csv (colonnes utilisées par
src/align.py : name, name_variants, ocr_attempt, ocr_load, slotN_state). Le pays n'est
affiché que par un drapeau : la colonne country reste vide (align l'ignore alors).

Usage :
    python -m src.read_scoreboard --video data/raw/9ukzMorOT9g.mp4 \
        --config configs/broadcasts/reno2026/scoreboard.yaml \
        --verdicts .../verdicts_detected.csv --out .../banners_ocr.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from src.detect_verdicts import ROOT, fmt_t, iter_crops
from src.read_banners import parse_load, tesseract, vote


class BoardReader:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.crop = cfg["column_xywh"]           # colonne du tableau (coordonnées image)
        self.th = cfg["thresholds"]

    def _row(self, hsv: np.ndarray) -> tuple[int, int] | None:
        """Ligne surlignée : la plus haute bande de lignes majoritairement blanches."""
        x0, x1 = self.cfg["row_white_x"]
        white = ((hsv[:, x0:x1, 1] < 40) & (hsv[:, x0:x1, 2] > 200)).mean(1) > self.th["row_white_frac"]
        rows = np.where(white)[0]
        if not len(rows):
            return None
        runs = np.split(rows, np.where(np.diff(rows) > 3)[0] + 1)
        runs = [r for r in runs if self.th["row_h"][0] <= r[-1] - r[0] + 1 <= self.th["row_h"][1]]
        if len(runs) != 1:
            return None
        return int(runs[0][0]), int(runs[0][-1])

    def _box_state(self, hsv: np.ndarray) -> str:
        # Essai refusé : chiffres ROUGES sur case sombre (pas de case rouge pleine).
        red_txt = (((hsv[..., 0] <= 10) | (hsv[..., 0] >= 170)) & (hsv[..., 1] >= 120) & (hsv[..., 2] >= 120)).mean()
        if red_txt >= self.th["red_text_frac"]:
            return "no_lift"
        h, s, v = (float(np.median(hsv[..., i][hsv[..., 2] < 200])) if (hsv[..., 2] < 200).any() else 0.0
                   for i in range(3))
        if v < self.th["empty_max_v"]:
            return "empty"
        if s >= 120 and 55 <= h <= 95:
            return "good"
        if s >= 120 and (h <= 10 or h >= 170):
            return "no_lift"
        if s >= 120 and 95 < h <= 120:
            return "current"
        return "?"

    def read(self, img: np.ndarray) -> dict | None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        row = self._row(hsv)
        if row is None:
            return None
        y0, y1 = row
        bh = self.cfg["box_h"]
        if y1 + 2 + bh > img.shape[0]:
            return None                     # ligne des essais hors du cadre
        nx0, nx1 = self.cfg["name_x"]
        name = tesseract(img[max(0, y0 - 1):y1 + 2, nx0:nx1], "otsu", psm=7,
                         whitelist="ABCDEFGHIJKLMNOPQRSTUVWXYZÀÁÂÄÇÈÉÊËÍÎÏÑÓÔÖÚÜ- ").strip()
        out = {"country": "", "rank": "", "best_load": None, "name": name}
        for k, (bx0, bx1) in enumerate(self.cfg["boxes_x"], 1):
            box = img[y1 + 3:y1 + 2 + bh, bx0:bx1]
            st = self._box_state(cv2.cvtColor(box, cv2.COLOR_BGR2HSV))
            mode = "otsu" if st == "no_lift" else "white"     # texte rouge : seuil d'Otsu
            load = parse_load(tesseract(box, mode, psm=7, whitelist="0123456789.")) if st in ("good", "no_lift", "current") else None
            out[f"slot{k}_state"], out[f"slot{k}_load"] = st, load
        return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--verdicts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--window", type=float, default=45.0, help="durée lue avant chaque verdict (s)")
    p.add_argument("--fps", type=float, default=1.0)
    a = p.parse_args(argv)

    cfg = yaml.safe_load(a.config.read_text())
    reader = BoardReader(cfg)
    x, y, w, h = reader.crop
    det = pd.read_csv(a.verdicts)
    rows = []
    prev_t = 0.0
    for d in det.itertuples():
        t0 = max(prev_t + 2.0, d.t_verdict - a.window)   # ne pas relire le verdict précédent
        prev_t = d.t_verdict
        reads, ts = [], []
        for t, img in iter_crops(a.video, [x, y, w, h], t0, d.t_verdict - 1.0, a.fps):
            r = reader.read(img)
            # On ne garde que les frames où un essai est « en cours » (avant le verdict).
            if r and any(r[f"slot{k}_state"] == "current" for k in (1, 2, 3)):
                reads.append(r); ts.append(t)
        reads, ts = reads[-cfg.get("frames_per_banner", 8):], ts[-cfg.get("frames_per_banner", 8):]
        base = {"det_id": d.det_id, "t_verdict": d.t_verdict, "t_verdict_hms": fmt_t(d.t_verdict)}
        if not reads:
            rows.append({**base, "banner_found": False, "notes": "tableau : aucune ligne surlignée avec essai en cours"})
            continue
        res, notes = vote(reads)
        rows.append({**base, "banner_found": True, "banner_t_start": round(ts[0], 2), "banner_t_end": round(ts[-1], 2),
                     "banner_score": None, "n_frames_ocr": len(reads), **res, "notes": "; ".join(notes)})
        print(f"#{d.det_id} {fmt_t(d.t_verdict)} {res['name']!r} essai {res['ocr_attempt']} @ {res['ocr_load']} "
              f"[{res['slot1_state']},{res['slot2_state']},{res['slot3_state']}]", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"→ {a.out} ({sum(r['banner_found'] for r in rows)}/{len(rows)} lus)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
