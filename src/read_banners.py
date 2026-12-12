"""Étape 6a — Lecture du bandeau d'athlète (OCR), en repli pour l'alignement.

L'alignement par la seule séquence des verdicts (good/no lift) ne suffit pas sur cette vidéo :
aucun sous-groupe d'athlètes OPL ne reproduit la séquence détectée (voir README, étape 6).
On lit donc, avant chaque verdict détecté, le bandeau affiché à l'appel de l'athlète :
pays, nom, charges des 3 essais avec leur état (vert / rouge / en cours / vide).

Pour chaque verdict n° i, on cherche le bandeau entre le verdict i-1 et le verdict i. On garde
la dernière apparition, et on OCRise plusieurs frames, avec un vote. Tesseract est appelé en
ligne de commande, sans dépendance Python en plus.

Usage :
    python -m src.read_banners                    # utilise verdicts_detected.csv
    python -m src.read_banners --only 15 51       # quelques détections, pour le debug
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from src.detect_verdicts import DEFAULT_VIDEO, ROOT, fmt_t, grab, iter_crops

DEFAULT_CFG = ROOT / "configs" / "lower_third.yaml"
DEFAULT_VERDICTS = ROOT / "data" / "annotations" / "verdicts_detected.csv"
DEFAULT_OUT = ROOT / "data" / "annotations" / "banners_ocr.csv"
FRAMES_DIR = ROOT / "data" / "frames" / "banners"
LOAD_RE = re.compile(r"^\d{2,3}(\.\d)?$")


# --------------------------------------------------------------------------- OCR

def _binarize(img: np.ndarray, mode: str) -> np.ndarray:
    """Texte noir sur fond blanc, agrandi ×4 pour tesseract."""
    big = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    if mode == "white":     # texte blanc sur fond bleu translucide / noir / vert / rouge
        hsv = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
        mask = (hsv[..., 1] < 70) & (hsv[..., 2] > 160)
        out = np.where(mask, 0, 255).astype(np.uint8)
    else:                   # « otsu » : texte sombre sur case jaune
        g = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        _, out = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if out.mean() < 128:
            out = 255 - out
    return cv2.copyMakeBorder(out, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)


def tesseract(img: np.ndarray, mode: str = "white", psm: int = 7, whitelist: str | None = None) -> str:
    ok, png = cv2.imencode(".png", _binarize(img, mode))
    cmd = ["tesseract", "stdin", "stdout", "--psm", str(psm)]
    if whitelist:
        cmd += ["-c", f"tessedit_char_whitelist={whitelist}"]
    res = subprocess.run(cmd, input=png.tobytes(), capture_output=True)
    return res.stdout.decode(errors="replace").strip()


def parse_load(text: str) -> float | None:
    t = text.replace(",", ".").replace(" ", "")
    if LOAD_RE.match(t):
        x = float(t)
        return x if 20 <= x <= 500 else None
    return None


# --------------------------------------------------------------------------- lecture d'une frame

class BannerReader:
    def __init__(self, cfg: dict, video: Path):
        self.cfg = cfg
        a = cfg["anchor"]
        # Le gabarit d'ancrage peut venir d'une autre vidéo de la même retransmission
        # (`template_video`, chemin relatif à la racine) : la bande est identique d'une session à l'autre.
        tpl_video = ROOT / a["template_video"] if a.get("template_video") else video
        ref = grab(tpl_video, a["ref_time"])
        x0, y0, x1, y1 = a["rect_xyxy"]
        self.tpl = cv2.cvtColor(ref[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        self.search = a["search_xyxy"]
        self.match_min = a["match_min"]
        self.sc = cfg["slot_colors"]

    @property
    def crop(self) -> list[int]:
        x0, y0, x1, y1 = self.search
        return [x0, y0, x1 - x0, y1 - y0]

    def locate(self, region: np.ndarray) -> tuple[float, tuple[int, int]]:
        g = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        r = cv2.matchTemplate(g, self.tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        return float(mx), loc            # loc relatif à la zone de recherche

    def fits(self, loc, shape) -> bool:
        """Tous les champs tiennent dans la zone de recherche, pour cette position d'ancre."""
        ax, ay = loc
        h, w = shape[:2]
        return all(ax + x0 >= 0 and ay + y0 >= 0 and ax + x1 <= w and ay + y1 <= h
                   for x0, y0, x1, y1 in self.cfg["fields"].values())

    def field(self, region: np.ndarray, loc, name: str) -> np.ndarray:
        x0, y0, x1, y1 = self.cfg["fields"][name]
        ax, ay = loc
        return region[max(ay + y0, 0): ay + y1, max(ax + x0, 0): ax + x1]

    def _hue_in(self, h: float, rng) -> bool:
        rngs = rng if isinstance(rng[0], list) else [rng]
        return any(lo <= h <= hi for lo, hi in rngs)

    def slot_state(self, img: np.ndarray) -> str:
        """good / no_lift / current / empty / best / ?"""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # V minimal : sur fond quasi noir, la saturation HSV est instable (ex. (5,0,0) → S=255)
        sat = (hsv[..., 1] >= self.sc["min_sat"]) & (hsv[..., 2] >= self.sc["min_val"])
        # Fond coloré du bandeau (ex. bleu à Velika Gorica 2024) : ses pixels ne comptent pas
        # comme couleur de case. Option absente = comportement d'avant (Malaga, Chemnitz…).
        bg = self.sc.get("background_hue")
        if bg:
            h = hsv[..., 0]
            for lo, hi in (bg if isinstance(bg[0], list) else [bg]):
                sat &= ~((h >= lo) & (h <= hi))
        white = (hsv[..., 1] < 70) & (hsv[..., 2] > 160)
        if sat.mean() >= self.sc["min_colored_frac"]:
            # médiane avec décalage de 20 : le rouge (0-10 et 165-179) ne se coupe plus en deux
            hue = float((np.median((hsv[..., 0][sat].astype(int) + 20) % 180) - 20) % 180)
            # `current` (option) : essai en cours écrit en couleur (jaune au Commonwealth 2026)
            # au lieu de blanc. Les clés absentes sont ignorées.
            for state in ("good", "no_lift", "best", "current"):
                if state in self.sc and self._hue_in(hue, self.sc[state]):
                    return state
            return "?"
        return "current" if white.mean() >= self.sc["min_text_frac"] else "empty"

    def read(self, region: np.ndarray, loc) -> dict:
        out = {"rank": tesseract(self.field(region, loc, "rank")),
               "country": re.sub(r"[^A-Z]", "", tesseract(self.field(region, loc, "country"),
                                                         whitelist="ABCDEFGHIJKLMNOPQRSTUVWXYZ")),
               "name": " ".join(tesseract(self.field(region, loc, "name"), psm=6).split())}
        for k in (1, 2, 3):
            img = self.field(region, loc, f"slot{k}")
            state = self.slot_state(img)
            # `slot_ocr_mode: otsu` (option) : charges écrites en couleur sur fond sombre
            # (Commonwealth 2026) ; par défaut, texte blanc.
            txt = "" if state == "empty" else tesseract(img, mode=self.cfg.get("slot_ocr_mode", "white"),
                                                         whitelist="0123456789.")
            out[f"slot{k}_state"], out[f"slot{k}_load"] = state, parse_load(txt)
        best = self.field(region, loc, "best")
        out["best_load"] = parse_load(tesseract(best, mode="otsu", whitelist="0123456789."))
        return out


# --------------------------------------------------------------------------- vote

def _mode(values, default=None):
    vals = [v for v in values if v not in (None, "", "?")]
    if not vals:
        return default, 0.0
    v, n = Counter(vals).most_common(1)[0]
    return v, n / len(values)


def vote(reads: list[dict]) -> tuple[dict, list[str]]:
    notes = []
    res = {}
    for key in ("country", "rank", "best_load"):
        res[key], _ = _mode([r[key] for r in reads], "")
    names = [r["name"] for r in reads if r["name"]]
    res["name"], _ = _mode(names, "")
    res["name_variants"] = " ¦ ".join(sorted(set(names)))
    for k in (1, 2, 3):
        st, agr = _mode([r[f"slot{k}_state"] for r in reads], "?")
        res[f"slot{k}_state"] = st
        ld, _ = _mode([r[f"slot{k}_load"] for r in reads if r[f"slot{k}_state"] == st], None)
        res[f"slot{k}_load"] = ld
        if agr < 0.6:
            notes.append(f"état de la case {k} instable ({agr:.0%})")
    current = [k for k in (1, 2, 3) if res[f"slot{k}_state"] == "current"]
    if len(current) == 1:
        k = current[0]
        res["ocr_attempt"], res["ocr_load"] = k, res[f"slot{k}_load"]
        if res["ocr_load"] is None:
            notes.append("charge de l'essai en cours illisible")
        prev = [res[f"slot{j}_state"] for j in range(1, k)]
        if any(p not in ("good", "no_lift") for p in prev):
            notes.append("case d'un essai précédent ni verte ni rouge")
    else:
        res["ocr_attempt"], res["ocr_load"] = None, None
        notes.append(f"essai en cours indéterminé ({len(current)} case(s) blanche(s))")
    return res, notes


# --------------------------------------------------------------------------- scan

def find_banner(reader: BannerReader, video: Path, t0: float, t1: float, fps: float):
    """Dernière apparition contiguë du bandeau dans [t0, t1] : liste de (t, score, loc, région)."""
    hits = []
    for t, region in iter_crops(video, reader.crop, t0, t1, fps):
        score, loc = reader.locate(region)
        # Une correspondance dont un champ sort de la zone de recherche est fausse (ex. un autre
        # logo SBD sur un plateau ou un t-shirt, Malte 2024) : on l'écarte au lieu de lire du vide.
        if score >= reader.match_min and reader.fits(loc, region.shape):
            hits.append((t, score, loc, region.copy()))
    if not hits:
        return [], 0
    runs, cur = [], [hits[0]]
    for h in hits[1:]:
        if h[0] - cur[-1][0] <= 2.0:
            cur.append(h)
        else:
            runs.append(cur)
            cur = [h]
    runs.append(cur)
    return runs[-1], len(runs)


def debug_tile(region: np.ndarray, loc, label: str, text: str) -> np.ndarray:
    ax, ay = loc
    tile = region[max(ay - 112, 0): ay + 26, max(ax - 20, 0): ax + 670].copy()
    tile = cv2.resize(tile, (690, int(tile.shape[0] * 690 / tile.shape[1])))
    bar = np.zeros((36, tile.shape[1], 3), np.uint8)
    cv2.putText(bar, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.putText(bar, text, (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return np.vstack([bar, tile])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    p.add_argument("--config", type=Path, default=DEFAULT_CFG)
    p.add_argument("--verdicts", type=Path, default=DEFAULT_VERDICTS)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--lookback", type=float, default=120.0,
                   help="fenêtre max avant le 1er verdict (s)")
    p.add_argument("--only", type=int, nargs="*", help="det_id à traiter (debug)")
    args = p.parse_args(argv)

    if shutil.which("tesseract") is None:
        sys.exit("tesseract introuvable : brew install tesseract (ou apt install tesseract-ocr)")
    cfg = yaml.safe_load(args.config.read_text())
    reader = BannerReader(cfg, args.video)
    fps, nvote = cfg["scan"]["fps"], cfg["scan"]["frames_per_banner"]
    verdicts = pd.read_csv(args.verdicts)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    rows, tiles = [], []
    prev_t = None
    for v in verdicts.itertuples():
        t0 = (prev_t + 3.0) if prev_t is not None else max(v.t_verdict - args.lookback, 0.0)
        prev_t = v.t_verdict
        if args.only and v.det_id not in args.only:
            continue
        run, n_runs = find_banner(reader, args.video, t0, v.t_verdict - 0.5, fps)
        row = {"det_id": v.det_id, "t_verdict": v.t_verdict, "t_verdict_hms": v.t_verdict_hms}
        if not run:
            row.update({"banner_found": False, "notes": "bandeau non trouvé entre les deux verdicts"})
            rows.append(row)
            print(f"#{v.det_id:>3} {v.t_verdict_hms}  bandeau non trouvé")
            continue
        best = sorted(run, key=lambda h: -h[1])[:nvote]
        reads = [reader.read(region, loc) for _, _, loc, region in best]
        res, notes = vote(reads)
        if n_runs > 1:
            notes.append(f"{n_runs} apparitions du bandeau dans la fenêtre, la dernière est gardée")
        tb = best[0]
        row.update({"banner_found": True, "banner_t_start": run[0][0], "banner_t_end": run[-1][0],
                    "banner_score": round(tb[1], 3), "n_frames_ocr": len(best), **res,
                    "notes": " ; ".join(notes)})
        rows.append(row)
        slots = " ".join(f"{res[f'slot{k}_state'][:4]}:{res[f'slot{k}_load'] or '-'}" for k in (1, 2, 3))
        summary = f"{res['country']} | {res['name']} | essai {res['ocr_attempt']} @ {res['ocr_load']} | {slots}"
        print(f"#{v.det_id:>3} {v.t_verdict_hms}  {summary}" + (f"  [{row['notes']}]" if notes else ""))
        tile = debug_tile(tb[3], tb[2], f"#{v.det_id} {v.t_verdict_hms}  bandeau {fmt_t(run[0][0])}-{fmt_t(run[-1][0])}", summary)
        cv2.imwrite(str(FRAMES_DIR / f"banner_{v.det_id:03d}.png"), tile)
        tiles.append(tile)

    out = pd.DataFrame(rows)
    if not args.only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out, index=False)
        print(f"→ {args.out.relative_to(ROOT)}  ({int(out.banner_found.sum())}/{len(out)} bandeaux lus)")
    w = max(t.shape[1] for t in tiles) if tiles else 0
    for k in range(0, len(tiles), 10):
        chunk = [cv2.copyMakeBorder(t, 0, 2, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles[k:k + 10]]
        cv2.imwrite(str(FRAMES_DIR / f"mosaic_{k // 10}.png"), np.vstack(chunk))
    return 0


if __name__ == "__main__":
    sys.exit(main())
