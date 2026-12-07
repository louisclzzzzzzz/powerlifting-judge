"""Étape 9 — Revue manuelle de squats_v0.csv dans le navigateur (outil local, sans dépendance).

Deux commandes :

    python -m src.review select [--target 30]
        Marque les clips à revoir (colonne `review_status`) :
          - tous les refusés ;
          - les valides avec un carton rouge minoritaire (cas limites) ;
          - complétés par des valides sans carton (témoins), en privilégiant les athlètes les
            moins représentées, jusqu'à `--target`.
        Les autres clips sont `not_selected`. Un clip déjà `validated` n'est jamais modifié.

    python -m src.review serve [--port 8765]
        Ouvre http://127.0.0.1:8765 : lecteur du clip (ralenti, image par image), lecteur de la
        vidéo source autour du clip (pour corriger les bornes), formulaire result / reason /
        hip_knee_visible / camera_view / notes. Chaque enregistrement réécrit squats_v0.csv
        (écriture atomique) et ajoute une ligne à review_log.jsonl. Si les bornes changent, le
        clip est redécoupé (même méthode qu'à l'étape 7).

Le serveur n'écoute que sur 127.0.0.1 et ne sert que data/clips/*.mp4 et la vidéo source.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"
CSV = ANN / "squats_v0.csv"
LOG = ANN / "review_log.jsonl"
UI = Path(__file__).with_name("review_ui.html")
CLIPS_DIR = ROOT / "data" / "clips"
RAW_DIR = ROOT / "data" / "raw"

RESULTS = ["good", "no_lift", "unknown"]
HIP_KNEE = ["yes", "no", "partial"]
CAMERA = ["front", "oblique", "side", "top", "multi", "unknown"]
# Sous-motifs du jaune (art. 4.1, fautes 1, 4, 6, 7, 8, 9 + essai non terminé de l'art. 2.9)
YELLOW_SUB = ["essai_non_termine", "pas_deplacement", "signaux_non_respectes", "aide_suiveurs",
              "coudes_sur_cuisses", "barre_lachee", "non_conformite"]
KEYS = ["t_move_start", "t_bottom", "t_move_end"]   # moments clés (s, vidéo source) ou « unknown »
EDITABLE = ["result", "reason", "hip_knee_visible", "camera_view", "notes", "t_start", "t_end"] + KEYS
LOCK = threading.Lock()


# --------------------------------------------------------------------------- CSV

def load() -> pd.DataFrame:
    df = pd.read_csv(CSV, dtype=str, keep_default_na=False)
    for k in reversed(KEYS):                 # CSV antérieur aux moments clés : colonnes ajoutées
        if k not in df.columns:
            df.insert(df.columns.get_loc("t_verdict") + 1, k, "")
    if "review_status" not in df.columns:
        df["review_status"] = ""
    return df


def save(df: pd.DataFrame) -> None:
    tmp = CSV.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, CSV)          # écriture atomique : pas de CSV à moitié écrit


def reason_vocab() -> dict:
    m = yaml.safe_load((ROOT / "configs" / "card_mapping.yaml").read_text())["squat"]
    motifs = [m[c]["motif_court"] for c in ("red", "blue", "yellow")]
    return {"motifs": motifs, "yellow": m["yellow"]["motif_court"], "yellow_sub": YELLOW_SUB,
            "labels": {m[c]["motif_court"]: m[c]["motif"] for c in ("red", "blue", "yellow")}}


def valid_reason(reason: str, vocab: dict) -> bool:
    if reason in ("none", "unknown"):
        return True
    for part in reason.split("|"):
        base, _, sub = part.partition("/")
        if base not in vocab["motifs"]:
            return False
        if sub and (base != vocab["yellow"] or sub not in YELLOW_SUB):
            return False
    return bool(reason)


def check(row: dict, vocab: dict, validating: bool) -> list[str]:
    """Erreurs bloquantes (cohérence des labels). Aucun champ n'est rempli à la place de l'utilisateur."""
    err = []
    if row["result"] not in RESULTS:
        err.append("result invalide")
    if not valid_reason(row["reason"], vocab):
        err.append(f"reason invalide : {row['reason']!r}")
    if row["result"] == "good" and row["reason"] != "none":
        err.append("un essai good a reason = none")
    if row["result"] == "no_lift" and row["reason"] == "none":
        err.append("un no_lift a un motif (ou unknown)")
    if row["camera_view"] not in CAMERA:
        err.append("camera_view invalide")
    if row["hip_knee_visible"] not in HIP_KNEE + [""]:
        err.append("hip_knee_visible invalide")
    if validating and row["hip_knee_visible"] == "":
        err.append("hip_knee_visible doit être rempli pour valider")
    t0, t1, tv = float(row["t_start"]), float(row["t_end"]), float(row["t_verdict"])
    if not t0 < t1:
        err.append("t_start doit précéder t_end")
    if t1 > tv - 0.5:
        err.append("t_end trop proche des lumières (≥ t_verdict − 0,5 s) : le verdict serait visible")
    # Moments clés : vides (non marqués), « unknown » (non déterminable) ou un temps dans le clip
    times = {}
    for k in KEYS:
        v = row.get(k, "")
        if v in ("", "unknown"):
            if validating and v == "":
                err.append(f"{k} doit être marqué (ou « inconnu ») pour valider")
            continue
        try:
            times[k] = float(v)
        except ValueError:
            err.append(f"{k} invalide : {v!r}")
            continue
        if not t0 - 1e-3 <= times[k] <= t1 + 1e-3:
            err.append(f"{k} hors du clip : élargis les bornes ou corrige le moment")
    order = [k for k in KEYS if k in times]
    for a, b in zip(order, order[1:]):
        if not times[a] < times[b]:
            err.append(f"{a} doit précéder {b}")
    return err


# --------------------------------------------------------------------------- sélection

def cmd_select(args) -> int:
    df = load()
    locked = df.review_status == "validated"
    refused = df.result == "no_lift"
    borderline = (df.result == "good") & df.lights.str.contains("R")
    sel = refused | borderline
    n_ctrl = max(args.target - int(sel.sum()), 0)
    controls = []
    pool = df[(df.result == "good") & (df.lights == "WWW")]
    counts = df[sel].athlete.value_counts().to_dict()
    for _ in range(n_ctrl):
        if pool.empty:
            break
        pool = pool.assign(_n=pool.athlete.map(lambda a: counts.get(a, 0)))
        pick = pool.sort_values(["_n"], kind="stable").index[0]   # athlète la moins représentée, puis ordre vidéo
        controls.append(pick)
        counts[df.at[pick, "athlete"]] = counts.get(df.at[pick, "athlete"], 0) + 1
        pool = pool.drop(index=pick)
    sel.loc[controls] = True
    df.loc[~locked & sel, "review_status"] = df.loc[~locked & sel, "review_status"].replace({"": "pending", "not_selected": "pending"})
    df.loc[~locked & ~sel, "review_status"] = "not_selected"
    save(df)
    s = df[df.review_status != "not_selected"]
    print(f"{len(s)} clips à revoir : {int((s.result == 'no_lift').sum())} refusés, "
          f"{int(borderline[s.index].sum())} valides avec carton minoritaire, {len(controls)} témoins "
          f"({', '.join(df.loc[controls, 'clip_id'].str[-3:])})")
    print(f"refusés dans la sélection : {(s.result == 'no_lift').mean():.0%}")
    return 0


# --------------------------------------------------------------------------- serveur

def recut(row: dict) -> tuple[str, str]:
    """Redécoupe le clip aux nouvelles bornes (grille des frames, comme l'étape 7)."""
    from src.make_clips import cut, probe
    cfg = yaml.safe_load((ROOT / "configs" / "clips.yaml").read_text())
    video_id = row["clip_id"].rsplit("_sq_", 1)[0]
    video = RAW_DIR / f"{video_id}.mp4"
    fps = probe(video)["fps"]
    k0 = math.ceil(float(row["t_start"]) * fps - 1e-6)
    k1 = math.ceil(float(row["t_end"]) * fps - 1e-6)
    cut(video, CLIPS_DIR / f"{row['clip_id']}.mp4", k0, k1 - k0, fps, cfg["encode"])
    return f"{k0 / fps:.4f}", f"{k1 / fps:.4f}"


class Handler(BaseHTTPRequestHandler):
    vocab: dict = {}

    def log_message(self, fmt, *a):          # journal sobre
        if not self.path.startswith("/media/"):
            sys.stderr.write(f"[review] {self.command} {self.path}\n")

    def _json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, ctype: str):
        """Fichier avec prise en charge de Range (nécessaire pour se déplacer dans la vidéo)."""
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)$", rng or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = max(size - int(m.group(2)), 0)
            end = min(end, size - 1)
            if start > end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            with open(path, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = fh.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass                                  # le navigateur annule souvent les requêtes vidéo

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            return self._file(UI, "text/html; charset=utf-8")
        if path == "/api/data":
            with LOCK:
                df = load()
            return self._json({"rows": df.to_dict("records"), "vocab": self.vocab,
                               "choices": {"result": RESULTS, "hip_knee_visible": HIP_KNEE, "camera_view": CAMERA}})
        m = re.fullmatch(r"/media/clip/([A-Za-z0-9_-]+)\.mp4", path)
        if m and (CLIPS_DIR / f"{m.group(1)}.mp4").is_file():
            return self._file(CLIPS_DIR / f"{m.group(1)}.mp4", "video/mp4")
        m = re.fullmatch(r"/media/source/([A-Za-z0-9_-]+)\.mp4", path)
        if m and (RAW_DIR / f"{m.group(1)}.mp4").is_file():
            return self._file(RAW_DIR / f"{m.group(1)}.mp4", "video/mp4")
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if self.path != "/api/save":
            return self.send_error(HTTPStatus.NOT_FOUND)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except ValueError:
            return self._json({"ok": False, "errors": ["JSON invalide"]}, HTTPStatus.BAD_REQUEST)
        with LOCK:
            df = load()
            idx = df.index[df.clip_id == req.get("clip_id")]
            if len(idx) != 1:
                return self._json({"ok": False, "errors": ["clip inconnu"]}, HTTPStatus.BAD_REQUEST)
            i = idx[0]
            old = df.loc[i].to_dict()
            new = dict(old)
            for k in EDITABLE:
                if k in req.get("fields", {}):
                    new[k] = str(req["fields"][k]).strip()
            if new["camera_view"] != "unknown":     # la note automatique de l'étape 8 n'a plus lieu d'être
                parts = [x.strip() for x in new["notes"].split(";")]
                new["notes"] = " ; ".join(x for x in parts if x and x != "camera_view à renseigner à la revue")
            validating = req.get("action") == "validate"
            errors = check(new, self.vocab, validating)
            if errors:
                return self._json({"ok": False, "errors": errors})
            bounds_changed = (abs(float(new["t_start"]) - float(old["t_start"])) > 1e-3
                              or abs(float(new["t_end"]) - float(old["t_end"])) > 1e-3)
            if bounds_changed:
                new["t_start"], new["t_end"] = recut(new)
                tag = f"bornes modifiées à la revue (avant : {float(old['t_start']):.2f}–{float(old['t_end']):.2f})"
                if tag.split(" (")[0] not in new["notes"]:
                    new["notes"] = f"{new['notes']} ; {tag}" if new["notes"] else tag
            new["review_status"] = "validated" if validating else (old["review_status"] or "pending")
            if new["review_status"] == "not_selected":
                new["review_status"] = "pending"      # un clip non sélectionné qu'on édite entre en revue
            for k, v in new.items():
                df.at[i, k] = v
            save(df)
            diff = {k: [old[k], new[k]] for k in new if old.get(k) != new[k]}
            with open(LOG, "a") as fh:
                fh.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                     "clip_id": new["clip_id"], "action": req.get("action"),
                                     "changes": diff}, ensure_ascii=False) + "\n")
        return self._json({"ok": True, "row": new, "recut": bounds_changed})


def cmd_serve(args) -> int:
    if not CSV.exists():
        sys.exit("squats_v0.csv introuvable : lance d'abord python -m src.build_dataset")
    df = load()
    if (df.review_status == "").all():
        print("aucune sélection : lance d'abord python -m src.review select", file=sys.stderr)
    Handler.vocab = reason_vocab()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Revue : http://127.0.0.1:{args.port}  (Ctrl+C pour arrêter)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="choisir les clips à revoir")
    s.add_argument("--target", type=int, default=30)
    s.set_defaults(func=cmd_select)
    v = sub.add_parser("serve", help="lancer l'outil de revue")
    v.add_argument("--port", type=int, default=8765)
    v.set_defaults(func=cmd_serve)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
