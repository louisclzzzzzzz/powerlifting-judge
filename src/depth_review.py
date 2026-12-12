"""Révision à la main pour le juge de profondeur (PLAN_PROFONDEUR.md, étapes 1 et 2).

Les labels restent ceux des arbitres (choix B du 12 déc.). Cet outil ajoute une couche de
révision humaine à côté, sans jamais modifier les jeux `squats_v*.csv` :
    data/annotations/depth_review.csv      une ligne par (file, clip_id), réécrite à chaque enregistrement
    data/annotations/depth_review_log.jsonl  historique de tous les enregistrements

Deux commandes (venv .venv-mlx, depuis pl-judge/) :

    python -m src.depth_review queues [--dataset squats_v7.csv]
        Construit data/annotations/depth_review_queues.csv, trois files :
          profil      les 62 essais de Reno filmés de profil : ça passe (marge limite / normale /
                      très large) ou refus ou invisible, point bas, position de la hanche et du
                      genou au point bas (contrôle du choix B) ;
          erreurs     les 20 refus pour profondeur les plus ratés et les 10 fausses alarmes les plus
                      fortes du juge de profondeur officiel (validation par retransmission) : cause ;
          recadrages  les recadrages s3 dont la pose est fiable sur moins de la moitié des images.
        Une file déjà révisée garde ses révisions (clé = file + clip_id).

    python -m src.depth_review serve [--port 8771]
        Ouvre http://127.0.0.1:8771. Le serveur n'écoute que sur 127.0.0.1 et ne sert que les
        clips de data/clips/ (et data/clips/depth_crop_s3/).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"
CLIPS = ROOT / "data" / "clips"
PRED = ROOT / "data" / "predictions"
FEAT = ROOT / "data" / "features"
QUEUES = ANN / "depth_review_queues.csv"
OUT = ANN / "depth_review.csv"
LOG = ANN / "depth_review_log.jsonl"
UI = Path(__file__).with_name("depth_review_ui.html")
CROP = "depth_crop_s3"
LOCK = threading.Lock()

FIELDS = ["queue", "clip_id", "avis_profondeur", "marge", "cause", "recadrage", "t_bas_clip",
          "hanche_x", "hanche_y", "genou_x", "genou_y", "note", "revu_le"]
CHOICES = {
    "avis_profondeur": ["sous_le_genou", "limite", "au_dessus", "invisible"],
    "cause": ["pose_ou_recadrage", "occlusion", "angle_camera", "label_douteux",
              "vraie_erreur_modele", "autre"],
    "recadrage": ["bon", "hanche_hors_cadre", "genou_hors_cadre", "mauvaise_personne", "autre"],
    # file profil : si ça passe, de combien (curseur à 3 crans) ; avis_profondeur vaut alors sous_le_genou
    "marge": ["limite", "normale", "tres_large"],
}
QUEUE_FIELDS = {   # champs proposés par file (l'interface n'affiche que ceux-là)
    "profil": ["marge", "t_bas_clip", "points", "note"],   # marge = curseur + boutons refus / invisible
    "erreurs": ["cause", "avis_profondeur", "t_bas_clip", "points", "note"],
    "recadrages": ["recadrage", "note"],
}


# --------------------------------------------------------------------------- files

def build_queues(dataset: str) -> None:
    stem = Path(dataset).stem
    ds = pd.read_csv(ANN / dataset)
    info = ds.set_index("clip_id")
    rows = []

    side = pd.read_csv(ANN / "squats_reno_side.csv")
    for i, c in enumerate(side.clip_id):
        rows.append({"queue": "profil", "rank": i, "clip_id": c, "pourquoi": "Reno, vue de profil"})

    j = pd.read_csv(PRED / f"depth_judge__{stem}.csv")
    j = j[j.in_pop.astype(bool) & j.score__broadcast.notna()]
    miss = j[j.y_depth == 1].nsmallest(20, "score__broadcast")
    for i, r in enumerate(miss.itertuples()):
        rows.append({"queue": "erreurs", "rank": i, "clip_id": r.clip_id,
                     "pourquoi": f"refus profondeur raté (score {r.score__broadcast:.2f}, rang centile)"})
    fa = j[(j.y_depth == 0) & (j.n_depth == 0)].nlargest(10, "score__broadcast")
    for i, r in enumerate(fa.itertuples()):
        rows.append({"queue": "erreurs", "rank": 20 + i, "clip_id": r.clip_id,
                     "pourquoi": f"fausse alarme : valide sans carton, score {r.score__broadcast:.2f}"})

    bad = []
    for c in ds.clip_id:
        f = FEAT / CROP / f"{c}.npz"
        if f.exists():
            z = np.load(f)
            if float(z["ok_frac"]) < 0.5:
                bad.append((float(z["ok_frac"]), c))
    for i, (ok, c) in enumerate(sorted(bad)):
        rows.append({"queue": "recadrages", "rank": i, "clip_id": c,
                     "pourquoi": f"pose fiable sur {ok:.0%} des images"})

    q = pd.DataFrame(rows)
    cols = ["athlete", "broadcast", "attempt", "load_kg", "result", "lights", "cards", "reason",
            "t_start", "t_bottom", "angle"]
    q = q.join(info[[c for c in cols if c in info]], on="clip_id")
    q["t_bas_annote_clip"] = (pd.to_numeric(q.t_bottom, errors="coerce")
                              - pd.to_numeric(q.t_start, errors="coerce")).round(3)
    q = q.drop(columns=["t_start", "t_bottom"])
    q.to_csv(QUEUES, index=False)
    print(q.groupby("queue").size().to_string())
    print(f"→ {QUEUES.relative_to(ROOT)}")


def load_reviews() -> pd.DataFrame:
    if OUT.exists():
        df = pd.read_csv(OUT, dtype=str).fillna("")
        for k in FIELDS:              # colonnes ajoutées après coup (ex. marge, 12 déc.)
            if k not in df:
                df[k] = ""
        return df
    return pd.DataFrame(columns=FIELDS)


def save_review(rec: dict) -> None:
    with LOCK:
        df = load_reviews()
        key = (df["queue"] == rec["queue"]) & (df["clip_id"] == rec["clip_id"])
        rec = {k: str(rec.get(k, "") if rec.get(k) is not None else "") for k in FIELDS}
        rec["revu_le"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        df = pd.concat([df[~key], pd.DataFrame([rec])], ignore_index=True)
        tmp = OUT.with_suffix(".tmp")
        df[FIELDS].to_csv(tmp, index=False)
        os.replace(tmp, OUT)
        with open(LOG, "a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- serveur

class Handler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *a):
        if not self.path.startswith("/media/"):
            sys.stderr.write(f"[depth_review] {self.command} {self.path}\n")

    def _json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(obj, ensure_ascii=False, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, ctype: str):
        """Fichier avec prise en charge de Range (nécessaire pour se déplacer dans la vidéo)."""
        size = path.stat().st_size
        start, end = 0, size - 1
        m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range") or "")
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
            pass

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            return self._file(UI, "text/html; charset=utf-8")
        if path == "/api/data":
            q = pd.read_csv(QUEUES).replace({np.nan: None})
            with LOCK:
                r = load_reviews()
            return self._json({"queues": q.to_dict("records"), "reviews": r.to_dict("records"),
                               "choices": CHOICES, "queue_fields": QUEUE_FIELDS})
        m = re.fullmatch(r"/media/clip/([A-Za-z0-9_-]+)\.mp4", path)
        if m and (CLIPS / f"{m.group(1)}.mp4").is_file():
            return self._file(CLIPS / f"{m.group(1)}.mp4", "video/mp4")
        m = re.fullmatch(r"/media/crop/([A-Za-z0-9_-]+)\.mp4", path)
        if m and (CLIPS / CROP / f"{m.group(1)}.mp4").is_file():
            return self._file(CLIPS / CROP / f"{m.group(1)}.mp4", "video/mp4")
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if self.path != "/api/save":
            return self.send_error(HTTPStatus.NOT_FOUND)
        try:
            rec = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except (ValueError, json.JSONDecodeError):
            return self._json({"ok": False, "erreur": "JSON invalide"}, HTTPStatus.BAD_REQUEST)
        if rec.get("queue") not in QUEUE_FIELDS or not re.fullmatch(r"[A-Za-z0-9_-]+", rec.get("clip_id", "")):
            return self._json({"ok": False, "erreur": "file ou clip inconnu"}, HTTPStatus.BAD_REQUEST)
        for k, allowed in CHOICES.items():
            if rec.get(k) and rec[k] not in allowed:
                return self._json({"ok": False, "erreur": f"{k} : valeur inconnue"}, HTTPStatus.BAD_REQUEST)
        if rec.get("marge") and rec.get("avis_profondeur") not in ("", "sous_le_genou"):
            return self._json({"ok": False, "erreur": "marge seulement si ça passe"}, HTTPStatus.BAD_REQUEST)
        if rec.get("marge"):
            rec["avis_profondeur"] = "sous_le_genou"
        save_review(rec)
        return self._json({"ok": True})


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("queues")
    q.add_argument("--dataset", default="squats_v7.csv")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8771)
    a = p.parse_args(argv)
    if a.cmd == "queues":
        build_queues(a.dataset)
    else:
        if not QUEUES.exists():
            build_queues("squats_v7.csv")
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
        print(f"Révision profondeur : http://127.0.0.1:{a.port}  (Ctrl+C pour arrêter)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
