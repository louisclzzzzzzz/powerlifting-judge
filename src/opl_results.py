"""Étape 3 — Résultats par essai depuis OpenPowerlifting (OPL).

Récupère les entrées d'une compétition, filtre une catégorie, et produit un CSV avec
une ligne par essai du mouvement choisi (squat par défaut, --lift Bench / Deadlift) : athlète, numéro d'essai, charge (valeur absolue), résultat.

Sources, dans l'ordre :
  1. ``entries.csv`` brut du dépôt opl-data (GitLab), épinglé sur le dernier commit
     qui l'a modifié, pour que le résultat soit reproductible ;
  2. repli : CSV bulk (openpowerlifting-latest.zip), filtré sur fédération + date +
     nom de compétition.

Convention OPL : une charge négative (ex. Squat2Kg = -150) = essai refusé. Le motif
du refus n'y figure pas. Un champ vide signifie qu'aucun essai n'est enregistré :
on ne devine pas pourquoi, le résultat est ``missing`` avec une note.

Usage :
    python -m src.opl_results                       # ipf/2503, F, 69 kg, Open
    python -m src.opl_results --meet ipf/2503 --sex F --weight-class 69 --division Open
    python -m src.opl_results --source bulk         # forcer le repli bulk
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
GITLAB_PROJECT = "openpowerlifting%2Fopl-data"
RAW_URL = "https://gitlab.com/openpowerlifting/opl-data/-/raw/{ref}/meet-data/{meet}/{name}"
COMMITS_API = "https://gitlab.com/api/v4/projects/{project}/repository/commits"
BULK_URL = "https://openpowerlifting.gitlab.io/opl-csv/files/openpowerlifting-latest.zip"
TIMEOUT = 60

OUT_COLUMNS = [
    "athlete", "country", "sex", "division", "weight_class_kg", "bodyweight_kg",
    "lift", "attempt", "load_kg", "result", "opl_value", "best3_squat_kg", "place",
    "meet_id", "notes",
]


# --------------------------------------------------------------------------- sources

def _get(url: str, **kw) -> requests.Response:
    r = requests.get(url, timeout=TIMEOUT, headers={"User-Agent": "pl-judge"}, **kw)
    r.raise_for_status()
    return r


def latest_commit(meet: str, name: str) -> str | None:
    """SHA du dernier commit d'opl-data qui a modifié meet-data/<meet>/<name>."""
    try:
        r = _get(COMMITS_API.format(project=GITLAB_PROJECT),
                 params={"path": f"meet-data/{meet}/{name}", "per_page": 1})
        commits = r.json()
        return commits[0]["id"] if commits else None
    except (requests.RequestException, ValueError, KeyError, IndexError):
        return None


def fetch_raw(meet: str, cache_dir: Path) -> tuple[pd.DataFrame, dict]:
    """entries.csv + meet.csv du dépôt opl-data, épinglés sur un commit si possible."""
    ref = latest_commit(meet, "entries.csv") or "main"
    provenance = {"source": "opl-data raw", "ref": ref, "files": {}}
    frames = {}
    for name in ("entries.csv", "meet.csv"):
        url = RAW_URL.format(ref=ref, meet=meet, name=name)
        content = _get(url).content
        path = cache_dir / name
        path.write_bytes(content)
        provenance["files"][name] = {"url": url, "sha256": hashlib.sha256(content).hexdigest()}
        frames[name] = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
    meet_row = frames["meet.csv"].iloc[0].to_dict()
    provenance["meet"] = meet_row
    return frames["entries.csv"], provenance


def fetch_bulk(meet_info: dict, cache_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Repli : CSV bulk OPL, filtré sur Federation + Date + MeetName."""
    zpath = cache_dir / "openpowerlifting-latest.zip"
    if not zpath.exists():
        with _get(BULK_URL, stream=True) as r, open(zpath, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    with zipfile.ZipFile(zpath) as z:
        csv_name = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(csv_name) as fh:  # ~3 M lignes : lecture par blocs, filtrage à la volée
            parts = [
                c[(c["Federation"] == meet_info["Federation"])
                  & (c["Date"] == meet_info["Date"])
                  & (c["MeetName"] == meet_info["MeetName"])]
                for c in pd.read_csv(fh, dtype=str, keep_default_na=False, chunksize=200_000)
            ]
    entries = pd.concat(parts, ignore_index=True)
    # Le bulk désambiguïse les homonymes par un suffixe « #n » : on le retire.
    entries["Name"] = entries["Name"].str.replace(r"\s+#\d+$", "", regex=True)
    provenance = {"source": "opl bulk csv", "url": BULK_URL, "file": csv_name,
                  "sha256_zip": hashlib.sha256(zpath.read_bytes()).hexdigest(),
                  "meet": meet_info}
    return entries, provenance


# --------------------------------------------------------------------------- transformation

def _parse_attempt(value: str) -> tuple[float | None, str, str]:
    """Valeur OPL brute → (charge absolue, résultat, note)."""
    v = (value or "").strip()
    if v == "":
        return None, "missing", "champ vide dans OPL : essai non enregistré (non tenté ou non renseigné)"
    x = float(v)
    if x == 0:
        return None, "missing", "valeur 0 dans OPL : essai non tenté"
    return abs(x), ("good" if x > 0 else "no_lift"), ""


def best_col(lift: str) -> str:
    # nom historique pour le squat (fichiers opl_squats.csv déjà produits) ; générique sinon
    return "best3_squat_kg" if lift == "Squat" else "best3_kg"


def to_attempts(entries: pd.DataFrame, meet_id: str, lift: str = "Squat") -> pd.DataFrame:
    rows = []
    bc = best_col(lift)
    cols = [bc if c == "best3_squat_kg" else c for c in OUT_COLUMNS]
    for _, e in entries.iterrows():
        for k in (1, 2, 3):
            raw = e.get(f"{lift}{k}Kg", "")
            load, result, note = _parse_attempt(raw)
            rows.append({
                "athlete": e["Name"], "country": e.get("Country", ""), "sex": e["Sex"],
                "division": e["Division"], "weight_class_kg": e["WeightClassKg"],
                "bodyweight_kg": e.get("BodyweightKg", ""), "lift": lift.lower(),
                "attempt": k, "load_kg": load, "result": result, "opl_value": raw,
                bc: e.get(f"Best3{lift}Kg", ""), "place": e.get("Place", ""),
                "meet_id": meet_id, "notes": note,
            })
    return pd.DataFrame(rows, columns=cols)


def check_consistency(att: pd.DataFrame, lift: str = "Squat") -> list[str]:
    """Contrôles de cohérence. Renvoie la liste des anomalies (et les note dans `notes`)."""
    issues: list[tuple[str, str]] = []
    for athlete, g in att.groupby("athlete", sort=False):
        g = g.sort_values("attempt")
        good = g.loc[g.result == "good", "load_kg"]
        best = g[best_col(lift)].iloc[0]
        expected = f"{good.max():g}" if len(good) else ""
        best_norm = f"{float(best):g}" if best not in ("", None) and float(best) > 0 else ""
        if expected != best_norm:
            issues.append((athlete, f"max des essais valides={expected or '∅'} ≠ Best3{lift}Kg={best or '∅'}"))
        loads = g["load_kg"].dropna().tolist()
        if any(b < a for a, b in zip(loads, loads[1:])):
            issues.append((athlete, f"charges décroissantes entre essais {loads} (interdit en IPF)"))
    for athlete, msg in issues:
        for i in att.index[att.athlete == athlete]:
            prev = att.at[i, "notes"]
            att.at[i, "notes"] = f"{prev} | incohérence: {msg}" if prev else f"incohérence: {msg}"
    return [f"{a}: {m}" for a, m in issues]


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meet", default="ipf/2503", help="chemin OPL fédération/compétition")
    p.add_argument("--sex", default="F")
    p.add_argument("--weight-class", default="69")
    p.add_argument("--division", default="Open")
    p.add_argument("--equipment", default="Raw", help="Raw = Classic en IPF")
    p.add_argument("--source", choices=["auto", "raw", "bulk"], default="auto")
    p.add_argument("--cached", action="store_true",
                   help="utiliser data/raw/opl/<meet>/entries.csv s'il existe (pas de réseau)")
    p.add_argument("--lift", choices=["Squat", "Bench", "Deadlift"], default="Squat",
                   help="mouvement (colonnes OPL <lift>1Kg…<lift>3Kg, Best3<lift>Kg)")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "annotations" / "opl_squats.csv")
    args = p.parse_args(argv)

    cache_dir = ROOT / "data" / "raw" / "opl" / args.meet.replace("/", "_")
    cache_dir.mkdir(parents=True, exist_ok=True)

    entries, prov = None, None
    cached = cache_dir / "entries.csv"
    if args.cached and cached.exists():
        # Copie locale déjà téléchargée (pour le squat) : mêmes données OPL pour les 3 mouvements,
        # sans requête réseau. Le commit d'origine est dans les fichiers *.provenance.json du squat.
        content = cached.read_bytes()
        entries = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
        prov = {"source": "opl-data raw (copie locale)", "file": str(cached.relative_to(ROOT)),
                "sha256": hashlib.sha256(content).hexdigest()}
    if entries is None and args.source in ("auto", "raw"):
        try:
            entries, prov = fetch_raw(args.meet, cache_dir)
        except requests.RequestException as exc:
            if args.source == "raw":
                raise
            print(f"[opl] dépôt brut inaccessible ({exc}), repli sur le bulk CSV", file=sys.stderr)
    if entries is None:
        meet_csv = cache_dir / "meet.csv"
        if not meet_csv.exists():
            sys.exit("Repli bulk : meet.csv introuvable (Federation/Date/MeetName nécessaires). "
                     f"Place-le dans {cache_dir}.")
        meet_info = pd.read_csv(meet_csv, dtype=str, keep_default_na=False).iloc[0].to_dict()
        entries, prov = fetch_bulk(meet_info, cache_dir)

    sel = entries[
        (entries["Sex"] == args.sex)
        & (entries["WeightClassKg"] == args.weight_class)
        & (entries["Division"] == args.division)
        & (entries["Equipment"] == args.equipment)
    ]
    if sel.empty:
        sys.exit("Aucune entrée après filtrage : vérifie --sex/--weight-class/--division/--equipment.")

    att = to_attempts(sel, args.meet, args.lift)
    issues = check_consistency(att, args.lift)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    att.to_csv(args.out, index=False)
    prov.update({
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filters": {"sex": args.sex, "weight_class_kg": args.weight_class,
                    "division": args.division, "equipment": args.equipment},
        "flight_group": "non disponible dans OPL : toutes les athlètes de la catégorie sont gardées, "
                        "le filtrage du groupe B se fera à l'alignement (étape 6)",
        "n_athletes": int(sel.shape[0]), "n_attempts": int(att.shape[0]),
        "consistency_issues": issues,
    })
    prov_path = args.out.with_suffix(".provenance.json")
    prov_path.write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n")

    counts = att["result"].value_counts().to_dict()
    shown = args.out.resolve().relative_to(ROOT) if args.out.resolve().is_relative_to(ROOT) else args.out
    print(f"{sel.shape[0]} athlètes, {att.shape[0]} essais → {shown}")
    print(f"résultats : {counts}")
    print(f"source : {prov['source']} @ {prov.get('ref', prov.get('url'))}")
    print("incohérences :", issues or "aucune")
    return 0


if __name__ == "__main__":
    sys.exit(main())
