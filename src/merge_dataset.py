"""Fusion des vidéos ingérées en un seul jeu d'essais : data/annotations/squats_v1.csv.

Sources :
- squats_v0.csv (CNDv4MzYW7c) : clips revus à la main, review_status = validated, moments revus ;
- data/annotations/videos/<id>/squats.csv : verdicts officiels (OPL) + lumières lues à l'écran,
  moments clés pré-annotés par Antigravity (moments_agy.csv), review_status = auto.

Le verdict vient toujours d'OPL et des lumières ; Antigravity ne fournit que les instants
(début du mouvement, point bas, fin) qui servent à découper le segment « movement ».
squats_v0.csv n'est jamais modifié.

Filtres sur les clips auto :
- moments agy présents, ordonnés, dans le clip, et non signalés (flag) ;
- `reversed` : lumières majoritaires ≠ décision officielle (dans les deux sens). Ces clips restent
  dans le fichier (évaluation sur les deux cibles) mais sont exclus de l'entraînement ;
- clip écarté si l'alignement est peu sûr (confidence < 0.5) ET que les lumières contredisent OPL :
  dans ce cas le label est plus probablement celui d'une autre athlète qu'un renversement du jury.

Développé couché et soulevé de terre (`--lift bench|deadlift`, 13 déc. 2026) : lit
videos/<id>/<lift>/lifts.csv, sans exigence de moments clés (ils viennent ensuite du squelette,
`src.lift_pose`). Mêmes règles `reversed` et « alignement douteux ». Sortie par défaut :
bench_v1.csv ou deadlift_v1.csv.

Usage :
    python -m src.merge_dataset --lift bench
    python -m src.merge_dataset
    python -m src.merge_dataset --videos 9ukzMorOT9g --no-v0 --out squats_reno_side.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"
VIDEOS = ANN / "videos"
OUT = ANN / "squats_v1.csv"

# vidéos ingérées avant l'option --broadcast
LEGACY_BROADCAST = {"CNDv4MzYW7c": "chemnitz2025", "EzhNEFRBOEY": "chemnitz2025", "1wQjFCpjhyQ": "chemnitz2025"}
ANGLE = {"chemnitz2025": "face+gros_plans", "druskininkai2026": "oblique_avant_gauche_multicam",
         "reno2026": "profil_fixe"}


def majority(lights) -> str:
    if not isinstance(lights, str) or len(lights) != 3:
        return "unknown"
    return "good" if lights.count("W") >= 2 else "no_lift"


def merge_lift(args) -> int:
    """Bench / deadlift : tous les essais alignés, sans moments (venus plus tard du squelette)."""
    out_path = ANN / (args.out if args.out != OUT.name else f"{args.lift}_v1.csv")
    parts, stats = [], []
    for d in sorted(VIDEOS.iterdir()):
        f = d / args.lift / "lifts.csv"
        if not f.exists() or (args.videos and d.name not in args.videos):
            continue
        df = pd.read_csv(f)
        maj = df.lights.map(majority)
        contradict = (maj != "unknown") & (maj != df.result)
        unsure = (df.confidence < 0.5) & contradict
        stats.append((d.name, len(df), int((~unsure).sum()), f"alignement douteux {int(unsure.sum())}"))
        df = df[~unsure].copy()
        df["video_id"] = d.name
        df["review_status"] = "auto"
        s = json.loads((d / args.lift / "ingest.summary.json").read_text())
        df["broadcast"] = s.get("broadcast") or LEGACY_BROADCAST.get(d.name, "unknown")
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["angle"] = out.broadcast.map(ANGLE).fillna("unknown")
    out["lights_majority"] = out.lights.map(majority)
    out["reversed"] = (out.lights_majority != "unknown") & (out.lights_majority != out.result)
    out.to_csv(out_path, index=False)
    print(f"{out_path.name} : {len(out)} essais, {out.athlete.nunique()} athlètes, "
          f"{out.video_id.nunique()} vidéos")
    for vid, n0, n1, why in stats:
        print(f"  {vid:<12} {n1:>3}/{n0:<3} gardés  ({why})")
    print(out.groupby(["broadcast", "result"]).size().unstack(fill_value=0).to_string())
    print(f"inversés (lumières ≠ OPL) : {int(out.reversed.sum())}")
    print(out[out.result == "no_lift"].reason.value_counts().to_string())
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", nargs="*", help="limiter à ces vidéos (défaut : toutes)")
    p.add_argument("--no-v0", action="store_true", help="ne pas inclure squats_v0.csv")
    p.add_argument("--out", default=OUT.name, help="fichier de sortie dans data/annotations")
    p.add_argument("--claude", action="store_true",
                   help="moments Claude (moments_claude.csv) pour les clips sans moments agy ou signalés par agy")
    p.add_argument("--lift", choices=["squat", "bench", "deadlift"], default="squat")
    args = p.parse_args(argv)
    if args.lift != "squat":
        return merge_lift(args)
    out_path = ANN / args.out
    v0 = pd.read_csv(ANN / "squats_v0.csv")
    v0 = v0[v0.review_status == "validated"].copy()
    v0["video_id"] = "CNDv4MzYW7c"
    v0["moments_source"] = "revue"
    parts = [] if args.no_v0 else [v0]
    stats = []
    for d in sorted(VIDEOS.iterdir()):
        sq, mo = d / "squats.csv", d / "moments_agy.csv"
        if not sq.exists() or d.name in set(v0.video_id):
            continue
        if args.videos and d.name not in args.videos:
            continue
        df = pd.read_csv(sq)
        n0 = len(df)
        mc_path = d / "moments_claude.csv"
        if mo.exists():
            m = pd.read_csv(mo).set_index("clip_id")
            for c in ("t_move_start", "t_bottom", "t_move_end"):
                df[c] = df.clip_id.map(m[c]).astype(float)
            df["agy_flag"] = df.clip_id.map(m.flag).fillna(True).astype(bool)
            df["agy_description"] = df.clip_id.map(m.description).astype(object)
            df["moments_source"] = "agy"
        elif args.claude and mc_path.exists():
            # pas de moments agy (ex. quota Gemini) : seuls les moments Claude peuvent servir
            for c in ("t_move_start", "t_bottom", "t_move_end"):
                df[c] = np.nan
            df["agy_flag"] = True
            df["agy_description"] = pd.Series([None] * len(df), dtype=object)
            df["moments_source"] = "aucun"
        else:
            stats.append((d.name, n0, 0, "pas de moments agy"))
            continue
        if args.claude and mc_path.exists():
            mc = pd.read_csv(mc_path).set_index("clip_id")
            good_c = mc.index[~mc.flag.fillna(True).astype(bool)
                              & mc[["t_move_start", "t_bottom", "t_move_end"]].notna().all(axis=1)]
            use = ((df[["t_move_start", "t_bottom", "t_move_end"]].isna().any(axis=1) | df.agy_flag)
                   & df.clip_id.isin(good_c))
            if use.any():
                for c in ("t_move_start", "t_bottom", "t_move_end"):
                    df.loc[use, c] = df.loc[use, "clip_id"].map(mc[c]).astype(float).to_numpy()
                df.loc[use, "agy_flag"] = False
                df.loc[use, "agy_description"] = df.loc[use, "clip_id"].map(mc.description).astype(str).to_numpy()
                df.loc[use, "moments_source"] = "claude"
        ok = (df[["t_move_start", "t_bottom", "t_move_end"]].notna().all(axis=1) & ~df.agy_flag
              & (df.t_move_start < df.t_bottom) & (df.t_bottom < df.t_move_end)
              & (df.t_move_start >= df.t_start) & (df.t_move_end <= df.t_end))
        maj = df.lights.map(majority)
        contradict = (maj != "unknown") & (maj != df.result)
        unsure = (df.confidence < 0.5) & contradict
        keep = ok & ~unsure
        stats.append((d.name, n0, int(keep.sum()),
                      f"sans moments {int((~ok).sum())}, alignement douteux {int((ok & unsure).sum())}"))
        df = df[keep].copy()
        df["video_id"] = d.name
        df["review_status"] = "auto"
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    summ = {}
    for vid in out.video_id.unique():
        s = VIDEOS / vid / "ingest.summary.json"
        if s.exists():
            summ[vid] = json.loads(s.read_text())
    out["broadcast"] = out.video_id.map(lambda v: (summ.get(v, {}).get("broadcast")
                                                   or LEGACY_BROADCAST.get(v, "unknown")))
    out["angle"] = out.broadcast.map(ANGLE).fillna("unknown")
    out["lights_majority"] = out.lights.map(majority)
    out["reversed"] = (out.lights_majority != "unknown") & (out.lights_majority != out.result)
    out.to_csv(out_path, index=False)

    print(f"{out_path.relative_to(ROOT)} : {len(out)} clips, {out.athlete.nunique()} athlètes, "
          f"{out.video_id.nunique()} vidéos")
    for vid, n0, n1, why in stats:
        print(f"  {vid:<12} {n1:>3}/{n0:<3} gardés  ({why})")
    print(out.groupby(["broadcast", "result"]).size().unstack(fill_value=0).to_string())
    print(f"inversés (lumières ≠ OPL) : {int(out.reversed.sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
