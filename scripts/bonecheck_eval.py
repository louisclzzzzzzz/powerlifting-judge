"""Expérience : contrôle des longueurs de segments (PL_BONE_CHECK=1) contre la version actuelle.
Variables recalculées dans un fichier à part (pose_features.csv n'est pas touché), puis mêmes
règles et même régression logistique sur les mêmes plis.
Usage : PL_BONE_CHECK=1 .venv-mlx/bin/python scripts/bonecheck_eval.py
Sorties : data/features/pose_features__bonecheck.csv, data/predictions/pose_bonecheck.csv"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
assert os.environ.get("PL_BONE_CHECK") == "1"
import numpy as np
import pandas as pd
import src.pose_features as pf
from src.vjepa_probe import cv_scores, score


def main():
    out_path = pf.ROOT / "data/features/pose_features__bonecheck.csv"
    if not out_path.exists():
        pf.feats_path = lambda dataset: out_path
        pf.build_features("squats_v1.csv")
    new = pd.read_csv(out_path)
    old = pd.read_csv(pf.ROOT / "data/features/pose_features.csv")
    old = old.set_index("clip_id").loc[new.clip_id].reset_index()
    rows = []
    for name, f in [("actuel", old), ("contrôle segments", new)]:
        y = (f.result == "no_lift").astype(int).values
        good, yel = f.result == "good", f.yellow_majority.astype(bool)
        for b in ["tous", *sorted(f.broadcast.unique())]:
            m = np.ones(len(f), bool) if b == "tous" else (f.broadcast == b).values
            rows.append({"version": name, "retransmission": b,
                         "redescente_faux_refus": round(float(f.rule_downward[m & good].mean()), 3),
                         "redescente_rappel_jaunes": round(float(f.rule_downward[m & yel].mean()), 3) if (m & yel).any() else None,
                         "non_termine_rappel_jaunes": round(float(f.rule_not_finished[m & yel].mean()), 3) if (m & yel).any() else None,
                         "regle_redescente_prec_eq": score(y[m], f.rule_downward[m].astype(float).values)["balanced_accuracy"]})
        X = f[pf.MODEL_FEATURES].astype(float)
        X = X.fillna(X.median()).values
        for cv in ["athlete", "broadcast"]:
            sc = score(y, cv_scores(X, y, f[cv].values, 0.1))
            rows.append({"version": name, "retransmission": f"logreg CV {cv}",
                         "prec_eq": sc["balanced_accuracy"], "auc": sc["auc"]})
    res = pd.DataFrame(rows)
    res.to_csv(pf.ROOT / "data/predictions/pose_bonecheck.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res.to_string(index=False))


if __name__ == "__main__":
    main()
