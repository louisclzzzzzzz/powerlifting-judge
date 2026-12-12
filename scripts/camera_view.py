"""Angle de caméra par clip, estimé depuis le squelette de l'athlète (expérimental).

Indice de frontalité = largeur des épaules à l'écran / longueur du buste (milieu des épaules →
milieu des hanches), médiane sur les images du mouvement où l'athlète est suivi.
De face (ou de dos) l'indice est grand ; de profil il est petit.
Puis : AUC de la profondeur mesurée (depth_max) contre les cartons « profondeur », par tranche d'indice.

    .venv-mlx/bin/python scripts/camera_view.py squats_v2.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import pose_features as pf  # noqa: E402

DS = sys.argv[1] if len(sys.argv) > 1 else "squats_v2.csv"
STEM = Path(DS).stem
OUT = ROOT / "data/predictions" / f"camera_view__{STEM}"


def frontality(cid: str, broadcast: str) -> float:
    z, sel, _, _ = pf.prepare(cid, broadcast)
    k, c = z["kpts"], z["conf"]
    vals = []
    for i in np.where(sel >= 0)[0]:
        p, q = k[i, sel[i]], c[i, sel[i]]
        if min(q[[5, 6, 11, 12]]) < 0.4:
            continue
        sw = abs(p[5, 0] - p[6, 0])
        torso = np.linalg.norm((p[5] + p[6]) / 2 - (p[11] + p[12]) / 2)
        if torso > 1:
            vals.append(sw / torso)
    return float(np.median(vals)) if len(vals) >= 5 else np.nan


def main() -> None:
    d = pd.read_csv(ROOT / "data/annotations" / DS)
    feats = pd.read_csv(ROOT / "data/features" / f"pose_features__{STEM}.csv")[
        ["clip_id", "depth_max", "depth_flag", "result"]]
    rows = []
    for r in d.itertuples():
        try:
            rows.append((r.clip_id, frontality(r.clip_id, r.broadcast)))
        except Exception as e:  # pose absente
            print("échec", r.clip_id, e)
    fr = pd.DataFrame(rows, columns=["clip_id", "frontalite"])
    m = d[["clip_id", "broadcast"]].merge(fr, on="clip_id").merge(feats, on="clip_id")
    m.to_csv(OUT.with_suffix(".csv"), index=False)
    m = m.dropna(subset=["frontalite", "depth_max"])
    # profondeur : refus avec carton « profondeur » contre essais valides
    m = m[(m.result == "good") | (m.depth_flag == 1)]
    y = m.depth_flag == 1
    res = {}
    for name, g in [("tout", m)] + list(m.groupby("broadcast")):
        yy = g.depth_flag == 1
        out = {"n": len(g), "n_profondeur": int(yy.sum()),
               "auc_tout": round(roc_auc_score(yy, -g.depth_max), 3) if 0 < yy.sum() < len(g) else None}
        for lab, sub in g.groupby(pd.qcut(g.frontalite, 3, labels=["profil", "trois-quarts", "face"])):
            ys = sub.depth_flag == 1
            out[str(lab)] = {"n": len(sub), "n_profondeur": int(ys.sum()),
                             "frontalite": [round(sub.frontalite.min(), 2), round(sub.frontalite.max(), 2)],
                             "auc": round(roc_auc_score(ys, -sub.depth_max), 3) if 0 < ys.sum() < len(sub) else None}
        res[name] = out
    json.dump(res, open(OUT.with_suffix(".summary.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
