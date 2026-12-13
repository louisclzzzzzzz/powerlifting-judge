"""Squat évalué avec le protocole du bench et du deadlift (src.lift_features.evaluate).

But : un tableau commun aux trois mouvements pour le rapport (docs/rapport/).
Mêmes scores : n° d'essai, contexte, squelette, squelette + contexte (arbres boostés),
V-JEPA 2 + sonde (C = 0,1, moyenne temporelle), fusion = moyenne des rangs.
Mêmes plis : 10 plis groupés par athlète, une retransmission laissée dehors.

Entrées : squats_v7.csv, pose_features__squats_v7.csv, sondes vjepa2_probe__<var>__squats_v7.
Sortie : data/predictions/lift_eval__squat.summary.json (aucun fichier existant écrasé).

Usage : .venv-mlx/bin/python scripts/rapport_squat_meme_protocole.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from src.lift_features import auc_ci, auc_diff_ci, context, cv_predict, referee_ceiling

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "data" / "predictions"
# variables qui ne viennent pas du squelette (labels, temps absolus, échelle de l'image)
NON_SKEL = {"n_frames", "S_px", "t_bottom", "n_red_cards", "n_depth_refs", "depth_flag", "yellow_majority"}


def main() -> None:
    d = pd.read_csv(ROOT / "data" / "annotations" / "squats_v7.csv")
    pf = pd.read_csv(ROOT / "data" / "features" / "pose_features__squats_v7.csv")
    skel = [c for c in pf.columns if (pd.api.types.is_numeric_dtype(pf[c]) or pd.api.types.is_bool_dtype(pf[c])) and c not in NON_SKEL]
    f = d.merge(pf[["clip_id"] + skel], on="clip_id", how="left")
    f = f[f.result.isin(["good", "no_lift"])].reset_index(drop=True)
    y = (f.result == "no_lift").astype(int).values
    train_mask = ~f.reversed.fillna(False).astype(bool).values
    ctx = context(f)
    S = f[skel].values.astype(float)
    sets = {"contexte": ctx.values, "squelette": S, "squelette+contexte": np.hstack([S, ctx.values])}
    oof = pd.DataFrame({"clip_id": f.clip_id, "base_attempt": f.attempt.astype(float)})
    for var in ("vitl", "vitl-crop"):
        for kind in ("athlete", "broadcast"):
            vo = pd.read_csv(PRED / f"vjepa2_probe__{var}__squats_v7__cv-{kind}.oof.csv")
            oof[f"p_vjepa_{var}_{kind}"] = f.clip_id.map(dict(zip(vo.clip_id, vo["p_official__mean__C0.1"])))
    for name, X in sets.items():
        for kind in ("athlete", "broadcast"):
            g = (f.athlete if kind == "athlete" else f.broadcast).astype(str).values
            model = "logreg" if name == "contexte" else "gbt"
            oof[f"p_{name}_{kind}"] = cv_predict(X, y, g, train_mask, kind, model)
    for var in ("vitl", "vitl-crop"):
        for kind in ("athlete", "broadcast"):
            r1 = oof[f"p_squelette+contexte_{kind}"].rank(pct=True)
            r2 = oof[f"p_vjepa_{var}_{kind}"].rank(pct=True)
            oof[f"p_fusion_{var}_{kind}"] = (r1 + r2) / 2
    reason = f.reason.fillna("").astype(str)
    good, nl = (f.result == "good").values, (f.result == "no_lift").values
    pops = {"tous": good | nl, "profondeur": good | (nl & reason.str.contains("profondeur").values)}
    groups = f.athlete.astype(str).values
    res = {}
    for col in [c for c in oof.columns if c.startswith(("p_", "base_"))]:
        p = oof[col].values.astype(float)
        for pop, m in pops.items():
            mm = m & np.isfinite(p)
            auc, lo, hi = auc_ci(y[mm], p[mm], groups[mm], n_boot=500)
            r = {"n": int(mm.sum()), "n_refus": int(y[mm].sum()), "auc": round(auc, 3), "ic95": [round(lo, 3), round(hi, 3)]}
            if col.startswith("p_") and not col.startswith("p_fusion"):
                r["ba"] = round(float(balanced_accuracy_score(y[mm], (p[mm] >= 0.5).astype(int))), 3)
            res[f"{col}|{pop}"] = r
    gains = {}
    for kind in ("athlete", "broadcast"):
        for col in (f"p_squelette+contexte_{kind}", f"p_fusion_vitl_{kind}", f"p_fusion_vitl-crop_{kind}"):
            m = pops["tous"]
            dd, lo, hi = auc_diff_ci(y[m], oof[col].values[m], oof[f"p_contexte_{kind}"].values[m], groups[m])
            gains[f"{col} - contexte"] = [round(dd, 3), round(lo, 3), round(hi, 3)]
    out = {"lift": "squat", "dataset": "squats_v7.csv", "n": int(len(f)), "n_refus": int(y.sum()),
           "athletes": int(f.athlete.nunique()), "retransmissions": f.broadcast.value_counts().to_dict(),
           "plafond_arbitres": referee_ceiling(f), "variables_squelette": skel, "resultats": res, "gains": gains}
    fp = PRED / "lift_eval__squat.summary.json"
    fp.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for k, v in res.items():
        if k.endswith("|tous") or "fusion" in k or "squelette+contexte" in k:
            print(f"{k:45s} {v}")
    print(json.dumps(gains), json.dumps(out["plafond_arbitres"]))
    print(f"→ {fp.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
