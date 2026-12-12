"""Erreurs du meilleur juge (fusion imbriquée squelette + V-JEPA recadré), hors pli.
1. Rappel des refus par motif et taux de faux refus, par retransmission (seuil 0,5).
2. Zone « incertain » : deux seuils choisis sur les prédictions CV athlète (part des essais
   renvoyés à un humain), appliqués tels quels aux prédictions CV retransmission.
Usage : .venv-mlx/bin/python scripts/error_analysis.py [squats_v2.csv]
Sortie : data/predictions/error_analysis[__<jeu>].json (pas de suffixe pour la v1)"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

DS = sys.argv[1] if len(sys.argv) > 1 else "squats_v1.csv"
SUF = "" if DS == "squats_v1.csv" else f"__{Path(DS).stem}"
o = pd.read_csv(ROOT / f"data/predictions/fusion_nested{SUF}.oof.csv")
o["fault"] = o.fault.fillna("")
o.loc[(o.result == "no_lift") & (o.fault == ""), "fault"] = "inconnu/mêlé"
y = (o.result == "no_lift").values
K = "stack1"   # squelette + vitl-crop
out = {"modele": "fusion imbriquée squelette + vitl-crop", "n": len(o)}

for cv in ["athlete", "broadcast"]:
    p = o[f"p__{K}__{cv}"].values
    yhat = p >= 0.5
    t = {}
    for b in ["tous", *sorted(o.broadcast.unique())]:
        m = np.ones(len(o), bool) if b == "tous" else (o.broadcast == b).values
        d = {"faux_refus": round(float(yhat[m & ~y].mean()), 3), "n_valides": int((m & ~y).sum())}
        for f in ["profondeur", "remontee", "inconnu/mêlé"]:
            mm = m & y & (o.fault == f).values
            if mm.sum():
                d[f"rappel_{f}"] = f"{yhat[mm].mean():.2f} ({int(yhat[mm].sum())}/{int(mm.sum())})"
        t[b] = d
    out[f"seuil_0.5__cv_{cv}"] = t

# zone incertain : seuils = quantiles des prédictions CV athlète
pa, pb = o[f"p__{K}__athlete"].values, o[f"p__{K}__broadcast"].values
zones = []
for share in [0.0, 0.2, 0.3, 0.4, 0.5]:
    if share == 0:
        lo = hi = 0.5
    else:
        # zone centrée en rang autour du seuil 0,5
        r = (pa >= 0.5).mean()        # part prédite « refus »
        c = 1 - r                     # rang du seuil 0,5
        lo_q, hi_q = max(c - share / 2, 0), min(c + share / 2, 1)
        lo, hi = np.quantile(pa, lo_q), np.quantile(pa, hi_q)
    for cv, p in [("athlete", pa), ("broadcast", pb)]:
        auto_ok, auto_no = p < lo, p >= hi
        unc = ~(auto_ok | auto_no)
        zones.append({"part_visee": share, "cv": cv, "seuil_bas": round(float(lo), 3), "seuil_haut": round(float(hi), 3),
                      "part_humain": round(float(unc.mean()), 3),
                      "erreurs_auto": round(float(((auto_ok & y) | (auto_no & ~y)).sum() / max((~unc).sum(), 1)), 3),
                      "refus_valides_a_tort": round(float((auto_no & ~y).sum() / (~y).sum()), 3),
                      "refus_manques": round(float((auto_ok & y).sum() / y.sum()), 3),
                      "refus_vus_par_humain": round(float((unc & y).sum() / y.sum()), 3)})
out["zone_incertain"] = zones
json.dump(out, open(ROOT / f"data/predictions/error_analysis{SUF}.json", "w"), ensure_ascii=False, indent=1)
for cv in ["athlete", "broadcast"]:
    print(f"--- seuil 0,5, CV {cv}")
    print(pd.DataFrame(out[f"seuil_0.5__cv_{cv}"]).T.to_string())
print("--- zone incertain (seuils choisis en CV athlète)")
print(pd.DataFrame(zones).to_string(index=False))
