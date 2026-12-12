"""Test « nouvelle caméra » : combien de clips étiquetés d'un angle inconnu faut-il pour
récupérer la perte du leave-one-broadcast-out ?

Pour chaque diffusion cible B (testée comme angle jamais vu) :
  - on tire k clips étiquetés de B (par athlètes entières, pour ne pas fuiter une athlète
    entre calibrage et test), k ∈ {0, 10, 20, 40, 80} ;
  - stratégie `seuil`  : sonde entraînée sur les autres diffusions, seul le seuil de décision
    est choisi sur les k clips (balanced accuracy maximale) ;
  - stratégie `ajout`  : les k clips sont ajoutés à l'entraînement (poids ×w), seuil 0,5 ;
  - stratégie `les deux` : ajout + seuil choisi sur les k clips (prédictions en CV interne, 4 plis par athlète).
  - référence `athlète` : leave-one-athlete-out restreint à B (toutes les autres données B
    disponibles), le plafond « on a beaucoup de données de cette caméra ».
On évalue sur les clips restants de B. 20 tirages par k.

Sortie : data/predictions/vjepa2_calib__<modèle>__<features>.csv / .summary.json

Usage (venv .venv-mlx) :
    python -m src.vjepa_calib --model vitl --features mean --C 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import src.vjepa_probe as vp


def fit(X, y, C, w=None):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    clf.fit(X, y, logisticregression__sample_weight=w)
    return clf


def best_threshold(y, p) -> float:
    if len(set(y)) < 2:
        return 0.5
    cands = np.unique(np.concatenate([p, [0.5]]))
    # milieu entre valeurs successives, pour un seuil qui généralise un peu mieux
    mids = (cands[:-1] + cands[1:]) / 2 if len(cands) > 1 else cands
    ba = [balanced_accuracy_score(y, (p >= t).astype(int)) for t in mids]
    best = np.flatnonzero(np.isclose(ba, max(ba)))
    return float(np.median(mids[best]))


def metrics(y, p, thr) -> dict:
    yhat = (p >= thr).astype(int)
    return {"ba": balanced_accuracy_score(y, yhat),
            "auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
            "rec_nl": yhat[y == 1].mean(), "rec_good": 1 - yhat[y == 0].mean()}


def draw_calib(ath: np.ndarray, y: np.ndarray, k: int, rng) -> np.ndarray:
    """Masque de calibrage : athlètes tirées au hasard jusqu'à ≥ k clips, avec au moins un
    no_lift et un good si possible (sinon le seuil n'est pas choisissable)."""
    if k == 0:
        return np.zeros(len(y), bool)
    for _ in range(50):
        order = rng.permutation(np.unique(ath))
        m = np.zeros(len(y), bool)
        for a in order:
            m |= ath == a
            if m.sum() >= k:
                break
        if len(set(y[m])) == 2:
            return m
    return m


def run(alias: str, feat: str, C: float, ks: list[int], seeds: int, w_add: float, variant: str,
        dataset: str = "squats_v1.csv") -> None:
    vp.DATASET = dataset
    df = vp.clips_table()
    keep = df.result.isin(["good", "no_lift"]).values
    df = df[keep].reset_index(drop=True)
    X = vp.feature_sets(alias + variant, df.clip_id.tolist())[feat]
    y = (df.result == "no_lift").astype(int).values
    ath, bc = df.athlete.values, df.broadcast.values
    rows = []
    for b in sorted(set(bc)):
        tgt = bc == b
        src = ~tgt
        base = fit(X[src], y[src], C)
        p_base = base.predict_proba(X[tgt])[:, 1]
        yt, at, Xt = y[tgt], ath[tgt], X[tgt]
        for k in ks:
            if k > 0.6 * tgt.sum():   # il faut garder assez de clips de test
                continue
            for s in range(seeds if k else 1):
                rng = np.random.default_rng(s)
                cal = draw_calib(at, yt, k, rng)
                te = ~cal
                r0 = {"broadcast": b, "k": k, "k_real": int(cal.sum()), "seed": s, "n_test": int(te.sum())}
                rows.append({**r0, "strategy": "aucun", **metrics(yt[te], p_base[te], 0.5)})
                if k == 0:
                    continue
                thr = best_threshold(yt[cal], p_base[cal])
                rows.append({**r0, "strategy": "seuil", **metrics(yt[te], p_base[te], thr)})
                Xa = np.concatenate([X[src], Xt[cal]])
                ya = np.concatenate([y[src], yt[cal]])
                wa = np.concatenate([np.ones(src.sum()), np.full(cal.sum(), w_add)])
                p_add = fit(Xa, ya, C, wa).predict_proba(Xt[te])[:, 1]
                rows.append({**r0, "strategy": "ajout", **metrics(yt[te], p_add, 0.5)})
                # seuil sur les k clips, mais avec des prédictions hors échantillon (CV par athlète)
                pc = np.full(cal.sum(), np.nan)
                ac, Xc, yc = at[cal], Xt[cal], yt[cal]
                ua = np.unique(ac)
                fold = {a: i % 4 for i, a in enumerate(rng.permutation(ua))}
                fa = np.array([fold[a] for a in ac])
                for f in np.unique(fa):
                    o = fa == f
                    Xi = np.concatenate([X[src], Xc[~o]])
                    yi = np.concatenate([y[src], yc[~o]])
                    wi = np.concatenate([np.ones(src.sum()), np.full((~o).sum(), w_add)])
                    pc[o] = fit(Xi, yi, C, wi).predict_proba(Xc[o])[:, 1]
                thr2 = best_threshold(yc, pc)
                rows.append({**r0, "strategy": "ajout+seuil", **metrics(yt[te], p_add, thr2)})
        # plafond : leave-one-athlete-out avec tout le reste (autres diffusions + reste de B)
        p_loao = vp.cv_scores(X, y, ath, C)[tgt]
        rows.append({"broadcast": b, "k": -1, "k_real": int(tgt.sum()), "seed": 0, "n_test": int(tgt.sum()),
                     "strategy": "plafond (CV athlète)", **metrics(yt, p_loao, 0.5)})
        print(f"{b} fait", flush=True)
    res = pd.DataFrame(rows)
    agg = (res.groupby(["broadcast", "strategy", "k"])
           .agg(k_real=("k_real", "mean"), ba=("ba", "mean"), ba_sd=("ba", "std"), auc=("auc", "mean"),
                rec_nl=("rec_nl", "mean"), rec_good=("rec_good", "mean"), n=("seed", "count"))
           .round(3).reset_index())
    run_name = f"vjepa2_calib__{alias}{variant}__{feat}__C{C:g}" + ("" if dataset == "squats_v1.csv" else f"__{Path(dataset).stem}")
    res.to_csv(vp.PRED / f"{run_name}.csv", index=False)
    (vp.PRED / f"{run_name}.summary.json").write_text(json.dumps(
        {"run": run_name, "C": C, "w_add": w_add, "seeds": seeds, "ks": ks,
         "results": agg.to_dict("records")}, ensure_ascii=False, indent=2, default=str))
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(agg.to_string(index=False))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="vitl")
    p.add_argument("--variant", default="", help="suffixe du dossier de features, ex. -crop")
    p.add_argument("--features", default="mean")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--k", nargs="*", type=int, default=[0, 10, 20, 40, 80])
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--w-add", type=float, default=3.0, help="poids des clips de la caméra cible ajoutés")
    p.add_argument("--dataset", default="squats_v1.csv")
    a = p.parse_args(argv)
    run(a.model, a.features, a.C, a.k, a.seeds, a.w_add, a.variant, a.dataset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
