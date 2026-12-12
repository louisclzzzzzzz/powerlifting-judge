"""Fusion squelette + V-JEPA sans biais : logit V-JEPA recalculé dans des plis imbriqués.

La fusion de `pose_features.evaluate` empile les variables du squelette et le logit hors pli de
la sonde V-JEPA. Biais : le logit d'un clip d'entraînement vient d'un modèle qui a pu voir le
clip de test. Ici, pour chaque pli externe (une athlète ou une retransmission laissée dehors) :
  1. sur le seul jeu d'entraînement, logit V-JEPA hors pli interne (GroupKFold par athlète) ;
  2. régression logistique « empileuse » sur [variables squelette, logits internes] ;
  3. sur le clip de test : sondes V-JEPA refaites sur tout l'entraînement, puis l'empileuse.
Le clip de test n'entre dans aucun modèle. Comparé, sur les mêmes plis, à la moyenne des
probabilités (juge actuel) et à la fusion biaisée.

Usage (venv .venv-mlx) :
    python -m src.fusion_nested --jobs 4 [--dataset squats_v2.csv]
Sorties : data/predictions/fusion_nested[__<jeu>].{csv,oof.csv,summary.json} (pas de suffixe pour la v1)
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import src.judge as jg
import src.vjepa_probe as vp

PRED = jg.PRED
C_PROBE = 0.1      # sondes V-JEPA et squelette (comme le juge)
C_STACK = 0.01     # empileuse (meilleur C de pose_features.evaluate)
INNER = 5          # plis internes (GroupKFold par athlète)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_proba(X, y, Xte, C):
    if len(set(y)) < 2:
        return np.full(len(Xte), y.mean())
    return jg.model(C).fit(X, y).predict_proba(Xte)[:, 1]


def inner_oof(X, y, athletes, C):
    from sklearn.model_selection import GroupKFold
    p = np.full(len(y), np.nan)
    for tr, te in GroupKFold(INNER).split(X, y, athletes):
        p[te] = fit_proba(X[tr], y[tr], X[te], C)
    return p


def one_fold(tr, te, S, Vs, y, athletes):
    """Probabilités du pli externe `te` pour chaque combinaison (aucun modèle ne voit `te`)."""
    out = {}
    pv_te = [fit_proba(V[tr], y[tr], V[te], C_PROBE) for V in Vs]
    ps_te = fit_proba(S[tr], y[tr], S[te], C_PROBE)
    lv_tr = [logit(inner_oof(V[tr], y[tr], athletes[tr], C_PROBE)) for V in Vs]
    for k in range(len(Vs)):
        out[f"mean{k}"] = (pv_te[k] + ps_te) / 2
        Xtr = np.c_[S[tr], lv_tr[k]]
        out[f"stack{k}"] = fit_proba(Xtr, y[tr], np.c_[S[te], logit(pv_te[k])], C_STACK)
    Xtr = np.c_[S[tr], *lv_tr]
    out["stack_all"] = fit_proba(Xtr, y[tr], np.c_[S[te], *[logit(p) for p in pv_te]], C_STACK)
    Xtr = np.c_[*lv_tr]
    out["vjepa_all"] = fit_proba(Xtr, y[tr], np.c_[*[logit(p) for p in pv_te]], C_STACK)
    for k in range(len(Vs)):
        out[f"vjepa{k}"] = pv_te[k]
    out["squelette"] = ps_te
    return te, out


def biased_stack(S, Vs, y, groups):
    """Fusion telle que dans pose_features.evaluate : logit hors pli global, puis CV."""
    lv = [logit(jg.oof(V, y, groups, C_PROBE)) for V in Vs]
    res = {}
    for k in range(len(Vs)):
        res[f"stack{k}_biaise"] = jg.oof(np.c_[S, lv[k]], y, groups, C_STACK)
    return res


def run(variants: list[str], jobs: int) -> None:
    from joblib import Parallel, delayed
    from sklearn.model_selection import LeaveOneGroupOut
    tables = [jg.table(v) for v in variants]
    df, _, S = tables[0]
    for d, _, _ in tables[1:]:
        assert (d.clip_id.values == df.clip_id.values).all()
    Vs = [t[1] for t in tables]
    y = (df.result == "no_lift").astype(int).values
    athletes = df.athlete.values
    names = {f"vjepa{k}": f"V-JEPA {v}" for k, v in enumerate(variants)}
    names |= {f"mean{k}": f"moyenne squelette + {v}" for k, v in enumerate(variants)}
    names |= {f"stack{k}": f"fusion imbriquée squelette + {v}" for k, v in enumerate(variants)}
    names |= {f"stack{k}_biaise": f"fusion biaisée squelette + {v}" for k, v in enumerate(variants)}
    names |= {"stack_all": "fusion imbriquée squelette + " + " + ".join(variants),
              "vjepa_all": "fusion imbriquée " + " + ".join(variants) + " (sans squelette)",
              "squelette": "squelette"}
    rows, oof = [], df[["clip_id", "athlete", "broadcast", "result", "cards", "reason", "fault"]].copy()
    for cv in ["athlete", "broadcast"]:
        t0 = time.time()
        groups = df[cv].values
        folds = list(LeaveOneGroupOut().split(S, y, groups))
        parts = Parallel(n_jobs=jobs)(delayed(one_fold)(tr, te, S, Vs, y, athletes) for tr, te in folds)
        P = {}
        for te, out in parts:
            for k, p in out.items():
                P.setdefault(k, np.full(len(y), np.nan))[te] = p
        P |= biased_stack(S, Vs, y, groups)
        for k, p in P.items():
            sc = vp.score(y, p)
            per = {b: vp.score(y[m], p[m]) for b in sorted(df.broadcast.unique()) for m in [(df.broadcast == b).values]}
            rows.append({"cv": cv, "modele": names[k], **sc,
                         **{f"auc_{b}": per[b]["auc"] for b in per}})
            oof[f"p__{k}__{cv}"] = p.round(4)
        print(f"cv={cv} : {len(folds)} plis, {time.time() - t0:.0f} s", flush=True)
    res = pd.DataFrame(rows)
    stem = PRED / ("fusion_nested" + ("" if jg.DATASET == "squats_v1.csv" else f"__{jg.Path(jg.DATASET).stem}"))
    res.to_csv(stem.with_suffix(".csv"), index=False)
    oof.to_csv(f"{stem}.oof.csv", index=False)
    json.dump({"dataset": jg.DATASET, "variants": variants, "C_probe": C_PROBE, "C_stack": C_STACK, "inner_folds": INNER,
               "n": len(y), "results": rows}, open(f"{stem}.summary.json", "w"), ensure_ascii=False, indent=1)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res.to_string(index=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variants", nargs="+", default=["vitl", "vitl-crop"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dataset", default="squats_v1.csv")
    a = ap.parse_args(argv)
    jg.DATASET = a.dataset
    run(a.variants, a.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
