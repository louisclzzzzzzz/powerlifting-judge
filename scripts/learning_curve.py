"""Courbe d'apprentissage du juge (moyenne des sondes V-JEPA recadré + squelette, C 0,1).

Question : faut-il plus de vidéos, et de quelle caméra ?
A. Reno seul (même caméra) : chaque session laissée dehors à son tour ; on entraîne sur n autres
   sessions tirées au hasard (5 tirages), avec ou sans Chemnitz + Druskininkai en plus.
   AUC et précision équilibrée sur les prédictions de toutes les sessions de test réunies.
B. Changement de retransmission : on teste sur une retransmission, on entraîne sur une fraction
   des athlètes des deux autres (5 tirages).
Aucun clip de test dans l'entraînement ; groupes = session (A) ou retransmission (B).

Usage : .venv-mlx/bin/python scripts/learning_curve.py [--dataset squats_v2.csv] [--jobs 4]
Sorties : data/predictions/learning_curve__<jeu>.{csv,summary.json}, docs/img/fig_learning_curve__<jeu>.png
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

import src.judge as jg
import src.vjepa_probe as vp

C = 0.1
SEEDS = 5


def fit_pred(X, y, Xte):
    if len(set(y)) < 2:
        return np.full(len(Xte), y.mean())
    return jg.model(C).fit(X, y).predict_proba(Xte)[:, 1]


def judge(tr, te, V, S, y):
    return (fit_pred(V[tr], y[tr], V[te]) + fit_pred(S[tr], y[tr], S[te])) / 2


def task_a(test_sess, n, seed, others, sessions, reno, V, S, y):
    pool = [s for s in sorted(set(sessions[reno])) if s != test_sess]
    rng = np.random.default_rng(seed * 1000 + sorted(set(sessions[reno])).index(test_sess))
    pick = set(rng.choice(pool, size=min(n, len(pool)), replace=False))
    te = np.where(sessions == test_sess)[0]
    tr = np.where(reno & np.isin(sessions, list(pick)))[0]
    if others:
        tr = np.r_[tr, np.where(~reno)[0]]
    return te, judge(tr, te, V, S, y)


def main(argv=None) -> int:
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="squats_v2.csv")
    ap.add_argument("--vjepa", default="vitl-crop")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    jg.DATASET = a.dataset
    df, V, S = jg.table(a.vjepa)
    y = (df.result == "no_lift").astype(int).values
    sessions = df.video_id.values
    reno = (df.broadcast == "reno2026").values
    rows = []

    # A. Reno seul, n sessions d'entraînement
    sess = sorted(set(sessions[reno]))
    ns = sorted({n for n in [1, 2, 4, 8, 12, len(sess) - 1] if 0 < n < len(sess)})
    for others in [False, True]:
        for n in ns + ([0] if others else []):
            for seed in range(SEEDS if 0 < n < len(sess) - 1 else 1):
                parts = Parallel(n_jobs=a.jobs)(delayed(task_a)(s, n, seed, others, sessions, reno, V, S, y)
                                                for s in sess)
                p = np.full(len(y), np.nan)
                for te, pp in parts:
                    p[te] = pp
                m = reno
                n_tr = round(reno.sum() / len(sess) * n)
                rows.append({"exp": "A_reno", "autres_retransmissions": others, "n_sessions": n,
                             "clips_reno_train_approx": n_tr, "seed": seed, **vp.score(y[m], p[m])})
            print(f"A others={others} n={n} fait", flush=True)

    # B. CV retransmission, fraction des athlètes d'entraînement
    for b in sorted(df.broadcast.unique()):
        te = np.where(df.broadcast == b)[0]
        src_ath = np.array(sorted(set(df.athlete[df.broadcast != b])))
        for frac in [0.1, 0.25, 0.5, 0.75, 1.0]:
            for seed in range(SEEDS if frac < 1 else 1):
                rng = np.random.default_rng(seed)
                keep = rng.choice(src_ath, size=max(2, int(frac * len(src_ath))), replace=False)
                tr = np.where((df.broadcast != b).values & df.athlete.isin(keep).values)[0]
                p = judge(tr, te, V, S, y)
                rows.append({"exp": "B_cv_retransmission", "test": b, "fraction_athletes": frac,
                             "n_train": len(tr), "seed": seed, **vp.score(y[te], p)})
        print(f"B {b} fait", flush=True)

    res = pd.DataFrame(rows)
    stem = f"learning_curve__{Path(a.dataset).stem}"
    res.to_csv(jg.PRED / f"{stem}.csv", index=False)
    keys_a = ["exp", "autres_retransmissions", "n_sessions"]
    keys_b = ["exp", "test", "fraction_athletes"]
    agg = []
    for keys, sub in [(keys_a, res[res.exp == "A_reno"]), (keys_b, res[res.exp == "B_cv_retransmission"])]:
        g = sub.groupby(keys).agg(auc=("auc", "mean"), auc_sd=("auc", "std"), ba=("balanced_accuracy", "mean"),
                                  ba_sd=("balanced_accuracy", "std"), n=("seed", "count")).round(3).reset_index()
        agg += g.to_dict("records")
        print(g.to_string(index=False))
    (jg.PRED / f"{stem}.summary.json").write_text(json.dumps(
        {"dataset": a.dataset, "vjepa": a.vjepa, "C": C, "seeds": SEEDS, "results": agg},
        ensure_ascii=False, indent=1, default=str))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    A = pd.DataFrame([r for r in agg if r["exp"] == "A_reno"])
    for others, lab in [(False, "Reno seul"), (True, "Reno + Chemnitz + Druskininkai")]:
        d = A[A.autres_retransmissions == others].sort_values("n_sessions")
        ax[0].errorbar(d.n_sessions, d.auc, yerr=d.auc_sd.fillna(0), marker="o", capsize=3, label=lab)
    ax[0].set(xlabel="sessions de Reno à l'entraînement", ylabel="AUC (sessions de Reno laissées dehors)",
              title="A. Même caméra")
    ax[0].legend(fontsize=8)
    B = pd.DataFrame([r for r in agg if r["exp"] == "B_cv_retransmission"])
    for b, d in B.groupby("test"):
        ax[1].errorbar(d.fraction_athletes, d.auc, yerr=d.auc_sd.fillna(0), marker="o", capsize=3, label=f"test {b}")
    ax[1].set(xlabel="fraction des athlètes des autres retransmissions", ylabel="AUC", title="B. Autre caméra")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    out = ROOT / "docs" / "img" / f"fig_learning_curve__{Path(a.dataset).stem}.png"
    fig.savefig(out, dpi=130)
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
