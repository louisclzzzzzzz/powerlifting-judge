"""Compare le choix de l'athlète au point bas, avec et sans PL_GROUP_FILTER, sur tout un jeu.
Sortie : logs/athlete_compare.csv (clip, personne choisie avant / après, positions des hanches)."""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import pose_features as pf


def one(a):
    cid, b, tb = a
    out = {"clip_id": cid, "broadcast": b}
    try:
        res = {}
        for flag in (False, True):
            pf.GROUP_FILTER = flag
            z, sel, cuts, A = pf.prepare(cid, b)
            t = z["t"].astype(float)
            win = np.abs(t - tb) <= 1.0
            i = int(np.argmin(np.abs(t - tb)))
            res[flag] = (sel, i, win)
        (s0, i, win), (s1, _, _) = res[False], res[True]
        out.update(sel_avant=int(s0[i]), sel_apres=int(s1[i]), diff_fenetre=float((s0[win] != s1[win]).mean()))
    except Exception as e:
        out["err"] = str(e)[:80]
    return out


if __name__ == "__main__":
    ds = pd.read_csv(pf.ROOT / "data" / "annotations" / "squats_v7.csv")
    ds = ds[ds.t_bottom.notna()]
    args = [(r.clip_id, r.broadcast, r.t_bottom - r.t_start) for r in ds.itertuples()
            if (pf.POSE / f"{r.clip_id}.npz").exists()]
    with Pool(4) as p:
        rows = p.map(one, args, chunksize=8)
    df = pd.DataFrame(rows)
    df.to_csv(pf.ROOT / "logs" / "athlete_compare.csv", index=False)
    df["change"] = df.sel_avant != df.sel_apres
    print(df.groupby("broadcast").agg(n=("clip_id", "size"), change_bas=("change", "mean"),
                                      diff_fenetre=("diff_fenetre", "mean")).round(3).to_string())
    print("total : point bas changé", int(df.change.sum()), "/", len(df))
