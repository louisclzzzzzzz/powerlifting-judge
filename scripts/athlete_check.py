"""Contrôle du choix de l'athlète (pose_features.athlete_track) contre la révision à la main du 12 déc.

Vérité :
  - file profil : clics hanche / genou de l'utilisateur au point bas → la personne dont la hanche
    est la plus proche du clic est l'athlète ;
  - files recadrages / erreurs : « mauvaise_personne » ou note « spoteur » → faux ; « bon » → juste
    (au moins au point bas).
Usage : .venv-mlx/bin/python scripts/athlete_check.py [--track module.fonction]
"""
from __future__ import annotations
import argparse, importlib, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import pose_features as pf

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"


def mid(kp, a, b):
    return np.nanmean(np.stack([kp[..., a, :], kp[..., b, :]]), 0)


def truth() -> pd.DataFrame:
    R = pd.read_csv(ANN / "depth_review.csv", dtype=str).fillna("")
    Q = pd.read_csv(ANN / "depth_review_queues.csv")
    ds = pd.read_csv(ANN / "squats_v7.csv").set_index("clip_id")
    R = R.merge(Q[["queue", "clip_id", "t_bas_annote_clip"]], on=["queue", "clip_id"], how="left")
    rows = []
    for r in R.itertuples():
        b = ds.broadcast.get(r.clip_id)
        if r.queue == "profil" and r.hanche_x:
            t = float(r.t_bas_clip) if r.t_bas_clip else r.t_bas_annote_clip
            rows.append(dict(clip_id=r.clip_id, broadcast=b, kind="clic", t=t,
                             hx=float(r.hanche_x), hy=float(r.hanche_y)))
        elif r.queue in ("recadrages", "erreurs"):
            bad = r.recadrage == "mauvaise_personne" or "spoteur" in r.note.lower()
            good = r.recadrage == "bon" or (r.queue == "erreurs" and not bad and r.cause in
                                            ("angle_camera", "vraie_erreur_modele", "label_douteux"))
            if bad or good:
                rows.append(dict(clip_id=r.clip_id, broadcast=b, kind="faux" if bad else "juste",
                                 t=r.t_bas_annote_clip, hx=np.nan, hy=np.nan))
    return pd.DataFrame(rows)


def check(track=None) -> pd.DataFrame:
    T = truth()
    out = []
    for r in T.itertuples():
        z, sel, cuts, A = pf.prepare(r.clip_id, r.broadcast)
        if track is not None:
            sel = track(z, cuts, sel)
        t = z["t"].astype(float)
        W, H = map(float, z["size"])
        res = dict(clip_id=r.clip_id, broadcast=r.broadcast, kind=r.kind)
        if r.kind == "clic":
            i = int(np.argmin(np.abs(t - r.t)))
            hips = mid(z["kpts"][i], pf.LHI, pf.RHI) / [W, H]
            d = np.hypot(hips[:, 0] - r.hx, hips[:, 1] - r.hy)
            d[np.isnan(d)] = np.inf
            res["ok"] = bool(sel[i] >= 0 and np.argmin(d) == sel[i] and d[sel[i]] < 0.08)
        else:
            # « faux » : on ne sait pas qui est l'athlète, on regarde seulement si le choix a changé
            res["ok"] = np.nan
        res["sel_bottom"] = int(sel[int(np.argmin(np.abs(t - r.t)))]) if np.isfinite(r.t) else -9
        out.append(res)
    return pd.DataFrame(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--track"); a = a.parse_args()
    tr = None
    if a.track:
        m, f = a.track.rsplit(".", 1); tr = getattr(importlib.import_module(m), f)
    c = check(tr)
    print(c.groupby("kind").agg(n=("clip_id", "size"), ok=("ok", "mean")).to_string())
    print(c[(c.kind == "clic") & (c.ok == False)].to_string(index=False))
