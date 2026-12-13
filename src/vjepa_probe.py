"""Baseline « modèle de fondation vidéo » : V-JEPA 2 gelé + sonde linéaire.

1. `extract` : chaque segment « movement » (les mêmes fichiers que la baseline VLM,
   data/clips/vlm_inputs/) passe dans l'encodeur V-JEPA 2 gelé. On garde, par clip :
     - `tmean` : la moyenne spatiale des tokens à chaque pas de temps, forme [T/2, D] ;
     - `pooler` : la sortie du pooler attentif, pour les checkpoints fine-tunés (SSv2, Diving48).
   Sortie : data/features/vjepa2/<modèle>/<clip_id>.npz (ignoré par git).
2. `probe` : régression logistique (standardisée, classes équilibrées) évaluée en
   leave-one-athlete-out : toutes les vidéos d'une athlète sortent ensemble du train.
   Les C sont tous rapportés : aucun n'est choisi sur le test (30 clips, ce serait du sur-ajustement).

Seuls les clips revus (moments clés connus) sont utilisés : les autres n'ont pas de segment
« movement », et mélanger les deux types de segment ferait fuiter le label (les clips non revus
sont presque tous `good`).

Usage (venv .venv-mlx) :
    python -m src.vjepa_probe extract --model vitl
    python -m src.vjepa_probe probe --model vitl
    python -m src.vjepa_probe --dataset squats_v1.csv extract --model vitl
    python -m src.vjepa_probe --dataset squats_v1.csv probe --model vitl --cv broadcast
    python -m src.vjepa_probe --dataset squats_v1.csv --variant crop extract --model vitl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"
FEAT = ROOT / "data" / "features" / "vjepa2"
PRED = ROOT / "data" / "predictions"

MODELS = {
    # alias: (dépôt HF, frames par clip, checkpoint de classification ?)
    "vitl": ("facebook/vjepa2-vitl-fpc64-256", 64, False),
    "vitl-diving48": ("facebook/vjepa2-vitl-fpc32-256-diving48", 32, True),
    "vitl-ssv2": ("facebook/vjepa2-vitl-fpc16-256-ssv2", 16, True),
    "vitg-384": ("facebook/vjepa2-vitg-fpc64-384", 64, False),
}


DATASET = "squats_v0.csv"   # --dataset ; squats_v1.csv = toutes les vidéos (moments revus ou agy)
VARIANT = ""                # --variant crop : entrée recadrée sur l'athlète (src.vjepa_crop)
PAD_AFTER = 1.0             # --pad-after : marge après la fin du mouvement (s). Les vidéos sont
                            # toujours découpées avec 1,0 s ; une marge plus courte tronque la fin
                            # à la lecture (test de fuite : lumières, réactions après la remontée).
DEFAULT_PAD = (0.5, 1.0)
INPUTS_DESC = {"-crop": "data/clips/vlm_inputs_crop (256², athlète)",
               "-noovl": "data/clips/vlm_inputs_noovl (480p, incrustations masquées en noir)",
               "-mask": "data/clips/vlm_inputs_mask (256², athlète, fond gris par SAM 2, 64 images)"}


def suffix() -> str:
    return VARIANT + ("" if PAD_AFTER == DEFAULT_PAD[1] else f"-pad{PAD_AFTER:g}")


def clips_table() -> pd.DataFrame:
    from src.vlm_zeroshot import majority_lights, segment_for
    df = pd.read_csv(ANN / DATASET)
    df = df[df.review_status.isin(["validated", "auto"])].copy()
    segs = [segment_for(r, "movement", DEFAULT_PAD) for _, r in df.iterrows()]
    df["seg_start_s"] = [a for _, a, _ in segs]
    df["seg_end_s"] = [b for _, _, b in segs]
    # fin effective quand --pad-after < 1,0 : fin du mouvement + PAD_AFTER, sans dépasser la vidéo
    df["seg_end_eff_s"] = np.minimum(df.seg_end_s, df.seg_end_s - DEFAULT_PAD[1] + PAD_AFTER)
    df["seg_dur_s"] = df.seg_end_eff_s - df.seg_start_s
    df["lights_majority"] = df.lights.map(majority_lights)
    return df.reset_index(drop=True)


def read_frames(path: Path, n: int, keep: float = 1.0) -> np.ndarray:
    """n images réparties uniformément sur la fraction `keep` du début de la vidéo."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"aucune frame lue : {path}")
    last = max(1, int(round(len(frames) * keep))) - 1
    idx = np.linspace(0, last, n).round().astype(int)
    return np.stack([frames[i] for i in idx])  # T H W C


# --------------------------------------------------------------------------- extraction

def extract(alias: str, force: bool) -> None:
    import torch
    from transformers import AutoModel, AutoVideoProcessor, VJEPA2ForVideoClassification
    from src.vlm_zeroshot import cut_input

    repo, nframes, is_cls = MODELS[alias]
    out_dir = FEAT / (alias + suffix())
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoVideoProcessor.from_pretrained(repo)
    if is_cls:
        full = VJEPA2ForVideoClassification.from_pretrained(repo, dtype=torch.float16).to(dev).eval()
        enc, pooler = full.vjepa2, full.pooler
    else:
        enc, pooler = AutoModel.from_pretrained(repo, dtype=torch.float16).to(dev).eval(), None
    tub = enc.config.tubelet_size

    df = clips_table()
    print(f"{alias} ({repo}) : {len(df)} clips, {nframes} frames, {dev}", flush=True)
    for i, r in df.iterrows():
        dst = out_dir / f"{r.clip_id}.npz"
        if dst.exists() and not force:
            continue
        vid = cut_input(r.clip_id, "movement", r.seg_start_s, r.seg_end_s, 480)
        if VARIANT:
            # -crop : src.vjepa_crop ; -noovl, -mask : src.lift_vjepa (même nom de fichier)
            vid = vid.parent.parent / f"vlm_inputs{VARIANT.replace('-', '_')}" / vid.name
            if not vid.exists():
                print(f"  entrée {VARIANT} manquante : {r.clip_id}", flush=True)
                continue
        keep = (r.seg_end_eff_s - r.seg_start_s) / max(r.seg_end_s - r.seg_start_s, 1e-3)
        frames = read_frames(vid, nframes, keep)
        x = proc(torch.from_numpy(frames).permute(0, 3, 1, 2), return_tensors="pt")
        pv = x["pixel_values_videos"].to(dev, torch.float16)
        t = time.time()
        with torch.no_grad():
            h = enc(pv, skip_predictor=True).last_hidden_state  # 1 N D
            pooled = pooler(h).float().cpu().numpy()[0] if pooler is not None else None
        h = h.float().cpu().numpy()[0]
        tprime = nframes // tub
        tmean = h.reshape(tprime, -1, h.shape[-1]).mean(1)  # T' D
        np.savez_compressed(dst, tmean=tmean.astype(np.float32),
                            **({"pooler": pooled.astype(np.float32)} if pooled is not None else {}))
        print(f"  [{i + 1:>2}/{len(df)}] {r.clip_id} {tuple(pv.shape[1:])} "
              f"→ tokens {h.shape}  {time.time() - t:.1f} s", flush=True)
    (out_dir / "meta.json").write_text(json.dumps(
        {"repo": repo, "nframes": nframes, "segment": f"movement, pad 0.5 s / {PAD_AFTER:g} s",
         "input": INPUTS_DESC.get(VARIANT, "data/clips/vlm_inputs (480p)"), "dtype": "float16"}, indent=2))


# --------------------------------------------------------------------------- sonde

def feature_sets(alias: str, ids: list[str]) -> dict[str, np.ndarray]:
    z = [np.load(FEAT / alias / f"{c}.npz") for c in ids]
    tm = [x["tmean"] for x in z]
    sets = {"mean": np.stack([t.mean(0) for t in tm]),
            "mean+max": np.stack([np.concatenate([t.mean(0), t.max(0)]) for t in tm])}
    if "pooler" in z[0]:
        sets["pooler"] = np.stack([x["pooler"] for x in z])
    return sets


def cv_scores(X: np.ndarray, y: np.ndarray, groups: np.ndarray, C: float) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.full(len(y), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        if len(set(y[tr])) < 2:
            p[te] = y[tr].mean()
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
        clf.fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return p


def score(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    yhat = (p >= 0.5).astype(int)
    return {"accuracy": round(float((yhat == y).mean()), 3),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, yhat)), 3),
            "auc": round(float(roc_auc_score(y, p)), 3) if len(set(y)) > 1 else None,
            "recall_no_lift": round(float(yhat[y == 1].mean()), 3),
            "recall_good": round(float(1 - yhat[y == 0].mean()), 3)}


def probe(alias: str, Cs: list[float], cv: str = "athlete") -> None:
    """cv = athlete (leave-one-athlete-out) ou broadcast (leave-one-broadcast-out : on teste
    sur un angle de caméra jamais vu à l'entraînement)."""
    df = clips_table()
    ids = df.clip_id.tolist()
    sets = feature_sets(alias + suffix(), ids)
    groups = df.athlete.values if cv == "athlete" else df.broadcast.values
    targets = {"official": (df.result == "no_lift").astype(int).values,
               "lights_majority": (df.lights_majority == "no_lift").astype(int).values}
    res, oof = [], pd.DataFrame({"clip_id": ids, "athlete": groups, "result": df.result,
                                 "lights": df.lights})
    for tname, y in targets.items():
        res.append({"target": tname, "features": "majority_class", "C": None,
                    **score(y, np.full(len(y), float(y.mean() >= 0.5)))})
        pdur = cv_scores(df[["seg_dur_s"]].values, y, groups, 1.0)
        res.append({"target": tname, "features": "segment_duration_only", "C": 1.0, **score(y, pdur)})
        for fname, X in sets.items():
            for C in Cs:
                p = cv_scores(X, y, groups, C)
                res.append({"target": tname, "features": fname, "C": C, **score(y, p)})
                oof[f"p_{tname}__{fname}__C{C:g}"] = p.round(3)
    res = pd.DataFrame(res)
    PRED.mkdir(parents=True, exist_ok=True)
    run = f"vjepa2_probe__{alias}{suffix()}" + ("" if DATASET == "squats_v0.csv" else f"__{Path(DATASET).stem}__cv-{cv}")
    if "broadcast" in df.columns:
        oof["broadcast"] = df.broadcast.values
        by = {}
        for col in [c for c in oof.columns if c.startswith("p_official__")]:
            by[col] = {b: score(targets["official"][m], oof[col].values[m])
                       for b in df.broadcast.unique() for m in [(df.broadcast == b).values]}
        by_broadcast = by
    else:
        by_broadcast = None
    oof.to_csv(PRED / f"{run}.oof.csv", index=False)
    res.to_csv(PRED / f"{run}.csv", index=False)
    summary = {"run": run, "model": MODELS[alias][0], "n_clips": len(df),
               "n_athletes": int(df.athlete.nunique()),
               "class_balance_official": df.result.value_counts().to_dict(),
               "class_balance_lights": df.lights_majority.value_counts().to_dict(),
               "dataset": DATASET, "cv": f"leave-one-{cv}-out", "Cs": Cs, "results": res.to_dict("records"),
               "by_broadcast_official": by_broadcast}
    (PRED / f"{run}.summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"{run} : {len(df)} clips, {df.athlete.nunique()} athlètes, CV leave-one-{cv}-out")
    print(res.to_string(index=False))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="squats_v0.csv", help="fichier dans data/annotations")
    p.add_argument("--variant", choices=["", "crop", "noovl", "mask"], default="",
                   help="crop : recadrée sur l'athlète ; noovl : incrustations masquées ; mask : fond masqué (src.lift_vjepa)")
    p.add_argument("--pad-after", type=float, default=1.0, help="marge après la fin du mouvement (≤ 1,0 s)")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--model", choices=MODELS, default="vitl")
    e.add_argument("--force", action="store_true")
    q = sub.add_parser("probe")
    q.add_argument("--model", choices=MODELS, default="vitl")
    q.add_argument("--C", nargs="*", type=float, default=[0.01, 0.1, 1.0])
    q.add_argument("--cv", choices=["athlete", "broadcast"], default="athlete")
    a = p.parse_args(argv)
    global DATASET, VARIANT, PAD_AFTER
    DATASET = a.dataset
    VARIANT = f"-{a.variant}" if a.variant else ""
    PAD_AFTER = a.pad_after
    assert PAD_AFTER <= DEFAULT_PAD[1], "les vidéos sont découpées avec 1,0 s après le mouvement"
    if a.cmd == "extract":
        extract(a.model, a.force)
    else:
        probe(a.model, a.C, a.cv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
