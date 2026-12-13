"""Bench et deadlift : V-JEPA 2 apprend-il le décor ? Deux parades testées.

1. Normalisation par retransmission : on retire à chaque embedding la moyenne de sa
   retransmission et on divise par son écart-type. Sans label : permis aussi pour une
   retransmission jamais vue (il faut seulement un lot de ses clips).
2. Recadrage sur l'athlète : même segment « movement » (data/clips/vlm_inputs, 480p), recadré
   en carré autour de l'athlète puis réduit à 256×256, comme au squat (`src.vjepa_crop`).
   Ici, pas de nouvelle détection : les boîtes viennent du suivi du squelette
   (`src.lift_features.track`, pose à 10 i/s). Un carré FIXE par plan de caméra :
     - bench : côté 1,3 × 90e centile de max(largeur, hauteur) de la boîte, centré sur la
       médiane du centre de la boîte (athlète allongée) ;
     - deadlift : même côté, centré horizontalement, ancré aux pieds (bas de boîte + 10 %),
       comme au squat (la boîte grandit quand l'athlète se redresse).
   Plan sans athlète suivie : carré central de la hauteur (comme au squat).

Pilote avant le calcul complet : un échantillon par retransmission (≤ 20 refus + ≤ 30 valides),
et une comparaison APPARIÉE (mêmes clips, mêmes plis) plein cadre / recadré / normalisé.

Sorties :
    data/annotations/lift_vjepa_pilot.csv                  clips du pilote
    data/clips/vlm_inputs_crop/<même nom>.mp4              256×256 (ignoré par git)
    data/features/crop/<clip_id>.npz                       carrés utilisés, coupes
    data/predictions/lift_vjepa_compare__<lift>__<sous-ensemble>.{csv,json}

Usage (venv .venv-mlx) :
    python -m src.lift_vjepa pilot
    python -m src.lift_vjepa crop --lift bench --subset pilot --workers 6
    python -m src.lift_vjepa sheet --lift bench --n 8
    python -m src.vjepa_probe --dataset bench_v1_moments.csv --variant crop extract --model vitl
    python -m src.lift_vjepa noovl --lift bench          # incrustations masquées
    python -m src.lift_vjepa mask --lift bench           # fond gris (SAM 2), après `crop`
    python -m src.vjepa_probe --dataset bench_v1_moments_pilot.csv --variant noovl extract --model vitl
    python -m src.lift_vjepa compare --lift bench --subset pilot

3. Incrustations masquées (`noovl`) : lumières ou badge de verdict, bandeau d'athlète avec les
   cases d'essais, tableau des scores de Reno, peints en noir (zones de configs/broadcasts/).
   Avec la coupe à la fin du mouvement (`--pad-after 0`), c'est le test de fuite des lumières.
4. Fond masqué (`mask`) : recadré, puis tout ce qui n'est pas l'athlète en gris (SAM 2, invite =
   boîte de l'athlète du suivi). 64 images par clip, celles que lit V-JEPA.
5. Direction « retransmission » retirée (INLP) : dans chaque pli, des sondes linéaires apprennent
   à reconnaître la retransmission ; on projette les embeddings hors de leurs directions.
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
FEAT = ROOT / "data" / "features"
PRED = ROOT / "data" / "predictions"
PILOT = ANN / "lift_vjepa_pilot.csv"
MARGIN = 1.3
PAD = (0.5, 1.0)          # marge du segment « movement », identique à src.vjepa_probe


def moments(lift: str) -> pd.DataFrame:
    return pd.read_csv(ANN / f"{lift}_v1_moments.csv")


def subset_ids(lift: str, subset: str) -> list[str]:
    df = moments(lift)
    if subset == "all":
        return df.clip_id.tolist()
    p = pd.read_csv(PILOT)
    return p[p.lift == lift].clip_id.tolist()


# --------------------------------------------------------------------------- pilote
def make_pilot(n_bad: int = 20, n_good: int = 30, seed: int = 0) -> None:
    """Par retransmission : jusqu'à n_bad refus et n_good valides, tirés au hasard.
    On sur-représente les refus pour avoir assez de cas positifs (l'AUC n'en dépend pas)."""
    rows = []
    for lift in ("bench", "deadlift"):
        df = moments(lift)
        df = df[df.result.isin(["good", "no_lift"])]
        for b, g in df.groupby("broadcast"):
            for res, n in (("no_lift", n_bad), ("good", n_good)):
                h = g[g.result == res]
                h = h.sample(min(n, len(h)), random_state=seed)
                rows += [{"lift": lift, "clip_id": c, "broadcast": b, "result": res} for c in h.clip_id]
    out = pd.DataFrame(rows)
    out.to_csv(PILOT, index=False)
    # jeux réduits pour `src.vjepa_probe --dataset` (extraction du pilote seulement)
    for lift in ("bench", "deadlift"):
        m = moments(lift)
        m[m.clip_id.isin(out[out.lift == lift].clip_id)].to_csv(ANN / f"{lift}_v1_moments_pilot.csv", index=False)
    print(out.groupby(["lift", "result"]).size().to_string())
    print(f"→ {PILOT.relative_to(ROOT)}")


# --------------------------------------------------------------------------- recadrage
def squares(lift: str, z2, sel, vt: np.ndarray, vcuts: np.ndarray, sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
    """Carré fixe par plan de la vidéo recadrée. vt = temps (s, clip) de chaque image vidéo."""
    T = len(vt)
    shot = np.cumsum(vcuts)
    pt = z2["t"].astype(float)
    ok = sel >= 0
    bb = np.full((len(pt), 4), np.nan)
    bb[ok] = z2["bbox"][np.where(ok)[0], sel[ok], :4]
    bb[:, [0, 2]] *= sx
    bb[:, [1, 3]] *= sy
    out = np.full((T, 4), np.nan)
    for sid in np.unique(shot):
        idx = np.flatnonzero(shot == sid)
        t0, t1 = vt[idx[0]] - 0.05, vt[idx[-1]] + 0.05
        m = (pt >= t0) & (pt <= t1) & ~np.isnan(bb[:, 0])
        if not m.any():
            continue
        r = bb[m]
        sz = np.percentile(np.maximum(r[:, 2] - r[:, 0], r[:, 3] - r[:, 1]), 90) * MARGIN
        cx = np.median((r[:, 0] + r[:, 2]) / 2)
        if lift == "bench":
            cy = np.median((r[:, 1] + r[:, 3]) / 2)
            out[idx] = [cx - sz / 2, cy - sz / 2, cx + sz / 2, cy + sz / 2]
        else:
            y2 = np.median(r[:, 3]) + 0.10 * sz
            out[idx] = [cx - sz / 2, y2 - sz, cx + sz / 2, y2]
    return out, ~np.isnan(out[:, 0])


def crop_one(args) -> str:
    lift, cid, force = args
    from src.lift_features import track
    from src.vjepa_crop import CUT_THR, OUT_BOX, crop_frame, crop_path, hist, read_all, write_mp4
    from src.vlm_zeroshot import cut_input, segment_for
    try:
        r = moments(lift).set_index("clip_id").loc[cid]
        r = pd.Series({**r.to_dict(), "clip_id": cid})
        _, a, b = segment_for(r, "movement", PAD)
        src = cut_input(cid, "movement", a, b, 480)
        dst = crop_path(src)
        if dst.exists() and not force:
            return f"{cid} déjà fait"
        t0 = time.time()
        fr, fps = read_all(src)
        H = np.stack([hist(f) for f in fr])
        vcuts = np.zeros(len(fr), bool)
        vcuts[1:] = 0.5 * np.abs(np.diff(H, axis=0)).sum(1) > CUT_THR
        z = dict(np.load(FEAT / "pose_lift" / f"{cid}.npz", allow_pickle=True))
        z2, sel, _, _, _ = track(z, lift)
        w0, h0 = (float(v) for v in z["size"])
        sx, sy = fr[0].shape[1] / w0, fr[0].shape[0] / h0
        vt = a + np.arange(len(fr)) / fps
        boxes, ok = squares(lift, z2, sel, vt, vcuts, sx, sy)
        write_mp4([crop_frame(f, bx) for f, bx in zip(fr, boxes)], fps, dst)
        OUT_BOX.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT_BOX / f"{cid}.npz", boxes=boxes.astype(np.float32), ok=ok, cuts=vcuts)
        return f"{cid} {len(fr)} images, athlète {ok.mean():.0%}, {int(vcuts.sum())} coupes, {time.time() - t0:.1f} s"
    except Exception as e:  # noqa: BLE001
        return f"{cid} ERREUR {e!r}"[:300]


def crop(lift: str, subset: str, workers: int, force: bool) -> None:
    from multiprocessing import get_context
    ids = subset_ids(lift, subset)
    print(f"{lift} : {len(ids)} clips à recadrer ({subset})", flush=True)
    with get_context("spawn").Pool(workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(crop_one, [(lift, c, force) for c in ids]), 1):
            print(f"[{i:>4}/{len(ids)}] {msg}", flush=True)


def sheet(lift: str, n: int, out: Path, seed: int = 1) -> None:
    """Planche : par clip, 6 images plein cadre (carré en vert) et la version recadrée."""
    import cv2
    from src.vjepa_crop import OUT_BOX, SIDE, crop_path, read_all
    from src.vlm_zeroshot import cut_input, segment_for
    df = moments(lift).set_index("clip_id")
    done = [c for c in subset_ids(lift, "pilot") if (OUT_BOX / f"{c}.npz").exists()]
    pdf = pd.read_csv(PILOT).set_index("clip_id")
    # un ou deux clips par retransmission
    pick = (pd.Series(done).groupby(pdf.loc[done, "broadcast"].values)
            .apply(lambda s: s.sample(min(len(s), max(1, n // 7)), random_state=seed)).tolist())[:n]
    rows = []
    for cid in pick:
        r = df.loc[cid]
        _, a, b = segment_for(pd.Series({**r.to_dict(), "clip_id": cid}), "movement", PAD)
        src = cut_input(cid, "movement", a, b, 480)
        fr, _ = read_all(src)
        cr, _ = read_all(crop_path(src))
        bx = np.load(OUT_BOX / f"{cid}.npz")["boxes"]
        idx = np.linspace(0, len(fr) - 1, 6).round().astype(int)
        top, bot = [], []
        for i in idx:
            f = fr[i].copy()
            if not np.isnan(bx[i, 0]):
                cv2.rectangle(f, tuple(bx[i, :2].astype(int)), tuple(bx[i, 2:].astype(int)), (0, 255, 0), 3)
            top.append(cv2.resize(f, (int(f.shape[1] * SIDE / f.shape[0]), SIDE)))
            bot.append(cr[min(i, len(cr) - 1)])
        rt, rb = np.concatenate(top, 1), np.concatenate(bot, 1)
        w = max(rt.shape[1], rb.shape[1])
        pad = lambda x: np.pad(x, ((0, 0), (0, w - x.shape[1]), (0, 0)))
        lab = np.zeros((28, w, 3), np.uint8)
        cv2.putText(lab, f"{cid}  {r.broadcast}  {r.result}  ({r.moments_source})", (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        rows.append(np.concatenate([lab, pad(rt), pad(rb)], 0))
    w = max(x.shape[1] for x in rows)
    img = np.concatenate([np.pad(x, ((0, 0), (0, w - x.shape[1]), (0, 0))) for x in rows], 0)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(out)


# --------------------------------------------------------------------------- incrustations
CLIPS = ROOT / "data" / "clips"


def overlay_boxes(broadcast: str, lift: str, margin: int = 12) -> list[list[float]]:
    """Rectangles (x1, y1, x2, y2, image 1280×720) des incrustations connues de la retransmission :
    lumières ou badge de verdict (`overlay_roi.yaml`), bandeau d'athlète avec les cases d'essais
    (`lower_third*.yaml` : ancre + champs), tableau des scores de Reno (`scoreboard.yaml`)."""
    import yaml
    d = ROOT / "configs" / "broadcasts" / broadcast
    out = []
    if (d / "overlay_roi.yaml").exists():
        x, y, w, h = yaml.safe_load(open(d / "overlay_roi.yaml"))["crop_xywh"]
        out.append([x, y, x + w, y + h])
    lt = d / f"lower_third_{lift}.yaml"
    lt = lt if lt.exists() else d / "lower_third.yaml"
    if lt.exists():
        c = yaml.safe_load(open(lt))
        ax1, ay1, ax2, ay2 = c["anchor"]["rect_xyxy"]
        r = [[ax1, ay1, ax2, ay2]] + [[ax1 + f[0], ay1 + f[1], ax1 + f[2], ay1 + f[3]] for f in c["fields"].values()]
        r = np.array(r, float)
        out.append([r[:, 0].min(), r[:, 1].min(), r[:, 2].max(), r[:, 3].max()])
    if (d / "scoreboard.yaml").exists():
        x, y, w, h = yaml.safe_load(open(d / "scoreboard.yaml"))["column_xywh"]
        out.append([x, y, x + w, y + h])
    return [[b[0] - margin, b[1] - margin, b[2] + margin, b[3] + margin] for b in out]


def noovl_one(args) -> str:
    """Segment 480p plein cadre, incrustations peintes en noir → data/clips/vlm_inputs_noovl/."""
    lift, cid, force = args
    from src.vjepa_crop import read_all
    from src.vlm_zeroshot import cut_input, segment_for
    import subprocess
    try:
        r = moments(lift).set_index("clip_id").loc[cid]
        _, a, b = segment_for(pd.Series({**r.to_dict(), "clip_id": cid}), "movement", PAD)
        src = cut_input(cid, "movement", a, b, 480)
        dst = CLIPS / "vlm_inputs_noovl" / src.name
        if dst.exists() and not force:
            return f"{cid} déjà fait"
        fr, fps = read_all(src)
        H, W = fr[0].shape[:2]
        sx, sy = W / 1280, H / 720
        boxes = overlay_boxes(r.broadcast, lift)
        for f in fr:
            for x1, y1, x2, y2 in boxes:
                f[max(0, int(y1 * sy)):int(y2 * sy) + 1, max(0, int(x1 * sx)):int(x2 * sx) + 1] = 0
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.mp4")
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
               "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "fast",
               "-pix_fmt", "yuv420p", str(tmp)]
        subprocess.run(cmd, input=np.stack(fr).tobytes(), check=True)
        tmp.rename(dst)
        return f"{cid} {len(fr)} images, {len(boxes)} zones"
    except Exception as e:  # noqa: BLE001
        return f"{cid} ERREUR {e!r}"[:300]


def noovl(lift: str, subset: str, workers: int, force: bool) -> None:
    from multiprocessing import get_context
    ids = subset_ids(lift, subset)
    print(f"{lift} : {len(ids)} clips, incrustations masquées ({subset})", flush=True)
    with get_context("spawn").Pool(workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(noovl_one, [(lift, c, force) for c in ids]), 1):
            print(f"[{i:>4}/{len(ids)}] {msg}", flush=True)


# --------------------------------------------------------------------------- fond masqué (SAM 2)
SAM_REPO = "facebook/sam2.1-hiera-tiny"
N_FRAMES = 64      # images lues par V-JEPA (vitl fpc64) : on n'écrit que celles-là
GRAY = 127


def athlete_box_per_frame(lift: str, cid: str, vt: np.ndarray, vcuts: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Boîte de l'athlète (480p) pour chaque image vidéo : pose la plus proche dans le même plan."""
    from src.lift_features import track
    z = dict(np.load(FEAT / "pose_lift" / f"{cid}.npz", allow_pickle=True))
    z2, sel, _, _, _ = track(z, lift)
    pt = z2["t"].astype(float)
    ok = sel >= 0
    bb = np.full((len(pt), 4), np.nan)
    bb[ok] = z2["bbox"][np.where(ok)[0], sel[ok], :4]
    bb[:, [0, 2]] *= sx
    bb[:, [1, 3]] *= sy
    shot = np.cumsum(vcuts)
    out = np.full((len(vt), 4), np.nan)
    for sid in np.unique(shot):
        idx = np.flatnonzero(shot == sid)
        m = (pt >= vt[idx[0]] - 0.05) & (pt <= vt[idx[-1]] + 0.05) & ~np.isnan(bb[:, 0])
        if not m.any():
            continue
        tt, bs = pt[m], bb[m]
        for i in idx:
            out[i] = bs[np.argmin(np.abs(tt - vt[i]))]
    return out


def mask(lift: str, subset: str, force: bool, shard: str = "0/1") -> None:
    """Recadré sur l'athlète (mêmes carrés que `crop`) puis fond gris : masque SAM 2 de l'athlète
    (invite = sa boîte), dilaté de 6 px. 64 images par clip (celles que lit V-JEPA)."""
    import cv2
    import torch
    from transformers import Sam2Model, Sam2Processor
    from src.vjepa_crop import CUT_THR, OUT_BOX, SIDE, crop_frame, hist, read_all, write_mp4
    from src.vlm_zeroshot import cut_input, segment_for
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = Sam2Processor.from_pretrained(SAM_REPO)
    model = Sam2Model.from_pretrained(SAM_REPO).to(dev).eval()
    df = moments(lift).set_index("clip_id")
    ids = subset_ids(lift, subset)
    k, n = map(int, shard.split("/"))
    ids = ids[k::n]
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    for j, cid in enumerate(ids, 1):
        t0 = time.time()
        r = df.loc[cid]
        _, a, b = segment_for(pd.Series({**r.to_dict(), "clip_id": cid}), "movement", PAD)
        src = cut_input(cid, "movement", a, b, 480)
        dst = CLIPS / "vlm_inputs_mask" / src.name
        if dst.exists() and not force:
            continue
        sq = np.load(OUT_BOX / f"{cid}.npz")["boxes"]           # carrés de `crop`, un par image
        fr, fps = read_all(src)
        H = np.stack([hist(f) for f in fr])
        vcuts = np.zeros(len(fr), bool)
        vcuts[1:] = 0.5 * np.abs(np.diff(H, axis=0)).sum(1) > CUT_THR
        w0, h0 = (float(v) for v in np.load(FEAT / "pose_lift" / f"{cid}.npz")["size"])
        sx, sy = fr[0].shape[1] / w0, fr[0].shape[0] / h0
        vt = a + np.arange(len(fr)) / fps
        ab = athlete_box_per_frame(lift, cid, vt, vcuts, sx, sy)
        idx = np.linspace(0, len(fr) - 1, N_FRAMES).round().astype(int)
        crops, boxes, have = [], [], []
        for i in idx:
            c = crop_frame(fr[i], sq[i])
            crops.append(c)
            if np.isnan(sq[i, 0]) or np.isnan(ab[i, 0]):
                have.append(False); boxes.append(None)
                continue
            s = (sq[i, 2] - sq[i, 0]) / SIDE                  # pixels 480p par pixel recadré
            bx = (ab[i] - np.r_[sq[i, :2], sq[i, :2]]) / s
            have.append(True); boxes.append(np.clip(bx, 0, SIDE - 1).tolist())
        out = [c.copy() for c in crops]
        sel = [i for i, h in enumerate(have) if h]
        for s0 in range(0, len(sel), 16):
            bt = sel[s0:s0 + 16]
            imgs = [cv2.cvtColor(crops[i], cv2.COLOR_BGR2RGB) for i in bt]
            inp = proc(images=imgs, input_boxes=[[boxes[i]] for i in bt], return_tensors="pt").to(dev)
            with torch.no_grad():
                o = model(**inp, multimask_output=False)
            ms = proc.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"])
            for i, m in zip(bt, ms):
                mk = cv2.dilate(np.asarray(m[0, 0], np.uint8), kern) > 0
                out[i][~mk] = GRAY
        dst.parent.mkdir(parents=True, exist_ok=True)
        write_mp4(out, fps * N_FRAMES / len(fr), dst)
        print(f"[{j:>4}/{len(ids)}] {cid} {len(sel)}/{N_FRAMES} images masquées, {time.time() - t0:.1f} s", flush=True)


# --------------------------------------------------------------------------- comparaison
def inlp(Xtr: np.ndarray, btr: np.ndarray, n_iter: int):
    """Projection itérative sur le noyau (INLP, Ravfogel et al. 2020) : à chaque tour, une sonde
    linéaire apprend à reconnaître la retransmission ; on retire les directions qu'elle utilise.
    Renvoie (scaler, base B) ; transformée : Z − Z B Bᵀ, Z = embeddings standardisés."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    Z = sc.transform(Xtr)
    B = np.zeros((Z.shape[1], 0))
    for _ in range(n_iter):
        Zp = Z - Z @ B @ B.T
        W = LogisticRegression(C=1.0, max_iter=2000).fit(Zp, btr).coef_
        W = W - W @ B @ B.T
        B, _ = np.linalg.qr(np.hstack([B, W.T]))
    return sc, B


def cv_predict_inlp(X, y, groups, bc, train_mask, kind, n_iter, C=0.1, seed=0) -> np.ndarray:
    """Comme `lift_features.cv_predict` (logreg), avec INLP appris sur le pli d'entraînement seul."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
    split = (GroupKFold(n_splits=10, shuffle=True, random_state=seed) if kind == "athlete" else LeaveOneGroupOut())
    p = np.full(len(y), np.nan)
    for tr, te in split.split(X, y, groups):
        tr = tr[train_mask[tr]]
        sc, B = inlp(X[tr], bc[tr], n_iter)
        proj = lambda A: (lambda Z: Z - Z @ B @ B.T)(sc.transform(A))
        Ztr, Zte = proj(X[tr]), proj(X[te])
        mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit((Ztr - mu) / sd, y[tr])
        p[te] = clf.predict_proba((Zte - mu) / sd)[:, 1]
    return p


def broadcast_probe_acc(X: np.ndarray, bc: np.ndarray, n_iter: int) -> float:
    """Précision (5 plis) d'une sonde qui reconnaît la retransmission, après INLP appris sur le pli."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold
    pred = np.empty(len(bc), dtype=object)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, bc):
        sc, B = inlp(X[tr], bc[tr], n_iter) if n_iter else (None, None)
        f = (lambda A: (lambda Z: Z - Z @ B @ B.T)(sc.transform(A))) if n_iter else (lambda A: A)
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(f(X[tr]), bc[tr])
        pred[te] = clf.predict(f(X[te]))
    return float(balanced_accuracy_score(bc, pred.astype(str)))


INLP_ITERS = (1, 5, 20)
VARIANTS = {"plein": "vitl", "recadre": "vitl-crop", "sans_incrust": "vitl-noovl",
            "coupe_fin": "vitl-pad0", "fond_masque": "vitl-mask"}


def per_broadcast_norm(X: np.ndarray, b: np.ndarray) -> np.ndarray:
    """z-score par retransmission (sans label)."""
    X = X.copy()
    for g in np.unique(b):
        m = b == g
        X[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-6)
    return X


def compare(lift: str, subset: str, C: float = 0.1) -> None:
    from src.lift_features import auc_ci, auc_diff_ci, cv_predict
    df = moments(lift)
    df = df[df.clip_id.isin(subset_ids(lift, subset)) & df.result.isin(["good", "no_lift"])].reset_index(drop=True)
    y = (df.result == "no_lift").astype(int).values
    train_mask = ~df.reversed.fillna(False).astype(bool).values
    bc = df.broadcast.astype(str).values
    sets = {}
    for name, d in VARIANTS.items():
        fs = [FEAT / "vjepa2" / d / f"{c}.npz" for c in df.clip_id]
        if not all(f.exists() for f in fs):
            print(f"  {name} : {sum(not f.exists() for f in fs)} embeddings manquants, variante ignorée")
            continue
        X = np.stack([np.load(f)["tmean"].mean(0) for f in fs])
        sets[name] = X
        if name in ("plein", "recadre"):
            sets[name + "+norm"] = per_broadcast_norm(X, bc)
        if name == "plein":
            for k in INLP_ITERS:
                sets[f"plein+inlp{k}"] = X          # projection apprise dans chaque pli
    acc_bc = {}
    if "plein" in sets:
        acc_bc = {f"inlp{k}": round(broadcast_probe_acc(sets["plein"], bc, k), 3) for k in (0,) + INLP_ITERS}
        print(f"  sonde « retransmission » (précision équilibrée, 5 plis, hasard {1 / len(np.unique(bc)):.2f}) : {acc_bc}")
    res, oof = [], df[["clip_id", "broadcast", "athlete", "result"]].copy()
    for kind in ("athlete", "broadcast"):
        groups = (df.athlete if kind == "athlete" else df.broadcast).astype(str).values
        ath = df.athlete.astype(str).values
        for name, X in sets.items():
            if "+inlp" in name:
                p = cv_predict_inlp(X, y, groups, bc, train_mask, kind, int(name.split("inlp")[1]), C)
            else:
                p = cv_predict(X, y, groups, train_mask, kind, "logreg", C)
            oof[f"p_{name}_{kind}"] = p.round(4)
            auc, lo, hi = auc_ci(y, p, ath)
            row = {"cv": kind, "variante": name, "auc": round(auc, 3), "ic_bas": round(lo, 3), "ic_haut": round(hi, 3)}
            if name != "plein" and "plein" in sets:
                d, dlo, dhi = auc_diff_ci(y, p, oof[f"p_plein_{kind}"].values, ath)
                row |= {"gain_vs_plein": round(d, 3), "gain_bas": round(dlo, 3), "gain_haut": round(dhi, 3)}
            if kind == "broadcast":
                from sklearn.metrics import roc_auc_score
                row["par_retransmission"] = {b: round(float(roc_auc_score(y[bc == b], p[bc == b])), 3)
                                             for b in np.unique(bc) if len(set(y[bc == b])) == 2}
            res.append(row)
    tag = f"{lift}__{subset}"
    PRED.mkdir(parents=True, exist_ok=True)
    oof.to_csv(PRED / f"lift_vjepa_compare__{tag}.oof.csv", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k != "par_retransmission"} for r in res]).to_csv(
        PRED / f"lift_vjepa_compare__{tag}.csv", index=False)
    (PRED / f"lift_vjepa_compare__{tag}.json").write_text(json.dumps(
        {"lift": lift, "subset": subset, "n": len(df), "n_refus": int(y.sum()), "C": C,
         "sonde": "LR standardisée, classes équilibrées, moyenne temporelle des tokens",
         "cv": "athlete = GroupKFold 10 ; broadcast = une retransmission laissée dehors",
         "norm": "z-score par retransmission, sans label",
         "inlp": "INLP appris sur le pli d'entraînement (tours de sonde « retransmission » retirés)",
         "sonde_retransmission_ba": acc_bc, "variantes": VARIANTS, "resultats": res}, ensure_ascii=False, indent=2))
    print(f"{lift} / {subset} : {len(df)} essais, {int(y.sum())} refus")
    print(pd.DataFrame([{k: v for k, v in r.items() if k != "par_retransmission"} for r in res]).to_string(index=False))
    for r in res:
        if "par_retransmission" in r:
            print(f"  {r['variante']:<14} " + "  ".join(f"{k[:8]} {v:.2f}" for k, v in r["par_retransmission"].items()))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pilot")
    c = sub.add_parser("crop")
    c.add_argument("--lift", choices=["bench", "deadlift"], required=True)
    c.add_argument("--subset", choices=["pilot", "all"], default="pilot")
    c.add_argument("--workers", type=int, default=6)
    c.add_argument("--force", action="store_true")
    s = sub.add_parser("sheet")
    s.add_argument("--lift", choices=["bench", "deadlift"], required=True)
    s.add_argument("--n", type=int, default=8)
    s.add_argument("--out", type=Path)
    o = sub.add_parser("noovl")
    o.add_argument("--lift", choices=["bench", "deadlift"], required=True)
    o.add_argument("--subset", choices=["pilot", "all"], default="pilot")
    o.add_argument("--workers", type=int, default=6)
    o.add_argument("--force", action="store_true")
    k = sub.add_parser("mask")
    k.add_argument("--lift", choices=["bench", "deadlift"], required=True)
    k.add_argument("--subset", choices=["pilot", "all"], default="pilot")
    k.add_argument("--shard", default="0/1")
    k.add_argument("--force", action="store_true")
    q = sub.add_parser("compare")
    q.add_argument("--lift", choices=["bench", "deadlift"], required=True)
    q.add_argument("--subset", choices=["pilot", "all"], default="pilot")
    a = p.parse_args(argv)
    if a.cmd == "pilot":
        make_pilot()
    elif a.cmd == "crop":
        crop(a.lift, a.subset, a.workers, a.force)
    elif a.cmd == "noovl":
        noovl(a.lift, a.subset, a.workers, a.force)
    elif a.cmd == "mask":
        mask(a.lift, a.subset, a.force, a.shard)
    elif a.cmd == "sheet":
        sheet(a.lift, a.n, a.out or ROOT / "data" / "frames" / "lift_sheets" / f"crop_{a.lift}.jpg")
    else:
        compare(a.lift, a.subset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
