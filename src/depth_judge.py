"""Juge de profondeur (PLAN_PROFONDEUR.md, étape 1).

Sous-commandes (venv .venv-mlx, depuis pl-judge/) :

    eval     évaluation de référence sur la population « profondeur » (bases + sondes disponibles)
    crop     recadrage serré hanche-genou autour du point bas (pose déjà extraite, pas de détection)
    sheet    planche de contrôle des recadrages
    extract  V-JEPA 2 ViT-L sur les recadrages : moyenne temporelle + grille de jetons 4 × 4
    attn     sonde attentive sur la grille de jetons (prédictions hors pli)

Population et métriques (voir PLAN_PROFONDEUR.md) :
- population : essais `good` + refus dont le motif contient `profondeur` ; les autres refus
  (non terminé, autre faute, motif inconnu) sont exclus ;
- `y_depth` = refus pour profondeur ; `n_depth` = nombre d'arbitres qui signalent la profondeur
  (cartons rouges ; à Reno, lumières rouges quand le badge dit « NOT DEEP ENOUGH ») ;
- M1 : AUC (et précision équilibrée pour les sondes probabilistes) refus profondeur contre valides ;
- M2 : AUC refus profondeur contre valides sans aucun carton profondeur ;
- M3 : Spearman entre le score et `n_depth`.
Validation croisée : par athlète (10 plis groupés) et par retransmission (une laissée dehors).

Recadrage (`crop`) : point bas = image la plus basse de la hanche selon la pose (repère compensé
de la caméra), gardé s'il est à moins de 0,75 s du point bas annoté, sinon point bas annoté.
Fenêtre de ± 1 s. Carré centré sur le milieu hanche-genou (lissé par plan), côté = SCALE × tibia
(80e centile par plan), lu sur le clip 720p `data/clips/<clip_id>.mp4`, réduit à 256².

Recadrage stabilisé (`--stable`, 12 déc.) : mêmes point bas et côté, mais dans chaque plan le centre
suit une droite (ajustement robuste sur la fenêtre, pour suivre un panoramique lent) au lieu de la pose
image par image ; les positions à plus d'un tiers de côté de la référence (aide, autre personne) sont
écartées ; interpolation à chaque image vidéo (plus d'escalier à 15 i/s). Dossiers suffixés `stab`
(ex. depth_crop_s3stab, vitl-depth-s3stab).

Sorties (ignorées par git) :
    data/clips/depth_crop_s<SCALE>/<clip_id>.mp4
    data/features/depth_crop_s<SCALE>/<clip_id>.npz     t, centres, côtés, point bas, ok
    data/features/vjepa2/vitl-depth-s<SCALE>/<clip_id>.npz   tmean [32, 1024], grid [16, 16, 1024] fp16
    data/predictions/depth_eval__<jeu>.{csv,summary.json}, depth_attn__<variante>__<jeu>.oof.csv
"""

from __future__ import annotations

import argparse
import os
import warnings
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="y_pred contains classes")
ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"
CLIPS = ROOT / "data" / "clips"
FEAT = ROOT / "data" / "features"
PRED = ROOT / "data" / "predictions"
SIDE = 256
WIN = 1.0          # ± secondes autour du point bas
SNAP = 0.75        # écart max entre point bas de la pose et point bas annoté
REPO = "facebook/vjepa2-vitl-fpc64-256"
NFRAMES = 64


STABLE = False     # --stable : recadrage stabilisé, dossiers suffixés « stab »
# PL_GROUP_FILTER=1 : choix de l'athlète corrigé (pose_features.GROUP_FILTER, 12 déc.) ; recadrages,
# variables squelette et évaluation suffixés « g », sans toucher aux fichiers de référence
GROUP = os.environ.get("PL_GROUP_FILTER") == "1"


def tag(scale: float) -> str:
    return f"s{scale:g}" + ("stab" if STABLE else "") + ("g" if GROUP else "")


def crop_dirs(scale: float) -> tuple[Path, Path]:
    return CLIPS / f"depth_crop_{tag(scale)}", FEAT / f"depth_crop_{tag(scale)}"


def feat_dir(scale: float) -> Path:
    return FEAT / "vjepa2" / f"vitl-depth-{tag(scale)}"


# --------------------------------------------------------------------------- données

def load(dataset: str) -> pd.DataFrame:
    """Tous les essais jugés, avec n_depth, y_depth et le masque de population."""
    d = pd.read_csv(ANN / dataset)
    d = d[d.review_status.isin(["validated", "auto"]) & d.result.isin(["good", "no_lift"])].copy()
    reason = d.reason.fillna("").astype(str)
    notes = d.notes.fillna("").astype(str)
    n_red = d.cards.fillna("").astype(str).str.count("R")
    badge = notes.str.contains("NOT DEEP ENOUGH")
    d["n_depth"] = np.where(badge, d.lights.fillna("").astype(str).str.count("R"), n_red)
    d["y_depth"] = ((d.result == "no_lift") & reason.str.contains("profondeur")).astype(int)
    d["in_pop"] = (d.result == "good") | (d.y_depth == 1)
    d["attempt"] = pd.to_numeric(d.attempt, errors="coerce")
    for c in ("t_start", "t_bottom", "t_move_start", "t_move_end"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.reset_index(drop=True)


# --------------------------------------------------------------------------- métriques

def metrics(df: pd.DataFrame, score: np.ndarray, prob: bool = False) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    s = pd.Series(score, index=df.index)
    m = df.in_pop & s.notna()
    y = df.y_depth[m]
    out = {"n": int(m.sum()), "n_refus": int(y.sum())}
    out["M1_auc"] = round(float(roc_auc_score(y, s[m])), 3) if y.nunique() > 1 else None
    if prob:
        out["M1_pe"] = round(float(balanced_accuracy_score(y, s[m] >= 0.5)), 3)
    clean = m & ((df.y_depth == 1) | (df.n_depth == 0))
    yc = df.y_depth[clean]
    out["M2_auc"] = round(float(roc_auc_score(yc, s[clean])), 3) if yc.nunique() > 1 else None
    out["M3_spearman"] = round(float(spearmanr(s[m], df.n_depth[m]).correlation), 3)
    return out


def folds(df: pd.DataFrame, cv: str):
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
    idx = np.flatnonzero(df.in_pop.values)
    if cv == "athlete":
        g = df.athlete.values[idx]
        split = GroupKFold(n_splits=min(10, len(set(g)))).split(idx, groups=g)
    else:
        g = df.broadcast.values[idx]
        split = LeaveOneGroupOut().split(idx, groups=g)
    for tr, te in split:
        yield idx[tr], idx[te]


def linear_oof(df: pd.DataFrame, X: np.ndarray, cv: str, kind: str, C: float) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.full(len(df), np.nan)
    for tr, te in folds(df, cv):
        if kind == "logit":
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
            m.fit(X[tr], df.y_depth.values[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        else:
            m = make_pipeline(StandardScaler(), Ridge(alpha=C))
            m.fit(X[tr], df.n_depth.values[tr])
            p[te] = m.predict(X[te])
    return p


# --------------------------------------------------------------------------- évaluation

FUSION_VARIANT = "vitl-depth-s3"   # sonde attentive retenue pour le juge officiel (nuit du 10 déc.)


def fusion_score(*scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Moyenne des rangs centiles de plusieurs scores, calculée sur la population (NaN ailleurs)."""
    n = len(scores[0])
    out = np.full(n, np.nan)
    ok = mask.copy()
    for x in scores:
        ok &= ~np.isnan(x)
    out[ok] = np.mean([pd.Series(x[ok]).rank(pct=True).values for x in scores], axis=0)
    return out


def evaluate(dataset: str) -> None:
    stem = Path(dataset).stem
    out_stem = stem + ("__g" if GROUP else "")
    fusion_variant = FUSION_VARIANT + ("g" if GROUP else "")
    df = load(dataset)
    rows, oof = [], pd.DataFrame({"clip_id": df.clip_id, "athlete": df.athlete, "broadcast": df.broadcast,
                                  "result": df.result, "reason": df.reason, "n_depth": df.n_depth,
                                  "y_depth": df.y_depth, "in_pop": df.in_pop})

    def add(name: str, cv: str, score, prob=False):
        r = {"modele": name, "cv": cv, **metrics(df, np.asarray(score, float), prob)}
        for b, g in df.groupby("broadcast"):
            sub = metrics(df.loc[g.index], np.asarray(score, float)[g.index], prob)
            r[f"M1_{b}"] = sub["M1_auc"]
        rows.append(r)
        oof[f"{name}__{cv}"] = np.round(np.asarray(score, float), 4)

    # bases sans apprentissage (identiques pour les deux CV)
    add("n_essai", "-", df.attempt.values)
    pf_path = FEAT / f"pose_features__{out_stem}.csv"
    if pf_path.exists():
        pf = df[["clip_id"]].merge(pd.read_csv(pf_path)[["clip_id", "depth_max", "thigh_angle_max"]],
                                   on="clip_id", how="left")
        add("squelette_depth_max", "-", -pf.depth_max.values)
        add("squelette_angle_cuisse", "-", -pf.thigh_angle_max.values)
    else:
        print(f"pas de variables squelette pour {stem} ({pf_path.name})")
    jp = PRED / f"judge__vitl-crop__{stem}.oof.csv"
    if jp.exists():
        j = df[["clip_id"]].merge(pd.read_csv(jp), on="clip_id", how="left")
        for cv in ("athlete", "broadcast"):
            add("juge_actuel_p_nolift", cv, j[f"p_nolift__{cv}"].values, prob=False)
    else:
        print(f"pas de juge pour {stem} ({jp.name})")

    # sondes linéaires sur les embeddings disponibles
    variants = {"vitl-crop": FEAT / "vjepa2" / "vitl-crop"}
    variants.update({p.name: p for p in sorted((FEAT / "vjepa2").glob("vitl-depth-s*"))})
    for name, d in variants.items():
        have = np.array([(d / f"{c}.npz").exists() for c in df.clip_id])
        cover = have[df.in_pop.values].mean()
        if cover < 0.95:
            print(f"{name} : {cover:.0%} des essais seulement, ignoré")
            continue
        X = np.zeros((len(df), 1024), np.float32)
        for i in np.flatnonzero(have):
            X[i] = np.load(d / f"{df.clip_id[i]}.npz")["tmean"].mean(0)
        sub = df.copy()
        sub.loc[~have, "in_pop"] = False
        for cv in ("athlete", "broadcast"):
            for kind, C in (("logit", 0.01), ("logit", 0.1), ("ridge", 1000.0)):
                p = linear_oof(sub, X, cv, kind, C)
                add(f"{name}__{kind}_C{C:g}", cv, p, prob=(kind == "logit"))

    # sondes attentives déjà calculées
    for f in sorted(PRED.glob(f"depth_attn__*__{stem}.oof.csv")):
        a = df[["clip_id"]].merge(pd.read_csv(f), on="clip_id", how="left")
        v = f.name.split("__")[1]
        for cv in ("athlete", "broadcast"):
            if f"p__{cv}" in a:
                add(f"attn_{v}", cv, a[f"p__{cv}"].values, prob=True)
                add(f"attn_{v}_ndepth", cv, a[f"n__{cv}"].values)

    # juge de profondeur officiel : moyenne des rangs (juge actuel, sonde attentive FUSION_VARIANT,
    # angle de cuisse du squelette). Pas d'apprentissage dans la fusion : les entrées sont déjà hors
    # pli (le squelette n'apprend rien), donc pas de fuite. Le squelette compte surtout de profil.
    official = None
    for cv in ("athlete", "broadcast"):
        cols = [f"juge_actuel_p_nolift__{cv}", f"attn_{fusion_variant}_ndepth__{cv}", "squelette_angle_cuisse__-"]
        if all(c in oof for c in cols):
            add("juge_profondeur_2", cv, fusion_score(*(oof[c].values for c in cols[:2]), mask=df.in_pop.values))
            s = fusion_score(*(oof[c].values for c in cols), mask=df.in_pop.values)
            add("juge_profondeur", cv, s)
            official = official if official is not None else {}
            official[cv] = s
    if official:
        out = oof[["clip_id", "athlete", "broadcast", "result", "reason", "n_depth", "y_depth", "in_pop"]].copy()
        for cv, s in official.items():
            out[f"score__{cv}"] = np.round(s, 4)
        out.to_csv(PRED / f"depth_judge__{out_stem}.csv", index=False)

    res = pd.DataFrame(rows)
    PRED.mkdir(parents=True, exist_ok=True)
    res.to_csv(PRED / f"depth_eval__{out_stem}.csv", index=False)
    oof.to_csv(PRED / f"depth_eval__{out_stem}.oof.csv", index=False)
    pop = df[df.in_pop]
    summary = {"dataset": dataset, "date": time.strftime("%Y-%m-%d %H:%M"),
               "population": {"n": int(len(pop)), "refus_profondeur": int(pop.y_depth.sum()),
                              "n_depth": pop.n_depth.value_counts().sort_index().to_dict(),
                              "par_retransmission": pop.groupby("broadcast").y_depth.agg(["size", "sum"]).to_dict("index")},
               "resultats": res.to_dict("records")}
    (PRED / f"depth_eval__{out_stem}.summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"{stem} : population {len(pop)} essais, {int(pop.y_depth.sum())} refus pour profondeur")
        print(res[["modele", "cv", "n", "M1_auc", "M1_pe", "M2_auc", "M3_spearman"]
                  if "M1_pe" in res else ["modele", "cv", "n", "M1_auc", "M2_auc", "M3_spearman"]].to_string(index=False))


# --------------------------------------------------------------------------- recadrage

def _fill(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return x
    return np.interp(t, t[ok], x[ok])


def plan_crop(row, scale: float) -> dict:
    """Point bas, centres et côtés du carré (repère image de la pose) pour un essai."""
    from src import pose_features as pf
    z, sel, cuts, A = pf.prepare(row.clip_id, row.broadcast)
    t = z["t"].astype(float)
    s = pf.series(z, sel)                         # repère image, pour recadrer
    tb_ann = row.t_bottom - row.t_start if np.isfinite(row.t_bottom) else np.nan
    tb_pose = np.nan
    try:
        f, _ = pf.clip_features(z, sel, cuts, A)  # repère compensé, pour le point bas
        tb_pose = f.get("t_bottom", np.nan)
    except Exception:
        pass
    if np.isfinite(tb_pose) and (not np.isfinite(tb_ann) or abs(tb_pose - tb_ann) <= SNAP):
        tb, src = tb_pose, "pose"
    elif np.isfinite(tb_ann):
        tb, src = tb_ann, "annote"
    else:
        raise ValueError("point bas inconnu")
    cx = (s["hip"][:, 0] + s["knee"][:, 0]) / 2
    cy = (s["hip"][:, 1] + s["knee"][:, 1]) / 2
    shot = np.cumsum(cuts)
    side = np.full(len(t), np.nan)
    gl = np.nanpercentile(s["shin"], 80) if np.isfinite(s["shin"]).any() else np.nan
    for k in np.unique(shot):
        m = shot == k
        v = s["shin"][m]
        side[m] = np.nanpercentile(v, 80) if np.isfinite(v).sum() >= 3 else gl
        # lissage par plan : médiane glissante sur ~0,3 s
        for arr in (cx, cy):
            seg = arr[m].copy()
            w = 9
            if np.isfinite(seg).sum() >= 3:
                sm = pd.Series(seg).rolling(w, center=True, min_periods=1).median().values
                arr[m] = np.where(np.isfinite(seg), sm, np.nan)
    ok = np.isfinite(cx) & np.isfinite(cy)
    if STABLE:
        cx, cy, side, ok = _stabilize(t, shot, cx, cy, side, s["shin"], tb)
        ok_win = ok[np.abs(t - tb) <= WIN]
    cx, cy, side = _fill(cx, t), _fill(cy, t), _fill(side, t)
    out = {"t": t, "shot": shot, "cx": cx, "cy": cy, "side": side * scale, "ok": ok, "tb": float(tb), "tb_src": src,
            "size": z["size"]}
    if STABLE:
        out["ok_frac"] = float(ok_win.mean()) if len(ok_win) else 0.0
    return out


def _stabilize(t, shot, cx, cy, side, shin, tb):
    """Cadre stable par plan, sur la fenêtre ± (WIN + 0,3 s). Référence = la position la plus dense
    (nombre de positions à moins d'un tibia, pondéré par la proximité du point bas dans le plan du
    point bas) : c'est une vraie position de l'athlète, jamais un point entre deux personnes. Les
    positions à plus d'un tibia (1/3 du côté) de la référence sont écartées (aide, autre personne) ;
    centre = droite ajustée sur les positions retenues (suit un panoramique lent) ou leur médiane.
    Le côté reste celui du plan entier (80e centile du tibia), plus stable que sur la seule fenêtre."""
    cx, cy = cx.copy(), cy.copy()
    ok = np.zeros(len(t), bool)
    win = np.abs(t - tb) <= WIN + 0.3
    kb = shot[int(np.argmin(np.abs(t - tb)))]
    for k in np.unique(shot[win]):
        m = (shot == k) & win
        good = np.flatnonzero(m & np.isfinite(cx) & np.isfinite(cy))
        sd = np.nanmedian(side[m]) if np.isfinite(side[m]).any() else np.nan
        if len(good) < 3 or not np.isfinite(sd):
            continue
        P = np.stack([cx[good], cy[good]], 1)
        close = np.linalg.norm(P[:, None] - P[None], axis=-1) <= sd
        w = np.exp(-np.abs(t[good] - tb) / 0.5) if k == kb else np.ones(len(good))
        i = int(np.argmax(close.astype(float) @ w))
        rx, ry = np.median(P[close[i]], 0)
        inl = good[np.hypot(cx[good] - rx, cy[good] - ry) <= sd]
        if len(inl) < 3:
            inl = good[close[i]]
        tt = t[inl]
        if tt.max() - tt.min() >= 0.5:                            # assez long : droite (panoramique lent)
            fx, fy = np.polyfit(tt, cx[inl], 1), np.polyfit(tt, cy[inl], 1)
            cx[m], cy[m] = np.polyval(fx, t[m]), np.polyval(fy, t[m])
        else:
            cx[m], cy[m] = np.median(cx[inl]), np.median(cy[inl])
        ok[inl] = True
    keep = win & np.isfinite(cx)
    cx[~keep], cy[~keep] = np.nan, np.nan
    return cx, cy, side, ok


def crop_one(row, scale: float, force: bool) -> str:
    import cv2
    out_vid, out_box = crop_dirs(scale)
    dst = out_vid / f"{row.clip_id}.mp4"
    if dst.exists() and not force:
        return "déjà fait"
    p = plan_crop(row, scale)
    if not np.isfinite(p["cx"]).any() or not np.isfinite(p["side"]).any():
        raise ValueError("pas d'athlète suivie")
    cap = cv2.VideoCapture(str(CLIPS / f"{row.clip_id}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sx, sy = W / float(p["size"][0]), H / float(p["size"][1])
    f0 = max(int(round((p["tb"] - WIN) * fps)), 0)
    f1 = int(round((p["tb"] + WIN) * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    frames, centers = [], []
    for fi in range(f0, f1 + 1):
        ok, img = cap.read()
        if not ok:
            break
        tv = fi / fps
        k = int(np.argmin(np.abs(p["t"] - tv)))
        if STABLE:                       # interpolation entre deux poses du même plan
            j = int(np.clip(np.searchsorted(p["t"], tv), 1, len(p["t"]) - 1))
            if p["shot"][j - 1] == p["shot"][j]:
                c = np.array([np.interp(tv, p["t"], p["cx"]) * sx, np.interp(tv, p["t"], p["cy"]) * sy])
            else:
                c = np.array([p["cx"][k] * sx, p["cy"][k] * sy])
        else:
            c = np.array([p["cx"][k] * sx, p["cy"][k] * sy])
        sd = max(p["side"][k] * sx, 32.0)
        x1, y1 = (c - sd / 2).round().astype(int)
        sdi = int(round(sd))
        canvas = np.zeros((sdi, sdi, 3), np.uint8)
        ax1, ay1, ax2, ay2 = max(x1, 0), max(y1, 0), min(x1 + sdi, W), min(y1 + sdi, H)
        if ax2 > ax1 and ay2 > ay1:
            canvas[ay1 - y1:ay2 - y1, ax1 - x1:ax2 - x1] = img[ay1:ay2, ax1:ax2]
        frames.append(cv2.resize(canvas, (SIDE, SIDE), interpolation=cv2.INTER_AREA))
        centers.append([tv, c[0], c[1], sd])
    cap.release()
    if len(frames) < 8:
        raise ValueError(f"{len(frames)} images lues")
    out_vid.mkdir(parents=True, exist_ok=True)
    out_box.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{SIDE}x{SIDE}",
           "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "fast",
           "-pix_fmt", "yuv420p", str(tmp)]
    subprocess.run(cmd, input=np.stack(frames).tobytes(), check=True)
    tmp.rename(dst)
    k0 = int(np.argmin(np.abs(p["t"] - p["tb"])))
    np.savez_compressed(out_box / f"{row.clip_id}.npz", frames=np.array(centers, np.float32),
                        tb=p["tb"], tb_src=p["tb_src"], ok_frac=p.get("ok_frac", float(p["ok"].mean())),
                        ok_bottom=bool(p["ok"][k0]))
    return f"{len(frames)} images, point bas {p['tb']:.2f} s ({p['tb_src']}), suivi {p.get('ok_frac', p['ok'].mean()):.0%}"


def crop(dataset: str, scale: float, shard: str, only: list[str] | None, force: bool) -> None:
    df = load(dataset)
    if only:
        df = df[df.clip_id.isin(only)]
    k, n = map(int, shard.split("/"))
    df = df.iloc[k::n]
    nok = 0
    for i, r in enumerate(df.itertuples()):
        t0 = time.time()
        try:
            msg = crop_one(r, scale, force)
            nok += 1
        except Exception as e:  # un clip raté ne doit pas arrêter la nuit
            msg = f"ÉCHEC {type(e).__name__}: {e}"
        print(f"[{i + 1:>4}/{len(df)}] {r.clip_id} {msg} ({time.time() - t0:.1f} s)", flush=True)
    print(f"fini : {nok}/{len(df)}", flush=True)


def sheet(dataset: str, scale: float, n: int = 24) -> None:
    """Planche : 5 images par essai (la 3e = point bas), refus profondeur et valides mêlés."""
    import cv2
    df = load(dataset)
    out_vid, _ = crop_dirs(scale)
    df = df[df.in_pop & df.clip_id.map(lambda c: (out_vid / f"{c}.mp4").exists())]
    rng = np.random.default_rng(0)
    pick = []
    for b, g in df.groupby("broadcast"):
        for yv in (1, 0):
            gg = g[g.y_depth == yv]
            pick += list(gg.clip_id.values[rng.permutation(len(gg))[: max(1, n // (2 * df.broadcast.nunique()))]])
    rows = []
    lab = df.set_index("clip_id")
    for cid in pick:
        cap = cv2.VideoCapture(str(out_vid / f"{cid}.mp4"))
        fr = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(f)
        cap.release()
        idx = np.linspace(0, len(fr) - 1, 5).round().astype(int)
        row = np.concatenate([fr[i] for i in idx], 1)
        r = lab.loc[cid]
        txt = f"{cid} {r.broadcast} {r.result} n_depth={r.n_depth}"
        cv2.putText(row, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        rows.append(row)
    dst = ROOT / "logs" / f"depth_crop_sheet_{tag(scale)}.jpg"
    cv2.imwrite(str(dst), np.concatenate(rows, 0))
    print(dst)


# --------------------------------------------------------------------------- extraction

def extract(dataset: str, scale: float, force: bool) -> None:
    import cv2
    import torch
    from transformers import AutoModel, AutoVideoProcessor
    df = load(dataset)
    out_vid, _ = crop_dirs(scale)
    out = feat_dir(scale)
    out.mkdir(parents=True, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoVideoProcessor.from_pretrained(REPO)
    enc = AutoModel.from_pretrained(REPO, dtype=torch.float16).to(dev).eval()
    tub = enc.config.tubelet_size
    print(f"{REPO} sur {dev}, {len(df)} essais", flush=True)
    for i, r in enumerate(df.itertuples()):
        dst = out / f"{r.clip_id}.npz"
        src = out_vid / f"{r.clip_id}.mp4"
        if (dst.exists() and not force) or not src.exists():
            continue
        cap = cv2.VideoCapture(str(src))
        fr = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()
        idx = np.linspace(0, len(fr) - 1, NFRAMES).round().astype(int)
        x = proc(torch.from_numpy(np.stack([fr[j] for j in idx])).permute(0, 3, 1, 2), return_tensors="pt")
        t0 = time.time()
        with torch.no_grad():
            h = enc(x["pixel_values_videos"].to(dev, torch.float16), skip_predictor=True).last_hidden_state
        h = h.float().cpu().numpy()[0]
        tp = NFRAMES // tub
        g = int(round(np.sqrt(h.shape[0] // tp)))
        h = h.reshape(tp, g, g, -1)
        tmean = h.mean((1, 2))
        # grille réduite : 2 pas de temps → 1, blocs 4 × 4 → 1 jeton ; [16, 16, D]
        q = g // 4
        grid = h.reshape(tp // 2, 2, 4, q, 4, q, -1).mean((1, 3, 5)).reshape(tp // 2, 16, -1)
        np.savez_compressed(dst, tmean=tmean.astype(np.float32), grid=grid.astype(np.float16))
        if i % 50 == 0:
            print(f"[{i + 1:>4}/{len(df)}] {r.clip_id} {time.time() - t0:.1f} s", flush=True)
    (out / "meta.json").write_text(json.dumps({"repo": REPO, "nframes": NFRAMES, "input": str(out_vid.relative_to(ROOT)),
                                               "tmean": "[T'=32, D]", "grid": "[16 pas, 4×4 blocs, D] float16"}, indent=1))
    print("fini", flush=True)


# --------------------------------------------------------------------------- sonde attentive

def attn(dataset: str, scale: float, epochs: int, seeds: int, center: bool = False) -> None:
    """Sonde attentive hors pli. `center` : retire à chaque essai la moyenne des jetons de sa
    retransmission (position par position), pour effacer le décor fixe. Sans label : la moyenne
    de la retransmission test est calculée sur ses propres vidéos, ce qui reste honnête."""
    import torch
    from torch import nn
    stem = Path(dataset).stem
    df = load(dataset)
    d = feat_dir(scale)
    have = np.array([(d / f"{c}.npz").exists() for c in df.clip_id])
    df.loc[~have, "in_pop"] = False
    idx_all = np.flatnonzero(have)
    X = np.zeros((len(df), 256, 1024), np.float16)
    for i in idx_all:
        X[i] = np.load(d / f"{df.clip_id[i]}.npz")["grid"].reshape(256, -1)
    if center:
        for b in df.broadcast.unique():
            ii = idx_all[df.broadcast.values[idx_all] == b]
            X[ii] = (X[ii].astype(np.float32) - X[ii].astype(np.float32).mean(0, keepdims=True)).astype(np.float16)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    Xt = torch.from_numpy(X)
    yb = torch.tensor(df.y_depth.values, dtype=torch.float32)
    yn = torch.tensor(df.n_depth.values / 3.0, dtype=torch.float32)

    class Probe(nn.Module):
        def __init__(self, dim=1024, h=256, heads=4, p=0.2):
            super().__init__()
            self.norm, self.proj = nn.LayerNorm(dim), nn.Linear(dim, h)
            self.q = nn.Parameter(torch.randn(1, 1, h) * 0.02)
            self.att = nn.MultiheadAttention(h, heads, dropout=p, batch_first=True)
            self.drop, self.out = nn.Dropout(p), nn.Linear(h, 2)

        def forward(self, x):
            z = self.proj(self.norm(x))
            o, _ = self.att(self.q.expand(len(x), -1, -1), z, z)
            return self.out(self.drop(o[:, 0]))

    res = pd.DataFrame({"clip_id": df.clip_id})
    for cv in ("athlete", "broadcast"):
        pb, pn = np.full(len(df), np.nan), np.full(len(df), np.nan)
        for fi, (tr, te) in enumerate(folds(df, cv)):
            acc_b, acc_n = np.zeros(len(te)), np.zeros(len(te))
            pos = float(yb[tr].sum())
            pw = torch.tensor((len(tr) - pos) / max(pos, 1.0), device=dev)
            for seed in range(seeds):
                torch.manual_seed(seed)
                m = Probe().to(dev)
                opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.05)
                rng = np.random.default_rng(seed)
                for ep in range(epochs):
                    m.train()
                    for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 64)):
                        xb = Xt[b].to(dev, torch.float32)
                        o = m(xb)
                        loss = (nn.functional.binary_cross_entropy_with_logits(o[:, 0], yb[b].to(dev), pos_weight=pw)
                                + nn.functional.mse_loss(o[:, 1], yn[b].to(dev)))
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                m.eval()
                with torch.no_grad():
                    o = torch.cat([m(Xt[b].to(dev, torch.float32)).cpu() for b in np.array_split(te, max(1, len(te) // 128))])
                acc_b += torch.sigmoid(o[:, 0]).numpy()
                acc_n += o[:, 1].numpy() * 3.0
            pb[te], pn[te] = acc_b / seeds, acc_n / seeds
            print(f"{cv} pli {fi + 1} : {len(tr)} entraînement, {len(te)} test", flush=True)
        res[f"p__{cv}"] = pb.round(4)
        res[f"n__{cv}"] = pn.round(4)
        print(cv, metrics(df, pb, prob=True), flush=True)
    out = PRED / f"depth_attn__vitl-depth-{tag(scale)}{'-centre' if center else ''}__{stem}.oof.csv"
    res.to_csv(out, index=False)
    print(out, flush=True)


# --------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="squats_v7.csv")
    p.add_argument("--scale", type=float, default=2.2, help="côté du carré en longueurs de tibia")
    p.add_argument("--stable", action="store_true", help="recadrage stabilisé (dossiers suffixés « stab »)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("eval")
    c = sub.add_parser("crop")
    c.add_argument("--shard", default="0/1")
    c.add_argument("--only", help="identifiants séparés par des virgules (--only=a,b)")
    c.add_argument("--force", action="store_true")
    c.add_argument("--threads", type=int, default=0)
    sub.add_parser("sheet")
    e = sub.add_parser("extract")
    e.add_argument("--force", action="store_true")
    a_ = sub.add_parser("attn")
    a_.add_argument("--epochs", type=int, default=30)
    a_.add_argument("--seeds", type=int, default=3)
    a_.add_argument("--center", action="store_true", help="retirer la moyenne des jetons par retransmission")
    a = p.parse_args(argv)
    global STABLE
    STABLE = a.stable
    if a.cmd == "eval":
        evaluate(a.dataset)
    elif a.cmd == "crop":
        if a.threads:
            from src.pose_extract import limit_threads
            limit_threads(a.threads)
        crop(a.dataset, a.scale, a.shard, a.only.split(",") if a.only else None, a.force)
    elif a.cmd == "sheet":
        sheet(a.dataset, a.scale)
    elif a.cmd == "extract":
        extract(a.dataset, a.scale, a.force)
    else:
        attn(a.dataset, a.scale, a.epochs, a.seeds, a.center)
    return 0


if __name__ == "__main__":
    sys.exit(main())
