"""Juge complet : verdict (V-JEPA recadré + squelette), motif du refus, explication par un VLM.

1. `evaluate` : prédictions hors pli (CV par athlète et par retransmission) de
   - P(refus) = moyenne de deux sondes : V-JEPA 2 (embeddings `--vjepa`, moyenne temporelle,
     régression logistique C 0,1) et squelette (`pose_features.MODEL_FEATURES`, régression
     logistique C 0,1). La moyenne est la combinaison la plus robuste d'un angle à l'autre
     (journal du 8 déc., 15:48).
   - P(profondeur | refus) : même schéma, entraîné sur les refus dont le motif est connu et
     unique : `profondeur_insuffisante` contre « remontée » (`autre_faute_ou_essai_non_termine`,
     `verrouillage_ou_remontee`). Motifs mêlés ou inconnus exclus.
   Sorties : data/predictions/judge__<vjepa>.oof.csv / .summary.json
2. `explain` : pour un échantillon de clips, le VLM (Qwen3.5-9B, MLX) reçoit 3 images clés
   recadrées (début, point bas, fin), la décision et le motif prédits HORS PLI (CV athlète) et
   les mesures du squelette, et rédige l'explication. Il ne décide pas : à ce volume de données,
   le VLM seul ne voit pas la faute (LoRA : AUC 0,48). On vérifie qu'il ne contredit pas le
   motif donné et ce qu'il dit de la profondeur.
   Sorties : data/predictions/judge_explain__<vjepa>.jsonl, data/frames/judge/<clip>.jpg,
   data/frames/judge/index.html (planche lisible : images, verdicts, explication).

Usage (venv .venv-mlx) :
    python -m src.judge evaluate --vjepa vitl-crop
    python -m src.judge explain --vjepa vitl-crop --n 40
    python -m src.judge --dataset squats_v2.csv evaluate --vjepa vitl-crop
"""

from __future__ import annotations

import argparse
import html
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import src.vjepa_probe as vp

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "data" / "predictions"
FRAMES = ROOT / "data" / "frames" / "judge"
DATASET = "squats_v1.csv"   # --dataset (squats_v2.csv : + sessions de Reno)
VLM = "mlx-community/Qwen3.5-9B-MLX-8bit"
DEPTH = {"profondeur_insuffisante"}
RECOVERY = {"autre_faute_ou_essai_non_termine", "autre_faute_ou_essai_non_termine/essai_non_termine",
            "verrouillage_ou_remontee"}


def tag(vjepa: str) -> str:
    return vjepa + ("" if DATASET == "squats_v1.csv" else f"__{Path(DATASET).stem}")


def table(vjepa: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    from src.pose_features import MODEL_FEATURES, feats_path
    vp.DATASET = DATASET
    pad = vjepa.split("-pad")[1] if "-pad" in vjepa else None
    if pad is not None:
        vp.PAD_AFTER = float(pad)
    df = vp.clips_table()
    df = df[df.result.isin(["good", "no_lift"])].reset_index(drop=True)
    pose = pd.read_csv(feats_path(DATASET)).set_index("clip_id")
    S = pose.reindex(df.clip_id)[MODEL_FEATURES].astype(float).values
    V = vp.feature_sets(vjepa, df.clip_id.tolist())["mean"]
    df = df.join(pose.reindex(df.clip_id)[["depth_max", "knee_angle_min", "recovery", "knee_ext_end",
                                           "locked", "n_stalls", "ascent_time"]].reset_index(drop=True))
    df["fault"] = np.where(df.reason.isin(DEPTH), "profondeur",
                           np.where(df.reason.isin(RECOVERY), "remontee", ""))
    return df, V, S


def model(C: float):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def oof(X: np.ndarray, y: np.ndarray, groups: np.ndarray, C: float) -> np.ndarray:
    from sklearn.model_selection import LeaveOneGroupOut
    p = np.full(len(y), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        if len(set(y[tr])) < 2:
            p[te] = y[tr].mean()
            continue
        p[te] = model(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def evaluate(vjepa: str, C: float = 0.1) -> None:
    df, V, S = table(vjepa)
    y = (df.result == "no_lift").astype(int).values
    out = df[["clip_id", "athlete", "broadcast", "result", "lights", "cards", "reason", "fault"]].copy()
    res = []
    for cv in ["athlete", "broadcast"]:
        g = df[cv].values
        pv, ps = oof(V, y, g, C), oof(S, y, g, C)
        for name, p in [("vjepa", pv), ("squelette", ps), ("juge (moyenne)", (pv + ps) / 2)]:
            res.append({"tache": "verdict", "cv": cv, "modele": name, "n": len(y), **vp.score(y, p),
                        "par_retransmission": {b: vp.score(y[m], p[m]) for b in sorted(df.broadcast.unique())
                                               for m in [(df.broadcast == b).values]}})
        out[f"p_nolift_vjepa__{cv}"], out[f"p_nolift_squelette__{cv}"] = pv.round(3), ps.round(3)
        out[f"p_nolift__{cv}"] = ((pv + ps) / 2).round(3)
    # motif, parmi les refus au motif connu et unique (CV athlète seulement : trop peu de refus
    # de profondeur hors de Reno et Chemnitz pour une CV par retransmission parlante)
    m = (df.result == "no_lift").values & (df.fault != "").values
    yf = (df.fault[m] == "profondeur").astype(int).values
    g = df.athlete.values[m]
    pv, ps = oof(V[m], yf, g, C), oof(S[m], yf, g, C)
    rule = -df.depth_max.values[m]          # profondeur mesurée seule (plus haut = moins profond)
    from sklearn.metrics import roc_auc_score
    for name, p in [("vjepa", pv), ("squelette", ps), ("juge (moyenne)", (pv + ps) / 2)]:
        res.append({"tache": "motif profondeur vs remontee", "cv": "athlete", "modele": name, "n": int(m.sum()),
                    **vp.score(yf, p)})
    ok = np.isfinite(rule)
    res.append({"tache": "motif profondeur vs remontee", "cv": "aucune (mesure brute)",
                "modele": "profondeur mesurée seule", "n": int(ok.sum()),
                "auc": round(float(roc_auc_score(yf[ok], rule[ok])), 3)})
    out["p_depth__athlete"] = np.nan
    out.loc[m, "p_depth__athlete"] = ((pv + ps) / 2).round(3)
    # motif prédit pour tous les refus (modèle entraîné sur les autres athlètes) : pour l'explication
    pd_all = np.full(len(df), np.nan)
    for a in df.athlete.unique():
        te = (df.athlete == a).values & (df.result == "no_lift").values
        tr = m & ~(df.athlete == a).values
        if te.any():
            Vtr = model(C).fit(V[tr], (df.fault[tr] == "profondeur").astype(int).values)
            Str = model(C).fit(S[tr], (df.fault[tr] == "profondeur").astype(int).values)
            pd_all[te] = (Vtr.predict_proba(V[te])[:, 1] + Str.predict_proba(S[te])[:, 1]) / 2
    out["p_depth_any__athlete"] = pd_all.round(3)
    run = f"judge__{tag(vjepa)}"
    out.to_csv(PRED / f"{run}.oof.csv", index=False)
    (PRED / f"{run}.summary.json").write_text(json.dumps(
        {"run": run, "vjepa": vjepa, "C": C, "n": len(df), "class_balance": df.result.value_counts().to_dict(),
         "faults": df.fault[df.result == "no_lift"].replace("", "inconnu/mêlé").value_counts().to_dict(),
         "results": res}, ensure_ascii=False, indent=2, default=str))
    flat = pd.DataFrame([{k: v for k, v in r.items() if k != "par_retransmission"} for r in res])
    with pd.option_context("display.width", 200):
        print(flat.to_string(index=False))
        for r in res:
            if "par_retransmission" in r and r["modele"] == "juge (moyenne)":
                print(r["cv"], {b: (s["balanced_accuracy"], s["auc"]) for b, s in r["par_retransmission"].items()})


# --------------------------------------------------------------------------- explication

PROMPT = """Tu es arbitre international de force athlétique (IPF). Les 3 images montrent un essai \
de squat, recadré sur l'athlète : 1) début de la descente, 2) point bas, 3) fin de la remontée.

La décision est déjà prise par le jury et tu ne la discutes pas. Ton rôle : l'expliquer à \
l'athlète en 2 à 3 phrases.

DÉCISION : {decision}.
MOTIF À EXPLIQUER : {motif}

Règles IPF du squat (un seul manquement suffit pour un refus) :
- profondeur : le pli de la hanche doit descendre sous le sommet du genou ;
- remontée : pas de redescente de la barre pendant la remontée, et l'athlète doit finir debout, \
genoux verrouillés (tendus) ;
- autres : pieds qui bougent, coudes qui touchent les cuisses, aide des suiveurs.

Mesures automatiques du squelette, bruitées (surtout de face) :
- au point bas : {depth} ;
- angle minimal du genou : {knee} ;
- hauteur regagnée en fin d'essai : {recovery} ; arrêts pendant la remontée : {stalls}.

Consignes :
- explique UNIQUEMENT le motif ci-dessus ; ne mentionne aucune autre faute ;
- pour un essai valide, dis que la profondeur est atteinte et que la remontée est complète ;
- appuie-toi sur ce que montrent les images ; si une mesure contredit la décision, ne la cite pas ;
- pas de pourcentage de probabilité dans le texte.

Réponds uniquement par un objet JSON :
{{"explication": "...", "faute_citee": "profondeur" ou "remontee" ou "aucune", \
"profondeur_visible": "suffisante" ou "insuffisante" ou "incertaine"}}"""


def key_frames(r, size: int = 384) -> list:
    """Images clés recadrées sur l'athlète (boîtes de src.vjepa_crop, sur l'entrée 480p)."""
    import cv2
    from PIL import Image
    from src.vjepa_crop import OUT_BOX, crop_frame, read_all
    from src.vlm_zeroshot import cut_input
    src = cut_input(r.clip_id, "movement", r.seg_start_s, r.seg_end_s, 480)
    fr, fps = read_all(src)
    z = np.load(OUT_BOX / f"{r.clip_id}.npz")
    t0 = r.t_start + r.seg_start_s
    ts = [r.t_move_start, r.t_bottom if pd.notna(r.t_bottom) else (r.t_move_start + r.t_move_end) / 2, r.t_move_end]
    out = []
    for t in ts:
        i = int(np.clip(round((t - t0) * fps), 0, len(fr) - 1))
        im = crop_frame(fr[i], z["boxes"][i])
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_CUBIC)
        out.append(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
    return out


def fmt(x, unit="", nd=2):
    return "inconnue" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}{unit}".replace(".", ",")


def explain(vjepa: str, n: int, seed: int, max_tokens: int) -> None:
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from src.vlm_zeroshot import parse_answer
    df, _, _ = table(vjepa)
    o = pd.read_csv(PRED / f"judge__{tag(vjepa)}.oof.csv").set_index("clip_id")
    df = df.join(o[["p_nolift__athlete", "p_depth_any__athlete"]], on="clip_id")
    # échantillon équilibré : par retransmission, refus au motif connu + bons essais
    rng = np.random.default_rng(seed)
    pick = []
    for b, g in df.groupby("broadcast"):
        k = max(1, n // 6)
        for sub in [g[(g.result == "no_lift") & (g.fault != "")], g[g.result == "good"]]:
            pick += list(sub.clip_id.values[rng.permutation(len(sub))[:k]])
    df = df.set_index("clip_id").loc[pick].reset_index()
    FRAMES.mkdir(parents=True, exist_ok=True)
    model, proc = load(VLM)
    out_path = PRED / f"judge_explain__{tag(vjepa)}.jsonl"
    rows = []
    with out_path.open("w") as fh:
        for _, r in df.iterrows():
            p = float(r.p_nolift__athlete)
            dec = "REFUS (no lift)" if p >= 0.5 else "ESSAI VALIDE (good lift)"
            if p >= 0.5 and np.isfinite(r.p_depth_any__athlete):
                pdp = float(r.p_depth_any__athlete)
                motif = ("profondeur insuffisante : le pli de la hanche n'est pas descendu sous le sommet du genou."
                         if pdp >= 0.5 else
                         "remontée non conforme : la barre a calé ou redescendu, ou l'athlète n'a pas fini "
                         "debout genoux verrouillés.")
            else:
                motif = "aucun : essai valide."
            prompt_txt = PROMPT.format(
                decision=dec, motif=motif,
                depth=("hanche sous le genou" if r.depth_max > 0 else "hanche au-dessus du genou")
                if pd.notna(r.depth_max) else "inconnue",
                knee=fmt(r.knee_angle_min, "°", 0),
                recovery=fmt(r.recovery * 100 if pd.notna(r.recovery) else np.nan, " %", 0),
                stalls=fmt(r.n_stalls, "", 0))
            imgs = key_frames(r)
            for j, im in enumerate(imgs):
                im.save(FRAMES / f"{r.clip_id}_{j}.jpg", quality=85)
            msgs = [{"role": "user", "content": prompt_txt}]
            prompt = apply_chat_template(proc, model.config, msgs, num_images=len(imgs), enable_thinking=False)
            t = time.time()
            res = generate(model, proc, prompt, image=imgs, max_tokens=max_tokens, temperature=0.0,
                           verbose=False, enable_thinking=False)
            ans = parse_answer(res.text)
            row = {"clip_id": r.clip_id, "broadcast": r.broadcast, "athlete": r.athlete, "result": r.result,
                   "lights": r.lights, "cards": r.cards, "reason": r.reason, "fault": r.fault,
                   "p_nolift": round(p, 3), "pred": "no_lift" if p >= 0.5 else "good",
                   "p_depth": None if not np.isfinite(r.p_depth_any__athlete) else round(float(r.p_depth_any__athlete), 3),
                   "motif_donne": motif, "explication": ans.get("explication"), "faute_citee": ans.get("faute_citee"),
                   "profondeur_visible": ans.get("profondeur_visible"), "raw": res.text,
                   "seconds": round(time.time() - t, 1)}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            rows.append(row)
            print(f"{r.clip_id} {r.result:7s} juge={row['pred']:7s} motif={r.fault or '-':10s} "
                  f"→ {row['faute_citee']} ({row['seconds']} s)", flush=True)
    report(pd.DataFrame(rows), vjepa)


def report(d: pd.DataFrame, vjepa: str) -> None:
    """Page HTML : une carte par clip (3 images, vérité arbitres, juge, explication)."""
    given = np.where(d.pred == "good", "aucune",
                     np.where(d.p_depth.fillna(0) >= 0.5, "profondeur", "remontee"))
    d = d.assign(motif_donne_court=given)
    consist = (d.faute_citee == d.motif_donne_court).mean()
    nl = d[(d.result == "no_lift") & (d.pred == "no_lift") & (d.fault != "")]
    fault_ok = (nl.faute_citee == nl.fault).mean() if len(nl) else np.nan
    head = (f"<h1>PL-Judge : verdict et explication</h1><p>Juge = V-JEPA 2 ({vjepa}) + squelette, prédictions "
            f"hors pli (les athlètes affichées n'ont pas servi à l'entraînement). Explication : {VLM}.</p>"
            f"<p>{len(d)} essais. Verdict juste : {(d.pred == d.result).mean():.0%}. Explication cohérente avec le motif "
            f"donné : {consist:.0%}. Refus bien détectés au motif connu : {len(nl)}, motif juste : "
            f"{fault_ok:.0%}.</p>")
    cards = []
    for _, r in d.iterrows():
        ok = "#2e7d32" if r.pred == r.result else "#c62828"
        imgs = "".join(f'<img src="{r.clip_id}_{j}.jpg" width="180">' for j in range(3))
        cards.append(
            f'<div class="c"><div>{imgs}</div><b>{r.clip_id}</b> · {r.broadcast}<br>'
            f'Arbitres : <b>{r.result}</b> (lumières {r.lights}, motif {r.fault or r.reason})<br>'
            f'<span style="color:{ok}">Juge : <b>{r.pred}</b> (P refus {r.p_nolift:.2f}'
            f'{"" if r.p_depth is None or pd.isna(r.p_depth) else f", P profondeur {r.p_depth:.2f}"})</span><br>'
            f'<i>{html.escape(str(r.explication))}</i><br><small>faute citée : {r.faute_citee} · '
            f'profondeur vue : {r.profondeur_visible}</small></div>')
    page = ("<!doctype html><meta charset=utf-8><title>PL-Judge</title><style>body{font-family:system-ui;"
            "max-width:1200px;margin:auto}.c{display:inline-block;width:560px;vertical-align:top;margin:8px;"
            "padding:8px;border:1px solid #ddd;border-radius:8px}img{margin-right:4px}</style>"
            + head + "".join(cards))
    (FRAMES / "index.html").write_text(page)
    (PRED / f"judge_explain__{tag(vjepa)}.summary.json").write_text(json.dumps(
        {"n": len(d), "verdict_accuracy": float((d.pred == d.result).mean()), "explanation_consistent": float(consist),
         "n_nolift_detected_known_fault": int(len(nl)), "fault_accuracy": None if np.isnan(fault_ok) else float(fault_ok),
         "seconds_mean": float(d.seconds.mean())}, ensure_ascii=False, indent=2))
    print(f"cohérence {consist:.2f}, motif juste {fault_ok:.2f} sur {len(nl)} → {FRAMES / 'index.html'}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="squats_v1.csv")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--vjepa", default="vitl-crop")
    e.add_argument("--C", type=float, default=0.1)
    x = sub.add_parser("explain")
    x.add_argument("--vjepa", default="vitl-crop")
    x.add_argument("--n", type=int, default=36)
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--max-tokens", type=int, default=300)
    a = p.parse_args(argv)
    global DATASET
    DATASET = a.dataset
    if a.cmd == "evaluate":
        evaluate(a.vjepa, a.C)
    else:
        explain(a.vjepa, a.n, a.seed, a.max_tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
