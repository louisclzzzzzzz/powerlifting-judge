"""Fine-tuning LoRA d'un VLM (Qwen3.5-9B) pour juger un squat et expliquer le verdict.

L'entraîneur de mlx-vlm (0.8.4) n'accepte pas la vidéo : chaque essai est donné comme une suite
de N frames (par défaut 12) tirées du segment « movement », dans l'ordre chronologique. Le même
format sert à l'entraînement, à l'évaluation et à la baseline zéro-shot du modèle de base.

Cibles (réponse JSON de l'assistant) :
  decision, faute (catégorie de carton), profondeur_atteinte, essai_termine, explication.
Les explications sont écrites par gabarit à partir des labels et des notes de revue, sans rien
inventer (voir `explanation`). Les 4 décisions inversées par le jury (lumières majoritairement
blanches, refus officiel, motif inconnu) sont exclues de l'entraînement : la vidéo ne montre pas
leur motif. Elles restent dans l'évaluation, qui rapporte les deux cibles (officielle et lumières).

Validation : K folds groupés par athlète et stratifiés sur la décision (StratifiedGroupKFold) :
une athlète n'est jamais à la fois en train et en test.

Usage (venv .venv-mlx) :
    python -m src.vlm_lora build                 # frames + JSONL par fold
    python -m src.vlm_lora zeroshot              # modèle de base, même format
    python -m src.vlm_lora train --fold 0        # un fold
    python -m src.vlm_lora eval --fold 0
    python -m src.vlm_lora cv                    # tous les folds, puis le résumé
    python -m src.vlm_lora report
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.vlm_zeroshot import (ANN, FAULTS, PRED, ROOT, cut_input, majority_lights, normalize,
                              parse_answer, segment_for)

BASE_MODEL = "mlx-community/Qwen3.5-9B-bf16"
WORK = ROOT / "data" / "lora"                 # JSONL + frames (frames ignorées par git)
FRAMES = ROOT / "data" / "frames" / "lora"
ADAPTERS = ROOT / "models" / "lora"

N_FRAMES = 12
FRAME_W, FRAME_H = 448, 252
PAD = (0.5, 1.0)

PROMPT = """Tu es arbitre international de force athlétique (IPF). Les {n} images ci-dessus sont \
tirées, dans l'ordre chronologique, d'un essai de squat en compétition ({dur:.1f} s, une image \
toutes les {step:.2f} s). La séquence s'arrête avant l'allumage des lampes.

Règles (art. 4.1). Essai REFUSÉ si :
- carton ROUGE (profondeur_insuffisante) : au point bas, le pli de la hanche ne passe pas sous le \
sommet des genoux ;
- carton BLEU (verrouillage_ou_remontee) : genoux non verrouillés au début ou à la fin, double \
rebond, barre qui redescend pendant la montée ;
- carton JAUNE (autre_faute_ou_essai_non_termine) : pas, signaux non respectés, aide des \
suiveurs, coudes sur les cuisses, barre lâchée, essai non terminé.

Réponds uniquement par un objet JSON :
{{"decision": "good"|"no_lift", "faute": "none"|"profondeur_insuffisante"|"verrouillage_ou_remontee"|"autre_faute_ou_essai_non_termine", \
"profondeur_atteinte": "oui"|"non"|"limite", "essai_termine": "oui"|"non", "explication": "..."}}"""


# Réponse courte : seulement la décision et la catégorie de faute. Avec la réponse longue, le
# token de décision pèse peu dans la perte face à l'explication gabarit et le LoRA s'est effondré
# sur « good » (fold 0, v0). « non_identifiee » : refus dont le carton n'a pas été lu.
PROMPT_SHORT = PROMPT.split("Réponds uniquement")[0] + """Réponds uniquement par un objet JSON :
{{"decision": "good"|"no_lift", "faute": "none"|"profondeur_insuffisante"|"verrouillage_ou_remontee"|\
"autre_faute_ou_essai_non_termine"|"non_identifiee"}}"""

# Réglages du jeu en cours (--dataset, --target), relus depuis build.json par train/eval/report.
CFG = {"dataset": "squats_v0.csv", "target": "full"}


# --------------------------------------------------------------------------- labels

def clips() -> pd.DataFrame:
    df = pd.read_csv(ANN / CFG["dataset"])
    df = df[df.review_status.isin(["validated", "auto"])].copy().reset_index(drop=True)
    df["lights_majority"] = df.lights.map(majority_lights)
    if "reversed" in df.columns:   # squats_v1 : lumières ≠ OPL, dans les deux sens
        df["reversed"] = df.reversed.astype(bool)
    else:
        df["reversed"] = (df.result == "no_lift") & (df.lights_majority == "good")
    if "broadcast" not in df.columns:
        df["broadcast"] = "chemnitz2025"
    return df


def target_short(r) -> dict:
    if r.result == "good":
        return {"decision": "good", "faute": "none"}
    head = str(r.reason).split("|")[0].split("/")[0]
    return {"decision": "no_lift", "faute": head if head in FAULTS else "non_identifiee"}


def tgt(r) -> dict:
    return target_short(r) if CFG["target"] == "short" else target(r)


def _note_detail(notes: str) -> str | None:
    """Description factuelle tirée des notes de revue (« revue vidéo : … »)."""
    if not isinstance(notes, str) or "revue vidéo :" not in notes:
        return None
    d = notes.split("revue vidéo :")[1].split(";")[0].strip()
    return None if "non identifiable" in d else d


def target(r) -> dict:
    """Réponse attendue. Ne décrit que ce que les labels et la revue établissent."""
    reds = r.lights.count("R")
    sub = str(r.reason).split("/")[1] if "/" in str(r.reason) else None
    detail = _note_detail(r.notes)
    if r.result == "good" and reds == 0:
        return {"decision": "good", "faute": "none", "profondeur_atteinte": "oui", "essai_termine": "oui",
                "explication": "Descente jusqu'à ce que le pli de la hanche passe sous le sommet des genoux, "
                               "remontée continue sans rebond, genoux verrouillés en haut, sans déplacement "
                               "des pieds ni aide des suiveurs. Essai valide à l'unanimité."}
    if r.result == "good":
        return {"decision": "good", "faute": "none", "profondeur_atteinte": "limite", "essai_termine": "oui",
                "explication": "Remontée continue et verrouillage final corrects. La profondeur est un cas "
                               "limite : la majorité des arbitres la juge suffisante, un arbitre la refuse "
                               "(carton rouge minoritaire). Essai valide à la majorité."}
    head = str(r.reason).split("/")[0]
    if head == "profondeur_insuffisante":
        return {"decision": "no_lift", "faute": head, "profondeur_atteinte": "non", "essai_termine": "oui",
                "explication": "L'athlète remonte jusqu'en haut, mais au point bas le pli de la hanche ne "
                               "passe pas sous le sommet des genoux : profondeur insuffisante (carton rouge, "
                               f"{reds} arbitres sur 3)."}
    if head == "autre_faute_ou_essai_non_termine":
        if sub == "essai_non_termine":
            d = f" ({detail})" if detail else ""
            return {"decision": "no_lift", "faute": head, "profondeur_atteinte": "oui", "essai_termine": "non",
                    "explication": f"L'athlète descend mais ne parvient pas à remonter seule{d}. "
                                   "Essai non terminé (carton jaune)."}
        if sub == "aide_suiveurs":
            return {"decision": "no_lift", "faute": head, "profondeur_atteinte": "oui", "essai_termine": "non",
                    "explication": "Les suiveurs touchent la barre ou l'athlète pendant l'essai pour l'aider "
                                   "à remonter : faute (carton jaune)."}
        return {"decision": "no_lift", "faute": head, "profondeur_atteinte": "oui", "essai_termine": "oui",
                "explication": "Refus unanime au carton jaune : faute autre que la profondeur ou le "
                               "verrouillage (pas, signal, aide, appui des coudes…). Le motif précis "
                               "n'est pas identifiable sur ces images."}
    raise ValueError(f"{r.clip_id} : pas de cible d'entraînement (reason={r.reason})")


# --------------------------------------------------------------------------- frames

def frames_for(r, view: int = 0, seed: int = 0) -> tuple[list[str], float]:
    """N frames du segment movement. view 0 = canonique ; >0 = décalage temporel + miroir aléatoires."""
    import cv2
    kind, a, b = segment_for(r, "movement", PAD)
    vid = cut_input(r.clip_id, kind, a, b, 480)
    cap = cv2.VideoCapture(str(vid))
    allf = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        allf.append(f)
    cap.release()
    n = len(allf)
    rng = random.Random(f"{r.clip_id}-{view}-{seed}")
    shift = 0.0 if view == 0 else rng.uniform(-0.5, 0.5) * (n - 1) / N_FRAMES
    idx = np.clip(np.linspace(0, n - 1, N_FRAMES) + shift, 0, n - 1).round().astype(int)
    flip = view > 0 and rng.random() < 0.5
    out_dir = FRAMES / r.clip_id / f"v{view}"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, i in enumerate(idx):
        p = out_dir / f"{k:02d}.jpg"
        img = cv2.resize(allf[i], (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
        if flip:
            img = cv2.flip(img, 1)
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        paths.append(str(p))
    return paths, b - a


def prompt_for(dur: float) -> str:
    tpl = PROMPT_SHORT if CFG["target"] == "short" else PROMPT
    return tpl.format(n=N_FRAMES, dur=dur, step=dur / (N_FRAMES - 1))


def row(r, view: int) -> dict:
    imgs, dur = frames_for(r, view)
    return {"clip_id": r.clip_id, "view": view, "images": imgs,
            "messages": [{"role": "user", "content": prompt_for(dur)},
                         {"role": "assistant", "content": json.dumps(tgt(r), ensure_ascii=False)}]}


# --------------------------------------------------------------------------- folds

def make_folds(df: pd.DataFrame, k: int, seed: int) -> np.ndarray:
    from sklearn.model_selection import StratifiedGroupKFold
    fold = np.full(len(df), -1)
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (_, te) in enumerate(sgkf.split(df, df.result, df.athlete)):
        fold[te] = f
    return fold


def build(k: int, views: int, seed: int, nolift_views: int | None = None) -> None:
    """nolift_views : vues par refus (sur-échantillonnage de la classe minoritaire, vues augmentées)."""
    nolift_views = nolift_views or views
    df = clips()
    df["fold"] = make_folds(df, k, seed)
    WORK.mkdir(parents=True, exist_ok=True)
    df[["clip_id", "athlete", "result", "lights", "reason", "reversed", "fold"]].to_csv(WORK / "folds.csv", index=False)
    cache = {}
    for _, r in df.iterrows():
        if not r.reversed:
            cache[r.clip_id] = [row(r, v) for v in range(nolift_views if r.result == "no_lift" else views)]
    for f in range(k):
        d = WORK / f"fold{f}"
        d.mkdir(exist_ok=True)
        tr = df[(df.fold != f) & ~df.reversed]
        va = df[(df.fold == f) & ~df.reversed]
        with open(d / "train.jsonl", "w") as fh:
            rows = [x for c in tr.clip_id for x in cache[c]]
            random.Random(seed + f).shuffle(rows)
            for x in rows:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        with open(d / "validation.jsonl", "w") as fh:
            for c in va.clip_id:
                fh.write(json.dumps(cache[c][0], ensure_ascii=False) + "\n")
        te = df[df.fold == f]
        n_ex = sum(len(cache[c]) for c in tr.clip_id)
        print(f"fold {f}: train {len(tr)} clips → {n_ex} exemples "
              f"({(tr.result == 'no_lift').sum()} refus) | test {len(te)} clips "
              f"({(te.result == 'no_lift').sum()} refus, {te.reversed.sum()} inversés) "
              f"| athlètes test : {', '.join(sorted(te.athlete.unique()))}")
    (WORK / "build.json").write_text(json.dumps(
        {"k": k, "views": views, "nolift_views": nolift_views, "seed": seed, "n_frames": N_FRAMES,
         "frame_size": [FRAME_W, FRAME_H], "pad": PAD, "base_model": BASE_MODEL,
         "dataset": CFG["dataset"], "target": CFG["target"]}, indent=2))


# --------------------------------------------------------------------------- entraînement

DEFAULT_TAG = "lora_qwen35-9b"


def adapter_dir(tag: str, fold: int) -> Path:
    """Un dossier d'adaptateurs par variante (le tag par défaut garde l'emplacement historique)."""
    return ADAPTERS / f"fold{fold}" if tag == DEFAULT_TAG else ADAPTERS / tag / f"fold{fold}"


def train(fold: int, a) -> Path:
    out = adapter_dir(a.tag, fold)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cmd = [sys.executable, "-m", "mlx_vlm.train", "--model", a.model, "--data", str(WORK / f"fold{fold}"),
           "--train-type", "lora", "--lora-rank", str(a.rank), "--lora-alpha", str(2 * a.rank),
           "--lora-dropout", "0.05", "--learning-rate", str(a.lr), "--lr-schedule", "cosine_decay",
           "--warmup-steps", "5", "--min-learning-rate", str(a.lr / 10), "--epochs", str(a.epochs),
           "--batch-size", "1", "--grad-checkpoint", "--train-on-completions",
           "--steps-per-report", "10", "--steps-per-eval", "1000000", "--val-batches", "-1",
           "--max-memory-gb", "56", "--seed", str(a.seed), "--output-path", str(out),
           "--progress-file", str(out / "progress.jsonl")]
    if a.train_vision:
        cmd.append("--train-vision")
    print("$", " ".join(cmd), flush=True)
    t = time.time()
    subprocess.run(cmd, check=True, cwd=ROOT)
    (out / "run.json").write_text(json.dumps({"cmd": cmd, "minutes": round((time.time() - t) / 60, 1)}, indent=2))
    return out


# --------------------------------------------------------------------------- évaluation

def predict(model_id: str, adapter: str | None, df: pd.DataFrame, max_tokens: int) -> pd.DataFrame:
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    model, proc = load(model_id, adapter_path=adapter) if adapter else load(model_id)
    out = []
    for _, r in df.iterrows():
        imgs, dur = frames_for(r, 0)
        msgs = [{"role": "user", "content": prompt_for(dur)}]
        prompt = apply_chat_template(proc, model.config, msgs, num_images=len(imgs), enable_thinking=False)
        t = time.time()
        res = generate(model, proc, prompt, image=imgs, max_tokens=max_tokens, temperature=0.0,
                       verbose=False, enable_thinking=False)
        ans = parse_answer(res.text)
        dec, fault = normalize(ans)
        exp_fault = tgt(r)["faute"] if not r.reversed else "unknown"
        exp_fault = "unknown" if exp_fault == "non_identifiee" else exp_fault
        out.append({"clip_id": r.clip_id, "athlete": r.athlete, "broadcast": r.broadcast,
                    "result": r.result, "lights": r.lights,
                    "lights_majority": r.lights_majority, "reversed": r.reversed, "expected_fault": exp_fault,
                    "pred_decision": dec, "pred_fault": fault, "pred_depth": ans.get("profondeur_atteinte"),
                    "pred_completed": ans.get("essai_termine"), "explanation": ans.get("explication"),
                    "raw": res.text, "seconds": round(time.time() - t, 1), "prompt_tokens": res.prompt_tokens})
        print(f"  {r.clip_id} officiel={r.result:7s} lumières={r.lights} → {dec:7s} {fault:34s} "
              f"{'✓' if dec == r.result else '✗'} ({out[-1]['seconds']} s)", flush=True)
    return pd.DataFrame(out)


def scores(p: pd.DataFrame) -> dict:
    def block(d):
        if d.empty:
            return {"n": 0}
        rec = {c: round(float((d[d.result == c].pred_decision == c).mean()), 3)
               for c in ("good", "no_lift") if (d.result == c).any()}
        lm_rec = {c: round(float((d[d.lights_majority == c].pred_decision == c).mean()), 3)
                  for c in ("good", "no_lift") if (d.lights_majority == c).any()}
        f = d[(d.result == "no_lift") & (d.expected_fault != "unknown")]
        return {"n": int(len(d)), "invalid": int((~d.pred_decision.isin(["good", "no_lift"])).sum()),
                "accuracy_official": round(float((d.pred_decision == d.result).mean()), 3),
                "balanced_accuracy_official": round(sum(rec.values()) / len(rec), 3), "recall_official": rec,
                "accuracy_lights": round(float((d.pred_decision == d.lights_majority).mean()), 3),
                "balanced_accuracy_lights": round(sum(lm_rec.values()) / len(lm_rec), 3),
                "fault_accuracy_no_lift": round(float((f.pred_fault == f.expected_fault).mean()), 3) if len(f) else None}
    out = {"all": block(p), "without_reversed": block(p[~p.reversed])}
    if "broadcast" in p.columns and p.broadcast.nunique() > 1:
        out["by_broadcast"] = {b: block(d[~d.reversed]) for b, d in p.groupby("broadcast")}
    return out


def evaluate(fold: int | None, a, tag: str) -> pd.DataFrame:
    df = clips()
    if fold is not None:
        folds = pd.read_csv(WORK / "folds.csv").set_index("clip_id").fold
        df = df[df.clip_id.map(folds) == fold]
        adapter = str(adapter_dir(tag, fold))
    else:
        adapter = None
    p = predict(a.model, adapter, df, a.max_tokens)
    p.insert(0, "fold", -1 if fold is None else fold)
    name = f"{tag}{'' if fold is None else f'_fold{fold}'}"
    (PRED / "lora").mkdir(parents=True, exist_ok=True)
    p.to_csv(PRED / "lora" / f"{name}.csv", index=False)
    print(json.dumps(scores(p), ensure_ascii=False, indent=1))
    return p


def score_probs(model_id: str, adapter: str | None, df: pd.DataFrame) -> pd.DataFrame:
    """P(no_lift) lue sur le token de décision, au lieu de la réponse générée.

    On force le début de réponse commun aux deux cibles (`{"decision": "` à la tokenisation près),
    puis on compare les log-probabilités des premiers tokens qui diffèrent (good vs no_lift).
    Sert à distinguer un modèle qui ne voit rien (AUC ≈ 0,5) d'un modèle mal calibré (bonne AUC,
    mais seuil 0,5 inadapté à cause de la classe majoritaire)."""
    from mlx_vlm import load, stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template
    model, proc = load(model_id, adapter_path=adapter) if adapter else load(model_id)
    tok = getattr(proc, "tokenizer", proc)
    enc = lambda t: tok.encode(t, add_special_tokens=False)
    sg = enc(json.dumps({"decision": "good"}, ensure_ascii=False))
    sn = enc(json.dumps({"decision": "no_lift"}, ensure_ascii=False))
    k = next(i for i in range(min(len(sg), len(sn))) if sg[i] != sn[i])
    prefix, id_good, id_no = tok.decode(sg[:k]), sg[k], sn[k]
    print(f"préfixe forcé {prefix!r} ; tokens {tok.decode([id_good])!r} vs {tok.decode([id_no])!r}", flush=True)
    out = []
    for _, r in df.iterrows():
        imgs, dur = frames_for(r, 0)
        msgs = [{"role": "user", "content": prompt_for(dur)}]
        prompt = apply_chat_template(proc, model.config, msgs, num_images=len(imgs), enable_thinking=False)
        res = next(stream_generate(model, proc, prompt + prefix, image=imgs, max_tokens=1, temperature=0.0,
                                   enable_thinking=False))
        lp = np.array(res.logprobs.astype(mx_float32()))
        lg, ln = float(lp[id_good]), float(lp[id_no])
        p_no = float(1 / (1 + np.exp(lg - ln)))
        out.append({"clip_id": r.clip_id, "athlete": r.athlete, "broadcast": r.broadcast, "result": r.result,
                    "lights": r.lights, "lights_majority": r.lights_majority, "reversed": r.reversed,
                    "p_no_lift": round(p_no, 5), "lp_good": round(lg, 3), "lp_no": round(ln, 3)})
        print(f"  {r.clip_id} officiel={r.result:7s} P(no_lift)={p_no:.4f}", flush=True)
    return pd.DataFrame(out)


def mx_float32():
    import mlx.core as mx
    return mx.float32


def score_cmd(fold: int, a, tag: str) -> None:
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    df = clips()
    folds = pd.read_csv(WORK / "folds.csv").set_index("clip_id").fold
    df["fold"] = df.clip_id.map(folds)
    adapter = None if tag == "base" else str(adapter_dir(tag, fold))
    sub = df if a.score_train else df[df.fold == fold]
    p = score_probs(a.model, adapter, sub)
    p["split"] = np.where(p.clip_id.map(folds) == fold, "test", "train")
    name = f"{tag}_fold{fold}_scores"
    (PRED / "lora").mkdir(parents=True, exist_ok=True)
    p.to_csv(PRED / "lora" / f"{name}.csv", index=False)
    res = {}
    for split, d in p.groupby("split"):
        d = d[~d.reversed]
        y = (d.result == "no_lift").astype(int).values
        res[split] = {"n": len(d), "auc": round(float(roc_auc_score(y, d.p_no_lift)), 3) if len(set(y)) > 1 else None}
    tr = p[(p.split == "train") & ~p.reversed]
    if len(tr) and tr.result.nunique() > 1:
        y = (tr.result == "no_lift").astype(int).values
        grid = np.unique(tr.p_no_lift)
        thr = max(grid, key=lambda t: balanced_accuracy_score(y, (tr.p_no_lift >= t).astype(int)))
        te = p[(p.split == "test") & ~p.reversed]
        yt = (te.result == "no_lift").astype(int).values
        res["threshold_from_train"] = float(thr)
        res["test_balanced_accuracy_at_train_threshold"] = round(float(
            balanced_accuracy_score(yt, (te.p_no_lift >= thr).astype(int))), 3)
    (PRED / "lora" / f"{name}.summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


def report(tag: str) -> None:
    files = sorted((PRED / "lora").glob(f"{tag}_fold*.csv"))
    if not files:
        print("aucun fold évalué")
        return
    p = pd.concat([pd.read_csv(f) for f in files])
    s = {"tag": tag, "folds": [f.stem for f in files], "metrics": scores(p),
         "build": json.loads((WORK / "build.json").read_text())}
    (PRED / "lora" / f"{tag}.summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2, default=str))
    print(json.dumps(s["metrics"], ensure_ascii=False, indent=1))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["build", "zeroshot", "train", "eval", "cv", "report", "score"])
    p.add_argument("--fold", type=int)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--views", type=int, default=4, help="vues par clip d'entraînement (augmentation)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--train-vision", action="store_true")
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--tag", default=DEFAULT_TAG)
    p.add_argument("--dataset", default="squats_v0.csv", help="build : fichier dans data/annotations")
    p.add_argument("--target", choices=["full", "short"], default="full", help="build : réponse attendue")
    p.add_argument("--nolift-views", type=int, help="build : vues par refus (défaut = --views)")
    p.add_argument("--score-train", action="store_true", help="score : aussi les clips d'entraînement")
    p.add_argument("--work", default="", help="sous-dossier de data/lora (défaut : data/lora)")
    a = p.parse_args(argv)
    global WORK
    if a.work:
        WORK = ROOT / "data" / "lora" / a.work
    if a.cmd == "build":
        CFG.update(dataset=a.dataset, target=a.target)
    elif (WORK / "build.json").exists():
        b = json.loads((WORK / "build.json").read_text())
        CFG.update(dataset=b.get("dataset", "squats_v0.csv"), target=b.get("target", "full"))

    if a.cmd == "build":
        build(a.k, a.views, a.seed, a.nolift_views)
    elif a.cmd == "zeroshot":
        p0 = evaluate(None, a, "zeroshot_qwen35-9b_frames")
        (PRED / "lora" / "zeroshot_qwen35-9b_frames.summary.json").write_text(
            json.dumps({"metrics": scores(p0)}, ensure_ascii=False, indent=2, default=str))
    elif a.cmd == "train":
        train(a.fold, a)
    elif a.cmd == "eval":
        evaluate(a.fold, a, a.tag)
    elif a.cmd == "cv":
        k = json.loads((WORK / "build.json").read_text())["k"]
        for f in range(k):
            train(f, a)
            subprocess.run([sys.executable, "-m", "src.vlm_lora", "eval", "--fold", str(f), "--tag", a.tag,
                            "--model", a.model, "--max-tokens", str(a.max_tokens), "--work", a.work],
                           check=True, cwd=ROOT)
        report(a.tag)
    elif a.cmd == "report":
        report(a.tag)
    elif a.cmd == "score":
        score_cmd(a.fold, a, a.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
