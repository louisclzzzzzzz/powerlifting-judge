"""Baseline zéro-shot : un VLM vidéo juge chaque squat, sans entraînement.

Le modèle voit le clip (sans son, coupé avant les lumières) et le résumé des fautes de
l'art. 4.1 du règlement IPF. Il répond en JSON : décision, motif (catégorie de carton),
profondeur atteinte, explication. On compare à la décision officielle (`result`, OPL) et à la
majorité des lumières (ce que les arbitres ont vu, avant une éventuelle inversion du jury).

Segment vidéo envoyé (`--segment`) :
  - movement : de t_move_start − pad à t_move_end + pad (moments clés marqués à la revue) ;
  - context  : le clip complet de l'étape 7 (~24 s) ;
  - auto     : movement si les moments clés sont connus, sinon context (défaut).
Les segments sont découpés dans data/clips/vlm_inputs/ (ignoré par git).

Usage (venv MLX : .venv-mlx) :
    python -m src.vlm_zeroshot --only CNDv4MzYW7c_sq_017          # un clip, sortie détaillée
    python -m src.vlm_zeroshot --subset validated                  # les clips revus
    python -m src.vlm_zeroshot --subset all --thinking off
Sorties dans data/predictions/ : <run>.csv (une ligne par clip), <run>.jsonl (réponses brutes),
<run>.summary.json (métriques).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"
CLIPS = ROOT / "data" / "clips"
INPUTS = CLIPS / "vlm_inputs"
PRED = ROOT / "data" / "predictions"

# Qwen4-35B-A3B (déc. 2026), conversion mlx-vlm 8 bits. La table n-gram (~22 Go) est lue depuis
# le disque (ple_storage) pour tenir en 64 Go : voir `prepare-model` ci-dessous. Les conversions
# mlx-community 3/4/6 bits sont au format mlx-lm, sans vidéo, et ne se chargent pas dans mlx-vlm.
HF_MODEL = "mlx-community/Qwen4-35B-A3B-8bit"
DEFAULT_MODEL = str(ROOT / "models" / "Qwen4-35B-A3B-8bit-extple")


def allow_ple_group64() -> None:
    """mlx-vlm 0.8.4 ne liste que les groupes de 32 pour la table n-gram lue sur disque, alors que
    la conversion 8 bits utilise des groupes de 64. Le reste du code lit `group_size` depuis le
    manifeste : on ajoute seulement l'entrée manquante (mêmes tenseurs weight/scales/biases)."""
    from mlx_vlm.models.qwen4_exp import ple_storage as ps
    for bits in (4, 8):
        ps._QUANTIZATION_LAYOUTS.setdefault((bits, 64, "affine"), ps._AFFINE_TENSORS)


def prepare_model(hf_id: str = HF_MODEL, target: str = DEFAULT_MODEL) -> None:
    """Vue locale du modèle (liens physiques) avec la table n-gram sortie de la mémoire."""
    from huggingface_hub import snapshot_download
    from mlx_vlm.models.qwen4_exp.ple_storage import prepare_external_ple_model
    allow_ple_group64()
    src = snapshot_download(hf_id)
    print(prepare_external_ple_model(src, target))

FAULTS = ["none", "profondeur_insuffisante", "verrouillage_ou_remontee",
          "autre_faute_ou_essai_non_termine"]
CARD_TO_FAULT = {"R": "profondeur_insuffisante", "B": "verrouillage_ou_remontee",
                 "Y": "autre_faute_ou_essai_non_termine"}

SYSTEM = """Tu es arbitre international de force athlétique (IPF). Tu juges un essai de squat \
(flexion de jambes) filmé en compétition. La vidéo est sans son et s'arrête juste avant \
l'allumage des lampes : tu ne connais pas la décision.

Règles (art. 4.1, résumé). L'essai est REFUSÉ si au moins une de ces fautes se produit :
- Carton ROUGE (profondeur_insuffisante) : au point bas, le haut des cuisses au pli de la \
hanche ne passe pas sous le sommet des genoux.
- Carton BLEU (verrouillage_ou_remontee) : pas droit, genoux non verrouillés au début ou à la \
fin ; double rebond ou plusieurs tentatives de remontée en bas ; barre qui redescend pendant \
la montée.
- Carton JAUNE (autre_faute_ou_essai_non_termine) : pas en avant, en arrière ou latéral \
(décoller talons ou orteils est permis) ; signaux du chef de plateau non respectés ; contact \
des suiveurs avec la barre ou l'athlète pour aider ; coudes ou bras en appui sur les cuisses ; \
barre lâchée ; essai non terminé (l'athlète ne remonte pas, les suiveurs reprennent la barre).
Sinon l'essai est VALIDE. Le doute profite à l'athlète seulement si aucune faute n'est visible.
La caméra change parfois d'angle ; juge sur les images où la hanche et le genou sont visibles."""

USER = """Juge cet essai. Réponds UNIQUEMENT par un objet JSON, sans texte autour :
{"decision": "good" ou "no_lift",
 "faute": "none" | "profondeur_insuffisante" | "verrouillage_ou_remontee" | "autre_faute_ou_essai_non_termine",
 "profondeur_atteinte": "oui" | "non" | "incertain",
 "essai_termine": "oui" | "non",
 "explication": "2 à 4 phrases en français, factuelles, sur ce qui est visible",
 "confiance": nombre entre 0 et 1}
Si decision = good, faute = none."""


# --------------------------------------------------------------------------- données

def num(x) -> float | None:
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def majority_lights(lights: str) -> str:
    if not isinstance(lights, str) or len(lights) != 3:
        return "unknown"
    return "good" if lights.count("W") >= 2 else "no_lift"


def expected_fault(row) -> str:
    """Catégorie de carton attendue, ou 'unknown' (décision inversée, carton illisible…)."""
    if row["result"] == "good":
        return "none"
    r = str(row["reason"])
    head = r.split("|")[0].split("/")[0]
    return head if head in FAULTS else "unknown"


def segment_for(row, mode: str, pad: tuple[float, float]) -> tuple[str, float, float]:
    """(type, début, fin) en secondes relatives au début du clip context."""
    t0, t1 = num(row["t_start"]), num(row["t_end"])
    ms, me = num(row["t_move_start"]), num(row["t_move_end"])
    if mode in ("movement", "auto") and ms is not None and me is not None:
        a = max(0.0, ms - pad[0] - t0)
        b = min(t1 - t0, me + pad[1] - t0)
        return "movement", a, b
    if mode == "movement":
        raise ValueError(f"{row['clip_id']} : moments clés inconnus")
    return "context", 0.0, t1 - t0


def cut_input(clip_id: str, kind: str, a: float, b: float, height: int) -> Path:
    src = CLIPS / f"{clip_id}.mp4"
    if not src.exists():
        raise FileNotFoundError(src)
    INPUTS.mkdir(parents=True, exist_ok=True)
    dst = INPUTS / f"{clip_id}__{kind}_{a:.2f}_{b:.2f}_h{height}.mp4"
    if not dst.exists():
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{a:.3f}", "-i", str(src),
               "-t", f"{b - a:.3f}", "-vf", f"scale=-2:{height}", "-an",
               "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p", str(dst)]
        subprocess.run(cmd, check=True)
    return dst


# --------------------------------------------------------------------------- modèle

def parse_answer(text: str) -> dict:
    """Dernier objet JSON de la réponse, après le bloc de réflexion éventuel."""
    body = re.split(r"</think>", text)[-1]
    cands = re.findall(r"\{.*?\}", body, flags=re.S) or re.findall(r"\{.*?\}", text, flags=re.S)
    for c in reversed(cands):
        try:
            return json.loads(c)
        except json.JSONDecodeError:
            try:
                return json.loads(re.sub(r",\s*}", "}", c.replace("\n", " ")))
            except json.JSONDecodeError:
                continue
    # JSON mal formé (virgule ou guillemet en trop) : on récupère les champs un par un.
    fields = {}
    for k in ("decision", "faute", "profondeur_atteinte", "essai_termine", "explication"):
        m = re.findall(rf'"{k}"\s*:\s*"([^"]*)"', body)
        if m:
            fields[k] = m[-1]
    m = re.findall(r'"confiance"\s*:\s*([0-9.]+)', body)
    if m:
        fields["confiance"] = float(m[-1])
    return fields


def normalize(ans: dict) -> tuple[str, str]:
    d = str(ans.get("decision", "")).strip().lower().replace("-", "_").replace(" ", "_")
    d = {"nolift": "no_lift", "no_lift": "no_lift", "good": "good", "good_lift": "good"}.get(d, "invalid")
    f = str(ans.get("faute", "")).strip().lower()
    f = f if f in FAULTS else ("none" if d == "good" else "invalid")
    return d, f


class Judge:
    def __init__(self, model_id: str, thinking: str, fps: float, max_pixels: int, max_tokens: int):
        from mlx_vlm import load
        allow_ple_group64()
        self.model, self.processor = load(model_id)
        self.config = self.model.config
        self.thinking, self.fps, self.max_pixels, self.max_tokens = thinking, fps, max_pixels, max_tokens

    def __call__(self, video: Path) -> tuple[str, dict]:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template
        tpl = {"video": [str(video)], "fps": self.fps, "max_pixels": self.max_pixels}
        if self.thinking == "off":
            tpl["enable_thinking"] = False
        else:
            tpl["reasoning_effort"] = self.thinking
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
        prompt = apply_chat_template(self.processor, self.config, messages, **tpl)
        out = generate(self.model, self.processor, prompt, video=[str(video)],
                       fps=self.fps, max_pixels=self.max_pixels, max_tokens=self.max_tokens,
                       temperature=0.0, verbose=False,
                       **({"enable_thinking": False} if self.thinking == "off" else {}))
        info = {k: getattr(out, k, None) for k in
                ("prompt_tokens", "generation_tokens", "prompt_tps", "generation_tps", "peak_memory")}
        return out.text, info


# --------------------------------------------------------------------------- métriques

def metrics(df: pd.DataFrame) -> dict:
    def block(d: pd.DataFrame) -> dict:
        if d.empty:
            return {"n": 0}
        valid = d[d.pred_decision.isin(["good", "no_lift"])]
        out = {"n": int(len(d)), "invalid": int((~d.pred_decision.isin(["good", "no_lift"])).sum())}
        acc = (d.pred_decision == d.result)
        out["accuracy_official"] = round(float(acc.mean()), 3)
        rec = {c: round(float((d[d.result == c].pred_decision == c).mean()), 3)
               for c in ("good", "no_lift") if (d.result == c).any()}
        out["recall_official"] = rec
        out["balanced_accuracy_official"] = round(sum(rec.values()) / len(rec), 3)
        out["confusion_official"] = pd.crosstab(d.result, d.pred_decision).to_dict()
        lm = d[d.lights_majority != "unknown"]
        out["accuracy_vs_lights_majority"] = round(float((lm.pred_decision == lm.lights_majority).mean()), 3)
        f = valid[(valid.result == "no_lift") & (valid.expected_fault != "unknown")]
        if len(f):
            out["fault_accuracy_on_no_lift"] = {"n": int(len(f)),
                                                "acc": round(float((f.pred_fault == f.expected_fault).mean()), 3)}
        return out

    return {"all": block(df), "validated": block(df[df.review_status == "validated"])}


# --------------------------------------------------------------------------- main

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--subset", choices=["validated", "all"], default="validated")
    p.add_argument("--only", nargs="*", help="clip_id à traiter (prioritaire sur --subset)")
    p.add_argument("--segment", choices=["auto", "movement", "context"], default="auto")
    p.add_argument("--pad", nargs=2, type=float, default=[0.5, 1.0], metavar=("AVANT", "APRES"))
    p.add_argument("--fps", type=float, default=4.0)
    p.add_argument("--height", type=int, default=480, help="hauteur du segment ré-encodé")
    p.add_argument("--max-pixels", type=int, default=640 * 360)
    p.add_argument("--thinking", choices=["off", "low", "high"], default="off")
    p.add_argument("--max-tokens", type=int, default=600)
    p.add_argument("--tag", default="", help="suffixe du nom de run")
    p.add_argument("--prepare-model", action="store_true",
                   help=f"construit {DEFAULT_MODEL} depuis {HF_MODEL} puis quitte")
    args = p.parse_args(argv)
    if args.prepare_model:
        prepare_model()
        return 0
    if args.thinking != "off" and args.max_tokens < 4000:
        args.max_tokens = 4000

    df = pd.read_csv(ANN / "squats_v0.csv")
    if args.only:
        df = df[df.clip_id.isin(args.only)]
    elif args.subset == "validated":
        df = df[df.review_status == "validated"]
    if df.empty:
        print("aucun clip", file=sys.stderr)
        return 1

    slug = args.model.split("/")[-1]
    run = f"zeroshot__{slug}__{args.segment}__think-{args.thinking}__fps{args.fps:g}" + (f"__{args.tag}" if args.tag else "")
    PRED.mkdir(parents=True, exist_ok=True)
    print(f"run {run} : {len(df)} clips, chargement de {args.model}…", flush=True)
    t_load = time.time()
    judge = Judge(args.model, args.thinking, args.fps, args.max_pixels, args.max_tokens)
    print(f"modèle chargé en {time.time() - t_load:.0f} s", flush=True)

    rows, raw = [], []
    for i, (_, r) in enumerate(df.iterrows(), 1):
        kind, a, b = segment_for(r, args.segment, tuple(args.pad))
        vid = cut_input(r.clip_id, kind, a, b, args.height)
        t = time.time()
        text, info = judge(vid)
        dt = time.time() - t
        ans = parse_answer(text)
        dec, fault = normalize(ans)
        row = {"clip_id": r.clip_id, "athlete": r.athlete, "attempt": r.attempt, "load_kg": r.load_kg,
               "review_status": r.review_status, "result": r.result, "lights": r.lights,
               "lights_majority": majority_lights(r.lights), "expected_fault": expected_fault(r),
               "segment": kind, "seg_start_s": round(a, 2), "seg_end_s": round(b, 2),
               "pred_decision": dec, "pred_fault": fault,
               "pred_depth": ans.get("profondeur_atteinte"), "pred_completed": ans.get("essai_termine"),
               "pred_confidence": ans.get("confiance"), "explanation": ans.get("explication"),
               "seconds": round(dt, 1), **{k: info[k] for k in ("prompt_tokens", "generation_tokens")}}
        rows.append(row)
        raw.append({"clip_id": r.clip_id, "video": str(vid.relative_to(ROOT)), "text": text, **info})
        ok = "✓" if dec == r.result else "✗"
        print(f"[{i:>2}/{len(df)}] {r.clip_id} {kind:8s} officiel={r.result:7s} lumières={r.lights} "
              f"→ {dec:7s} {fault:34s} {ok}  ({dt:.0f} s, {info['prompt_tokens']} tok in)", flush=True)
        if args.only:
            print("   ", (ans.get("explication") or text[-600:]).replace("\n", " "), flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(PRED / f"{run}.csv", index=False)
    with open(PRED / f"{run}.jsonl", "w") as fh:
        for x in raw:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    summary = {"run": run, "model": args.model, "config": vars(args), "metrics": metrics(out),
               "mean_seconds_per_clip": round(float(out.seconds.mean()), 1),
               "prompt": {"system": SYSTEM, "user": USER}}
    (PRED / f"{run}.summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2, default=str))
    print(f"→ {PRED / run}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
