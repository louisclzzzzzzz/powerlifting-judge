"""Étape 8 — Construction de data/annotations/squats_v0.csv (une ligne par clip).

Sources :
  - clips.csv          (étape 7) : clip_id, t_start, t_end, t_verdict
  - aligned.csv        (étape 6) : athlète, n° d'essai, charge, résultat OPL, résultat du bandeau,
                                   lumières et cartons détectés, confiance d'alignement
  - card_mapping.yaml  (étape 5) : couleur de carton → motif, règles de dérivation de `reason`

Règles (aucun label deviné) :
  - result = résultat officiel : OPL, recoupé avec le bandeau quand il existe.
  - reason :
      * good                       → none (un carton minoritaire va dans notes) ;
      * no_lift, lumières d'accord → motifs des cartons des arbitres qui refusent (art. 2.9),
                                     plusieurs motifs séparés par « | » ;
      * no_lift mais lumières en majorité blanches (décision inversée, art. 8.1 §9) → unknown ;
      * carton absent ou illisible (« ? ») sous une lumière rouge → unknown.
  - hip_knee_visible : vide, à remplir à la main (yes / no / partial) à l'étape 9.
  - t_move_start, t_bottom, t_move_end : vides, marqués à la main à l'étape 9 (début du mouvement,
    image la plus basse, athlète debout genoux verrouillés ; secondes dans la vidéo source).
  - camera_view : unknown, à renseigner à la revue (le cadrage change pendant le clip).
  - confidence : confiance de l'alignement clip ↔ essai OPL (étape 6).

Usage :
    python -m src.build_dataset
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"
COLUMNS = ["clip_id", "source_url", "t_start", "t_end", "t_verdict", "t_move_start", "t_bottom", "t_move_end",
           "athlete", "attempt", "load_kg",
           "lift", "result", "lights", "cards", "reason", "hip_knee_visible", "camera_view",
           "confidence", "notes"]
TOKEN = re.compile(r"\([RBY?]+\)|[-RBY?]")
CODE2COLOR = {"R": "red", "B": "blue", "Y": "yellow"}


def parse_cards(cards: str) -> list[str]:
    """'-R-' → ['-', 'R', '-'] ; '(RY)-Y' → ['RY', '-', 'Y']."""
    return [t.strip("()") for t in TOKEN.findall(str(cards))]


def derive_reason(result: str, lights: str, cards: str, mapping: dict) -> tuple[str, list[str]]:
    """(reason, notes) selon les règles de configs/card_mapping.yaml."""
    notes: list[str] = []
    toks = parse_cards(cards)
    if len(toks) != len(lights):
        return "unknown", [f"cartons '{cards}' illisibles pour les lumières '{lights}'"]
    motif = {code: mapping[color]["motif_court"] for code, color in CODE2COLOR.items()}

    def describe(i: int, tok: str) -> str:
        return f"arbitre {i + 1} : " + "+".join(f"{c} ({motif.get(c, '?')})" for c in tok)

    n_red = lights.count("R")
    majority_no = n_red >= 2
    if result == "good":
        if majority_no:
            notes.append(f"lumières {lights} (refus) mais essai valide dans OPL : décision inversée")
        for i, (l, tok) in enumerate(zip(lights, toks)):
            if l == "R" and tok != "-":
                notes.append("carton minoritaire, " + describe(i, tok))
            elif l == "R":
                notes.append(f"arbitre {i + 1} : lumière rouge sans carton lu")
        return "none", notes

    if result != "no_lift":
        return "unknown", [f"résultat '{result}' : pas de motif dérivable"]
    if not majority_no:
        notes.append(f"lumières {lights} (majorité blanche) mais essai refusé officiellement : décision "
                     "vraisemblablement inversée par le jury (art. 8.1 §9), motif de l'inversion non affiché")
        for i, (l, tok) in enumerate(zip(lights, toks)):
            if l == "R" and tok not in ("-", "?"):
                notes.append("carton de l'arbitre minoritaire, " + describe(i, tok) + " (pas forcément le motif de l'inversion)")
        return "unknown", notes
    reasons: list[str] = []
    for i, (l, tok) in enumerate(zip(lights, toks)):
        if l != "R":
            continue
        if tok in ("-", "") or "?" in tok:
            return "unknown", [f"arbitre {i + 1} : lumière rouge, carton {'absent' if tok in ('-', '') else 'illisible'}"]
        for c in tok:
            if motif[c] not in reasons:
                reasons.append(motif[c])
    if "autre_faute_ou_essai_non_termine" in reasons:
        notes.append("motif jaune = fourre-tout (faute technique ou essai non terminé) : à préciser à la revue")
    return "|".join(reasons), notes


# Motifs affichés en clair par le badge de Reno 2026 (barre rouge, après « NO LIFT ») →
# codes de configs/card_mapping.yaml. Mots-clés, dans l'ordre de priorité.
BADGE_REASONS = [
    ("RED CARD", "profondeur_insuffisante"),
    ("BLUE CARD", "verrouillage_ou_remontee"),
    ("YELLOW CARD", "autre_faute_ou_essai_non_termine"),
    ("DEEP", "profondeur_insuffisante"),
    ("DEPTH", "profondeur_insuffisante"),
    ("DOWNWARD", "verrouillage_ou_remontee"),
    ("UPRIGHT", "verrouillage_ou_remontee"),
    ("LOCK", "verrouillage_ou_remontee"),
    ("KNEE", "verrouillage_ou_remontee"),
]


def badge_reason(text: str, mapping: dict | None = None, lift: str = "squat") -> str | None:
    """« NO LIFT / NOT DEEP ENOUGH » → profondeur_insuffisante ; texte non reconnu → None.

    Bench et deadlift : seules les couleurs de carton sont traduites (RED/BLUE/YELLOW CARD →
    motifs de configs/card_mapping.yaml pour ce mouvement) ; tout autre texte → None (unknown).
    """
    if lift != "squat":
        parts = [t.strip() for t in str(text or "").split("/") if t.strip()]
        found = []
        for t in parts:
            for color in ("red", "blue", "yellow"):
                if t == f"{color.upper()} CARD" and mapping[color]["motif_court"] not in found:
                    found.append(mapping[color]["motif_court"])
        others = [t for t in parts if "GOOD" not in t and t != "NO LIFT" and not t.endswith(" CARD")]
        return None if (others or not found) else "|".join(found)
    parts = [t.strip() for t in str(text or "").split("/") if t.strip()]
    motifs = [t for t in parts if "GOOD" not in t and t != "NO LIFT"]
    if not motifs:
        return None
    found = []
    for m in motifs:
        code = next((c for k, c in BADGE_REASONS if k in m), "autre_faute_ou_essai_non_termine")
        if code not in found:
            found.append(code)
    return "|".join(found)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", type=Path, default=ANN / "clips.csv")
    p.add_argument("--aligned", type=Path, default=ANN / "aligned.csv")
    p.add_argument("--mapping", type=Path, default=ROOT / "configs" / "card_mapping.yaml")
    p.add_argument("--out", type=Path, default=ANN / "squats_v0.csv")
    p.add_argument("--force", action="store_true", help="écraser un squats_v0.csv déjà revu")
    p.add_argument("--lift", choices=["squat", "bench", "deadlift"], default="squat")
    p.add_argument("--verdicts", type=Path, help="verdicts_detected.csv ; sa colonne badge_text (Reno 2026) "
                   "donne le motif en clair quand il n'y a pas de cartons")
    args = p.parse_args(argv)

    if args.out.exists() and not args.force:
        prev = pd.read_csv(args.out, dtype=str, keep_default_na=False)
        if (prev.get("hip_knee_visible", pd.Series(dtype=str)) != "").any():
            sys.exit(f"{args.out.name} contient déjà des annotations manuelles : relance avec --force "
                     "pour l'écraser (les annotations seraient perdues).")

    mapping = yaml.safe_load(args.mapping.read_text())[args.lift]
    clips = pd.read_csv(args.clips)
    al = pd.read_csv(args.aligned)
    al = al[al.det_id.notna()].astype({"det_id": int})
    df = clips.merge(al, on="det_id", how="left", suffixes=("", "_al"))
    if args.verdicts is not None:
        ver = pd.read_csv(args.verdicts)
        if "badge_text" in ver:
            df = df.merge(ver[["det_id", "badge_text"]], on="det_id", how="left")
    if "badge_text" not in df:
        df["badge_text"] = ""
    missing = df[df.athlete_al.isna()]
    if len(missing):
        sys.exit(f"clips sans alignement : {missing.clip_id.tolist()}")

    rows = []
    for r in df.itertuples():
        result = r.opl_result
        notes = []
        if r.banner_result in ("good", "no_lift") and r.banner_result != result:
            notes.append(f"bandeau ({r.banner_result}) ≠ OPL ({result})")
            result = "unknown"
        btxt = r.badge_text if isinstance(r.badge_text, str) else ""
        if btxt:
            # Badge (pas de cartons) : motif lu en clair quand la majorité est rouge.
            notes.append(f"badge : {btxt}")
            breason = badge_reason(btxt, mapping, args.lift)
            if result == "good":
                reason = "none"
            elif result == "no_lift" and r.lights.count("R") >= 2 and breason:
                reason = breason
            else:
                reason = "unknown"
        else:
            reason, rnotes = derive_reason(result, r.lights, r.cards, mapping)
            notes += rnotes
        if result == "no_lift" and r.lights.count("R") < 2:
            notes.append("refus confirmé par le bandeau suivant (case rouge)" if r.banner_result == "no_lift"
                         else "refus attesté par OPL seulement (pas de bandeau ultérieur)")
        if isinstance(r.notes_al, str) and r.notes_al and "désaccord" not in r.notes_al:
            notes.append("alignement : " + r.notes_al)
        if isinstance(r.notes, str) and r.notes:
            notes.append("clip : " + r.notes)
        notes.append("camera_view à renseigner à la revue")
        rows.append({
            "clip_id": r.clip_id, "source_url": r.source_url, "t_start": r.t_start, "t_end": r.t_end,
            "t_verdict": r.t_verdict, "t_move_start": "", "t_bottom": "", "t_move_end": "", "athlete": r.athlete, "attempt": int(r.attempt), "load_kg": r.load_kg,
            "lift": args.lift, "result": result, "lights": r.lights, "cards": r.cards, "reason": reason,
            "hip_knee_visible": "", "camera_view": "unknown", "confidence": r.confidence,
            "notes": " ; ".join(notes),
        })
    out = pd.DataFrame(rows, columns=COLUMNS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    n = len(out)
    nl = int((out.result == "no_lift").sum())
    print(f"{n} clips → {args.out.relative_to(ROOT)}")
    print(f"result : {out.result.value_counts().to_dict()}  (refusés : {nl}/{n} = {nl / n:.0%})")
    print(f"reason : {out.reason.value_counts().to_dict()}")
    print(f"confidence min : {out.confidence.min():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
