"""Étape 6 — Alignement des verdicts détectés avec les essais OPL.

Entrées :
  - data/annotations/verdicts_detected.csv   (étape 4 : un verdict par apparition du panneau)
  - data/annotations/opl_squats.csv          (étape 3 : un essai OPL par ligne)
  - data/annotations/banners_ocr.csv         (étape 6a, src/read_banners.py : bandeau d'athlète)

Principe :
  1. Chaque verdict reçoit, pour chaque essai OPL, un score d'indices venant du bandeau lu
     avant lui : nom, pays, numéro d'essai (colonne de la case « en cours ») et charge.
     Le résultat (good / no lift) n'entre PAS dans ce score : l'accord détection ↔ OPL
     reste une mesure indépendante.
  2. Groupe et vagues : les athlètes identifiées avec certitude (nom + pays) forment le
     groupe. Une nouvelle vague commence quand un 1er essai (lu sur le bandeau) suit un 2e ou
     un 3e essai. La vidéo CNDv4MzYW7c contient 2 vagues (8 + 9 athlètes).
  3. Séquence attendue (règle IPF des rounds) : pour chaque vague, tous les 1ers essais par
     charge croissante, puis les 2es, puis les 3es. En cas d'égalité de charge, l'ordre
     dépend du numéro de tirage, que l'on ne connaît pas : on prend l'ordre observé, avec
     une note.
  4. Alignement de Needleman-Wunsch entre la séquence détectée et la séquence attendue,
     tolérant aux trous : verdict non détecté, essai OPL absent de la vidéo, fausse détection.
  5. Confiance = indices concordants. Si elle est faible ou si un autre essai est proche,
     des candidats sont proposés.

Usage :
    python -m src.align
"""

from __future__ import annotations

import argparse
import difflib
import itertools
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"

# Codes pays affichés par la retransmission (CIO / IPF) ↔ noms de pays OPL.
IOC = {
    "Argentina": "ARG", "Australia": "AUS", "Austria": "AUT", "Belgium": "BEL", "Brazil": "BRA",
    "Bulgaria": "BUL", "Canada": "CAN", "Chile": "CHI", "China": "CHN", "Colombia": "COL",
    "Croatia": "CRO", "Cyprus": "CYP", "Czechia": "CZE", "Denmark": "DEN", "Ecuador": "ECU",
    "Egypt": "EGY", "England": "GBR", "Estonia": "EST", "Finland": "FIN", "France": "FRA",
    "Germany": "GER", "Great Britain": "GBR", "Greece": "GRE", "Hong Kong": "HKG",
    "Hungary": "HUN", "Iceland": "ISL", "India": "IND", "Indonesia": "INA", "Iran": "IRI",
    "Ireland": "IRL", "Israel": "ISR", "Italy": "ITA", "Japan": "JPN", "Kazakhstan": "KAZ",
    "Latvia": "LAT", "Lithuania": "LTU", "Luxembourg": "LUX", "Malaysia": "MAS", "Malta": "MLT",
    "Mexico": "MEX", "Mongolia": "MGL", "Netherlands": "NED", "New Zealand": "NZL",
    "Northern Ireland": "GBR", "Norway": "NOR", "Philippines": "PHI", "Poland": "POL",
    "Portugal": "POR", "Puerto Rico": "PUR", "Romania": "ROU", "Scotland": "GBR",
    "Serbia": "SRB", "Singapore": "SGP", "Slovakia": "SVK", "Slovenia": "SLO",
    "South Africa": "RSA", "South Korea": "KOR", "Spain": "ESP", "Sweden": "SWE",
    "Switzerland": "SUI", "Taiwan": "TPE", "Thailand": "THA", "Turkey": "TUR", "Ukraine": "UKR",
    "US Virgin Islands": "ISV", "USA": "USA", "Uzbekistan": "UZB", "Venezuela": "VEN",
    "Wales": "GBR",
}
# Le CIO code les Îles Vierges américaines ISV ; la retransmission affiche VIR.
IOC_ALIASES = {"ISV": {"ISV", "VIR"}, "GBR": {"GBR", "SCO", "ENG", "WAL", "NIR"},
               # Bandeau EPF 2023-2024 (Tartu, Velika Gorica) : codes non olympiques vus à l'image
               # le 9 déc. 2026 (FINL Saario, ESTO Rast, ICEL Matthiasdottir, AUS = Autriche pour Würflinger).
               "FIN": {"FIN", "FINL"}, "EST": {"EST", "ESTO"}, "ISL": {"ISL", "ICEL"}, "AUT": {"AUT", "AUS"}}

W_NAME, W_COUNTRY, W_ATTEMPT, W_LOAD = 0.4, 0.2, 0.2, 0.2
STRONG_ID = 0.8        # nom ≥ 0.8 ET pays concordant → identité sûre (pour le groupe et les vagues)
GAP = -1.0


# --------------------------------------------------------------------------- similarité

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", s.lower())


def name_sim(variants: list[str], full_name: str) -> float:
    """Similarité OCR ↔ nom OPL (0-1), robuste aux lettres perdues en début de mot."""
    target_full = _norm(full_name)
    # Noms de famille candidats : le dernier mot, et aussi chaque mot d'au moins 4 lettres hors
    # prénom (noms composés : « Maiara Suellen Cabral da Silva » s'affiche « Cabral »).
    # Les mots vides après normalisation (« #1 », suffixe OPL des homonymes) sont ignorés :
    # une chaîne vide ressemblerait à 100 % à n'importe quel OCR.
    words = [w for w in (_norm(x) for x in full_name.split()) if w]
    lasts = {words[-1]} | {w for w in words[1:] if len(w) >= 4} if words else set()
    best = 0.0
    for v in variants:
        vn = _norm(v)
        if not vn:
            continue
        best = max(best, difflib.SequenceMatcher(None, vn, target_full).ratio())
        for last in lasts:
            L = len(last)
            for w in (L - 1, L, L + 1):           # fenêtre glissante sur le nom de famille
                for i in range(0, max(len(vn) - w, 0) + 1):
                    best = max(best, difflib.SequenceMatcher(None, vn[i:i + w], last).ratio())
    return best


def country_match(ocr_code: str, opl_country: str) -> float | None:
    code = IOC.get(opl_country)
    # « nan » : pays absent relu depuis un CSV (tableau des scores de Reno : drapeau seul).
    if not ocr_code or ocr_code == "nan" or code is None:
        return None
    return 1.0 if ocr_code in IOC_ALIASES.get(code, {code}) else 0.0


# --------------------------------------------------------------------------- indices

def evidence(b: dict | None, a: dict) -> dict:
    """Indices d'un bandeau b (ou None) pour l'essai OPL a."""
    if b is None or not b.get("banner_found"):
        return {"score": None, "name": None, "country": None, "attempt": None, "load": None}
    variants = [x for x in str(b.get("name_variants") or "").split(" ¦ ") if x] or [str(b.get("name") or "")]
    ns = name_sim(variants, a["athlete"])
    cm = country_match(str(b.get("country") or ""), a["country"])
    am = None if pd.isna(b.get("ocr_attempt")) else float(int(b["ocr_attempt"]) == int(a["attempt"]))
    lm = None if pd.isna(b.get("ocr_load")) else float(abs(float(b["ocr_load"]) - float(a["load_kg"])) < 0.01)
    score = W_NAME * ns + W_COUNTRY * (cm or 0) + W_ATTEMPT * (am or 0) + W_LOAD * (lm or 0)
    return {"score": score, "name": ns, "country": cm, "attempt": am, "load": lm}


# --------------------------------------------------------------------------- séquence attendue

def identify(banners: dict, athletes: pd.DataFrame) -> dict[int, str]:
    """det_id → athlète, seulement quand nom ET pays sont sûrs et sans concurrent."""
    out = {}
    for det, b in banners.items():
        if not b.get("banner_found"):
            continue
        variants = [x for x in str(b.get("name_variants") or "").split(" ¦ ") if x]
        scored = sorted(((name_sim(variants, r.athlete), country_match(str(b.get("country") or ""), r.country), r.athlete)
                         for r in athletes.itertuples()),
                        key=lambda x: (x[0], -1.0 if x[1] is None else x[1]), reverse=True)
        (s1, c1, a1), (s2, _, _) = scored[0], scored[1]
        if s1 >= STRONG_ID and c1 != 0.0 and s1 - s2 >= 0.1:
            out[det] = a1
        elif s1 >= STRONG_ID and variants:
            # Même nom de famille dans la table OPL (Clara et Nicolas Peyraud, Malaga 2025, session
            # mixte) : le nom complet lu sur le bandeau, prénom compris, départage. Sans prénom lu
            # (« Peyraud » seul), l'écart reste faible et rien n'est décidé.
            near = [(s, c, a) for s, c, a in scored if s1 - s < 0.1 and c != 0.0]
            full = sorted(((max(difflib.SequenceMatcher(None, _norm(v), _norm(a)).ratio() for v in variants), a)
                           for _, _, a in near), reverse=True)
            if len(full) >= 2 and full[0][0] >= 0.8 and full[0][0] - full[1][0] >= 0.15:
                out[det] = full[0][1]
    return out


def infer_flights(det_ids: list[int], banners: dict, ids: dict[int, str]) -> list[list[str]]:
    """Vagues : une nouvelle vague commence quand un 1er essai suit un 2e ou 3e essai.

    Le numéro d'essai vient de la colonne « en cours » du bandeau, bien plus fiable que l'OCR
    du nom. Les athlètes d'une vague sont celles identifiées avec certitude dans ce segment
    (il suffit d'une identification sûre sur l'un de ses 3 passages).
    """
    flights: list[list[str]] = [[]]
    prev_att = None
    for d in det_ids:
        b = banners.get(d)
        att = None if b is None or pd.isna(b.get("ocr_attempt")) else int(b["ocr_attempt"])
        if att == 1 and prev_att is not None and prev_att > 1:
            flights.append([])
        if att is not None:
            prev_att = att
        a = ids.get(d)
        if a and not any(a in f for f in flights):
            flights[-1].append(a)
    return [f for f in flights if f]


def expected_sequence(opl: pd.DataFrame, flights: list[list[str]], observed_t: dict):
    """Séquence attendue + notes + blocs d'égalité dont l'ordre n'est pas observé (début, fin, note)."""
    seq, notes, open_blocks = [], [], []
    for fi, flight in enumerate(flights, 1):
        sub = opl[opl.athlete.isin(flight) & (opl.result != "missing")]
        for k in (1, 2, 3):
            rnd = sub[sub.attempt == k].copy()
            rnd["t_obs"] = [observed_t.get((r.athlete, k), np.inf) for r in rnd.itertuples()]
            rnd = rnd.sort_values(["load_kg", "t_obs", "athlete"])
            start = len(seq)
            for load, g in rnd.groupby("load_kg", sort=False):
                if len(g) > 1:
                    pos = start + rnd.index.get_loc(g.index[0])
                    unobs = int(np.isinf(g.t_obs).sum())
                    note = f"vague {fi}, round {k} : égalité à {load:g} kg entre {', '.join(g.athlete)}"
                    if unobs == 0:
                        notes.append(note + " → ordre observé")
                    else:
                        open_blocks.append((pos, pos + len(g), note))
            for r in rnd.itertuples():
                seq.append({**r._asdict(), "flight": fi})
    return seq, notes, open_blocks


# --------------------------------------------------------------------------- Needleman-Wunsch

def needleman_wunsch(sim: np.ndarray, gap: float = GAP) -> tuple[list[tuple[int | None, int | None]], float]:
    n, m = sim.shape
    F = np.zeros((n + 1, m + 1))
    F[:, 0] = gap * np.arange(n + 1)
    F[0, :] = gap * np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            F[i, j] = max(F[i - 1, j - 1] + sim[i - 1, j - 1], F[i - 1, j] + gap, F[i, j - 1] + gap)
    pairs, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and np.isclose(F[i, j], F[i - 1, j - 1] + sim[i - 1, j - 1]):
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and np.isclose(F[i, j], F[i - 1, j] + gap):
            pairs.append((i - 1, None)); i -= 1
        else:
            pairs.append((None, j - 1)); j -= 1
    return pairs[::-1], float(F[n, m])


def substitution(ev: dict, seen_elsewhere: bool = False) -> float:
    if ev["score"] is None:
        # pas de bandeau : on se fie à la position, sauf si cet essai a été vu sur un autre bandeau
        return -1.0 if seen_elsewhere else 0.3
    return 4.0 * ev["score"] - 1.0


def build_sim(det: pd.DataFrame, banners: dict, seq: list[dict], observed_t: dict):
    evs = [[evidence(banners.get(d.det_id), a) for a in seq] for d in det.itertuples()]
    sim = np.array([[substitution(e, (a["athlete"], int(a["attempt"])) in observed_t)
                     for e, a in zip(row, seq)] for row in evs])
    return evs, sim


# --------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--verdicts", type=Path, default=ANN / "verdicts_detected.csv")
    p.add_argument("--opl", type=Path, default=ANN / "opl_squats.csv")
    p.add_argument("--banners", type=Path, default=ANN / "banners_ocr.csv")
    p.add_argument("--out", type=Path, default=ANN / "aligned.csv")
    p.add_argument("--video-url", default="https://www.youtube.com/watch?v=CNDv4MzYW7c")
    p.add_argument("--aliases", type=Path, help="YAML {nom affiché: nom OPL} pour les athlètes inscrites "
                   "sous un autre nom dans OPL (changement de nom) ; chaque alias doit être justifié")
    args = p.parse_args(argv)

    det = pd.read_csv(args.verdicts)
    opl = pd.read_csv(args.opl)
    ban = pd.read_csv(args.banners) if args.banners.exists() else pd.DataFrame(columns=["det_id"])
    banners = {int(r["det_id"]): r for r in ban.to_dict("records")}
    if args.aliases is not None and args.aliases.exists():
        import yaml
        aliases = {_norm(k): v for k, v in (yaml.safe_load(args.aliases.read_text()) or {}).get("aliases", {}).items()}
        for b in banners.values():
            target = aliases.get(_norm(b.get("name") or ""))
            if target:
                # Le nom OPL remplace la lecture : l'OCR reste dans les notes.
                b["notes"] = "; ".join(filter(None, [str(b.get("notes") or "") if not pd.isna(b.get("notes")) else "",
                                                     f"alias : « {b['name']} » = {target} (OPL)"]))
                b["name"], b["name_variants"] = target, target
    athletes = opl.drop_duplicates("athlete")[["athlete", "country"]]

    # 1-2. identités sûres → groupe et vagues
    ids = identify(banners, athletes)
    flights = infer_flights([int(d) for d in det.det_id], banners, ids)
    # Ordre observé (pour départager les égalités de charge) : meilleur candidat de chaque bandeau,
    # s'il est net (score ≥ 0.8 : pays + n° d'essai + charge concordent au minimum).
    observed_t = {}
    all_att = opl[opl.result != "missing"].to_dict("records")
    for d in det.itertuples():
        b = banners.get(d.det_id)
        if b is None or not b.get("banner_found"):
            continue
        s_best, a_best = max(((evidence(b, a)["score"] or 0.0, a) for a in all_att), key=lambda x: x[0])
        if s_best >= 0.8:
            observed_t.setdefault((a_best["athlete"], int(a_best["attempt"])), d.t_verdict)

    # 3. séquence attendue
    seq, seq_notes, open_blocks = expected_sequence(opl, flights, observed_t)
    if not seq:
        sys.exit("Aucune athlète identifiée : impossible de construire la séquence attendue.")

    # 4. alignement. Égalités de charge dont l'ordre n'est pas observé : on essaie toutes les
    #    permutations du bloc et on garde celle qui maximise le score d'alignement.
    for b0, b1, note in open_blocks:
        best_perm, best_score = None, -np.inf
        for perm in itertools.permutations(seq[b0:b1]):
            trial = seq[:b0] + list(perm) + seq[b1:]
            _, sc = needleman_wunsch(build_sim(det, banners, trial, observed_t)[1])
            if sc > best_score + 1e-9:
                best_perm, best_score = list(perm), sc
        seq[b0:b1] = best_perm
        seq_notes.append(note + " → ordre NON observé (tirage inconnu), choisi par l'alignement : "
                         + ", ".join(a["athlete"] for a in best_perm))
    evs, sim = build_sim(det, banners, seq, observed_t)
    pairs, _ = needleman_wunsch(sim)


    rows = []
    for i, j in pairs:
        if i is None:
            a = seq[j]
            rows.append({"det_id": None, "athlete": a["athlete"], "country": a["country"], "flight": a["flight"],
                         "attempt": a["attempt"], "load_kg": a["load_kg"], "opl_result": a["result"],
                         "confidence": 0.0, "notes": "essai OPL sans verdict détecté dans la vidéo"})
            continue
        d = det.iloc[i]
        b = banners.get(int(d.det_id))
        base = {"det_id": int(d.det_id), "t_verdict": d.t_verdict, "t_verdict_hms": d.t_verdict_hms,
                "lights": d.lights, "cards": d.cards, "detected_decision": d.decision}
        if b is not None and b.get("banner_found"):
            base.update({"ocr_country": b.get("country"), "ocr_name": b.get("name"),
                         "ocr_attempt": b.get("ocr_attempt"), "ocr_load": b.get("ocr_load")})
        if b is not None and b.get("banner_found"):
            cand = sorted(((evidence(b, a)["score"] or 0.0, a) for a in all_att), key=lambda x: -x[0])
            cand_txt = " | ".join(f"{a['athlete']}#{a['attempt']} {a['load_kg']:g}kg ({s:.2f})" for s, a in cand[:3])
        else:   # pas de bandeau : les candidats sont les voisins dans la séquence attendue
            js = [x for x in ((j - 1, j, j + 1) if j is not None else ()) if 0 <= x < len(seq)]
            cand = []
            cand_txt = " | ".join(f"{seq[x]['athlete']}#{seq[x]['attempt']} {seq[x]['load_kg']:g}kg (position)" for x in js)
        if j is None:
            rows.append({**base, "athlete": "unknown", "attempt": None, "confidence": 0.0, "candidates": cand_txt,
                         "notes": "verdict détecté sans essai OPL correspondant dans la séquence attendue "
                                  "(fausse détection ou athlète hors groupe)"})
            continue
        a, ev = seq[j], evs[i][j]
        notes = []
        if ev["score"] is None:
            conf = 0.3
            notes.append("aucun bandeau lu : appariement par la position seule")
        else:
            conf = round(ev["score"], 3)
            for key, label in (("country", "pays"), ("attempt", "n° d'essai"), ("load", "charge")):
                if ev[key] == 0.0:
                    notes.append(f"{label} OCR ≠ OPL")
                elif ev[key] is None:
                    notes.append(f"{label} non lu")
            if ev["name"] < 0.6:
                notes.append(f"nom OCR peu ressemblant ({ev['name']:.2f})")
            bn = banners.get(int(d.det_id), {}).get("notes")
            if isinstance(bn, str) and "alias :" in bn:
                notes.append(bn[bn.index("alias :"):])
        second = next((sc for sc, c in cand if not (c["athlete"] == a["athlete"] and c["attempt"] == a["attempt"])), 0.0)
        ambiguous = conf < 0.8 or (ev["score"] is not None and ev["score"] - second < 0.15)
        if ambiguous:
            notes.append("ambigu : voir candidates")
        agree = (d.decision == a["result"]) if a["result"] in ("good", "no_lift") else None
        rows.append({**base, "athlete": a["athlete"], "country": a["country"], "flight": a["flight"],
                     "attempt": a["attempt"], "load_kg": a["load_kg"], "opl_result": a["result"],
                     "agree": agree, "name_score": round(ev["name"], 3) if ev["name"] is not None else None,
                     "confidence": conf, "candidates": cand_txt if ambiguous else "",
                     "notes": " ; ".join(notes)})

    # Résultat officiel affiché plus tard : quand une athlète revient pour l'essai k, les cases
    # 1..k-1 de son bandeau sont vertes (valide) ou rouges (refusé). Source indépendante d'OPL
    # et des lumières, qui révèle les décisions changées après l'allumage des lampes.
    banner_res: dict[tuple[str, int], str] = {}
    for r in rows:
        b = banners.get(r["det_id"]) if r.get("det_id") is not None else None
        if b is None or r.get("athlete") in (None, "unknown") or pd.isna(b.get("ocr_attempt")):
            continue
        for k in range(1, int(b["ocr_attempt"])):
            if b.get(f"slot{k}_state") in ("good", "no_lift"):
                banner_res[(r["athlete"], k)] = b[f"slot{k}_state"]
    bcheck = []
    for r in rows:
        if r.get("athlete") in (None, "unknown") or r.get("attempt") is None:
            continue
        br = banner_res.get((r["athlete"], int(r["attempt"])))
        r["banner_result"] = br or ""
        if br and r.get("opl_result") in ("good", "no_lift"):
            bcheck.append(br == r["opl_result"])
        if r.get("agree") is False:
            n_red = str(r["lights"]).count("R")
            msg = f"désaccord : lumières {r['lights']} ({r['detected_decision']}), OPL {r['opl_result']}"
            if br == r["opl_result"]:
                msg += ", confirmé par le bandeau suivant (case " + ("rouge" if br == "no_lift" else "verte") + ")"
            elif not br:
                msg += ", pas de bandeau ultérieur pour confirmer"
            if 0 < n_red < 3:
                msg += (" → décision non unanime vraisemblablement inversée par le jury (art. 8.1 §9) ;"
                        " motif de l'inversion non affiché")
            r["notes"] = " ; ".join(x for x in (r.get("notes"), msg) if x)

    cols = ["det_id", "t_verdict", "t_verdict_hms", "athlete", "country", "flight", "attempt", "load_kg",
            "opl_result", "banner_result", "detected_decision", "agree", "lights", "cards", "ocr_country",
            "ocr_name", "ocr_attempt", "ocr_load", "name_score", "confidence", "candidates", "notes"]
    out = pd.DataFrame(rows).reindex(columns=cols)
    out.insert(0, "source_url", args.video_url)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    matched = out[out.det_id.notna() & out.agree.notna()]
    agree_n = int(matched.agree.astype(bool).sum())
    conf_tab = {f"detecte_{d}": {f"opl_{o}": int(n) for o, n in row.items()}
                for d, row in pd.crosstab(matched.detected_decision, matched.opl_result).iterrows()}
    in_group = [a for f in flights for a in f]
    summary = {
        "n_detected": int(len(det)), "n_opl_attempts_group": len(seq),
        "n_aligned": int(len(matched)), "n_low_confidence": int((out.confidence < 0.8).sum()),
        "verdict_agreement": {"agree": agree_n, "total": int(len(matched)),
                              "rate": round(agree_n / len(matched), 4) if len(matched) else None,
                              "tableau_croise": conf_tab},
        "banner_slots_vs_opl": {"agree": int(sum(bcheck)), "total": len(bcheck)},
        "disagreements": out.loc[out.agree == False, ["det_id", "t_verdict_hms", "athlete", "attempt",  # noqa: E712
                                                       "lights", "cards", "opl_result", "banner_result"]
                                 ].to_dict("records"),
        "flights": flights,
        "not_in_video": sorted(set(athletes.athlete) - set(in_group)),
        "tie_notes": seq_notes,
        "unmatched_detections": out.loc[out.athlete == "unknown", "det_id"].tolist(),
        "unmatched_opl": out.loc[out.det_id.isna(), ["athlete", "attempt"]].to_dict("records"),
    }
    sp = args.out.with_suffix(".summary.json")
    sp.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n")

    print(f"vagues : {[len(f) for f in flights]} athlètes → {len(seq)} essais OPL attendus ; {len(det)} verdicts détectés")
    for fi, f in enumerate(flights, 1):
        print(f"  vague {fi} : {', '.join(f)}")
    print(f"alignés : {len(matched)} ; confiance < 0.8 : {summary['n_low_confidence']}")
    print(f"accord détection ↔ OPL : {agree_n}/{len(matched)} = {summary['verdict_agreement']['rate']:.1%}")
    print(f"cases du bandeau ↔ OPL : {sum(bcheck)}/{len(bcheck)}")
    for r in summary["disagreements"]:
        print(f"  désaccord #{r['det_id']:g} {r['t_verdict_hms']} {r['athlete']} essai {r['attempt']:g} : "
              f"{r['lights']}/{r['cards']} → OPL {r['opl_result']}, bandeau {r['banner_result'] or '∅'}")
    for n in seq_notes:
        print("  note :", n)
    if summary["unmatched_detections"] or summary["unmatched_opl"]:
        print("trous :", summary["unmatched_detections"], summary["unmatched_opl"])
    rel = (lambda x: x.relative_to(ROOT) if x.resolve().is_relative_to(ROOT) else x)
    print(f"→ {rel(args.out)}, {rel(sp)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
