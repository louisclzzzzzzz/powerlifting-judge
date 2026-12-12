"""Pipeline complet pour une nouvelle vidéo de la même retransmission (Mondial IPF Classic 2025).

Enchaîne les étapes 3 à 8 du README avec des sorties rangées dans
data/annotations/videos/<video_id>/ (rien n'est écrit dans les fichiers de CNDv4MzYW7c) :

  3. opl_squats.csv      résultats OpenPowerlifting de la catégorie
  4. verdicts_all.csv    scan du panneau des lumières sur toute la vidéo
     verdicts_detected.csv  partie squat seulement : les verdicts avant le premier long trou
                            (changement de mouvement, ~10 min d'écran « UP NEXT »)
  6. banners_ocr.csv     OCR du bandeau, gabarit d'ancrage pris dans la vidéo de référence
     aligned.csv        alignement vidéo ↔ OPL (+ aligned.summary.json : taux d'accord)
  7. clips.csv          clips « context » dans data/clips/ (clip_id = <video_id>_sq_<n>)
  8. squats.csv         annotations, review_status vide (pas encore revues)

Chaque étape est sautée si sa sortie existe (--force pour tout refaire).

Usage (venv .venv) :
    python -m src.ingest_video EzhNEFRBOEY --sex F --weight-class 76
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "data" / "annotations" / "videos"
REF_VIDEO = "data/raw/CNDv4MzYW7c.mp4"
SECTION_GAP_S = 360.0   # trou entre deux verdicts qui marque un changement de mouvement


def sh(args: list[str], log: Path) -> None:
    print("$", " ".join(args), flush=True)
    with log.open("a") as f:
        f.write("$ " + " ".join(args) + "\n")
        f.flush()
        subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True, stdout=f, stderr=subprocess.STDOUT)


def squat_section(all_csv: Path, out_csv: Path) -> dict:
    d = pd.read_csv(all_csv).sort_values("t_verdict").reset_index(drop=True)
    gaps = d.t_verdict.diff().fillna(0)
    cut = len(d)
    for i in range(1, len(d)):
        if gaps.iloc[i] > SECTION_GAP_S and i >= 6:
            cut = i
            break
    sq = d.iloc[:cut].copy()
    sq["det_id"] = range(1, len(sq) + 1)
    sq.to_csv(out_csv, index=False)
    info = {"n_all": int(len(d)), "n_squat": int(len(sq)),
            "squat_first_t": float(sq.t_verdict.min()) if len(sq) else None,
            "squat_last_t": float(sq.t_verdict.max()) if len(sq) else None,
            "next_section_t": float(d.t_verdict.iloc[cut]) if cut < len(d) else None}
    return info


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video_id")
    p.add_argument("--sex", required=True, help="F ou M ; ou un sexe par catégorie (« F,M » avec --weight-class 76,120 : Malaga 2025)")
    p.add_argument("--weight-class", required=True, help="une catégorie, ou plusieurs séparées par des virgules")
    p.add_argument("--division", default="Open")
    p.add_argument("--meet", default="ipf/2503")
    p.add_argument("--broadcast", help="dossier configs/broadcasts/<nom>/ (overlay_roi.yaml, lower_third.yaml) ; "
                   "par défaut : la retransmission de Chemnitz 2025 (configs/*.yaml)")
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)

    vid = a.video_id
    video = ROOT / "data" / "raw" / f"{vid}.mp4"
    if not video.exists():
        sys.exit(f"vidéo absente : {video}")
    d = VIDEOS / vid
    d.mkdir(parents=True, exist_ok=True)
    log = d / "ingest.log"
    need = lambda f: a.force or not (d / f).exists()  # noqa: E731
    bdir = ROOT / "configs" / "broadcasts" / a.broadcast if a.broadcast else None
    overlay = bdir / "overlay_roi.yaml" if bdir else ROOT / "configs" / "overlay_roi.yaml"
    lt_src = bdir / "lower_third.yaml" if bdir else ROOT / "configs" / "lower_third.yaml"

    if need("opl_squats.csv"):
        # Plusieurs catégories possibles dans une même session (« 57,63 » : Masters de Reno).
        # Sessions mixtes (« F,M » + « 76,120 » : Malaga 2025) : un sexe par catégorie.
        parts = []
        wcs = a.weight_class.split(",")
        sexes = a.sex.split(",")
        if len(sexes) == 1:
            sexes = sexes * len(wcs)
        if len(sexes) != len(wcs):
            sys.exit("--sex : un seul sexe, ou autant que de catégories")
        # Une division par catégorie possible (« Sub-Juniors,Sub-Juniors,Juniors » : Mondiaux
        # SJr/Jr 2024 à Malte, deux vagues de divisions différentes dans la même session).
        divs = a.division.split(",")
        if len(divs) == 1:
            divs = divs * len(wcs)
        if len(divs) != len(wcs):
            sys.exit("--division : une seule division, ou autant que de catégories")
        for sex, wc, div in zip(sexes, wcs, divs):
            out = d / f"opl_squats_{sex}{wc}{'' if len(set(divs)) == 1 else '_' + div}.csv"
            sh(["src.opl_results", "--meet", a.meet, "--sex", sex, "--weight-class", wc,
                "--division", div, "--out", str(out)], log)
            parts.append(pd.read_csv(out))
            out.unlink()
        pd.concat(parts, ignore_index=True).to_csv(d / "opl_squats.csv", index=False)

    if need("verdicts_all.csv"):
        sh(["src.detect_verdicts", "--video", str(video), "--config", str(overlay), "scan", "--out", str(d / "verdicts_all.csv")], log)
    sec = squat_section(d / "verdicts_all.csv", d / "verdicts_detected.csv")
    print("partie squat :", sec, flush=True)

    board = bdir / "scoreboard.yaml" if bdir else None
    if board is not None and board.exists():
        # Pas de bandeau d'athlète : identité lue dans le tableau des scores (Reno 2026).
        if need("banners_ocr.csv"):
            sh(["src.read_scoreboard", "--video", str(video), "--config", str(board),
                "--verdicts", str(d / "verdicts_detected.csv"), "--out", str(d / "banners_ocr.csv")], log)
    else:
        lt = yaml.safe_load(lt_src.read_text())
        lt["video_id"] = vid
        lt["anchor"].setdefault("template_video", REF_VIDEO)  # une config de retransmission donne le sien
        (d / "lower_third.yaml").write_text(yaml.safe_dump(lt, allow_unicode=True, sort_keys=False))
        if need("banners_ocr.csv"):
            sh(["src.read_banners", "--video", str(video), "--config", str(d / "lower_third.yaml"),
                "--verdicts", str(d / "verdicts_detected.csv"), "--out", str(d / "banners_ocr.csv")], log)

    if need("aligned.csv"):
        sh(["src.align", "--verdicts", str(d / "verdicts_detected.csv"), "--opl", str(d / "opl_squats.csv"),
            "--banners", str(d / "banners_ocr.csv"), "--out", str(d / "aligned.csv"),
            "--video-url", f"https://www.youtube.com/watch?v={vid}",
            *(["--aliases", str(d / "aliases.yaml")] if (d / "aliases.yaml").exists() else [])], log)
    summ = json.loads((d / "aligned.summary.json").read_text())

    if need("clips.csv"):
        sh(["src.make_clips", "--video", str(video), "--overlay", str(overlay), "--aligned", str(d / "aligned.csv"),
            "--verdicts", str(d / "verdicts_detected.csv"), "--out", str(d / "clips.csv")], log)
    if need("squats.csv"):
        # Les verdicts sans essai OPL (fausse détection, athlète hors groupe) n'ont pas de label :
        # leurs clips sont écartés du dataset (ils restent listés dans clips.csv).
        al = pd.read_csv(d / "aligned.csv")
        ok = set(al[al.attempt.notna() & al.det_id.notna()].det_id.astype(int))  # essais OPL non vus : pas de det_id
        cl = pd.read_csv(d / "clips.csv")
        cl[cl.det_id.isin(ok)].to_csv(d / "clips_aligned.csv", index=False)
        sh(["src.build_dataset", "--clips", str(d / "clips_aligned.csv"), "--aligned", str(d / "aligned.csv"),
            "--verdicts", str(d / "verdicts_detected.csv"),
            "--out", str(d / "squats.csv")], log)

    sq = pd.read_csv(d / "squats.csv")
    report = {"video_id": vid, "broadcast": a.broadcast or "chemnitz2025", "meet": a.meet, "category": f"{a.sex} {a.weight_class} {a.division}", "section": sec,
              "aligned_agreement": summ.get("verdict_agreement"),
              "n_low_confidence": summ.get("n_low_confidence"),
              "unmatched_detections": summ.get("unmatched_detections"),
              "disagreements": summ.get("disagreements"),
              "n_clips": int(len(sq)), "results": sq.result.value_counts().to_dict(),
              "lights": sq.lights.value_counts().to_dict()}
    (d / "ingest.summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    print(json.dumps(report, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
