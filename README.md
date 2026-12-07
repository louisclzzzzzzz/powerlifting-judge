# PL-Judge

Dataset de vidéos de squats de compétition de force athlétique (IPF), annotés avec les
**verdicts réels des arbitres** (lumières + cartons de motif), pour entraîner un modèle
de fondation vidéo et un VLM capables de juger un mouvement et d'expliquer le verdict.

> Statut : v0, prototype sur une seule vidéo (Mondial IPF Classic 2025, Chemnitz,
> femmes −69 kg, groupe B). Objectif : 20 à 30 squats validés à la main.

## Principe

Comme Kinetics, le dataset publié ne contient **que des annotations**
(URL source + timecodes + labels). Aucune vidéo ni frame n'est versionnée :
`data/raw/`, `data/frames/` et `data/clips/` sont ignorés par git.

Sources des labels :
- **OpenPowerlifting** (meet `ipf/2503`) : résultat de chaque essai (good / no lift).
- **Incrustation vidéo** : 3 lumières (blanc = valide, rouge = refus) et, sous chacune,
  la couleur du carton de motif.
- **Règlement technique IPF 2025** : correspondance carton → motif.

Règle : aucun label n'est deviné. En cas de doute, la valeur est `unknown` avec une note.

## Installation

Prérequis système : Python ≥ 3.11, `ffmpeg` (tesseract optionnel).

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

(ou `python3 -m venv .venv && pip install -r requirements.txt`)

## Pipeline

| Étape | Script | Sortie |
|---|---|---|
| 2. Téléchargement 720p | `src/download.py` | `data/raw/<id>.mp4`, `data/raw/meta.json` |
| 3. Résultats OPL | `src/opl_results.py` | `data/annotations/opl_squats.csv` |
| 4. Détection des verdicts | `src/detect_verdicts.py` | `data/annotations/verdicts_detected.csv` |
| 5. Mapping cartons | (manuel) | `configs/card_mapping.yaml` |
| 6. Alignement vidéo ↔ OPL | `src/align.py` | `data/annotations/aligned.csv` |
| 7. Découpage des clips | `src/make_clips.py` | `data/clips/*.mp4` |
| 8–9. Annotations + revue | `src/review.py` | `data/annotations/squats_v0.csv` |

Toutes les commandes se lancent depuis la racine `pl-judge/`, venv activé.

### 2. Téléchargement

```bash
python -m src.download "https://www.youtube.com/watch?v=CNDv4MzYW7c"   # 720p par défaut
python -m src.download <url> --height 1080                              # autre résolution max
python -m src.download <url> --meta-only                                # recalcule seulement les métadonnées
```

Produit `data/raw/<video_id>.mp4` et `data/raw/<video_id>.meta.json`. Durée, fps et
résolution sont mesurés par `ffprobe` sur le fichier téléchargé (pas déclarés par
YouTube), avec titre, chaîne, date de mise en ligne, format yt-dlp et version de l'outil.
Un fichier par vidéo, nommé par l'identifiant YouTube, pour passer à plusieurs vidéos.

Les autres commandes seront documentées au fur et à mesure de l'implémentation.

## Arborescence

```
pl-judge/
  configs/       overlay_roi.yaml, card_mapping.yaml
  data/
    raw/         vidéos sources        (ignoré par git)
    frames/      vignettes de debug    (ignoré par git)
    clips/       clips découpés        (ignoré par git)
    annotations/ CSV d'annotations     (versionné)
  src/           scripts du pipeline
  notebooks/     exploration
```
