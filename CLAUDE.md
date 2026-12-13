# PL-Judge — instructions pour Claude

Juger un essai de **squat** de force athlétique (IPF) à partir de la vidéo de retransmission :
valide (`good`) ou refusé (`no_lift`), et pourquoi. Le dépôt construit un jeu de données
annoté avec les **décisions réelles des arbitres** et compare plusieurs familles de modèles
(V-JEPA 2 + sonde, squelette 2D + géométrie, VLM zero-shot et LoRA).

Depuis le 13 décembre 2026, le **développé couché** (`bench`) et le **soulevé de terre**
(`deadlift`) suivent la même chaîne sur les mêmes vidéos (option `--lift`), sans revue manuelle :
moments clés tirés du squelette (`src/lift_features.py`). Jeux : `bench_v1.csv`, `deadlift_v1.csv`.

## Où lire quoi

| Fichier | Contenu |
|---|---|
| [PLAN_PROFONDEUR.md](PLAN_PROFONDEUR.md) | **Feuille de route en cours** (depuis le 9 déc.) : juge de profondeur, métrique de référence, étapes à cocher |
| [JOURNAL.md](JOURNAL.md) | **Journal de bord** daté : ce qui a été fait, lancé, décidé, et ce qui est en cours |
| [DONNEES.md](DONNEES.md) | Photographie des données et des résultats (sources, annotations, disque, chiffres clés) |
| [README.md](README.md) | Présentation publique du projet (GitHub `louisclzzzzzzz/powerlifting-judge`), GIF dans `docs/media/` |
| [PIPELINE.md](PIPELINE.md) | Pipeline de construction du jeu de données, commandes étape par étape |
| [docs/rapport/rapport.pdf](docs/rapport/rapport.pdf) | Rapport exécutif de 6 pages (LaTeX), même méthode sur les trois mouvements |
| [REPORT.md](REPORT.md) | Rapport : v0 (une vidéo), cas d'échec, baseline squelette (§7) |
| `graphify-out/GRAPH_REPORT.md` | Carte du code (modules centraux, communautés) |

## Règles de travail

- **Tenir le journal.** Après chaque étape notable (script écrit ou modifié, calcul lancé ou
  terminé, résultat, décision, fausse piste, fichier régénéré ou écrasé), ajouter une entrée
  à la fin de [JOURNAL.md](JOURNAL.md), sous la date du jour : heure, ce qui a été fait,
  chiffres, fichiers. Noter aussi les processus lancés en arrière-plan et leur journal.
- **Labels.** Ils viennent uniquement des arbitres (lumières, cartons, badge écrit) et
  d'OpenPowerlifting. Aucun label deviné : en cas de doute, `unknown` avec une note. Si OPL
  écrit un nom autrement, utiliser un `aliases.yaml` explicite et justifié, jamais une
  correspondance de nom plus lâche.
- **Validation croisée par athlète ou par retransmission**, jamais par clip : une athlète a
  plusieurs essais. Rapporter la précision équilibrée et l'AUC (22 % de refus seulement).
- **YouTube.** Après quelques téléchargements rapprochés, YouTube demande une vérification
  anti-robot : espacer les téléchargements et réessayer plus tard. Ne jamais utiliser les
  cookies du navigateur de l'utilisateur.
- **Rien supprimer sans confirmation** (clips, vidéos, caches de modèles, prédictions).
  Avant d'écraser des résultats, les archiver (ex. `data/predictions/archive_307_2026-12-08/`).
- **Processus des autres sessions.** Plusieurs sessions travaillent en parallèle (sondes
  V-JEPA, recadrage, LoRA). Vérifier `ps` avant de lancer un calcul lourd ; ne pas tuer ni
  ralentir un processus qu'on n'a pas lancé. Les fichiers partagés (`squats_v1.csv`,
  `*.oof.csv`) peuvent être régénérés par une autre session : relire avant de s'y fier.
- **Calculs longs** (> 2 min) : en arrière-plan avec `nohup`, journal dans `logs/`, et
  `caffeinate -i` pour la nuit. Les files d'attente sont dans `scripts/`.
- **Après une modification du code**, reconstruire le graphe :
  `python3 -c "from graphify.watch import _rebuild_code; from pathlib import Path; _rebuild_code(Path('.'))"`
- **Langue** : documents et commentaires en français, phrases courtes, chiffres avec unités,
  virgule décimale dans les textes.

## Environnements

Toutes les commandes se lancent depuis `pl-judge/`.

| Venv | Python | Usage |
|---|---|---|
| `.venv` | 3.13 (uv) | Pipeline de données : téléchargement, OPL, détection des verdicts, OCR, alignement, clips, fusion (`src.merge_dataset`) |
| `.venv-mlx` | 3.12 (Homebrew) | Modèles : V-JEPA 2, VLM (MLX), LoRA, pose (rtmlib + onnxruntime), figures |

Le projet a été déplacé de `~/Desktop/divers/vlm-power` vers `~/Projets/vlm-power` le
8 décembre 2026 : des chemins absolus anciens traînent encore (ex. `pl-judge-review` dans
`../.claude/launch.json`).

## Données (rien de lourd n'est versionné)

- `data/annotations/` (versionné) : `squats_v1.csv` = **973 essais** (Chemnitz 2025,
  Druskininkai 2026, Reno 2026), `squats_v0.csv` = 30 clips revus à la main,
  `squats_reno_side.csv` = 62 essais de Reno (vue de profil).
- `data/clips/` : clips de 24 s (`<video>_sq_NNN.mp4`), segments « mouvement » et recadrés.
- `data/features/` : `pose/*.npz` (pose 2D de toutes les personnes), `pose_cam/`,
  `pose_features*.csv`, `crop/`, `vjepa2/<variante>/` (embeddings).
- `data/predictions/` : résultats de tous les modèles (`*.summary.json`, `*.oof.csv`).
- `data/frames/` : rendus de debug ; `data/frames/pose_viz/index.html` = page des vidéos
  annotées (serveur `pose-viz` dans `../.claude/launch.json`, port 8770).
- Configurations par retransmission : `configs/broadcasts/<retransmission>/`.

## Modules principaux (`src/`)

| Module | Rôle |
|---|---|
| `download`, `ingest_video`, `opl_results`, `detect_verdicts`, `read_banners`, `read_scoreboard`, `align`, `make_clips`, `build_dataset`, `merge_dataset`, `review` | Construction du jeu de données |
| `agy_bench`, `scripts/agy_backfill.py` | Pré-annotation des moments clés (Gemini) |
| `vjepa_probe`, `vjepa_crop`, `vjepa_calib` | Embeddings V-JEPA 2 + sonde linéaire, recadrage sur l'athlète, calibration |
| `pose_extract`, `pose_features` | Baseline squelette : pose 2D, choix de l'athlète, variables, règles, évaluation |
| `pose_viz`, `pose_viz_html` | Vidéos annotées (squelette, angles, courbes en direct) et page HTML |
| `vlm_zeroshot`, `vlm_lora` | VLM Qwen en zero-shot et fine-tuning LoRA |
| `lift_pose`, `fast_det`, `lift_features` | Bench et deadlift : pose 2D (CoreML), choix de l'athlète, variables, moments, évaluation |

Commandes fréquentes de la baseline squelette (venv `.venv-mlx`) :

```bash
for k in 0 1 2 3; do .venv-mlx/bin/python -m src.pose_extract --dataset squats_v1.csv --shard $k/4 --threads 4 & done; wait
.venv-mlx/bin/python -m src.pose_features features --dataset squats_v1.csv
.venv-mlx/bin/python -m src.pose_features evaluate --dataset squats_v1.csv
.venv-mlx/bin/python -m src.pose_viz clips --clips <clip_id> ...   # puis : views, html
```
