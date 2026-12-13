# PL-Judge — journal de bord

Une entrée par étape notable, dans l'ordre chronologique : on ajoute à la fin, sous la date du
jour. Heures en heure de Paris. Les entrées avant le 8 décembre à 11 h ont été reconstituées le
8 décembre d'après les horodatages des fichiers, les journaux de `logs/` et les documents
([README.md](README.md), [REPORT.md](REPORT.md), [DONNEES.md](DONNEES.md)) : les heures
sont celles de la dernière écriture des fichiers produits.

## 2026-12-07 — v0 sur une vidéo, premiers modèles

- **15:40** Création du dépôt `pl-judge` (alors dans `~/Desktop/divers/vlm-power`). Principe :
  ne versionner que les annotations (URL + timecodes + labels), comme Kinetics.
- **15:47** Résultats OpenPowerlifting du Mondial Classic 2025 (`ipf/2503`) →
  `data/annotations/opl_squats.csv`.
- **16:13** Détection des verdicts dans l'incrustation (3 lumières + cartons) sur
  `CNDv4MzYW7c` (F 69 kg B, Chemnitz) → `verdicts_detected.csv` : 51 verdicts de squat.
- **18:07 – 18:12** OCR du bandeau athlète et alignement vidéo ↔ OPL → `aligned.csv` : 51/51
  alignés ; accord lumières majoritaires ↔ OPL 47/51 (92 %).
- **18:29** Découpage des clips de 24 s → `data/clips/`, `clips.csv`.
- **19:26** Revue manuelle (`src/review.py`) : **30 clips validés**, 15 `good` / 15 `no_lift`
  → `squats_v0.csv`, `review_log.jsonl`. Rapport v0 : [REPORT.md](REPORT.md) §1 à §6.
- **20:12** V-JEPA 2 ViT-L + sonde linéaire sur les 30 clips : AUC 0,87 (petit échantillon).
- **20:19 – 21:15** VLM Qwen 35B-A3B (8 bits, MLX) en zero-shot sur les 30 clips, avec et sans
  réflexion : précision équilibrée 0,53, il valide presque tout (1 refus retrouvé sur 15).
- **21:58 – 22:33** Premiers essais LoRA Qwen3.5-9B (pli 0) et zero-shot sur images.
- **22:32** File de nuit (`scripts/night_queue.sh`, puis `download_queue.sh`,
  `ingest_queue.sh`, `queue_2026.sh`) : téléchargement et ingestion de nouvelles
  retransmissions (Chemnitz 2025, Druskininkai 2026, Reno 2026 Masters).
- **22:57** Banc de pré-annotation des moments clés par Gemini (`agy_bench`) sur les 30 clips
  revus : début du mouvement à ±0,5 s dans 100 % des cas, point bas 97 %, fin 60 %.
- **23:15 → nuit** Pré-annotation `agy` de chaque vidéo ingérée (`logs/agy_annotate_*.log`).
  YouTube demande une vérification anti-robot après plusieurs téléchargements rapprochés :
  téléchargements espacés et relancés (`retry_2026.sh`).

## 2026-12-08 — passage à 20 vidéos, V-JEPA sur 973 essais, baseline squelette

- **00:00 – 04:50** Suite de la file de nuit : 20 vidéos ingérées au total (64,8 h).
  Configurations par retransmission dans `configs/broadcasts/` (Druskininkai, Reno). Reno :
  pas de bandeau athlète, identité lue sur le tableau des scores (`src/read_scoreboard.py`) ;
  le badge de verdict écrit le motif en clair (« NOT DEEP ENOUGH », « YELLOW CARD »).
- **02:45** Premières extractions V-JEPA 2 (vitl, vitl-diving48) et sondes sur la phase 1.
- **04:54 – 08:26** LoRA Qwen3.5-9B sur `v1_short` (307 clips), pli 0 : AUC 0,48 en test,
  0,50 en entraînement. Aucun signal appris à ce stade.
- **09:50** `scripts/agy_backfill.py` : pré-annotation des moments clés sur toutes les vidéos.
- **≈ 09:52** Projet déplacé vers `~/Projets/vlm-power`. Des chemins absolus anciens restent
  (`.claude/launch.json` du dossier parent, configuration `pl-judge-review`).
- **09:21 – 11:30** Baseline squelette, extraction : `src/pose_extract.py` (rtmlib, YOLOX-m +
  RTMPose-m, 17 points COCO, onnxruntime sur CPU). CoreML écarté (le détecteur plante, points
  décalés de plus de 200 px). 15 images/s, détecteur une image sur trois, 4 processus ×
  4 threads, ~45 s par clip et par processus. 307 clips de Chemnitz et Druskininkai.
- **10:48** `scripts/phase2.sh` (autre session) : quand `agy_backfill` a fini, fusion de toutes
  les vidéos puis V-JEPA 2 + sondes.
- **11:40** `squats_v1.csv` régénéré par la phase 2 : **973 essais**, 20 vidéos, 314 athlètes
  (756 `good`, 216 `no_lift`, 1 `unknown`). Les prédictions V-JEPA hors pli sur 307 clips
  sont écrasées. Liste des 307 clips d'origine gardée dans
  `data/features/pose_v1_307_clips.txt`.
- **11:40** Baseline squelette, évaluation sur les 307 clips (`src/pose_features.py`), mêmes
  plis que V-JEPA :

  | Méthode | CV athlète préc. éq. / AUC | CV retransmission préc. éq. / AUC |
  |---|---|---|
  | Règle « la hanche redescend pendant la remontée » | 0,66 / — | 0,66 / — |
  | Squelette + régression logistique | 0,67 / 0,71 | 0,69 / 0,75 |
  | V-JEPA 2 ViT-L + sonde | 0,74 / 0,79 | 0,67 / 0,71 |
  | Moyenne des deux | 0,74 / 0,81 | 0,69 / 0,78 |

  Les essais ratés se lisent dans la vitesse ; la profondeur ne se lit pas de face (AUC 0,61).
  Pièges corrigés en route : normalisation image par image par le tibia (fausses
  redescentes → une échelle par plan), fin de remontée qui débordait sur le retour au rack
  (→ verrouillage des genoux à 165°), volets de fin de clip pris pour des coupes, logos fixes
  qui faussaient le recalage de caméra, confusion athlète / suiveur arrière (Viterbi sur la
  continuité du tronc + filtre de Hampel). Détails : [REPORT.md](REPORT.md) §7.
- **11:51** Reno (vue de profil) : `src/merge_dataset.py` accepte `--videos`, `--no-v0`,
  `--out` → `squats_reno_side.csv` (62 essais). Nouvel indice de choix de l'athlète
  « épaules les plus basses » (le suiveur latéral tient la barre à hauteur d'épaules) :
  mauvaise personne 50 % → 0 % à Reno. Sur les 307 clips, résultats dans le bruit (0,67 / 0,73
  et 0,66 / 0,72).
- **12:07 – 12:24** Sondes V-JEPA 2 sur les 973 essais (autre session) : vitl AUC 0,82 en CV
  athlète, 0,69 en CV retransmission ; vitl-diving48 0,79 ; calibration (`vjepa_calib`).
- **12:16** Reno, profondeur : AUC 0,88 à 0,92 pour séparer les refus de profondeur des
  essais valides sans réserve ; la mesure suit le nombre d'arbitres « not deep »
  (Spearman −0,45). La règle stricte « hanche sous le genou » attrape les 8 refus mais refuse
  28 % des bons essais (ex. `_057` valide mesuré −0,17, comme le refus `_061` à −0,15).
- **12:30 – 13:00** Rapport de la baseline squelette en Claude Doc (« PL-Judge : baseline
  squelette (pose 2D + géométrie) ») avec un graphique de la profondeur à Reno.
- **13:55** Visualisation : `src/pose_viz.py` + `src/pose_viz_html.py`. 12 vidéos annotées
  (4 par retransmission : valide, non terminé, profondeur, erreur des règles) avec squelette,
  lignes hanche / genou, angle du genou, angle de cuisse, flèche de vitesse, état des règles
  et courbes tracées en direct ; galerie des 10 positions de caméra. Page :
  `data/frames/pose_viz/index.html`, servie par `pose-viz` (port 8770).
- **13:57** Évaluation : ajout d'une fusion « variables squelette + logit V-JEPA hors pli »
  dans `pose_features.evaluate` (léger biais optimiste noté dans le code). Test sur Reno
  (62 essais, CV athlète) : 0,68 / 0,74, pas mieux que le squelette seul (0,72 / 0,72).
- **13:57** Archive des résultats squelette sur 307 clips →
  `data/predictions/archive_307_2026-12-08/`.
- **13:57** Lancement de `scripts/nightly_pose.sh` (`nohup caffeinate -i`, journal
  `logs/nightly_2026-12-08.log`) : attendre la fin de la sonde V-JEPA, extraire la pose des
  604 clips manquants de `squats_v1`, puis variables + évaluation (squelette, V-JEPA, moyenne,
  fusion) sur les 973 essais. Les suites 4 (vidéos de profil) et 5 (confusion avec le suiveur
  arrière) ne sont pas programmées : elles demandent des choix.
- **14:10** Sonde V-JEPA sur entrée recadrée autour de l'athlète (`vitl-crop`, autre
  session) : AUC 0,82 en CV athlète, **0,74 en CV retransmission** (contre 0,69 sans
  recadrage).
- **14:17** La sonde V-JEPA est terminée : le script de nuit démarre l'extraction
  (4 processus, `logs/nightly_extract_*.log`).
- **14:46** `CLAUDE.md` (instructions du projet) et ce journal. Extraction en cours :
  555 fichiers de pose sur 973 ; fin estimée vers 17 h, puis évaluation (~10 min).

**15:48** Script de nuit terminé (lancé à 14:17) : pose extraite sur les 973 essais de `squats_v1.csv`,
`data/features/pose_features.csv` régénéré, évaluation dans `data/predictions/pose_baseline.*`
(ancienne version 369 clips archivée dans `archive_307_2026-12-08/`). AUC sur 973 essais :

| Modèle | CV athlète | CV retransmission |
|---|---|---|
| Squelette seul (logreg, C 0,1) | 0,69 | 0,66 |
| V-JEPA vitl | 0,82 | 0,69 |
| Fusion squelette + logit vitl (C 0,01) | 0,82 | 0,74 |
| V-JEPA vitl-crop (C 0,1) | 0,82 | 0,74 |
| Moyenne squelette + vitl-crop | 0,82 | 0,76 |
| Fusion squelette + logit vitl-crop (C 0,01) | 0,81 | **0,76** (préc. équilibrée 0,71) |

Le squelette n'aide pas en CV par athlète, mais aide quand on change de retransmission
(+0,05 sur vitl, +0,02 sur vitl-crop) : la géométrie se transfère mieux que les embeddings.
Règles seules faibles sur tout le jeu (meilleure : « barre redescend », préc. équilibrée 0,62).
Profondeur mesurée vs cartons rouges profondeur : AUC 0,62 (Chemnitz 0,60, Druskininkai 0,66,
Reno 0,71). Règle « pas fini » : 24 % des cartons jaunes majoritaires détectés.

**16:00** `evaluate` étendu à `vitl-crop` (liste des variantes V-JEPA, `src/pose_features.py`),
réévaluation (9 s). Sorties précédentes archivées dans `data/predictions/archive_973_2026-12-08/`.

**16:20** (session V-JEPA / recadrage) Récapitulatif et lancements :
- `src/vjepa_calib.py` : angle jamais vu + k clips étiquetés de la caméra cible (seuil choisi sur
  les k clips, ou clips ajoutés à l'entraînement). vitl plein cadre, préc. équilibrée sans → avec
  20-40 clips : Chemnitz 0,67 → 0,71, Druskininkai 0,58 → 0,64, Reno 0,64 → 0,69.
  vitl-crop : Reno 0,70 → 0,73 (seuil, 20 clips), Druskininkai 0,63 → 0,70 (ajout, 40 clips),
  Chemnitz sans gain (0,70). Sorties `data/predictions/vjepa2_calib__vitl{,-crop}__mean__C1.*`.
- `src/vjepa_crop.py` : carré FIXE par plan (côté 1,3 × boîte de l'athlète debout, ancré aux
  pieds) ; un cadre qui suit la boîte zoomait au point bas et effaçait la descente. Choix de
  l'athlète par `pose_features.athlete_scores` (importé, non modifié). 973 vidéos 256² en 78 min
  (6 processus × 2 threads), `scripts/crop_queue.sh`.
- Plein cadre + recadré concaténés : pas de gain (CV retransmission 0,67 contre 0,68 recadré seul).
- Chemnitz est meilleur en plein cadre (CV athlète 0,79 contre 0,75). Hypothèse : fuite par la
  seconde qui suit la fin du mouvement (incrustation des lumières, réactions). Test lancé :
  `--pad-after` dans `src/vjepa_probe.py` (tronque la fin à la lecture, sans redécouper),
  `scripts/leak_queue.sh` → `logs/leak_queue.log`, features `vitl-pad0`, `vitl-crop-pad0`.
- **Nouvelles vidéos de profil** : 16 sessions Classic du Mondial Masters 2026 (Reno, ipf/2605,
  même retransmission que `9ukzMorOT9g`), liste et catégories OPL vérifiées dans
  `data/sources/reno2026_sessions.txt` (F M4 47/52 et H M4 120+ absents d'OPL, retirés).
  `scripts/queue_reno.sh` (lancé 16:04, `nohup caffeinate -i`) : téléchargement espacé de 10 min
  (pause 1 h si anti-robot, sans cookies), ingestion `--broadcast reno2026` 2 à la fois, agy
  `gemini-4-hydrogen-medium`, puis `agy_backfill`. Journal `logs/queue_reno.log`.
- Note : le binaire `.venv/bin/yt-dlp` pointe encore vers l'ancien chemin (shebang cassé depuis
  le déplacement) ; `src.download` passe par le module Python et fonctionne.

**17:05** (session V-JEPA / juge)
- **Pas de fuite après la remontée.** V-JEPA vitl sans la seconde qui suit la fin du mouvement
  (`--pad-after 0`, features `vitl-pad0`, `vitl-crop-pad0`) : CV athlète 0,74-0,76 / AUC
  0,82-0,83, comme avec la seconde ; Chemnitz 0,76-0,78 / 0,87-0,88 dans les deux cas. L'avantage
  du plein cadre à Chemnitz ne vient pas de l'incrustation des lumières. On garde `vitl-crop`.
- **`src/judge.py`** : juge = moyenne de deux sondes hors pli (V-JEPA recadré + squelette
  `MODEL_FEATURES`), et tête « motif » profondeur contre remontée (refus au motif connu et
  unique, 166 essais). `vitl-crop` : verdict CV athlète 0,76 / AUC 0,82, CV retransmission
  0,69 / 0,76 (Reno 0,73 / 0,84). Motif : préc. éq. 0,93, AUC 0,96 (0,90-0,97 dans chaque
  retransmission : pas un effet de retransmission ; profondeur mesurée seule : AUC 0,68).
  `vitl-crop-pad0` : motif 0,96 / 0,97. Sorties `data/predictions/judge__*.oof.csv/.summary.json`.
- Explication (`judge explain`, Qwen3.5-9B MLX 8 bits, 3 images clés recadrées + décision + motif
  hors pli + mesures du squelette) : premier prompt → le VLM change de motif (profondeur au lieu
  de remontée) et invente une règle (« genoux non verrouillés autorisés ») ; prompt resserré
  (motif imposé, mesures contradictoires à taire) → cohérent mais formulaire. Le VLM rédige, il
  ne juge pas. Lot de 36 essais lancé (`logs/judge_explain.log`, page `data/frames/judge/index.html`).
- File Reno : bug corrigé (identifiant `-0uLQyV32dg` lu comme une option → `-- "$id"`,
  script remplacé par un nouveau fichier pour ne pas gêner la file en cours). Les sessions
  Masters ne montrent qu'un groupe : 13 à 39 clips par vidéo (OPL compte toute la catégorie).
  `scripts/reno_post.sh` attend `logs/queue_reno.done` puis : `squats_v2.csv` (la v1 n'est pas
  touchée), recadrage + pose des nouveaux clips, V-JEPA crop (pad 1 et 0), sondes, juge v2.
  Journal `logs/reno_post.log`.

**17:55** Documents mis à jour avec les résultats sur 973 essais :
- `DONNEES.md` §4.2 (fichiers de pose, 643 Mo) et §5.2 réécrit (tableau, figure).
- Nouvelle figure `docs/img/fig_methodes_973.png` (`fig_methodes_973` dans `docs/make_figures.py`,
  lit `data/predictions/pose_baseline.csv`).
- Claude Doc « baseline squelette » : section « Résultats sur les 973 essais », résumé, état des
  fichiers ; suites 1 à 3 cochées, 3 nouvelles suites (fusion sans biais en plis imbriqués,
  analyse des erreurs par motif avec zone « incertain », nouvelles retransmissions).

**18:05 – 18:20** (session squelette) Étapes suivantes lancées, sans gêner les autres files
(charge 14-18 sur 16 cœurs : `queue_reno.sh` télécharge et ingère, `mediaanalysisd`) :
- **Fusion sans biais** `src/fusion_nested.py` (nouveau) : logit V-JEPA recalculé dans des plis
  imbriqués (5 plis internes par athlète), 4 processus, 2 min. Squelette + vitl-crop, CV
  retransmission : AUC 0,76, préc. éq. 0,71, comme la version biaisée (biais négligeable). La
  moyenne (juge actuel) : AUC 0,76 mais préc. éq. 0,69 (rappel des refus 0,49 contre 0,55).
  Fusion à trois (squelette + vitl + vitl-crop) : CV athlète 0,83, CV retransmission 0,75 (pas
  de gain). Sorties `data/predictions/fusion_nested.{csv,oof.csv,summary.json}`.
- **Erreurs par motif** `scripts/error_analysis.py` → `data/predictions/error_analysis.json`.
  Rappel au seuil 0,5, CV athlète / CV retransmission : remontée 0,92 / 0,88, profondeur
  0,44 / 0,25 (Druskininkai 1 sur 28 en CV retransmission), inconnu 0,46 / 0,26 ; faux refus
  18 % / 13 %. Zone « incertain » (seuils 0,41 et 0,75 choisis en CV athlète) : 27 % des essais
  à un humain en CV retransmission, 3 % de faux refus, mais 34 % des refus encore validés
  (surtout profondeur).
- **Suiveur arrière** : `bone_check` dans `src/pose_features.py` (désactivé par défaut,
  `PL_BONE_CHECK=1`) : une cuisse ou un tibia projeté > 1,25 × son 75e centile → hanche ou
  genou mis à NaN. `scripts/bonecheck_eval.py` (variables dans
  `data/features/pose_features__bonecheck.csv`, `pose_features.csv` non touché) : faux refus
  « redescente » à Druskininkai 11,2 → 10,7 %, logreg AUC 0,694 → 0,700 et 0,661 → 0,672.
  Dans le bruit : la confusion vient de sauts du squelette entier. Laissé désactivé.
- **Nouvelles retransmissions** : OPL vérifié pour EPF Europeans Classic 2025 Malaga (`epf/2506`,
  252 lignes) et Sheffield 2025 (`ipf/2501`). `scripts/queue_new_broadcasts.sh` (lancé 18:06,
  `nohup caffeinate -i`) attend `logs/queue_reno.done` et qu'aucun `src.download` ne tourne, puis
  télécharge `kB-pq-8VMqM`, `KVWuV0CyXiM` (Malaga) et `Da29HBV-bZY` (Sheffield), 10 min d'écart,
  pause 1 h si anti-robot. Téléchargement seul : l'ingestion demande de calibrer l'incrustation
  (`configs/broadcasts/`). Journal `logs/queue_new_broadcasts.log`.
- Vidéos de profil : déjà couvertes par la file Reno de l'autre session (16 sessions).
- Claude Doc : sous-section « Fusion sans biais et erreurs par motif », suites 6 et 7 cochées.

## 2026-12-09 — déblocage de la file Reno, programme de nuit

- **00:25** Constat : `agy_backfill.py` (lancé par `queue_reno.sh`) attend la remise à zéro du
  quota Gemini, annoncée dans 8 575 min (≈ 6 jours). `queue_reno.done` n'était donc jamais écrit
  et bloquait `reno_post.sh` et `queue_new_broadcasts.sh`. Les 16 sessions de Reno sont
  téléchargées, ingérées et pré-annotées, sauf 28 clips de `c3miZsS-l68` (quota) : ils seront
  absents de `squats_v2.csv` jusqu'à la reprise d'agy. **`logs/queue_reno.done` créé à la main**
  pour lancer la suite ; `agy_backfill` n'est pas touché et le recréera à sa fin.
  Vidéos ingérées : 35, 1 737 clips (973 dans la v1).
- **00:25** `scripts/nuit_2026-12-09.sh` (nouveau, journal `logs/nuit_2026-12-09.log`) : attend
  `logs/reno_post.done`, puis V-JEPA vitl plein cadre sur la v2 + sondes, juge v2 plein cadre,
  explications du juge v2 sur 60 essais (page v1 archivée en `data/frames/judge/index__squats_v1.html`).
- **00:25** `reno_post.sh` a démarré : `squats_v2.csv` = **1 717 essais**, 576 athlètes, 36 vidéos.
  Recadrage des nouveaux clips en cours (6 processus). `queue_new_broadcasts.sh` débloqué aussi
  (téléchargement de Malaga et Sheffield, 10 min d'écart).
- **00:36** Programme étendu jusqu'à 7 h 15. Code adapté à la v2 (défauts inchangés pour la v1) :
  `src/fusion_nested.py` et `src/vjepa_calib.py` acceptent `--dataset` (sorties suffixées
  `__squats_v2`), `scripts/error_analysis.py` prend le jeu en argument,
  `pose_features.evaluate` lit les sondes V-JEPA du jeu évalué (elle lisait toujours celles de
  la v1). Test de la fusion sur la v1, sorties dans `/tmp` : AUC 0,813 / 0,762, identiques.
- **00:36** `scripts/learning_curve.py` (nouveau) : courbe d'apprentissage du juge (sondes
  vitl-crop + squelette). A : sessions de Reno laissées dehors, entraînement sur n sessions de
  Reno, avec ou sans les autres retransmissions. B : CV retransmission avec une fraction des
  athlètes. Test sur la v1 : en CV retransmission, l'AUC monte encore entre 75 % et 100 % des
  athlètes (Chemnitz 0,76 → 0,77, Druskininkai 0,75 → 0,76). Sorties
  `data/predictions/learning_curve__squats_v1.*`, `docs/img/fig_learning_curve__squats_v1.png`.
- **00:36** `scripts/nuit_2026-12-09_b.sh` (nouveau, journal `logs/nuit_2026-12-09_b.log`) :
  attend la phase A, puis sur la v2 : évaluation du squelette, fusion imbriquée, erreurs par
  motif, courbe d'apprentissage, calibration vitl et vitl-crop, et planches d'images de Malaga
  et Sheffield (`data/frames/new_broadcasts/`) pour préparer leur calibrage.
- **00:47** **Sonnet à la place de Gemini pour les moments clés.** `src/claude_moments.py`
  (nouveau) : planches horodatées à 2 i/s du clip entier (comme `agy_bench`) et planches
  « zoom » à 6 i/s sur une fenêtre de 6 s au plus ; `score` compare au banc des 30 clips revus
  à la main (même mesure qu'agy : début 100 %, bas 97 %, fin 60 % à ± 0,5 s) ; `collect` écrit
  `moments_claude.csv` (même format que `moments_agy.csv`, source `claude/sonnet-5.5`). Les
  sous-agents ne voient que les planches, aucun CSV ni annotation, et ne posent aucun verdict.
  Vague 1 : 6 sous-agents Sonnet, 15 clips du banc (`data/predictions/claude_bench/`) et
  15 des 28 clips de `c3miZsS-l68` sans moments (`.../c3miZsS-l68/claude_raw/`).
  Usage : fenêtre de 5 h à 18 % (remise à zéro 2 h 50), semaine à 57 %.
- **00:52** Vague 2 lancée sans attendre (accord de l'utilisateur, remise à zéro hebdomadaire
  ce week-end) : 6 sous-agents, les 15 derniers clips du banc et les 13 derniers de `c3miZsS-l68`.
- **00:53** Banc Sonnet, consigne v1 (sans indice), 30 clips : à ± 0,5 s, début 83 %, bas 73 %,
  fin 70 % (Gemini : 100 %, 97 %, 60 %). Médianes 0,2 s, mais erreurs grossières quand l'agent
  prend un ralenti ou le placement plus tôt dans le clip (026, 048, 051 : 8 à 11 s d'écart). Même
  défaut sur les 28 clips de `c3miZsS-l68` : plusieurs mouvements placés à 3-12 s (ex. `_043` :
  10,7 s annoncé, squat en direct visible à 18-21 s sur la planche) ; `_050`, `_052`, `_055` :
  aucun squat vu (écran de chrono, mise en place) → clips peut-être mal découpés.
- **00:53** Consigne v2 `scripts/claude_moments_prompt.md` : indice de construction des clips (fin
  du clip 1 s avant les lumières, donc l'essai en direct est dans les dernières secondes ; fin du
  mouvement 0 à 4 s avant la fin du clip sur 1 702 clips agy), « tout premier fléchissement ».
  Vague 3 : 10 sous-agents, banc v2 sur 20 clips (`data/predictions/claude_bench_v2/`), 28 clips
  de `c3miZsS-l68` refaits (`claude_raw_v2/`, la v1 est gardée dans `claude_raw/`). Les 9 clips
  signalés par agy sont remis après 2 h 50 (2 agents arrêtés pour rester sous la limite :
  usage 58 % à 00 h 51 après les vagues 1 et 2).
- **00:55** Banc Sonnet, consigne v2 (avec indice), 20 clips : à ± 0,5 s, début 85 %, bas 85 %,
  fin 75 % ; à ± 1 s, 100 %, 95 %, 85 % ; erreur moyenne 0,28 / 0,29 / 0,42 s (v1 : 1,25 / 1,22 /
  1,13 s). Plus d'erreur grossière (026 et 048 retrouvés). Mêmes 20 clips, Gemini : 100 %, 95 %,
  65 % ; Sonnet est plus juste sur la fin, un peu en retard sur le début (+0,25 s en moyenne).
  Sorties `data/predictions/claude_bench_v2.{csv,summary.json}`.
- **00:55** `c3miZsS-l68`, consigne v2 : accord avec la passe v1 à ± 0,5 s sur 11 clips ; les
  14 autres étaient faux en v1 (ralenti ou mise en place pris pour l'essai). `_050` et `_052` :
  aucun squat (écran du chrono) ; `_055` : mouvement de 1,3 s, trop court → signalés et exclus.
  `src/claude_moments.py collect --raw claude_raw_v2` signale tout mouvement de moins de 2 s
  (≥ 2,57 s sur les 30 clips revus). `src/merge_dataset.py --claude` : moments Claude pour les clips
  sans moments agy ou signalés par agy (`moments_source = claude`). Essai : 1 742 essais
  (agy 1 687, revue 30, claude 25).
- **00:55** `scripts/nuit_2026-12-09_c.sh` (lancé, journal `logs/nuit_2026-12-09_c.log`) : après la
  phase B, `squats_v3.csv` (v2 + moments Claude), recadrage, pose, V-JEPA (recadré, plein cadre),
  sondes, juges, évaluation squelette, fusion imbriquée et erreurs par motif sur la v3.
- **00:59** Banc Sonnet v2 complet (30 clips) : à ± 0,5 s début 83 %, bas 77 %, fin 77 % ; à ± 1 s 100 %, 93 %, 90 % ; erreur moyenne 0,29 / 0,37 / 0,37 s (Gemini : 100 %, 97 %, 60 % à ± 0,5 s). Sonnet v2 vaut Gemini sur la fin, un peu moins sur le début et le bas, sans erreur grossière. 9 clips signalés par agy :
  1 utilisable (`1wQjFCpjhyQ_sq_059`), 4 sans squat ou
  tronqués (`Bgu2BWL8hHY_sq_053`, `_054` : athlète immobile ; `KmJs0mtZOEM_sq_014` : clip de 2,2 s ;
  `E5yr-3fF8KM_sq_023` : 4,2 s), 2 coupés ou trop courts (`9ZuWN2SlH1Y_sq_029`, `9ukzMorOT9g_sq_004`),
  2 utilisables (`FaOpagHT7-M_sq_018`, `RjVXEY8lJvk_sq_034`). `collect` signale aussi les clips
  de moins de 20 s (fin de vidéo).

### 02:00-02:40 — Malaga 2025 : réglage de la retransmission (session « baseline squelette »)

- `kB-pq-8VMqM` (F 76 kg + M 120 kg, groupes A, 4 h 04, 720p 60 i/s) téléchargé à 01:56 par
  `scripts/queue_new_broadcasts.sh`. `KVWuV0CyXiM` suit (attente de 10 min puis téléchargement).
- Ordre de la vidéo : squat F, squat H, développé couché F, H, soulevé de terre F, H. Pas de long
  trou entre squat F et squat H : `squat_section` doit garder les deux.
- **Lumières** : même panneau que Druskininkai (3 disques sur fond noir, en bas à droite), à
  (1093, 631, 116×41). `configs/broadcasts/malaga2025/overlay_roi.yaml` créé par
  `detect_verdicts calibrate` (11 instants). Différence : le carton est un rectangle 11×7 px
  **centré** sous le disque, quelle que soit sa couleur. `card_band` y = 666, demi-hauteur 3,
  `card_slots_dx` = 0 pour les 3 couleurs.
- `src/detect_verdicts.py` (`Classifier._cards`) : si tous les emplacements sont égaux, seule la
  position est contrôlée et la couleur décide. Aucun effet sur Chemnitz ni Druskininkai
  (emplacements différents). Contrôle sur 16 instants : WWW, WWR (carton R, Y, B), RRR (YYY),
  panneaux absents bien rejetés. Image : `data/frames/malaga/check_grid.png`.
- Rendus de calibration de Druskininkai copiés dans `data/frames/calibration/archive_druskininkai/`
  avant écrasement.
- **Bandeau** : `configs/broadcasts/malaga2025/lower_third.yaml`, ancre = bande « ESN … MALAGA
  2025 » (105, 672)-(765, 690), gabarit pris à 20:28. Score des vrais bandeaux 0,96-0,97, fondus et
  décor 0,55-0,63 → `match_min` 0,8. Lecture correcte des pays, charges et états (ex. Stefanikova
  200 vert, 211 vert, 216 en cours) ; nom parfois amputé de la 1re lettre (vote sur 6 images).
- **OPL** `epf/2506` : F 76 = 78 essais de squat, M 120 = 57, M 93 = 78, M 105 = 57 (groupes A et B
  confondus ; la vidéo ne montre que les groupes A).
- `src/ingest_video.py` : `--sex` accepte un sexe par catégorie (`--sex F,M --weight-class 76,120`).
- Scan des verdicts de `kB-pq-8VMqM` lancé en arrière-plan (pid 37534, `nice`), sortie
  `data/annotations/videos/kB-pq-8VMqM/verdicts_all.csv`, journal `logs/malaga_scan_kB.log`.

### 02:15-02:40 — Malaga : verdicts, alignement OPL, homonymes

- Scan des verdicts de `kB-pq-8VMqM` fini : 198 apparitions du panneau sur toute la vidéo, partie
  squat = 67 (3:57 → 1:12:18, trou suivant de 535 s). Femmes puis hommes sans long trou.
- `src.ingest_video kB-pq-8VMqM --sex F,M --weight-class 76,120 --meet epf/2506 --broadcast
  malaga2025` lancé (pid 40286, `logs/ingest_malaga_kB.log`). 1re version de l'alignement :
  59 alignés, accord 58/59 (98,3 %), mais Clara Peyraud (F 76) et Nicolas Peyraud (M 120) non
  alignés alors que leur bandeau était bien lu : même nom de famille dans la table OPL mixte.
- `src/align.py` (`identify`) : en cas d'égalité sur le nom de famille, départage par le nom
  complet lu (prénom compris), écart ≥ 0,15 et similarité ≥ 0,8 exigés. « Clara Peyraud » :
  1,0 contre 0,77 ; « Deve eyraud » (prénom mal lu) : 0,55 contre 0,50 → rien décidé, comme voulu.
  Ne change que des cas auparavant non identifiés.
- Test (`/tmp/malaga_aligned_test.csv`) : 65 alignés sur 67, accord 64/65 (98,5 %), refus 5/5
  détectés. Désaccord restant : Víctor Vázquez Hernández-Carrillo, 1er essai, lumières WWR,
  OPL et bandeau = refus (label OPL gardé). Non alignés : det 66, 67 (après le dernier essai,
  sans bandeau). Essai OPL non vu : Mara Hames, 3e essai.

### 02:40-02:55 — Malaga : 1re vidéo ingérée, 2e lancée

- Ingestion de `kB-pq-8VMqM` finie (1re passe, 02:40) : 59 clips, accord 58/59. Alignement v1
  archivé dans `data/annotations/videos/kB-pq-8VMqM/archive_align_v1/` (aligned*, clips*,
  squats.csv, ingest.summary.json), puis refait avec le nouveau `align.py`. `clips.csv` : seules
  les colonnes athlete/attempt sont recopiées du nouvel alignement (un clip par verdict, fichiers
  inchangés).
- **Résultat** : `squats.csv` = 65 essais (59 valides, 6 refus, 9 %), accord lumières/OPL 64/65.
  Lumières : WWW 52, WWR 7, RRR 4, RWR 1, RWW 1. Clip `kB-pq-8VMqM_sq_033` vérifié à l'œil
  (squat visible de 14 à 22 s, plan public avant le verdict).
- Les trois vidéos de la file sont téléchargées (02:34) : `KVWuV0CyXiM` (H 93 + 105 kg A, 3 h 00)
  et `Da29HBV-bZY` (« Sheffield 2025 Powerlifting Championships », 5 h 31, session inconnue,
  incrustation pas encore regardée).
- `scripts/queue_malaga.sh` lancé (pid 51217, `logs/queue_malaga.log`) : ingestion de
  `KVWuV0CyXiM` (`--sex M --weight-class 93,105 --meet epf/2506 --broadcast malaga2025`,
  `logs/ingest_malaga_KV.log`), puis agy (`gemini-4-hydrogen-medium`, 3 tâches) sur les deux
  vidéos ; `logs/queue_malaga.done` à la fin.

### 02:55 — contrôle qualité Sonnet sur Reno (après la remise à zéro de 2 h 50)

- Pose v2 en cours : 1276 clips sur 1717 à 02:52 ; fin estimée vers 04:20, puis phases A, B, C.
- 15 clips de Reno tirés au hasard, un par session (graine 0), tous avec des moments agy non signalés :
  moments agy copiés dans `data/predictions/claude_reno_qc.agy.csv`.
- 3 sous-agents Sonnet 5.5 (5 clips chacun, consigne v2) écrivent dans `data/predictions/claude_reno_qc/`.
  But : mesurer l'accord Sonnet / Gemini sur la caméra de Reno (pas de vérité terrain manuelle ici).

### 03:02 — résultat du contrôle Sonnet / Gemini sur Reno (15 clips)

- Accord à ± 0,5 s : début 73 %, bas 93 %, fin 87 % ; à ± 1 s : 100 %, 100 %, 93 %.
  Écart moyen 0,39 / 0,29 / 0,27 s. Aucune erreur grossière (aucun ralenti pris pour l'essai).
- Biais : Sonnet place le début **0,4 s plus tard** que Gemini (médiane signée), le bas 0,2 s plus tard,
  la fin sans biais. Cohérent avec le biais de +0,25 s mesuré sur squats_v0 : Sonnet prend le
  fléchissement net, Gemini le tout premier.
- Seul écart > 1 s : c3miZsS-l68_sq_022 (fin + 1,5 s) ; le clip s'arrête avant le verrouillage, Sonnet
  a mis la fin du clip.
- Conclusion : sur Reno, Sonnet et Gemini sont interchangeables pour le bas et la fin ; pour le début,
  compter un décalage d'environ 0,3-0,4 s si on mélange les deux sources (v3).
- Fichiers : `data/predictions/claude_reno_qc.{csv,summary.json}`, JSON bruts dans `claude_reno_qc/`.

### 02:48-03:15 — Malaga : 2e vidéo, ancre du bandeau, quota agy

- 1re ingestion de `KVWuV0CyXiM` en échec : 47 verdicts squat, mais **0/47 bandeaux** lus →
  `align` : « Aucune athlète identifiée ». Cause : le logo en bas à gauche du bandeau change
  d'une session à l'autre (ESN, VisitMalta) et l'ancre l'incluait. Ancre déplacée à
  (200, 672)-(765, 690), champs décalés de −95 px. Scores : 0,95-1,0 sur les deux vidéos.
  `banners_ocr.csv` vide et `lower_third.yaml` archivés dans
  `data/annotations/videos/KVWuV0CyXiM/archive_anchor_v1/`. `kB-pq-8VMqM` garde sa lecture faite
  avec l'ancienne ancre (bonne : 64/65).
- **`KVWuV0CyXiM`** (H 93 A + H 105 A, 2 vagues de 8) : 47 essais, 40 valides, 7 refus, accord
  lumières/OPL **47/47**. Essai OPL non vu : Antonio Pérez Barros, 1er essai.
- **Malaga total** : 112 essais (99 valides, 13 refus, 12 %). Pas ajouté à `squats_v1.csv` ni
  `squats_v2.csv` (l'autre session calcule les poses sur `squats_v2.csv` : ne pas régénérer
  pendant ce temps).
- agy (`gemini-4-hydrogen-medium`) : **0/65 et 0/47** annotés, quota Google atteint (réponse vide en
  3 s par clip). `scripts/agy_backfill.py` (autre session, pid 86489, en pause quota) relit la liste
  des dossiers de vidéos à chaque tour : il reprendra Malaga. Non touché.
- `DONNEES.md` §2.1 et §2.2 : lignes Malaga, `epf/2506`.
- Reste : Sheffield `Da29HBV-bZY` (5 h 31, session inconnue, incrustation à regarder, OPL `ipf/2501`
  à confirmer).

### 05:30 — phase A finie (05:28) : juges v2

- `reno_post.sh` a fini à 04:59 (pose plus longue que prévu), donc la phase A a démarré à 05:00 et fini à 05:28.
  La phase B (fusion, erreurs, courbe d'apprentissage, calibration) tourne ; la phase C suivra.
- Juge (moyenne V-JEPA + squelette), AUC sur tout v2 (1715 essais) : vitl-crop 0,804 (athlète) / 0,757
  (retransmission) ; pad0 0,814 / 0,712 ; plein cadre vitl 0,804 / 0,710. En v1 : vitl-crop 0,816 / 0,756.
  La baisse globale vient de la composition : les 743 nouveaux essais de Reno sont plus durs (AUC 0,77-0,78).
- **Comparaison juste, sur les mêmes 972 essais de v1** (AUC du juge, prédictions hors échantillon) :

  | Juge | CV | entraîné v1 | entraîné v2 |
  |---|---|---|---|
  | vitl-crop | athlète | 0,816 | **0,830** |
  | vitl-crop | retransmission | 0,756 | **0,791** |
  | vitl-crop-pad0 | athlète | 0,826 | **0,842** |
  | vitl-crop-pad0 | retransmission | 0,729 | 0,734 |

  Ajouter Reno aide aussi Chemnitz et Druskininkai : Chemnitz en CV retransmission passe de 0,767 à
  0,803 (crop) et de 0,746 à 0,813 (pad0). Plus de caméras différentes à l'entraînement = meilleure
  généralisation à une caméra inconnue.
- Explications (judge explain, vitl-crop, v2) : cohérence 0,92, motif juste 0,90 sur 20 refus détectés.
  Page : `data/frames/judge/index.html` (l'ancienne copiée en `index__squats_v1.html`).

### 05:39 — phase B finie (05:38) : fusion, erreurs, courbe d'apprentissage, calibration (v2)

- **Fusion imbriquée v2** (AUC, 1715 essais) : la meilleure en CV athlète reste « squelette + vitl + vitl-crop »
  (0,819 ; v1 : 0,834). En CV retransmission, « squelette + vitl-crop » (0,758 ; v1 : 0,762) ; vitl plein cadre
  seul tombe à 0,674. Le recadrage reste indispensable pour une caméra inconnue.
  Fichiers : `fusion_nested__squats_v2.{csv,oof.csv,summary.json}` (la v1 n'est pas écrasée).
- **Erreurs par motif** (juge, seuil 0,5, CV athlète) : remontée vue à 94 % (147/157), profondeur à 44 %
  (58/132), motif inconnu/mêlé 53 % ; 21 % de faux refus. Même profil sur les 3 retransmissions. La profondeur
  reste le point faible. Zone d'incertitude : envoyer 30 % des essais à un humain fait passer les erreurs
  automatiques de 24 % à 14 % (CV athlète). `error_analysis__squats_v2.json`.
- **Courbe d'apprentissage** (juge, AUC sur une session de Reno jamais vue, 5 tirages) :

  | Sessions Reno à l'entraînement | 0 | 1 | 2 | 4 | 8 | 12 | 16 |
  |---|---|---|---|---|---|---|---|
  | Reno seul | – | 0,632 | 0,685 | 0,728 | 0,749 | 0,774 | 0,776 |
  | + Chemnitz et Druskininkai | 0,723 | 0,731 | 0,741 | 0,756 | 0,759 | 0,774 | 0,774 |

  Les deux autres retransmissions valent environ 4 sessions de Reno ; le gain plafonne vers 12 sessions
  (≈ 560 essais) à 0,77. Au-delà, il faut de nouvelles caméras plutôt que plus d'essais de la même.
  CV retransmission par fraction d'athlètes : Chemnitz 0,713 (10 %) → 0,802 (100 %), encore en hausse à 75 %.
  Figure : `docs/img/fig_learning_curve__squats_v2.png`.
- **Calibration sur caméra inconnue** (vitl plein cadre, v2) : Reno sans exemple 0,645 ; ajouter 10 / 40 / 80
  essais de Reno à l'entraînement → 0,690 / 0,704 / 0,713 (plafond CV athlète 0,744). Ajouter des exemples
  vaut mieux que recaler le seuil seul (aucun gain).
- `vitl-crop` en calibration a échoué : `--variant "-crop"` lu comme une option par argparse. Relancé à
  05:39 avec `--variant=-crop` (journal `logs/vjepa_calib_v2_vitl-crop.log`).
- Planches de Malaga/Sheffield prêtes : `data/frames/new_broadcasts/{kB-pq-8VMqM,KVWuV0CyXiM,Da29HBV-bZY}_planche.jpg`
  (calibrage de l'incrustation à faire à la main).

### 05:41 — phase C : échec de la fusion v3, corrigé, relancée

- `merge_dataset --claude` plantait (`TypeError: Invalid value '[]' for dtype 'float64'`) : affectation
  pandas d'une sélection vide. Et c3miZsS-l68 (pas de `moments_agy.csv`) était ignorée avant même de lire
  les moments Claude.
- Correction (`src/merge_dataset.py`) : une vidéo sans moments agy mais avec `moments_claude.csv` est
  traitée (moments_source « aucun » puis « claude » quand le moment Claude est valable) ; affectation
  seulement si au moins une ligne, en tableau numpy.
- Vérifié : sans `--claude`, la fusion redonne exactement les 1717 clips de squats_v2. Avec `--claude` :
  **1744 clips** (1687 agy, 30 revue, 27 Claude).
- Phase C relancée à 05:40 (`scripts/nuit_2026-12-09_c.sh`, journal `logs/nuit_2026-12-09_c.log`).

### 05:42 — calibration v2 vitl-crop (relancée) finie

- Reno comme caméra inconnue, AUC V-JEPA seul : sans exemple 0,699 (plein cadre : 0,645) ; + 10 / 40 / 80 essais
  de Reno → 0,709 / 0,712 / 0,710 ; plafond CV athlète 0,742. Le recadrage généralise déjà bien à une caméra
  inconnue ; quelques exemples de la caméra n'ajoutent presque rien (plein cadre : + 0,07 avec 80 essais).
- Fichiers : `vjepa2_calib__vitl-crop__mean__C1__squats_v2.*`, journal `logs/vjepa_calib_v2_vitl-crop.log`.

### 06:10 — phase C finie (06:09) : v3 avec les moments Claude

- squats_v3 : 1744 clips (1742 jugés), dont 27 avec moments Claude Sonnet (25 de c3miZsS-l68, 2 autres).
- Juge vitl-crop, AUC : 0,797 (athlète) / 0,754 (retransmission) ; v2 : 0,804 / 0,757. Sur les clips de v2,
  v3 redonne 0,804 / 0,757 : rien n'a bougé. Fusion squelette + vitl + vitl-crop : 0,816 (v2 : 0,819).
- Les 27 nouveaux clips sont mal prédits (AUC 0,41 sur 25 clips de c3miZsS, contre 0,74 sur les 30 clips agy
  de la même vidéo) ; mais 7 de leurs 9 refus sont des refus de profondeur, le point faible connu du juge, et
  25 clips ne suffisent pas pour conclure sur la qualité des moments.
- Conclusion : les moments Sonnet permettent de récupérer des clips sans Gemini ; l'effet sur les modèles est
  nul à cette taille. Fichiers `*__squats_v3.*` dans `data/predictions/`.

### 06:10 — bilan de la nuit

| Étape | Prévu | Fait | Résultat principal |
|---|---|---|---|
| Déblocage file Reno | 00:25 | ✔ | reno_post fini à 04:59 (pose 1717 clips) |
| Sonnet à la place de Gemini | nuit | ✔ | banc 30 clips : 83 / 77 / 77 % à ± 0,5 s ; Reno : accord 73 / 93 / 87 % avec Gemini |
| Phase A (juges v2) | 04:20 | ✔ 05:28 | v2 améliore les essais de v1 : 0,816 → 0,830 (athlète), 0,756 → 0,791 (retransmission) |
| Phase B (fusion, erreurs, courbe, calibration) | 05:00 | ✔ 05:38 | plateau à 0,77 après 12 sessions de Reno ; profondeur vue à 44 % seulement |
| Phase C (v3) | 05:45 | ✔ 06:09 (après correction) | neutre |

Ce qui reste à faire (humain) :
1. Calibrer l'incrustation de Malaga / Sheffield (`configs/broadcasts/`) à partir des planches
   `data/frames/new_broadcasts/*_planche.jpg`.
2. La profondeur reste le point faible (44 % de rappel) : la piste la plus prometteuse reste la vue de
   profil (AUC 0,88-0,92 à Reno) ou un modèle dédié à la profondeur.
3. Courbe d'apprentissage : chercher de nouvelles caméras plutôt que plus de sessions d'une même compétition.

Correctifs de code de la nuit : `merge_dataset --claude` (vidéos sans moments agy), `pose_features`
(chemin V-JEPA en dur sur v1), `--dataset` dans `fusion_nested`, `error_analysis`, `vjepa_calib` ;
nouveaux `src/claude_moments.py`, `scripts/learning_curve.py`. DONNEES.md : nouvelle §5.4 (ancienne version
archivée dans `data/predictions/archive_donnees_2026-12-09/`).

### 06:11 — expérience bonus : Claude Sonnet 5.5 en juge zero-shot sur les 30 clips revus

- Même lot que les VLM Qwen zero-shot (15 `good` / 15 `no_lift`, CNDv4MzYW7c), qui étaient au niveau du hasard.
- Consigne `scripts/claude_judge_prompt.md` : règles IPF (profondeur, remontée, autre), indice de position de
  l'essai, planches 2 i/s + zooms 6 i/s ; sortie verdict, p_no_lift, motif, visibilité de la profondeur.
  Aucun accès aux labels (le clip s'arrête avant les lumières).
- 3 sous-agents Sonnet (10 clips chacun) → `data/predictions/claude_judge_v0/`.

### 06:15 — résultat : Sonnet juge zero-shot = hasard, comme Qwen

- 30 clips revus (15 / 15) : **AUC 0,56, précision équilibrée 0,50**. Sonnet valide 28 clips sur 30, avec
  p_no_lift entre 0,08 et 0,60. Refus retrouvés : 1 sur 15 (sq_050, « remontée ») ; 1 faux refus (sq_044).
  Qwen 35B zero-shot sur le même lot : précision équilibrée 0,53, 1 refus sur 15.
- Sonnet juge la visibilité de la profondeur « bonne » sur 20 clips, mais ne voit aucun des 7 refus
  « essai non terminé » : avec des images à 2-6 i/s, les fautes de remontée (barre qui redescend, verrouillage
  incomplet) et les écarts de profondeur de quelques centimètres ne sont pas lisibles.
- Conclusion : un VLM généraliste sur des planches d'images ne sait pas arbitrer. Il sait **localiser** les
  moments (banc ci-dessus), pas **juger**. Le signal vient des modèles entraînés sur les décisions
  (V-JEPA + sonde : AUC 0,82). Fichiers : `data/predictions/claude_judge_v0.{csv,summary.json}`, JSON bruts
  dans `claude_judge_v0/`.

### 06:15 — profondeur mesurée par le squelette sur Reno v2

- AUC de `depth_max` contre les cartons rouges « profondeur » : Reno 0,705 sur 62 essais (v1) → **0,659 sur
  806 essais** (v2). Le chiffre de v1 était dû au petit échantillon. Tout v2 : 0,618 (v1 : 0,615).
- Le 0,88-0,92 « de profil » (REPORT §7) portait sur le sous-ensemble Reno vu de profil ; les 16 sessions de
  Reno ajoutées n'ont pas d'angle de caméra renseigné (`camera_view = unknown`). Piste : annoter l'angle par
  session et mesurer la profondeur sur les seules vues de profil.

### 06:19 — angle de caméra par clip et profondeur (expérimental, non concluant)

- Les planches `data/frames/reno_angles/<session>.jpg` (3 essais par session de Reno, image au point bas)
  montrent que l'angle **change d'un essai à l'autre dans une même session** (face, trois-quarts) : annoter
  l'angle par session ne suffit pas.
- Nouveau `scripts/camera_view.py` : indice de frontalité par clip = largeur des épaules à l'écran / longueur
  du buste (médiane sur le mouvement). 1717 clips en 1 min 30 s, aucun échec.
- L'indice va de 0,48 à 1,47 : **aucune vraie vue de profil** dans v2 (un profil strict donnerait ~0,1-0,3).
- AUC de la profondeur mesurée (good contre refus avec carton « profondeur »), par tiers d'indice :

  | | tout | profil relatif | trois-quarts | face |
  |---|---|---|---|---|
  | tout v2 (1490) | 0,621 | 0,580 | 0,636 | 0,659 |
  | Chemnitz | 0,596 | 0,640 | 0,636 | 0,561 |
  | Druskininkai | 0,661 | 0,714 | 0,685 | 0,603 |
  | Reno | 0,672 | 0,616 | 0,626 | 0,794 |

  Pas de tendance commune aux trois retransmissions ; l'indice mélange angle, corpulence et inclinaison du
  buste. Non concluant. Le 0,88-0,92 de REPORT §7 venait de vraies vues de profil, absentes du flux principal.
  Fichiers : `data/predictions/camera_view__squats_v2.{csv,summary.json}`.

### 08:26 — Sheffield : cadres de l'incrustation proposés

- Correction du bilan de 06:10 : Malaga est déjà calibrée par une autre session (`configs/broadcasts/malaga2025/`, 112 essais avec labels). Il lui manque seulement les moments clés : `moments_agy.csv` existe mais est vide (0/65 et 0/47, quota Gemini).
- Sheffield (`Da29HBV-bZY`, 1280×720) : le bandeau SBD est en bas à gauche. L'ancre proposée est le logo SHF (65, 600)-(155, 668). Champs relatifs à l'ancre : catégorie, pays, nom, 3 essais (y +13 à +44), meilleur S. Les cadres tombent juste sur 3 images (2 squats, 1 développé couché).
- Vérification visuelle : `data/frames/sheffield_calib/verif_cadres.png`. Pas encore de `configs/broadcasts/sheffield2025/`.
- Non vérifié : couleur d'un essai refusé (vert = valide, blanc = à venir ; aucun rouge vu), et identifiant OPL `ipf/2501`.

### 08:31 — Malaga : moments clés par Sonnet ; Sheffield : config du bandeau

- Consigne de l'utilisateur : ne lancer que des tâches légères pour la machine.
- **Malaga, moments clés par Sonnet 5.5** : 112 clips (65 `kB-pq-8VMqM` + 47 `KVWuV0CyXiM`) en 8 lots de 14. La consigne v2 est dans `scripts/claude_moments_prompt.md`. Sorties dans `data/annotations/videos/<vidéo>/claude_raw_v2/`. 4 agents tournent (lots 0-3), les lots 4-7 suivront. Sur la machine, seules les planches d'images sont calculées.
- **Sheffield, identifiant OPL** : `ipf/2501` confirmé (Sheffield, 26 janvier 2025). Les charges vues à l'image correspondent à OPL : Tongotea 220, Olivares 425, Krastev S 317,5 et B 227,5.
- **Sheffield, couleurs** : images clés seulement (`ffmpeg -skip_frame nokey`, 1 image toutes les 20 s, `nice`, 996 images). Le bandeau est présent sur 823 images. Chiffres verts = valide (teinte 57), rose-rouge = refusé (teinte 168, 57 images), blanc = en cours.
- **Sheffield, pas de lumières d'arbitres à l'écran.** L'essai finit sur un fondu au logo « SHF 25 ». Le verdict ne se lit que par la case qui change de couleur. `detect_verdicts` (lumières) ne marchera pas : il faudra un mode « verdict par le bandeau » (non écrit).
- **Sheffield, angle de caméra** : le squat est filmé de biais et de côté, en contre-plongée. Pas vu ailleurs : ce sera intéressant pour la profondeur.
- `configs/broadcasts/sheffield2025/lower_third.yaml` écrit. Ancre = logo SHF. Champs essais, nom, catégorie et meilleur S. Pays réglé sur le drapeau, ce qui donne un OCR vide, ignoré par align.
- Test de `BannerReader` sur 6 images : ancre trouvée (score 0,98-1,0) et états des cases justes. Charge en cours bien lue 4 fois sur 5 ; erreur 227,5 → 220,5 sur Krastev.
- Limites : le nom est mal lu quand le fond change (caméra des coulisses), avec 6 images par vote à vérifier. La charge des cases vertes n'est pas lue (binarisation « white »), mais align n'utilise que la case en cours.

### 08:39 — Malaga : moments Sonnet finis, squats_v4.csv

- Les 8 lots Sonnet sont finis, en 4 à 5,5 min chacun : 112/112 JSON dans `claude_raw_v2/`. L'essai en direct est presque toujours entre 15 et 23 s, comme le prévoit la consigne.
- Cas notés par les agents :
  - `kB-pq-8VMqM_sq_003` : remontée non visible, `essai_termine=false`.
  - `sq_025` : deux squats visibles, mouvement de 1,1 s.
  - `sq_001` et `sq_005` : rediffusion en fin de clip.
  - `KVWuV0CyXiM_sq_019` : bloqué en bas, barre reprise.
  - 3 agents ont un peu dévié de la consigne : `mkdir`, `printf` au lieu de Write, un zoom de 7 s.
- `collect --raw claude_raw_v2` → `moments_claude.csv` pour les 2 vidéos. 2 clips sont signalés, donc écartés : `kB-pq-8VMqM_sq_003` et `sq_025`.
- `merge_dataset --claude --out squats_v4.csv` → **1854 essais**, 606 athlètes. La v3 est entièrement incluse.
  - Malaga : 110 essais, 97 valides, 13 refus, tous `moments_source = claude`.
  - Ligne ajoutée dans `DONNEES.md` §3.1.
- Pas encore fait : embeddings V-JEPA, recadrage et pose des 110 clips. C'est un calcul lourd, à lancer la nuit, avant d'entraîner et d'évaluer sur la v4 (Malaga = caméra inconnue).

### 08:55 — v4 programmée à 13 h ; recherche de nouveaux angles de caméra

- `scripts/malaga_v4.sh` est lancé (`nohup caffeinate -i`, pid 54014, `logs/malaga_v4.log`). Il attend 13:00, puis tout un calcul que `squats_v4.csv` n'a pas encore :
  - recadrage (4 parts), pose (4 parts), variables du squelette ;
  - extraction V-JEPA vitl, recadrée et plein cadre, puis sondes par athlète et par retransmission ;
  - juges, évaluation du squelette, fusion imbriquée, erreurs par motif ;
  - calibration vitl-crop.

  Le tout tourne en `nice 10`. Le script attend si un calcul lourd d'une autre session tourne. Fin : `logs/malaga_v4.done`.
- Recherche web par un agent Sonnet : 12 pistes trouvées, avec leur meet OPL. Pour chacune, vignettes YouTube (storyboard `sb0`, 4 planches de 3×3, `yt-dlp -J` sans cookies, 10 s entre vidéos), rangées dans `data/sources/storyboards/`.
- **Vues de côté sur le squat** :
  - **EPF 2023 Tartu** `mYEfLA5VBYE` (`epf/2310`, 0,8 Go) ;
  - **EPF 2024 Velika Gorica** `EfFKTdSTrMc` (`epf/2403`, 3,9 Go, plus une vue du dessus) ;
  - **Mondiaux juniors IPF 2024 Malte** `vdFOExXQMVQ` (`ipf/2407`, 3,4 Go, 717 athlètes) ;
  - **EPF 2026 Malte** `7_90qt_-zOE` (`epf/2604`).

  Les lumières des arbitres sont visibles sur toutes (3 disques).
- **Nouvelle salle, angle en diagonale avant** : Commonwealth 2026 `kHoc8AY4bgo` (`commonwealthpf/2601`).
- **De face, peu utiles pour la profondeur** : Asie 2025, FFForce Masters 2026, PA Nationals 2025 et 2026, British Nationals 2026, Mondiaux IPF 2024.
- Catalogue `data/sources/candidates.csv` : 12 lignes ajoutées (copie de sauvegarde `candidates.csv.bak_2026-12-09`). Aucune vidéo téléchargée : ça attend l'accord de l'utilisateur.

### 09:32 — Tartu 2023 et Croatie 2024 téléchargés

- L'utilisateur a donné son accord. `scripts/queue_epf_side.sh` (un flux à la fois, 10 min d'écart, sans cookies), journal `logs/queue_epf_side.log` :
  - `mYEfLA5VBYE` (EPF 2023 Tartu, H 120+) : 2 h 46, 720p30, 1,01 Go, téléchargé de 09:12 à 09:13 ;
  - `EfFKTdSTrMc` (EPF 2024 Velika Gorica, F 84/84+ et H 120+) : 4 h 20, 720p60, 4,11 Go, téléchargé de 09:24 à 09:32.

  Aucun refus anti-robot.
- Meets OPL vérifiés (`meet.csv`) :
  - `epf/2310` = Tartu, 4 décembre 2023 ;
  - `epf/2403` = Velika Gorica, 12 mars 2024.

  Les essais sont détaillés. Les 120+ de Tartu sont classic (Raw).
- `candidates.csv` mis à jour. Reste à faire avant l'ingestion : calibrer les lumières (`overlay_roi.yaml`) et le bandeau (`lower_third.yaml`) de chaque retransmission dans `configs/broadcasts/`.

### 10:25 — Tartu 2023 et Croatie 2024 : lumières et bandeau réglés

- Images clés seules (`ffmpeg -skip_frame nokey`, 1 toutes les 8 s, `nice 15`) : 1246 pour Tartu, 1948 pour la Croatie, dans `/tmp/kf_*`.
- **Lumières** : `locate_panel` trouve le panneau EPF en bas à droite, (1093, 656, 115×43), le même qu'à Malaga. Panneau vu sur 56 images clés à Tartu et 108 en Croatie ; instants exacts relus à ±6 s.
  - `detect_verdicts calibrate` → `configs/broadcasts/{tartu2023,croatia2024}/overlay_roi.yaml`.
  - Le carton est centré sous le disque, comme à Malaga : `card_slots_dx` mis à 0 pour les 3 couleurs.
  - Contrôles Tartu : WWW, et RRR avec 3 cartons jaunes (1:28:06, 1:34:08, 2:25:04).
  - Contrôles Croatie : WWW, RWW et carton R, RWR et R-R, RRR et YYY.
  - Grilles : `data/frames/calibration/roi_zoom_grid_{tartu2023,croatia2024}.png`. L'ancienne grille est gardée dans `roi_zoom_grid_avant_2026-12-09_tartu.png`.
- **Bandeau** : même habillage SBD bleu en 2023 et 2024, à la même position.
  - Ancre = logo SBD (262, 660)-(330, 690), score 1,0 sur 231 images clés (Croatie) et 133 (Tartu).
  - Champs : mouvement et rang (« SQUAT RANK 7 »), pays (texte), nom de famille (ligne du bas seule : les 2 lignes ensemble ratent « LOVAS »), 3 cases, meilleur.
  - `lower_third.yaml` écrit pour les 2. Tartu reprend le gabarit pris sur la vidéo de 2024.
- **`src/read_banners.py`** :
  - nouvelle option `slot_colors.background_hue` pour ignorer le fond bleu des cases ;
  - médiane de teinte décalée de 20 pour ne plus couper le rouge (0-10 / 165-179) en deux.

  Non-régression vérifiée sur Malaga à 1228 s : Mazur, 180 valide, 192,5 en cours, case vide, comme avant.
- **`src/align.py`** : alias de pays vus à l'image, FIN = FINL, EST = ESTO, ISL = ICEL, AUT = AUS (Autriche affichée AUS).
- **Test sur 10 bandeaux**, comparés à OPL : états et charges justes.
  - Croatie : Matthíasdóttir 182,5 valide et 190 refusé ; Ottarsson 315 valide et 325 refusé ; Lovas 165 valide et 172,5 en cours ; Ivančić 135 en cours.
  - Tartu : Rast, Saario, Würflinger, Juszczyk, Kocak.
  - La charge des cases vertes n'est pas toujours relue (texte blanc sur vert), mais align n'utilise que la case en cours. Le rang est souvent vide, sans effet.
- Images de vérification : `data/frames/epf_calib/verif_cadres_{croatia2024,tartu2023}.png`. Graphe graphify reconstruit.
- Reste : ingestion. Avec `ingest_video`, mêmes étapes que Malaga : scan des verdicts sur toute la vidéo, OCR, alignement OPL, clips. Calcul moyen. Rien n'est lancé.

### 10:31 — ingestion de Tartu 2023 et de la Croatie 2024 lancée

- `scripts/queue_epf_ingest.sh` (`nohup caffeinate -i`, `nice 10`, journal `logs/queue_epf_ingest.log`, fin : `logs/queue_epf_ingest.done`) :
  - `mYEfLA5VBYE` : `--sex M --weight-class 120+ --meet epf/2310 --broadcast tartu2023`, journal `logs/ingest_tartu_mY.log` ;
  - puis `EfFKTdSTrMc` : `--sex F,F,M --weight-class 84,84+,120+ --meet epf/2403 --broadcast croatia2024`, journal `logs/ingest_croatia_Ef.log`.
- Pas d'agy : les moments clés seront faits par Sonnet après l'ingestion. Le calcul v4 de Malaga reste programmé à 13:00.

### 10:41 — tout mis en pause à la demande de l'utilisateur

- Les processus sont suspendus avec `kill -STOP` (reprise : `kill -CONT`), pas tués :
  - ingestion de la Croatie : `queue_epf_ingest.sh` 89212, `ingest_video` 93630, `detect_verdicts scan` 93675, `ffmpeg` 93681 ;
  - `malaga_v4.sh` 54014, qui attendait 13:00 : il ne démarrera pas tant qu'il est suspendu.
- Les 2 agents Sonnet de Tartu sont arrêtés. Les JSON déjà écrits sont dans `mYEfLA5VBYE/claude_raw_v2/`. Une relance saute les clips déjà faits.
- Tartu 2023 est ingéré (10:31-10:38) : 30 essais, 28 valides, 2 refus. Accord lumières/OPL 29/30 (Ringoot, 3e essai : WWR, OPL refusé). Cases du bandeau 20/20.
- `agy_backfill` (autre session) n'a pas été touché.

### 13:15 — reprise à fond

- Tous les processus suspendus repartent avec `kill -CONT` :
  - l'ingestion de la Croatie reprend la détection des lumières ;
  - `malaga_v4.sh` reprend aussi. L'heure de 13:00 était passée, il a démarré à 13:14:59 (recadrage v4, 4 lots).
- Moments clés de Tartu : 10/30 clips étaient déjà faits. Les 20 restants sont confiés à 4 agents Sonnet en parallèle (5 clips chacun, lots C à F).

### 13:19 — moments clés de Tartu terminés (Sonnet)

- 30/30 clips annotés (`mYEfLA5VBYE/claude_raw_v2/`), puis collectés dans `mYEfLA5VBYE/moments_claude.csv` (30 clips).
- Deux clips sont vérifiés sur une planche d'images (1 image/s) :
  - **sq_018** (Mansukoski, 2e essai, 320 kg, WWW) : le squat en direct est au tout début du clip (0,9-3,8 s). Les lumières arrivent après le ralenti, donc le clip est décalé. L'annotation est cohérente. La descente frôle le début du clip.
  - **sq_030** (Saario, 3e essai, 350 kg, WRW) : l'essai est très lent. Le passage en bas à 20,2 s est plausible (images 18-19 s). Le début du mouvement (15,3 s) est à revoir à la main.

### 13:41 — Croatie 2024 ingérée (`EfFKTdSTrMc`, 10:38-13:40, avec la pause)

- 66 verdicts détectés, 51 essais OPL dans le groupe, 51 alignés. 22 alignements ont une confiance basse, surtout parce que le nom n'a pas été lu sur le bandeau ; le pays et la charge suffisent.
- **Accord lumières/OPL : 51/51** (46 valides, 5 refus). Cases du bandeau : 33/33.
- 17 athlètes × 3 essais. Trois vagues sont bien captées : F84 (6), F84+ (7), M120+ (4). 5 athlètes OPL ne sont pas dans la vidéo.
- Une égalité au 1er essai à 235 kg (Muluh / Mierger) est tranchée par le pays lu sur le bandeau (BEL / FRA).
- 15 détections ne sont pas appariées (ralentis, autres mouvements).
- Steve Ringoot est aussi à Tartu 2023 : une validation par athlète doit le regrouper.
- Moments clés : 51 clips confiés à 6 agents Sonnet en parallèle (8 à 9 clips chacun).

### 13:49 — moments de la Croatie, jeu v5, calcul v5 en file

- Croatie : 51/51 clips annotés par Sonnet (6 lots), collectés dans `EfFKTdSTrMc/moments_claude.csv`.
- 5 clips sont signalés (`flag`) et donc exclus à la fusion :
  - les 3 essais de Ziana Azariah (sq_009, 018, 027) : direct et ralentis mêlés. Sur la planche de sq_009, Sonnet place le mouvement trop tôt (12,7-18,8 s) ;
  - sq_033 (Muluh) et sq_063 (Simonsen) : Sonnet note une aide des suiveurs, mais les lumières sont WWW.
- sq_036 (Matthíasdóttir, RRR) est gardé : la remontée n'est pas finie à la fin du clip, ce qui est cohérent avec un essai raté.
- Tartu : sq_007 est signalé, donc exclu.
- `merge_dataset --claude --out squats_v5.csv` donne **1929 essais**, 628 athlètes :
  - Tartu 29 essais (27 valides, 2 refus), Croatie 46 (41 valides, 5 refus) ;
  - la v4 est incluse à l'identique (0 différence de résultat ni de moments) ;
  - 56 essais inversés (lumières ≠ OPL).
- DONNEES.md §3.1 : ligne v5 ajoutée.
- `scripts/queue_v5.sh` est lancé (nohup + caffeinate, journal `logs/v5.log`, fin `logs/v5.done`) :
  - c'est une copie de `malaga_v4.sh` avec D=squats_v5.csv ;
  - il attend `logs/malaga_v4.done`, puis fait recadrage, pose, V-JEPA, sondes, juge, fusion, erreurs et calibration ;
  - les sorties sont suffixées `__squats_v5`.

### 14:20 — nouvelle pause demandée

- Suspendus (`kill -STOP`, reprise `kill -CONT`) : `malaga_v4.sh` 54014, puis `vjepa_probe extract` v4 crop 69098 (+ 69160), puis `queue_v5.sh` 58954 (+ son `sleep`).
- Avant la pause, la v4 avait fait le recadrage (13:45) et les variables squelette (14:17). L'extraction V-JEPA crop venait de commencer.
- Aucun agent Sonnet ne tourne. Les processus des autres sessions ne sont pas touchés.

### 18:24 — reprise

- `kill -CONT` sur les 5 processus suspendus à 14:20. L'extraction V-JEPA crop v4 repart, et la v5 attend toujours la fin de la v4.

### 18:56 — résultats v4 (v3 + Malaga), calcul fini à 18:54

Journal `logs/malaga_v4.log`. Toutes les étapes sont OK. Sorties `data/predictions/*__squats_v4*`.

**Validation par athlète** (1852 essais), comparée à la v3 (1742 essais) :

| Modèle | v3 PE | v3 AUC | v4 PE | v4 AUC | AUC Malaga |
|---|---|---|---|---|---|
| Fusion imbriquée squelette + vitl + vitl-crop | 0,741 | 0,816 | 0,741 | **0,822** | 0,860 |
| Fusion vitl + vitl-crop (sans squelette) | 0,735 | 0,808 | 0,744 | 0,811 | 0,837 |
| V-JEPA vitl-crop seul | 0,727 | 0,792 | 0,724 | 0,798 | 0,882 |
| Squelette seul | 0,639 | 0,684 | 0,640 | 0,688 | 0,694 |

**Validation par retransmission** (caméra jamais vue) :

| Modèle | v3 PE | v3 AUC | v4 PE | v4 AUC | AUC Malaga |
|---|---|---|---|---|---|
| Sonde vitl-crop (mean+max, C 0,01) | 0,681 | 0,748 | **0,697** | **0,769** | — |
| Fusion imbriquée squelette + vitl-crop | 0,689 | 0,752 | 0,680 | 0,763 | 0,794 |
| V-JEPA vitl-crop seul | 0,675 | 0,734 | 0,670 | 0,749 | 0,790 |
| V-JEPA vitl plein cadre | 0,607 | 0,673 | 0,618 | 0,669 | 0,684 |

- Ajouter Malaga ne dégrade rien et améliore un peu la généralisation : AUC par retransmission 0,748 → 0,769 pour la sonde recadrée.
- Malaga vue comme caméra inconnue est classée correctement (AUC 0,79 avec le recadrage). Le plein cadre reste nettement moins bon (0,68).
- **Calibration sur Malaga** (vitl-crop mean, C 1, 20 tirages ; seulement 13 refus, donc chiffres bruités) :
  - sans exemple : AUC 0,741, mais PE 0,572. Le seuil est mal placé : 15 % des refus seulement sont détectés ;
  - avec 40 essais étiquetés (ajout + seuil) : PE 0,677, AUC 0,782 ;
  - plafond (CV par athlète sur Malaga) : PE 0,690, AUC 0,825.
  - Comme pour les autres caméras, le classement se transfère, mais le seuil doit être recalé avec quelques dizaines d'exemples.
- `queue_v5.sh` a démarré à 18:55.

### 19:52 — résultats v5 (v4 + Tartu 2023 + Croatie 2024), calcul 18:55-19:50

Journal `logs/v5.log`. Toutes les étapes sont OK. Le message final « malaga v5 terminé » est un reste du copier-coller. Sorties `*__squats_v5*`, 1927 essais évalués.

| Modèle | CV | v4 PE | v4 AUC | v5 PE | v5 AUC |
|---|---|---|---|---|---|
| Sonde vitl-crop (mean+max, C 0,01) | retransmission | 0,697 | 0,769 | **0,709** | **0,783** |
| Fusion imbriquée squelette + vitl-crop | retransmission | 0,680 | 0,763 | 0,694 | 0,774 |
| V-JEPA vitl plein cadre | retransmission | 0,618 | 0,669 | 0,620 | 0,673 |
| Fusion imbriquée squelette + vitl + vitl-crop | athlète | 0,741 | 0,822 | **0,745** | **0,823** |
| Squelette seul | athlète | 0,640 | 0,688 | 0,643 | 0,686 |

- Les nouvelles caméras EPF, vues comme inconnues, avec vitl-crop : Croatie AUC 0,888, Tartu 0,704. Ces chiffres sont très bruités : 5 refus en Croatie et 2 à Tartu.
- La calibration sur ces deux retransmissions n'est pas interprétable, car il y a trop peu de refus.
- Conclusion : chaque retransmission ajoutée fait progresser la généralisation à une caméra inconnue (AUC 0,748 en v3, 0,769 en v4, 0,783 en v5). La validation par athlète est déjà saturée (≈ 0,82).

### 20:58 — 3 nouvelles retransmissions en téléchargement (accord de l'utilisateur, « vasy »)

- `scripts/queue_dl3.sh` (copie de `queue_epf_side.sh`) est lancé avec nohup + caffeinate. Journal `logs/queue_dl3.log`, fin `logs/queue_dl3.done`.
- Un flux à la fois, 10 min d'écart. En cas d'anti-robot : pause 1 h, 3 essais. Pas de cookies.
- Vidéos :
  - `vdFOExXQMVQ` : IPF Worlds SJr/Jr 2024 Malte, M SJr 120/120+ et Jr 120+, environ 3,4 Go ;
  - `7_90qt_-zOE` : EPF Europeans 2026 Malte, F 76 A et M 105 A, environ 4,3 Go ;
  - `kHoc8AY4bgo` : Commonwealth 2026 Winnipeg, Day 2 S1, environ 3,1 Go.
- Les compétitions sont vérifiées dans OPL (`opl_results`) : ipf/2407 (Sub-Juniors / Juniors), epf/2604, commonwealthpf/2601. Commonwealth : la catégorie de la séance reste à lire dans la vidéo.
- 185 Go libres sur le disque.

### 21:52 — 3 vidéos téléchargées, Malte réglée, ingestion lancée

- Téléchargements terminés (`logs/queue_dl3.log`), sans anti-robot :
  - `vdFOExXQMVQ` : 3,6 Go, 21:05 ;
  - `7_90qt_-zOE` : 4,5 Go, 21:23 ;
  - `kHoc8AY4bgo` : 2,7 Go, 21:38.
- **EPF 2026 Malte** (`configs/broadcasts/malta2026/`) :
  - lumières : panneau noir à (1126, 649), 108 × 38 px, disques r = 10,4. Il est plus petit que celui de 2024 ;
  - cartons : rectangle centré sous le disque. J'ai mis `card_slots_dx` à 0 et la bande à y = 680,5 ± 2. Le fichier auto est gardé dans `/tmp/chk/malta2026_overlay_auto.yaml` ;
  - test 650-1700 s : 17 verdicts, cartons lus (RR- ; YYY pour les RRR) ;
  - bandeau : nouvel habillage, ancre « MALTA 2026 » (674, 671). Les 17 bandeaux de test sont lus correctement (pays, nom, cases, charges).
- **IPF SJr/Jr 2024 Malte** (`configs/broadcasts/maltajr2024/`) :
  - lumières : panneau à (1093, 636), comme en Croatie, avec des cartons centrés (rouge, jaune, bleu vus) ;
  - test 1100-1800 s : 14 verdicts ;
  - bandeau : même habillage et même géométrie que la Croatie 2024. La config est reprise, avec un gabarit pris dans cette vidéo à 1512 s ;
  - 14/14 bandeaux lus. Quelques charges sont mal lues par l'OCR (ex. 285.9) ; l'alignement les tolère.
- **Code** :
  - `src/read_banners.py` : une correspondance d'ancre dont un champ sort de la zone de recherche est écartée. Avant, un autre logo SBD faisait planter l'OCR sur une image vide ;
  - `src/ingest_video.py` : `--division` accepte une division par catégorie, comme `--sex`.
  - Graphe graphify reconstruit.
- **Commonwealth 2026** (`kHoc8AY4bgo`) : les lumières sont 3 disques posés sur l'image, sans panneau noir, vers (545-690, 625-655). `detect_verdicts` suppose un panneau sombre : il faut un mode adapté. Pas encore ingéré.
- `scripts/queue_malta_ingest.sh` est lancé à 21:51 (nohup + caffeinate, nice 10). Journal `logs/queue_malta_ingest.log`, fin `logs/queue_malta_ingest.done`.
  - EPF 2026 : `--sex F,M --weight-class 76,105` ;
  - Juniors : `--sex M,M,M --weight-class 120,120+,120+ --division Sub-Juniors,Sub-Juniors,Juniors`.
- `data/sources/candidates.csv` est mis à jour.

### 22:12 — détecteur adapté au Commonwealth ; EPF 2026 ingérée

- **`src/detect_verdicts.py`** :
  - nouveau `FloatingClassifier` (`kind: floating`) : 3 disques posés sur l'image, sans panneau noir. Un disque est lu blanc s'il est très lumineux, peu saturé et uniforme ; rouge s'il est saturé. S'il est texturé (sol, contours pâles), il est indéterminé ;
  - ses cartons sont cherchés couleur par couleur. Deux cartons collés sous le même disque (bleu + jaune, 2476 s) sont bien séparés ;
  - option `dot_max_abs_dx` (aussi dans `Classifier`) : un point coloré loin du centre du disque est du décor. Option absente = comportement d'avant.
- **`src/read_banners.py`** : options `slot_colors.current` (essai en cours écrit en couleur) et `slot_ocr_mode` (charges colorées sur fond sombre). Clés absentes = comportement d'avant.
- **`configs/broadcasts/commonwealth2026/`** :
  - lumières : disques à (570/628/686, 641), r = 22 ; cartons à y = 668 ;
  - bandeau : ancre sur la case bleue « SQUAT ». Il n'y a pas de pays à l'écran ;
  - test 1900-2900 s : 18 verdicts, cartons corrects, 18/18 noms et charges lus ;
  - scan complet : 234 apparitions, partie squat 926-5422 s, 78 verdicts (65 valides, 13 refus) ;
  - 26 athlètes sur les bandeaux, tous dans OPL (3 avec le suffixe « #1 » d'homonyme) : M 105 SJr + Jr, M 120 Jr, M 120+ Jr + SJr.
- `scripts/queue_cw_ingest.sh` est lancé (journal `logs/queue_cw_ingest.log`).
- **EPF 2026 Malte ingérée** (21:51-22:06) :
  - 68 verdicts détectés, 63 essais OPL dans le groupe, 63 alignés, 5 à confiance basse ;
  - **accord lumières/OPL 63/63** (50 valides, 13 refus). Cases du bandeau 42/42 ;
  - 2 vagues : F76 (9 athlètes) et M105 (12) ;
  - moments clés : 63 clips confiés à 7 agents Sonnet.
- Les juniors de Malte sont en cours d'ingestion. Graphe graphify reconstruit.

### 22:18 — moments Sonnet d'EPF 2026 ; nouvelle règle « point bas tardif »

- Les 7 lots sont finis : 63 clips annotés. Collecte faite : `data/annotations/videos/7_90qt_-zOE/moments_claude.csv`.
- sq_006 est signalé : seul un plan large lointain montre l'essai en direct.
- sq_062 n'est pas signalé : l'essai n'est pas fini, mais c'est un refus (RRR).
- **Défaut vu sur les essais lents** :
  - sur sq_022 et sq_058, Sonnet place le point bas à la fin du blocage, pas à l'arrivée en bas. Les planches le montrent : le vrai point bas est 3 à 5 s plus tôt ;
  - même défaut, vérifié aussi sur les planches, sur EfFKTdSTrMc sq_066 et mYEfLA5VBYE sq_030. Ces 2 clips étaient déjà dans squats_v5.csv avec ces moments.
- **Correction** :
  - nouvelle règle dans `src/claude_moments.py` (collect) : le clip est signalé si la descente dure plus de 2,5 s et plus de 2,5 fois la remontée. Elle attrape les 4 cas, et seulement eux ;
  - `scripts/claude_moments_prompt.md` précise que sur un essai lent, le point bas est l'arrivée en bas, pas la fin du blocage.
- **Limite** : ces essais lents sont surtout des refus. Les écarter retire une partie des cas difficiles.

### 22:21 — juniors de Malte 2024 ingérés

- vdFOExXQMVQ (IPF Mondiaux SJr/Jr 2024, M 120 SJr, M 120+ SJr et Jr) :
  - 60 verdicts détectés, 54 essais OPL dans le groupe, 54 alignés, 7 à confiance basse ;
  - **accord lumières/OPL 54/54** (47 valides, 7 refus). Cases du bandeau 36/36 ;
  - 2 vagues (10 et 8 athlètes). 2 athlètes OPL absents de la vidéo (Guan-Ting Ke, Kristiaan Ten).
- Moments clés : 54 clips confiés à 6 agents Sonnet, avec la consigne corrigée sur le point bas.

### 22:44 — Commonwealth ingéré ; limite Sonnet atteinte ; v6 lancée

- **Commonwealth 2026** (kHoc8AY4bgo, ingestion 22:11-22:28) :
  - 78 verdicts détectés, 78 essais OPL dans le groupe, 77 alignés, 18 à confiance basse ;
  - accord lumières/OPL 75/77 (64 valides, 11 refus). Cases du bandeau 52/52 ;
  - les 2 désaccords sont des lumières rouges bien visibles à l'écran, vérifiées sur l'image entière : Joshua Hely (essai 2, RWR) et Sennen Coleman (essai 3, RRR). OPL les donne valides. Ce sont donc des inversions probables du jury : marquées `reversed`, exclues de l'entraînement comme d'habitude (DONNEES.md).
- **Limite hebdomadaire Claude atteinte à 22:3x** (réinitialisation le 13 déc. à 16 h). Les 6 agents Sonnet des juniors de Malte se sont arrêtés après 3 clips (sq_001 à 003).
  - Restent sans moments : juniors de Malte (51 clips) et Commonwealth (77 clips).
  - À reprendre après le 13 déc. 16 h (SendMessage aux agents arrêtés, ou nouveaux lots ; les fichiers déjà écrits sont sautés).
- **`squats_v6.csv`** : **1987 essais**, 633 athlètes = v5 − 2 clips (point bas tardif : EfFKTdSTrMc sq_066, mYEfLA5VBYE sq_030) + EPF 2026 (60 essais : 49 valides, 11 refus).
  - v5 incluse à l'identique pour le reste (0 différence de résultat ni de moments).
  - Les juniors de Malte et le Commonwealth n'y sont pas encore (moments manquants).
  - Incident sans suite : `--videos` ne marche pas avec un identifiant qui commence par « - » (-0uLQyV32dg, lu comme une option). J'ai fusionné toutes les vidéos, puis retiré les deux sans moments.
- `scripts/queue_v6.sh` est lancé à 22:44 : copie de queue_v5 avec D=squats_v6.csv. Journal `logs/v6.log`, fin `logs/v6.done`.

### 22:46 — limite levée, annotation reprise

- L'utilisateur a réinitialisé la limite d'usage.
- Les 6 agents des juniors de Malte reprennent là où ils s'étaient arrêtés (51 clips restants).
- Commonwealth : 77 clips confiés à 8 agents Sonnet.
- Le calcul v6 continue en parallèle.

### 22:51 — moments des juniors de Malte collectés

- 54/54 clips annotés (6 lots), collectés dans `vdFOExXQMVQ/moments_claude.csv`.
- 2 clips signalés : sq_004 et sq_010. Lumières WWW, mais « essai non terminé » selon Sonnet : il s'est sans doute trompé de mouvement.
- Aucun « point bas tardif » ici. La consigne corrigée a été appliquée : descente médiane 1,05 s (0,6 à 2,1), remontée médiane 2,05 s.
- Contrôle visuel de 4 clips sur planches : sq_013, sq_032 (descente la plus courte, 0,6 s), sq_025 (remontée de 6,5 s, RRR) et sq_001 (refait par l'agent).
  - Les points bas sont justes à environ 0,3 s près. Sur sq_032, le vrai point bas est un peu plus tard (vers 20,0-20,3 s au lieu de 19,8).
  - Pas de surcorrection grave.

### 22:55 — moments du Commonwealth ; v7 fusionnée et en file

- Commonwealth : 77/77 clips annotés (8 lots), collectés dans `kHoc8AY4bgo/moments_claude.csv`.
- 2 clips sont signalés par les règles : sq_001 (mouvement trop court) et sq_008 (remontée de 8,8 s, essai noté inachevé, WWW).
- 5 clips sont rejetés à la main après contrôle sur planches (sq_002, 014, 048, 069, 075). Les motifs sont dans le nouveau fichier `kHoc8AY4bgo/moments_rejets.csv` :
  - sq_014 et sq_075 : moments faux, visibles sur la planche (point bas tardif de 2 à 5 s) ;
  - sq_069 : le squat commence avant le début du clip ;
  - sq_048 : mouvement 15,8 s avant les lumières, direct incertain ;
  - sq_002 : descente de 2,9 s avec une caméra instable.
- **`src/claude_moments.py`** : collect lit maintenant `<vidéo>/moments_rejets.csv` (clip_id, motif) s'il existe et signale ces clips. Graphe graphify reconstruit.
- Écart entre la fin du mouvement et les lumières, toutes vidéos : médiane 1 à 6 s. Des clips non signalés dépassent 7 s dans kB-pq-8VMqM (5) et mYEfLA5VBYE (2), déjà dans la v5. **À revoir** : leurs moments viennent peut-être d'un autre mouvement.
- **`squats_v7.csv`** : **2109 essais**, 675 athlètes, 9 retransmissions, 58 inversés :
  - v6 incluse à l'identique ;
  - juniors de Malte : 52 essais (45 valides, 7 refus) ;
  - Commonwealth : 70 essais (60 valides, 10 refus, dont 2 inversés par le jury).
- `scripts/queue_v7.sh` est lancé : il attend `logs/v6.done`, puis fait la même chaîne. Journal `logs/v7.log`. La v5 avait pris environ 55 min de calcul.

### 22:55 — bilan critique : baselines naïves et plafond humain (v5, 1927 essais)

- Calcul en ligne (aucun fichier écrit), à partir de `squats_v5.csv` et `judge__vitl-crop__squats_v5.oof.csv`.
- AUC des prédicteurs naïfs : n° d'essai seul **0,67** ; charge relative au 1er essai 0,61 ; durée de remontée (moments agy/Claude) 0,56.
  Régression logistique n° d'essai + charge relative + durées : AUC 0,68 (CV athlète et CV retransmission), au niveau du squelette seul (0,69).
- Juge (V-JEPA recadré + squelette) décomposé par motif, CV athlète :
  - valides contre refus jaunes (non terminé / autre) : AUC **0,96** ;
  - valides contre refus de profondeur seule (147) : AUC **0,69** (0,68 en CV retransmission), contre 0,62 pour le n° d'essai seul.
- Plafond humain : un arbitre seul contre la décision officielle, précision équilibrée **0,87-0,88** ; majorité des lumières 0,94. 23 % des décisions ne sont pas unanimes.
- Conclusion : l'AUC globale vient surtout des essais ratés. La profondeur, cœur de l'arbitrage, est à peine au-dessus du n° d'essai.
- Constats annexes : `queue_reno.sh` (+ `caffeinate`) tourne encore depuis le 8 déc. 16:04, car `agy_backfill` est en pause quota de 8575 min (vers le 14 déc.) ; tout le code de modélisation (16 modules de `src/`) n'est pas versionné ; `data/raw/` contient de nouveau 60 Go de vidéos (DONNEES.md dit le contraire).

### 22:58 — décision : le livrable est un juge de profondeur ; inventaire des données utiles

- Décision de l'utilisateur : viser un **juge de profondeur** plutôt que la publication du jeu de données.
- Replays après le verdict (planches `data/frames/depth_replays/*.jpg`, 5 vidéos) :
  - EPF (Malte 2026, Malaga 2025, Croatie 2024) : replay de 8 à 10 s depuis une caméra arrière-latérale, mais les suiveurs cachent souvent la hanche et le genou ;
  - Reno : pas de replay de l'essai, retour à l'appel suivant ;
  - ces retransmissions EPF ne comptent que 13 refus pour profondeur : piste écartée pour l'instant.
- Inventaire v6 (1985 essais) : **166 refus pour profondeur**, dont 89 à Reno (trois-quarts arrière, la meilleure vue).
  212 essais valides ont 1 carton profondeur minoritaire (cas limites).
- Cible graduée « nombre d'arbitres qui signalent la profondeur » (cartons rouges, badge à Reno) : 0 → 1563, 1 → 258, 2 → 114, 3 → 50.
- Rappel (06:19) : aucune vraie vue de profil dans le flux principal ; profondeur mesurée par le squelette AUC 0,62 à 0,66.

### 23:08 — plan « juge de profondeur » écrit, file de nuit lancée

- Plan des prochains jours : [PLAN_PROFONDEUR.md](PLAN_PROFONDEUR.md) (référencé dans CLAUDE.md). Métrique de référence :
  population = valides + refus pour profondeur ; M1 = AUC refus profondeur contre valides ; M2 = contre valides sans carton
  profondeur ; M3 = Spearman avec `n_depth` ; CV athlète (10 plis) et retransmission.
- Nouveau `src/depth_judge.py` : `eval`, `crop` (recadrage hanche-genou ± 1 s autour du point bas, depuis la pose, clip 720p,
  côté = SCALE × tibia), `sheet`, `extract` (V-JEPA vitl : `tmean` [32, 1024] + grille [16, 16, 1024]), `attn` (sonde attentive).
- Référence sur v5 (1675 essais, 161 refus pour profondeur), M1 en CV athlète : n° d'essai 0,613 ; squelette `depth_max` 0,641 ;
  juge actuel 0,708 (0,682 en CV retransmission) ; sonde vitl-crop 0,700. Sortie `data/predictions/depth_eval__squats_v5.*`.
- Tests : recadrage de 6 essais (un par retransmission, 0,5 s par clip, planche `logs/depth_crop_test.jpg` : hanches et
  genoux bien cadrés), extraction des 6 (1,3 s par clip), sonde attentive en 2 époques. La sortie de test de la sonde a été supprimée.
- **`scripts/nuit_profondeur.sh`** lancé à 23:07 (`nohup caffeinate -i`, PID 61616). Attend `logs/v7.done` (file v7 de
  l'autre session, après v6), repli sur v6 à 3 h 30 si v7 n'a pas fini et que rien ne tourne. Puis, sans intervention :
  évaluation de référence → recadrage s2.2 → planche → V-JEPA → évaluation → sonde attentive → évaluation → mêmes étapes
  pour s3 et s1.6 → sonde attentive s3 → évaluation finale. Chaque tâche est arrêtée à **7 h**.
  Journal `logs/nuit_profondeur.log` (+ `logs/nuit_profondeur_<tâche>.log`), fin `logs/nuit_profondeur.done`.

## 2026-12-10 — bilan de la nuit profondeur

- **09:50** File `scripts/nuit_profondeur.sh` : démarrée à 01:09 sur `squats_v7.csv` (v7 finie à 01:09), toutes les
  tâches OK, finie à **03:58** (aucune tâche lancée entre 4 h et 7 h, la file était épuisée). Population profondeur :
  1 841 essais, 174 refus profondeur (dont 89 à Reno). Recadrages s1.6, s2.2, s3 : 2 107 clips chacun
  (`data/clips/depth_crop_s*/`), embeddings `data/features/vjepa2/vitl-depth-s*/`, planches `logs/depth_crop_sheet_s*.jpg`.
- Résultats (`data/predictions/depth_eval__squats_v7.csv`, détail dans PLAN_PROFONDEUR.md) : juge actuel 0,702 (athlète) /
  0,691 (retransmission) ; meilleure sonde seule = attentive s3 avec `n_depth`, 0,744 / 0,681 (+ 0,041 par athlète, IC95
  [− 0,013 ; + 0,098], non significatif). **Moyenne des rangs juge + sonde attentive s3 : 0,776 / 0,733**, gain significatif
  (+ 0,074 [+ 0,046 ; + 0,101] par athlète ; + 0,042 [+ 0,014 ; + 0,070] par retransmission).
- Les sondes linéaires sur recadrage s'effondrent par retransmission (0,60-0,65) : sur-apprentissage du décor.
- Étapes 1.1 à 1.6 cochées dans PLAN_PROFONDEUR.md. Reste 1.7 (réentraîner les derniers blocs) et la décision A/B de l'étape 2.

## 2026-12-12 — choix B, outil de révision, juge officiel, préparation de la nuit 1.7

- **12:30** Commit `c4c344c` : tout le code et les documents non versionnés depuis l'étape 9 (3 490 fichiers,
  surtout annotations et prédictions). `logs/` ajouté au `.gitignore`.
- **12:32** `src/depth_judge.py` : juge de profondeur officiel `juge_profondeur` = moyenne des rangs centiles
  (juge actuel, sonde attentive s3 `n_depth`, angle de cuisse), sans apprentissage donc sans fuite.
  v7 : **0,781** (athlète) / **0,745** (compétition inconnue), contre 0,702 / 0,691 pour le juge actuel.
  Version à 2 scores (sans squelette) gardée sous `juge_profondeur_2` (0,776 / 0,733).
  Scores par essai : `data/predictions/depth_judge__squats_v7.csv`.
- **12:33** Test de profil, 62 essais de Reno (`squats_reno_side.csv`, déjà dans v7 ; 9 refus profondeur) :
  squelette seul 0,89, juge actuel 0,76, sonde s3 compétition inconnue **0,52**, juge officiel 0,87.
  Sur tout Reno (`profil_fixe`, 726 essais) : squelette 0,72, sonde 0,66. Le modèle appris sur les
  retransmissions ne se transfère pas de profil ; la géométrie du squelette fait l'essentiel.
- **12:35** Décision de l'utilisateur pour l'étape 2 : **choix B** (décisions des arbitres), avec un outil de
  révision à la main. `src/depth_review.py` + `src/depth_review_ui.html` (port 8771, serveur `depth-review`) :
  files `profil` (62), `erreurs` (20 refus ratés + 10 fausses alarmes, validation par retransmission ; 14 des
  20 refus ratés sont à Reno), `recadrages` (188 recadrages s3 avec pose fiable < 50 %). Testé dans le
  navigateur (lecture, points hanche/genou, enregistrement) ; ligne de test effacée.
- **12:38** `src/depth_finetune.py` (étape 1.7) : cache de l'entrée des 2 derniers blocs (16 images, s3,
  0,18 s par essai, ~8,5 Go), puis réentraînement blocs + tête par pli. Contrôle : sortie par le cache
  = sortie du modèle complet (cosinus 0,999). ~0,1 s par essai et par époque. `depth_judge attn --center` :
  retire la moyenne des jetons de chaque retransmission (décor fixe).
- **12:40** `scripts/nuit_profondeur_17.sh` lancé (`nohup caffeinate -i`), démarre à 22 h, arrêt à 7 h :
  cache → sonde centrée → ft2 par retransmission (~2 h 30) → témoin gelé (~1 h 30) → ft2 par athlète.
  Journal `logs/nuit_profondeur_17.log`.
- **12:41** Ménage : `queue_reno.sh`, son `caffeinate` et `agy_backfill` (en pause quota depuis le 8 déc.)
  arrêtés avec l'accord de l'utilisateur. DONNEES.md : volume disque corrigé (~133 Go, dont `data/raw/` 60 Go).
- **12:42** Rappels : 3 événements dans l'agenda (révisions à 15 h et 16 h, lecture du bilan le 13 à 8 h 30)
  et une tâche planifiée `pl-judge-bilan-nuit-17` (13 déc., 7 h 15) qui écrit le bilan de la nuit ici.
- **13:00** Outil de révision : la touche H ne faisait rien dans la file `erreurs` (points prévus seulement pour
  `profil`, sans message). Corrigé : points hanche/genou et point bas aussi dans `erreurs`, message clair dans
  `recadrages`, bandeau jaune sur la vidéo pendant le placement, Échap pour annuler. Serveur relancé.
- **14:35** Outil de révision : zoom dans la vidéo (`src/depth_review_ui.html`), à la demande. Molette ou
  pincement du pavé tactile = zoom ×1 à ×8 autour du curseur, sans zoomer la page ; glisser = déplacer ;
  `+` / `−` / `0` et boutons « 🔍 + », « 🔍 − », « taille réelle ». Le zoom revient à ×1 à chaque clip.
  Les points hanche/genou restent en coordonnées normalisées de l'image entière : vérifié (clic à
  (0,300 ; 0,600) sous zoom ×1,8 → enregistré (0,300 ; 0,599)). État des révisions à 14:35 :
  erreurs 30/30, recadrages 188/188, profil 0/62.
- **14:55** Outil de révision, file `profil` : les boutons « sous le genou » et « limite » sont remplacés
  par un **curseur à 3 crans** « ça passe : limite / normale / très large » (nouvelle colonne `marge`,
  `avis_profondeur` vaut alors `sous_le_genou`) ; restent les boutons « refus » (`au_dessus`) et
  « invisible ». Touches `1`–`3` curseur, `4` refus, `5` invisible. Le serveur refuse une marge avec un
  refus ou invisible. File `erreurs` inchangée. Avant la modification, `depth_review.csv` et le
  journal JSONL ont été archivés dans `data/annotations/archive_depth_review_2026-12-12/`.
  17 essais `profil` étaient déjà revus avec les anciens boutons (8 sous le genou, 5 limite,
  1 au-dessus, 3 invisible) : les 13 « ça passe » n'ont pas de marge, à refaire si on la veut.
- **15:05** Révisions à la main terminées (profil 62, erreurs 30, recadrages 188). Bilan dans
  PLAN_PROFONDEUR.md (2.2 et 2.3 cochés) : avis humain vs refus profondeur AUC 0,84 ; clics AUC 0,78 ;
  causes d'erreurs : angle 8, vraie erreur 8, occlusion 6, recadrage 6 ; recadrages « suspects » 172/188 bons.
- **15:05** Saccades des recadrages s3 (remarque de l'utilisateur), mesure sur 2 107 recadrages →
  `logs/crop_jitter_s3.csv`. Cause du « saccadé » : (1) cadre recalculé à chaque pose (15 i/s) au plus
  proche, donc en escalier, et centré sur le milieu hanche-genou qui descend avec l'athlète ;
  (2) vidéos 60 i/s avec 1/3 d'images dupliquées ; (3) sauts du cadre vers un aide (9 % des essais).
  Seuls les sauts nuisent : sonde AUC 0,46 sur ces essais contre 0,69 (IC 95 % de l'écart [+0,08 ; +0,38]).
- **15:08** **Recadrage stabilisé** (`src/depth_judge.py --stable`, dossiers `*_s3stab`) : dans chaque plan,
  référence = position la plus dense près du point bas, positions à plus d'un tibia écartées (aides),
  centre sur une droite (panoramique lent), côté du plan entier, interpolation à chaque image vidéo.
  Test sur 10 clips (5 plus gros sauts, 3 « saute sur l'aide » de la révision, 2 normaux) : plus aucun
  saut, l'athlète reste dans le cadre (planche `logs/depth_crop_stab_compare.jpg`). Reste faux :
  `RjVXEY8lJvk_sq_014`, où la pose suit un arbitre au point bas (déjà faux avant).
  1re version écartée : référence = médiane près du point bas (tombait entre l'aide et l'athlète) et
  côté sur la seule fenêtre (trop serré).
- **15:08** File `scripts/stab_s3.sh` lancée (`nohup caffeinate -i`, PID 89607) : crop (4 processus) →
  planche → extraction V-JEPA (~46 min) → sonde attentive → éval ; arrêt de sécurité à 21 h 50.
  Journal `logs/stab_s3.log`, fin `logs/stab_s3.done`. Ne touche pas aux dossiers s3 de la nuit.
- **16:12** File `stab_s3.sh` terminée (crop 4 min, extraction 52 min, sonde 8 min, éval). 37 essais sans
  recadrage stabilisé (« pas d'athlète suivie » dans la fenêtre : l'ancien recadrage les remplissait
  par extrapolation). Comparaison sur les **1 808 essais communs** (170 refus profondeur), sonde
  attentive, `logs/stab_s3*.log` :
  - CV athlète : s3 0,751 → stab 0,745 (écart −0,006, IC 95 % [−0,044 ; +0,031]) ;
  - CV retransmission : s3 0,682 → stab 0,705 (écart +0,024, IC 95 % [−0,017 ; +0,065]) ;
  - juge de profondeur 3 voies : 0,785 → 0,783 (athlète), 0,749 → 0,751 (retransmission) ;
  - essais à sauts (176) : 0,572 → 0,677 (athlète), 0,456 → 0,487 (retransmission).
  **Conclusion : la saccade ne limite pas le modèle.** Gain non significatif ; sur les essais à sauts,
  le problème est surtout que la pose suit la mauvaise personne, ce que la stabilisation ne corrige
  pas. Le juge officiel reste sur s3 ; la nuit 1.7 reste sur s3.
- **16:58** File de nuit `nuit_profondeur_17.sh` **avancée à maintenant** à la demande : ancien processus
  arrêté (36510, 36512), START mis à 16 h 25, relancée (PID 32174). `cache` OK à 17:05, puis `attn_centre`.
- **17:05** **Choix de l'athlète** (`pose_features.athlete_scores`) contrôlé contre la révision à la main
  (`scripts/athlete_check.py`) : sur les 57 clics « profil », la personne choisie au point bas est la bonne
  dans 49 cas. Cause des 8 erreurs (Reno profil) : une silhouette coupée au bord gauche de l'image
  entrait dans le « groupe » qui sert de repère au critère « central », qui glissait vers l'aide arrière
  (lui aussi accroupi). Correctif `PL_GROUP_FILTER=1` : le repère ignore les silhouettes coupées par le
  bord gauche ou droit et les petites (< 0,6 × la plus grande). Résultat : clics **56/57** ; cas « cadre
  l'aide » de la révision : 3 corrigés sur 15 ; cas jugés bons : 3 changés sur 188. Sur 2 109 essais, le
  choix au point bas change pour 171 : Commonwealth 44 %, Reno 16 %, ailleurs ≤ 9 %. Contrôle à l'œil
  (`scripts/athlete_sheet.py`, `logs/athlete_compare_sheet.jpg`) : presque toujours mieux, en particulier
  à Commonwealth où l'ancien choix était l'aide latéral. 1re version écartée : filtre de hauteur seul
  (gardait l'officiel assis au premier plan à Commonwealth).
- **17:06** File `scripts/athlete_g.sh` lancée (`nohup caffeinate -i`) : variables squelette → recadrage
  s3g → extraction V-JEPA → sonde attentive → évaluation, tout suffixé `g`
  (`pose_features__squats_v7__g.csv`, `depth_crop_s3g`, `vitl-depth-s3g`, `depth_eval__squats_v7__g.*`).
  En parallèle de la file de nuit (64 Go de mémoire, 81 % libres). Journal `logs/athlete_g.log`.
- **19:05** File `athlete_g` terminée (19:00, toutes les étapes OK). Comparaison avec la référence
  sur les mêmes 1 841 essais (174 refus), bootstrap par athlète (2 000 tirages) :
  squelette angle de cuisse 0,648 → 0,672 (+0,025 [+0,008 ; +0,043]) ; juge 3 voies CV athlète
  0,781 → 0,802 (+0,021 [+0,005 ; +0,037]), CV retransmission 0,745 → 0,749 (n.s.) ; sonde seule
  CV athlète +0,023 (n.s.), CV retransmission −0,026 [−0,052 ; −0,001]. Reno : juge +0,05 dans les
  deux CV (IC > 0). Les 165 essais au choix changé : juge 0,62 → 0,85. Reno profil (55) : squelette
  0,894 → 0,860 (−0,034, IC touche 0). La baisse de la sonde en CV retransmission vient de
  Chemnitz, Druskininkai, Malte, dont les recadrages n'ont pas changé : effet du jeu d'entraînement,
  pas des recadrages. Fichiers `data/predictions/*__g*`, `depth_attn__vitl-depth-s3g__squats_v7.oof.csv`.
  Juge officiel non modifié ; bascule proposée à l'utilisateur.
- **22:19** File de nuit 1.7 **arrêtée à la main** (demande de l'utilisateur) pendant `ft2_athlete`
  (pli 7/10) : le résultat principal était connu. CV retransmission, sur 1 841 essais (174 refus) :
  affinage des 2 derniers blocs (`attn_vitl-depth-s3-f16-ft2_ndepth`) AUC **0,654**, témoin figé
  (`-ft2-gel`) **0,655**, sonde attentive actuelle (`attn_vitl-depth-s3_ndepth`) **0,681**. L'affinage de
  V-JEPA n'apporte rien ; piste close. Juge officiel inchangé (0,781 athlète, 0,745 retransmission).
  Pas de prédictions `ft2_athlete` (pli interrompu). Journaux `logs/nuit_profondeur_17*.log`.

## 2026-12-13 — développé couché et soulevé de terre (session de nuit autonome)

Demande de l'utilisateur (00 h 30) : appliquer au bench et au deadlift ce qui a été fait au squat, pour
finaliser le dépôt (projet de CV pour une candidature en thèse). Choix faits avec lui avant la nuit :
pas de nouveau téléchargement (23 vidéos encore dans `data/raw/`), moments clés par le squelette seul
(pas d'agents Sonnet), commits autorisés.

- **00:34** Règlement IPF 2025 re-téléchargé (SHA-256 identique à celui de `card_mapping.yaml`).
  Tableau de l'art. 2.9 et fautes des art. 4.2 (p. 23) et 4.3 (p. 25) → sections `bench` et `deadlift`
  de `configs/card_mapping.yaml` (`a_verifier: true`, lecture du texte extrait, pas relue à la main) :
  - bench : rouge = barre pas à la poitrine / coudes pas assez bas ; bleu = redescente pendant la
    poussée ou coudes non verrouillés ; jaune = fourre-tout (signaux, fessiers, enfoncement, suiveurs,
    essai non terminé) ;
  - deadlift : rouge = verrouillage final (genoux, épaules) ; bleu = redescente ou appui sur les cuisses ;
    jaune = fourre-tout (reposer avant « Down », pas, essai non terminé).
- **00:35** Inventaire : `verdicts_all.csv` (scan des lumières sur toute la vidéo, fait pour le squat)
  contient déjà les 3 mouvements, séparés par des trous de plus de 6 min. Sur les 23 vidéos locales :
  ~1 240 verdicts par mouvement. Badges de Reno : au bench, refus surtout « YELLOW CARD » (147) ; au
  deadlift, « YELLOW CARD » 98, rouge ~20, bleu ~16.
- **00:40** Code (rétrocompatible, squat inchangé) :
  - `src/opl_results.py` : `--lift Squat|Bench|Deadlift`, `--cached` (copie locale d'`entries.csv`,
    mêmes données OPL que le squat, sans réseau) ;
  - `src/ingest_video.py` : `--lift` ; sorties dans `videos/<id>/<lift>/` (`opl_attempts.csv`,
    `verdicts_detected.csv` = 2e ou 3e partie, `banners_ocr.csv`, `aligned.csv`, `clips.csv`, `lifts.csv`),
    bandeau propre au mouvement possible (`lower_third_<lift>.yaml`) ;
  - `src/make_clips.py` : `--prefix` (clip_id `<vid>_bp_NNN`, `<vid>_dl_NNN`) ;
  - `src/build_dataset.py` : `--lift` (motifs du mouvement ; badges de Reno traduits par couleur de carton).
- **00:45** Test bench sur Malte 2026 (7_90qt_-zOE) : 66 verdicts, 61 alignés, **accord lumières/OPL
  61/61**, cases du bandeau 41/41, 9 refus. ~10 min par vidéo et par mouvement (OCR 3 min, clips 6,5 min).
- **00:45** File `scripts/queue_lifts_ingest.sh` lancée (`nohup caffeinate -i`, 3 en parallèle, 45
  ingestions). Journal `logs/queue_lifts_ingest.log`, fin `logs/queue_lifts_ingest.done`.
- **00:50** Commonwealth 2026 (kHoc8AY4bgo) : échec de l'alignement au bench et au deadlift (« aucune
  athlète identifiée ») car le gabarit du bandeau cherche la case « SQUAT ». Ajout de
  `configs/broadcasts/commonwealth2026/lower_third_bench.yaml` et `lower_third_deadlift.yaml` (case
  « BENCH » / « DEADLIFT », cases des essais décalées de 12 px au deadlift). Relance : bench accord
  78/78 ; deadlift 77/78 (1 désaccord : n° 74, lumières blanches, OPL `no_lift` → retiré comme « incertain »).
- **00:55** Accélération de la pose : `src/fast_det.py`. YOLOX coupé avant le NMS (graphe ONNX
  extrait, NMS refait en numpy avec les constantes du graphe : top 5 000, IoU 0,65, score > 0,3) et
  exécuté sur CoreML ; RTMPose sur CoreML `MLProgram` + `CPUAndGPU`. Contrôle sur 3 clips × 20 images :
  boîtes identiques au CPU (0,00 px). Le mode `mps` de rtmlib (ANE, fp16) a été écarté : 1 % des points
  à plus de 5 % de la taille du corps.
- **00:58** `src/lift_pose.py extract` : pose de toutes les personnes à 10 images/s sur le clip entier
  (24 s), `data/features/pose_lift/<clip>.npz`. File `scripts/queue_lift_pose.sh` (3 morceaux, 2 fils
  chacun, mode `--watch` : attend la fin de l'ingestion). Journaux `logs/lift_pose_<k>.log`, fin
  `logs/lift_pose.done`. ~10 à 20 s par clip.
- **01:00** Ingestion : `make_clips --preset veryfast` pour bench et deadlift (vaut pour les tâches
  lancées après ce changement). Vidéo `-0uLQyV32dg` : son identifiant commence par un tiret et était lu
  comme une option → échec dans la file ; relancée à part avec `--` (journaux
  `logs/ingest_<lift>_-0uLQyV32dg.log`).
- **01:05** `src/lift_features.py` (variables squelette, sans annotation manuelle des moments) :
  - choix de l'athlète par Viterbi (coût de continuité du squat) sur les **14 dernières secondes** du
    clip ; bench : personne allongée, poignets au-dessus des épaules ; deadlift : bras tendus le long du
    corps, buste penché, au centre. Un chargeur et une athlète qui entre dans le champ trompaient la
    première version ;
  - bench : hauteur des poignets au-dessus des épaules (en longueurs de bras), dernier cycle
    descente-poussée : pause, enfoncement, durées, vitesses, arrêts, angle des coudes en fin, asymétrie,
    décollement des hanches et de la tête, pieds, personnes proches (suiveurs) ;
  - deadlift : hauteur des poignets au-dessus des chevilles (en longueurs de jambe), dernier cycle :
    montée, arrêts, redescente, angle des genoux et des hanches au sommet, inclinaison du buste,
    re-flexion des genoux (appui sur les cuisses), pieds ;
  - contrôle image par image sur 4 clips de Reno au deadlift (005, 010, 020, 030) : athlète et
    moments corrects (ex. 005 : décollage 20,3 s, verrouillage 21,5 s, barre posée 23,7 s).
- **01:10** Fusion provisoire (`merge_dataset --lift`) et variables sur les vidéos déjà prêtes :
  bench 128 clips avec pose, cycle trouvé 88 % ; deadlift 32 clips, 81 %. Écriture de
  `lift_features.py evaluate` (contexte = n° d'essai, charge relative, saut, échec précédent ;
  régression logistique et arbres boostés ; CV par athlète et par retransmission ; populations « tous »
  et par couleur de carton ; IC à 95 % par bootstrap sur les athlètes ; plafond des arbitres).
- **01:18** Variables squelette, corrections après planches de contrôle (`data/frames/lift_sheets/`) :
  - pause sur la poitrine : la courbe lissée sur 5 images (0,5 s) transformait le palier en « V »
    (pause = 0 s pour presque tous les essais). Nouvelle mesure sur une courbe lissée sur 3 images,
    barre à moins de 12 % de la course du point bas : pause ≥ 0,3 s vue sur 53 % des essais valides
    seulement (38 % des refus). Le squelette 2D à 10 images/s ne juge pas la pause de façon fiable ;
  - bench, état « personne » : quand l'athlète est masquée par un pareur, Viterbi prenait le pareur
    penché. Une image dont l'élu a un score < 1,5 (athlète allongée ~2,9, pareur ~1,3) est ignorée,
    seulement dans les plans où l'athlète est vue allongée (de face, depuis les pieds, l'athlète
    allongée paraît « debout » à l'image) ;
  - bench, fenêtre d'analyse = clip entier (23,5 s) au lieu des 14 dernières secondes : au
    Commonwealth, les lumières arrivent tard et l'essai tombait avant la fenêtre. Cycle trouvé :
    Commonwealth 38 → 56 %, Malte 85 → 93 %, Malte juniors 63 → 78 %, Reno 82 → 84 %. Deadlift :
    14 s gardées (faux cycles des chargeurs) ;
  - Commonwealth au bench reste difficile : caméra basse et lointaine, pareurs devant l'athlète.
- **01:21** `lift_features.py moments` : `data/annotations/<lift>_v1_moments.csv` pour la sonde V-JEPA
  (moments du squelette, sinon fenêtre fixe [fin − 9 s ; fin − 2 s], colonne `moments_source`).
  Test d'extraction V-JEPA 2 ViT-L sur 3 clips : 1,5 s par clip.
- **01:24** File `scripts/queue_lift_post.sh` lancée (`nohup caffeinate -i`, PID 32869) : attend
  `logs/lift_pose.done`, puis fusion, variables, moments, évaluation squelette, extraction V-JEPA
  (`--force`, clips bp/dl seulement) et sondes (CV athlète et retransmission). Journal
  `logs/queue_lift_post.log`, fin `logs/queue_lift_post.done`.
- **02:10** Deadlift, contrôle sur Malte, Commonwealth, Malte juniors et une 2e vidéo de Reno (357 clips
  avec pose, cycle trouvé 83 %). Test de la fenêtre d'analyse 14 / 18 / 23,5 s : le clip entier trouve
  plus de cycles (78 → 85 % à Reno), mais les planches (`data/frames/lift_sheets/dl_w14.jpg` contre
  `dl_w23.jpg`, 8 clips où le résultat change) montrent que ces cycles en plus sont faux : athlète qui
  entre, gros plans sur les jambes (Malte), vue de dessus. **14 s gardées au deadlift.** Limites vues :
  réalisation multicaméra de Malte (gros plans, vue de dessus), chargeurs devant l'athlète au
  Commonwealth, et essais qui finissent après le clip (athlète encore penchée sur la barre à 23,9 s).
- **02:10** Ingestion : 15 vidéos-mouvements terminées, aucun échec depuis `-0uLQyV32dg`.
- **02:25** Évaluation provisoire du deadlift (357 essais, 56 refus, 5 retransmissions ; à refaire sur le
  jeu complet) : numéro d'essai seul AUC 0,78 ; squelette + contexte (arbres boostés) 0,80 (CV athlète)
  et 0,82 (CV retransmission). Le squelette apporte peu au-delà du numéro d'essai. Un arbitre seul :
  précision équilibrée 0,94. Rouge et bleu : moins de 10 refus chacun, pas de métrique par motif possible.
  Variables seules les plus parlantes : genou qui se replie pendant la montée (AUC 0,67), genou au
  sommet (0,67), arrêts pendant la montée (0,66).
- **02:40** `lift_features.py evaluate` lit aussi les prédictions hors pli de la sonde V-JEPA
  (`vjepa2_probe__vitl__<lift>_v1_moments__cv-*.oof.csv`, C = 0,1) et calcule une fusion (moyenne des
  rangs avec « squelette + contexte, arbres ») ; `figure` → `docs/figures/lift_auc.png`.
- **04:11** Ingestion terminée (`logs/queue_lifts_ingest.done`) : 46 vidéos-mouvements (23 vidéos ×
  2), aucun échec hors `-0uLQyV32dg` (relancée à part, OK). Accord lumières / OPL :
  - bench : 1 162 / 1 174 (99,0 %) ; 961 `good`, 211 `no_lift`, 2 `unknown` ;
  - deadlift : 1 147 / 1 164 (98,5 %) ; 968 `good`, 193 `no_lift`, 3 `unknown`.
  Retransmissions : Reno 2026 (17 vidéos), Malte 2026, Malte juniors 2024, Commonwealth 2026,
  Malaga 2025 (2), Croatie 2024, Tartu 2023. Les désaccords sont écartés à la fusion (« incertains »).
- **04:13** Pose terminée (`logs/lift_pose.done`) : 2 338 clips, aucun manquant. La file
  `queue_lift_post.sh` démarre (fusion, variables, évaluation, V-JEPA).
- **04:17** Évaluation squelette sur les jeux complets (`data/predictions/lift_eval__<lift>.*`,
  `logs/lift_eval_<lift>.log`). AUC refus contre valides, IC 95 % bootstrap sur les athlètes :
  - **bench** (1 169 essais, 210 refus dont 177 « jaune seul », 5 rouges, 18 bleus ; cycle trouvé 81 %) :
    n° d'essai seul 0,785 [0,76 ; 0,81] ; contexte (essai, charge relative, saut, échec précédent)
    0,80 ; squelette seul 0,785 (CV athlète) / 0,71 (CV retransmission) ; **squelette + contexte
    0,85 [0,82 ; 0,88] (CV athlète) / 0,80 [0,77 ; 0,84] (CV retransmission)**. Essais que le
    squelette voit terminés (713, 98 refus) : 0,85 / 0,79. Meilleure variable seule : angle du coude
    en fin de poussée (AUC 0,76 ; bras non verrouillés ou barre pas remontée). Un arbitre seul :
    précision équilibrée 0,95 ;
  - **deadlift** (1 160 essais, 192 refus dont 138 « jaune seul », 27 avec rouge, 27 avec bleu ; cycle
    trouvé 82 %) : n° d'essai 0,785 ; contexte 0,78 ; squelette seul 0,75 / 0,74 ; **squelette +
    contexte 0,83 (CV athlète) / 0,84 (CV retransmission)**. Variables seules alignées sur le
    règlement : refus rouges (verrouillage) → angle du genou au sommet (AUC 0,65) ; refus bleus
    (appui sur les cuisses) → genou qui se replie pendant la montée (0,65). Un arbitre seul : 0,94 ;
  - comme au squat, le numéro d'essai porte déjà beaucoup (les 3es essais ratent plus) ; le
    squelette ajoute ~0,05 d'AUC au contexte. Rouge et bleu : trop peu de refus pour conclure.
- **04:17** Commit local `76f2052` (code, configurations, jeux, prédictions ; pas les fichiers
  d'autres sessions : `depth_eval__squats_v7*`, `archive_depth_review_2026-12-12/`).
- **04:53 → 05:34** File `queue_lift_post.sh` terminée (`logs/queue_lift_post.done`). Extraction
  V-JEPA 2 ViT-L : ~30 min par mouvement (1,3 s par clip). Sondes (`logs/lift_vjepa_probe_*.log`,
  moyenne temporelle, C = 0,1 fixé d'avance) :
  - bench : AUC 0,81 (une athlète laissée dehors), 0,63 (une retransmission laissée dehors) ;
  - deadlift : 0,78 et 0,62. « Moyenne + max » donne +0,02 à +0,05, non retenu (choix après coup).
  Même schéma qu'au squat : V-JEPA apprend la retransmission plus que le geste.
- **05:35** Évaluation relancée avec V-JEPA et la fusion (`logs/lift_eval_<lift>_vjepa.log`, écrase les
  sorties de 04:17, régénérables). Écart d'AUC apparié « squelette + contexte » − contexte :
  - bench : +0,05 [+0,03 ; +0,08] en CV athlète, **+0,00 [−0,02 ; +0,03] en CV retransmission** ;
  - deadlift : +0,05 [+0,03 ; +0,08] et **+0,06 [+0,04 ; +0,09]** ;
  - fusion (rangs squelette + contexte et V-JEPA) : bench 0,87 [0,84 ; 0,91] en CV athlète, 0,78 en
    CV retransmission ; deadlift 0,85 et 0,78.
- **05:38** Documents : `REPORT.md` § 8 (données, méthodes, résultats, limites), figure
  `docs/img/lift_auc.png` (`lift_features.py figure`), `DONNEES.md` § 5.5, statut du `README.md`,
  `CLAUDE.md` (périmètre trois mouvements, nouveaux modules).

## 2026-12-13 — bilan de la nuit 1.7

Bilan écrit par la tâche planifiée `pl-judge-bilan-nuit-17`. File `scripts/nuit_profondeur_17.sh`,
journal `logs/nuit_profondeur_17.log`. Démarrage avancé à la demande au 12 déc., 16 h 58.

| Tâche | Début → fin (12 déc.) | Statut |
|---|---|---|
| cache (entrée des 2 derniers blocs) | 16:58 → 17:06 | OK |
| attn_centre | 17:06 → 17:21 | OK |
| eval_centre | 17:21 → 17:21 | OK |
| ft2_broadcast | 17:21 → 20:12 | OK (2 h 51) |
| eval_ft2 | 20:12 → 20:13 | OK |
| gel_broadcast | 20:13 → 20:48 | OK (35 min) |
| eval_gel | 20:48 → 20:48 | OK |
| ft2_athlete | 20:48 → 22:18 | **STOP** : arrêt manuel (demande de l'utilisateur), pli 7/10, époque 4/6. Pas de prédictions. |

Évaluation lue dans `data/predictions/depth_eval__squats_v7.csv` (20:48, produite par `eval_gel`,
dernière tâche OK) : pas de relance. Population : 1 841 essais, 174 refus profondeur. M1 = AUC.

| Modèle | M1 athlète | M1 retransmission |
|---|---|---|
| Juge actuel (`juge_actuel_p_nolift`) | 0,702 | 0,691 |
| Sonde attentive s3 (`attn_vitl-depth-s3_ndepth`) | 0,744 | 0,681 |
| Juge de profondeur (`juge_profondeur`) | 0,781 | **0,745** |
| s3 centrée | 0,705 | 0,597 |
| s3 centrée + `n_depth` | 0,716 | 0,613 |
| 16 images, blocs gelés (`-f16-ft2-gel`) | — | 0,630 |
| 16 images, blocs gelés + `n_depth` | — | 0,655 |
| 16 images, 2 blocs réentraînés (`-f16-ft2`) | — | 0,643 |
| 16 images, 2 blocs réentraînés + `n_depth` | — | 0,654 |

Écarts d'AUC (CV retransmission sauf mention), IC 95 % par bootstrap sur les athlètes (2 000 tirages,
`scripts/bilan_nuit17_bootstrap.py`, graine 0) :

- ft2 − gel (`_ndepth`) : **−0,000** [−0,015 ; +0,014] ; sans `n_depth` : +0,013 [−0,008 ; +0,033].
- ft2 − sonde s3 (`_ndepth`) : **−0,027** [−0,072 ; +0,020] ; sans `n_depth` : −0,031 [−0,074 ; +0,017].
- gel − sonde s3 (`_ndepth`) : −0,027 [−0,073 ; +0,023].
- centrée − sonde s3 (`_ndepth`) : −0,068 [−0,109 ; −0,026] (retransmission) ; −0,028 [−0,074 ; +0,015] (athlète).

**Conclusion.** Réentraîner les 2 derniers blocs de V-JEPA n'aide pas sur une compétition inconnue :
à entrée égale (16 images, même tête), l'écart avec le témoin gelé est nul (−0,000 [−0,015 ; +0,014]).
Les deux variantes à 16 images restent sous la sonde s3 actuelle (−0,03, non significatif), et
retirer le décor moyen (`-centre`) dégrade nettement (−0,07, significatif). Piste 1.7 close ; le juge
de profondeur officiel (0,745 par retransmission) reste inchangé.

## 2026-12-13 — rapport exécutif pour la candidature en thèse

- **09:50** Rapport LaTeX de 6 pages, fil rouge = la même chaîne sur les trois mouvements (squelette 2D +
  contexte + V-JEPA 2, fusion par rangs). Source `docs/rapport/rapport.tex`, PDF `docs/rapport/rapport.pdf`,
  figures `docs/rapport/make_figures_rapport.py` → `docs/rapport/fig/` (images de `IzxiCh9mlXI` : même
  athlète au squat, au couché et au soulevé de terre ; badge de refus de `_sq_005`). Les `.jpg` sont ignorés
  par git (règle « aucune frame versionnée »).
- Squat réévalué avec **le protocole du bench et du deadlift** (`scripts/rapport_squat_meme_protocole.py`,
  fonctions de `src.lift_features`) sur `squats_v7.csv` (2 107 essais, 440 refus) : contexte 0,68 ;
  squelette + contexte (arbres) 0,77 (CV athlète) / 0,73 (CV retransmission) ; V-JEPA vitl 0,81 / 0,72 ;
  fusion 0,83 / 0,78 (avec vitl-crop : 0,82 / 0,80). Arbitre seul : précision équilibrée 0,88.
  Sortie nouvelle, rien d'écrasé : `data/predictions/lift_eval__squat.summary.json`.
- Message du rapport : fusion 0,83 / 0,87 / 0,85 sur athlète inconnue et 0,78 pour les trois mouvements
  sur compétition inconnue ; la géométrie se transfère, V-JEPA non (0,62 à 0,72 sur compétition inconnue).

## 2026-12-13 — bench / deadlift : V-JEPA et le décor (matin)

Question de l'utilisateur : le modèle apprend le décor, peut-on le corriger en amont ? Deux parades
testées, avec un pilote avant tout calcul complet. Nouveau module `src/lift_vjepa.py`
(`pilot`, `crop`, `sheet`, `compare`).

- **09:40 Normalisation par retransmission** (z-score des embeddings `vitl` existants, sans label),
  tous les essais, CV retransmission : bench 0,630 → 0,628 (−0,00 [−0,02 ; +0,02]) ; deadlift
  0,620 → 0,684 (+0,06 [+0,03 ; +0,10]). Centrage seul : 0,649 / 0,678. Diagnostic : au deadlift,
  scores très décalés par retransmission (moyenne 0,73 Reno, 0,03 Commonwealth) ; au bench, le
  problème est Reno laissée dehors (AUC intra-Reno 0,62). Sorties
  `data/predictions/lift_vjepa_compare__<lift>__all.{csv,json,oof.csv}`.
- **09:42 Pilote recadrage** : `data/annotations/lift_vjepa_pilot.csv` (289 bench, 288 deadlift ; ≤ 20
  refus + ≤ 30 valides par retransmission, graine 0). Recadrage depuis le suivi du squelette (pas de
  nouvelle détection), ~2 s par clip, 0 erreur ; 5 clips sans athlète suivie (carré central).
  Vidéos `data/clips/vlm_inputs_crop/`, boîtes `data/features/crop/`. Planches
  `data/frames/lift_sheets/crop_{bench,deadlift}.jpg` : bon cadrage en plan large ; en gros plan, le
  carré déborde (presque tout le cadre). Logs `logs/lift_crop_pilot_<lift>.log`.
- **09:44 Extraction V-JEPA recadrée du pilote** (`vjepa_probe --variant crop`, 577 clips, ~10 min),
  features dans `data/features/vjepa2/vitl-crop/` (même dossier que le squat, identifiants distincts).
  Logs `logs/lift_vjepa_crop_pilot_<lift>.log`.
- **09:51 Comparaison appariée sur le pilote** (`lift_vjepa_compare__<lift>__pilot.*`), écart d'AUC
  avec le plein cadre, IC bootstrap sur les athlètes :

  | | bench athlète | bench retransmission | deadlift athlète | deadlift retransmission |
  |---|---|---|---|---|
  | Plein cadre (AUC) | 0,744 | 0,645 | 0,748 | 0,669 |
  | + normalisation | −0,13 [−0,20 ; −0,05] | +0,01 [−0,04 ; +0,06] | −0,03 [−0,07 ; +0,01] | +0,02 [−0,04 ; +0,08] |
  | Recadré | −0,04 [−0,10 ; +0,02] | +0,02 [−0,06 ; +0,09] | −0,05 [−0,11 ; −0,00] | +0,01 [−0,04 ; +0,06] |
  | Recadré + normalisation | −0,16 | +0,01 | −0,07 | +0,00 |

  (Normalisation en CV athlète sur le pilote : z-score sur ~50 clips par retransmission, bruité ;
  sur tous les essais, l'effet est −0,01.)
- **Décision** : pas de calcul complet du recadrage. Le pilote ne montre pas le saut vu au squat
  (~+0,08) ; borne haute +0,06 au deadlift, +0,09 au bench. On garde la normalisation pour le
  deadlift. REPORT.md § 8.5.
- **10:10** README public (GitHub `louisclzzzzzzz/powerlifting-judge`, dépôt vide jusque-là) : reprend le
  rapport exécutif, avec 4 GIF (`docs/media/*.gif`, `docs/make_readme_media.py` : squat, couché, soulevé
  de terre de la même athlète, et un refus pour profondeur de profil) et 3 figures PNG du rapport.
  Exception à la règle « aucun média versionné », demandée par l'utilisateur (courts extraits basse
  définition, crédits dans le README). Ancien README → `PIPELINE.md` (liens mis à jour). Figures du
  rapport et GIF régénérés avec le choix d'athlète corrigé (`PL_GROUP_FILTER=1`) : l'ancien choix
  suivait un pareur au début du squat `IzxiCh9mlXI_sq_040`. Commit de l'état complet du dépôt, y compris
  le travail V-JEPA en cours d'une autre session (`src/lift_vjepa.py`, compilé sans erreur), puis push.
