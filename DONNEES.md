# PL-Judge — récapitulatif des données

Photographie au **8 décembre 2026** de tout ce que contient le projet : sources, annotations,
données dérivées (clips, poses, embeddings) et résultats des modèles. Les chiffres viennent des
fichiers du dépôt (`data/annotations/squats_v1.csv`, `data/predictions/*.summary.json`,
`data/raw/*.meta.json`) ; les figures sont régénérées par `python docs/make_figures.py`
(venv `.venv-mlx`). Pour la méthode et les cas d'échec, voir [PIPELINE.md](PIPELINE.md) et
[REPORT.md](REPORT.md).

## 1. L'essentiel en un coup d'œil

| | |
|---|---|
| Tâche | Juger un essai de **squat** en force athlétique (IPF) : valide (`good`) ou refusé (`no_lift`), et pourquoi |
| Vidéos sources | **20** retransmissions YouTube, **64,8 h**, 720p (30 ou 60 i/s) |
| Compétitions | Mondial Classic 2025 (Chemnitz), Mondial Classic 2026 (Druskininkai), Mondial Masters 2026 (Reno) |
| Essais annotés (`squats_v1.csv`) | **973** clips, **314 athlètes** (une athlète = un nom, 1 à 3 essais par session), charges de 85 à 382,5 kg |
| Décision officielle | **756 `good`** (78 %), **216 `no_lift`** (22 %), 1 `unknown` |
| Labels | Décision officielle (OpenPowerlifting + bandeau), lumières des 3 arbitres, cartons de motif, motif normalisé |
| Qualité des annotations | 30 clips **revus à la main** (`review_status = validated`), 943 en **pré-annotation automatique** (`moments_source = agy`) |
| Volume sur disque (12 déc.) | ~133 Go : vidéos sources `data/raw/` 60 Go (24 vidéos), clips 26 Go, modèles 42 Go, features 5 Go, annotations 23 Mo |
| Meilleur résultat modèle | V-JEPA 2 + sonde linéaire : AUC **0,82** (CV par athlète), **0,69** (CV par retransmission) |

![Pipeline de construction](docs/img/fig_pipeline.png)

Principe du dépôt : **seules les annotations sont versionnées** (URL + timecodes + labels). Les
vidéos, frames et clips sont ignorés par git. **Correction du 12 déc.** : `data/raw/` contient de
nouveau 24 vidéos sources (60 Go), retéléchargées pour les retransmissions ajoutées après la v1 ;
elles ne sont pas versionnées.

## 2. Sources

### 2.1 Vidéos (20 ingérées)

![Angles de caméra des retransmissions](docs/img/photo_angles_retransmissions.jpg)

*Un exemple de plan par retransmission (de haut en bas : Chemnitz 2025, Druskininkai 2026 femmes
et hommes, Reno 2026 en trois-quarts arrière).*

| Retransmission | Vidéo | Catégorie | Date | Durée | i/s | Essais | good | no_lift | Athlètes | Lumières = officiel |
|---|---|---|---|---|---|---|---|---|---|---|
| Chemnitz 25 | [`E5yr-3fF8KM`](https://www.youtube.com/watch?v=E5yr-3fF8KM) | F 47 | 2025-06-08 | 3.2 h | 30 | 34 | 27 | 7 | 12 | 100 % |
| Chemnitz 25 | [`1wQjFCpjhyQ`](https://www.youtube.com/watch?v=1wQjFCpjhyQ) | F 57 B | 2025-06-10 | 3.8 h | 30 | 67 | 59 | 8 | 23 | 97 % |
| Chemnitz 25 | [`saKUqe3Kdh8`](https://www.youtube.com/watch?v=saKUqe3Kdh8) | F 63 B+C | 2025-06-11 | 3.6 h | 30 | 58 | 43 | 15 | 20 | 100 % |
| Chemnitz 25 | [`CNDv4MzYW7c`](https://www.youtube.com/watch?v=CNDv4MzYW7c) | F 69 B | 2025-06-12 | 2.9 h | 30 | 30 | 15 | 15 | 17 | 87 % |
| Chemnitz 25 | [`EzhNEFRBOEY`](https://www.youtube.com/watch?v=EzhNEFRBOEY) | F 76 B | 2025-06-13 | 2.7 h | 30 | 36 | 30 | 6 | 12 | 97 % |
| Chemnitz 25 | [`wQkrGcbSMko`](https://www.youtube.com/watch?v=wQkrGcbSMko) | H 105 B | 2025-06-13 | 4.2 h | 30 | 62 | 46 | 15 | 21 | 97 % |
| Chemnitz 25 | [`FaOpagHT7-M`](https://www.youtube.com/watch?v=FaOpagHT7-M) | H 59 | 2025-06-08 | 2.9 h | 30 | 28 | 20 | 8 | 11 | 96 % |
| Chemnitz 25 | [`NWIq5HReOvQ`](https://www.youtube.com/watch?v=NWIq5HReOvQ) | H 74 B | 2025-06-10 | 3.0 h | 30 | 37 | 31 | 6 | 13 | 95 % |
| Chemnitz 25 | [`kq6KUshvl1A`](https://www.youtube.com/watch?v=kq6KUshvl1A) | H 93 B | 2025-06-12 | 5.7 h | 30 | 97 | 64 | 33 | 33 | 92 % |
| Druskininkai 26 | [`QVjeY204Pxc`](https://www.youtube.com/watch?v=QVjeY204Pxc) | F 57 B | 2026-06-15 | 2.4 h | 60 | 39 | 35 | 4 | 13 | 97 % |
| Druskininkai 26 | [`JEVTczyf45w`](https://www.youtube.com/watch?v=JEVTczyf45w) | F 63 B | 2026-06-16 | 3.1 h | 60 | 39 | 28 | 11 | 14 | 97 % |
| Druskininkai 26 | [`5A8hwM41emk`](https://www.youtube.com/watch?v=5A8hwM41emk) | F 69 B | 2026-06-18 | 2.7 h | 60 | 50 | 37 | 13 | 17 | 98 % |
| Druskininkai 26 | [`fXIAIFS6FHE`](https://www.youtube.com/watch?v=fXIAIFS6FHE) | F 76 | 2026-06-19 | 3.7 h | 60 | 66 | 56 | 10 | 22 | 94 % |
| Druskininkai 26 | [`mA3bN8JZaGE`](https://www.youtube.com/watch?v=mA3bN8JZaGE) | F 84 B | 2026-06-20 | 2.7 h | 60 | 39 | 34 | 5 | 13 | 100 % |
| Druskininkai 26 | [`wxxHK8ndIvc`](https://www.youtube.com/watch?v=wxxHK8ndIvc) | H 105 B | 2026-06-18 | 2.9 h | 60 | 50 | 47 | 3 | 17 | 100 % |
| Druskininkai 26 | [`9amBhA7gpQo`](https://www.youtube.com/watch?v=9amBhA7gpQo) | H 120 B | 2026-06-20 | 2.8 h | 60 | 51 | 35 | 16 | 17 | 90 % |
| Druskininkai 26 | [`KmJs0mtZOEM`](https://www.youtube.com/watch?v=KmJs0mtZOEM) | H 59 | 2026-06-13 | 3.2 h | 60 | 36 | 31 | 5 | 16 | 100 % |
| Druskininkai 26 | [`8HyLg6L1Nyo`](https://www.youtube.com/watch?v=8HyLg6L1Nyo) | H 74 B | 2026-06-15 | 2.5 h | 60 | 32 | 26 | 6 | 12 | 100 % |
| Druskininkai 26 | [`SaqKhl6U1s4`](https://www.youtube.com/watch?v=SaqKhl6U1s4) | H 93 | 2026-06-17 | 3.5 h | 60 | 60 | 46 | 14 | 20 | 92 % |
| Reno 26 | [`9ukzMorOT9g`](https://www.youtube.com/watch?v=9ukzMorOT9g) | F Masters 1, 57 + 63 | 2026-10-20 | 3.3 h | 60 | 62 | 46 | 16 | 21 | 100 % |
| Malaga 25 (EPF) | [`kB-pq-8VMqM`](https://www.youtube.com/watch?v=kB-pq-8VMqM) | F 76 A + H 120 A | 2025-03-22 | 4.1 h | 60 | 65 | 59 | 6 | 22 | 98 % |
| Malaga 25 (EPF) | [`KVWuV0CyXiM`](https://www.youtube.com/watch?v=KVWuV0CyXiM) | H 93 A + H 105 A | 2025-03-20 | 3.0 h | 60 | 47 | 40 | 7 | 16 | 100 % |

*Malaga 2025 (ingérée le 9 déc., pas encore dans `squats_v1.csv` ni `squats_v2.csv`) : 112 essais,
99 valides, 13 refus (12 %), configuration `configs/broadcasts/malaga2025/`. Date = mise en ligne YouTube.*

*« Lumières = officiel » : part des essais où la majorité des lumières affichées à l'écran coïncide
avec la décision officielle.* Chaque vidéo ne couvre qu'un groupe de la catégorie (souvent le
B) : une partie des athlètes d'OPL n'apparaît pas dans la vidéo.

![Essais par vidéo](docs/img/fig_clips_par_video.png)

Catalogue (`data/sources/candidates.csv`) : 27 vidéos suivies, **20 ingérées**, 7 candidates non
traitées au 8 déc. (Europe Malaga 2025 ×2, ingérées le 9 déc. ; Mondial Equipped 2025, Powerlifting America 2026, British Open,
Western European 2026, Sheffield 2025, téléchargée le 9 déc., pas encore ingérée). Les équipées (combinaison) ont une autre distribution de
gestes : à traiter à part.

![État du catalogue](docs/img/fig_sources.png)

### 2.2 Résultats officiels : OpenPowerlifting

Un fichier par vidéo (`data/annotations/videos/<id>/opl_squats.csv`) et un fichier de référence
(`data/annotations/opl_squats.csv`, Mondial 2025 F −69 kg : 75 essais). Une ligne par essai :
athlète, pays, catégorie, poids de corps, n° d'essai, charge, `result` (`good` / `no_lift` /
`missing`), valeur brute OPL. Chaque fichier a son `*.provenance.json` (commit `opl-data` épinglé,
SHA-256, filtres). Compétitions couvertes : `ipf/2503` (Chemnitz), `ipf/2603` (Druskininkai),
`ipf/2605` (Reno), `epf/2506` (Malaga 2025).

OPL ne contient ni le groupe, ni l'ordre de passage, ni le **motif** des refus.

### 2.3 Règlement IPF 2025

`configs/card_mapping.yaml` : correspondance carton → motif de squat (art. 2.9 et 4.1).

| Carton | Motif normalisé | Occurrences (lumières rouges) |
|---|---|---|
| Rouge | `profondeur_insuffisante` | 272 cartons |
| Bleu | `verrouillage_ou_remontee` | 33 cartons (27 clips, aucun à Reno) |
| Jaune | `autre_faute_ou_essai_non_termine` | 306 cartons (fourre-tout : pas, signal, aide des suiveurs, essai non terminé…) |

## 3. Annotations — `data/annotations/`

### 3.1 Fichiers

| Fichier | Contenu | Lignes |
|---|---|---|
| **`squats_v1.csv`** | **Table maître** : tous les essais, toutes vidéos | 973 |
| **`squats_v2.csv`** | v1 + 16 sessions de Reno (Mondial Masters 2026) ; moments agy | 1717 |
| `squats_v3.csv` | v2 + 27 clips dont les moments viennent de Claude Sonnet 5.5 (`moments_source = claude`) | 1744 |
| `squats_v4.csv` | v3 + Malaga 2025 (`malaga2025`, 110 essais : 97 valides, 13 refus), moments par Claude Sonnet 5.5 ; 606 athlètes. Pas encore d’embeddings ni de pose | 1854 |
| `squats_v5.csv` | v4 + Tartu 2023 (`tartu2023`, 29 essais : 27 valides, 2 refus) + Croatie 2024 (`croatia2024`, 46 essais : 41 valides, 5 refus), moments par Claude Sonnet 5.5 ; 628 athlètes. Steve Ringoot est dans les deux retransmissions EPF. Calcul en file (`scripts/queue_v5.sh`) | 1929 |
| `squats_v6.csv` | v5 − 2 clips (point bas placé en fin de blocage) + EPF 2026 Malte (`malta2026`, 60 essais : 49 valides, 11 refus), moments par Claude Sonnet 5.5 ; 633 athlètes. Calcul en file (`scripts/queue_v6.sh`) | 1987 |
| `squats_v7.csv` | v6 + IPF SJr/Jr 2024 Malte (`maltajr2024`, 52 essais : 45 valides, 7 refus) + Commonwealth 2026 Winnipeg (`commonwealth2026`, 70 essais : 60 valides, 10 refus), moments par Claude Sonnet 5.5 ; 675 athlètes. Calcul en file (`scripts/queue_v7.sh`, après la v6) | 2109 |
| `squats_v0.csv` | Version historique, une seule vidéo (`CNDv4MzYW7c`), revue à la main | 51 |
| `squats_reno_side.csv` | Sous-ensemble Reno (vue de profil), avec badge de motif en clair | 62 |
| `opl_squats.csv` | Résultats OPL de la vidéo de référence | 75 |
| `verdicts_detected.csv`, `aligned.csv`, `banners_ocr.csv`, `clips*.csv` | Étapes intermédiaires de la vidéo de référence | 51 |
| `review_log.jsonl` | Journal de chaque correction manuelle (champ `by`) | — |
| `videos/<id>/` | Étapes intermédiaires de chacune des 20 vidéos : `verdicts_all.csv`, `banners_ocr.csv`, `aligned.csv` (+ résumé d'accord), `clips.csv`, `squats.csv`, `moments_agy.csv`, `agy_raw/`, `ingest.summary.json` | — |

### 3.2 Schéma de `squats_v1.csv` (29 colonnes)

| Groupe | Colonnes |
|---|---|
| Clip | `clip_id`, `source_url`, `video_id`, `t_start`, `t_end`, `t_verdict` (secondes dans la vidéo source) |
| Moments clés | `t_move_start`, `t_bottom`, `t_move_end`, `moments_source` (`revue` ou `agy`) |
| Essai | `athlete`, `attempt`, `load_kg`, `lift` |
| Labels | `result` (**décision officielle**), `lights` (ex. `WRW`), `cards` (ex. `-R-`), `reason`, `lights_majority`, `reversed` |
| Revue | `hip_knee_visible`, `camera_view`, `review_status`, `confidence`, `notes` |
| Contexte | `broadcast`, `angle`, `agy_flag`, `agy_description` (description en texte du mouvement) |

### 3.3 Composition

![Répartition par retransmission](docs/img/fig_retransmissions.png)

| Retransmission | Vidéos | Essais | Athlètes | Refus | Angle de caméra |
|---|---|---|---|---|---|
| Chemnitz 2025 | 9 | 449 | 162 | 25 % | de face + gros plans |
| Druskininkai 2026 | 10 | 462 | 161 | 19 % | oblique avant-gauche, multi-caméras |
| Reno 2026 | 1 | 62 | 21 | 26 % | trois-quarts arrière fixe (≈ profil) |

![Charges, refus par essai, durée du mouvement](docs/img/fig_charges_durees.png)

- **Essais** : 329 premiers, 318 deuxièmes, 326 troisièmes. La part de refus monte avec le
  numéro d'essai : **10 %, 19 %, 37 %** (les 3es essais sont les plus lourds).
- **Durée du mouvement** (`t_move_end − t_move_start`) : médiane 3,8 s (2 à 9,5 s). Descente
  médiane 1,5 s ; remontée 2,0 s (valide) contre 2,5 s (refusé).

### 3.4 Lumières, cartons et motifs

![Lumières, cartons et motifs](docs/img/fig_labels.png)

Chaque essai est jugé par 3 arbitres : lumière blanche (valide) ou rouge (refus). Au moins 2
rouges = essai refusé. Un arbitre qui refuse montre un carton de motif.

![Panneau de lumières lu par le détecteur](docs/img/photo_panneau_lumieres.jpg)

*Panneau d'incrustation tel que lu par `src/detect_verdicts.py` : 3 disques et, dessous, les
cartons (jaune, bleu ou rouge selon l'emplacement). Le titre de chaque case donne la lecture.*

Motifs attribués aux 216 refus (un refus peut en cumuler) :
`autre_faute_ou_essai_non_termine` 105, `profondeur_insuffisante` 73, `unknown` 38,
`verrouillage_ou_remontee` 11. À Reno, il n'y a pas de cartons mais le badge écrit le motif
(« NOT DEEP ENOUGH »…), y compris pour les arbitres minoritaires.

### 3.5 Les lumières ne sont pas la vérité terrain

![Lumières vs décision officielle](docs/img/fig_lumieres_vs_officiel.png)

Sur **37 essais (3,8 %)**, la majorité des lumières contredit la décision officielle :
33 essais « 2 blanches / 1 rouge » refusés officiellement, 3 essais « 2 rouges » validés, 1 essai
`unknown` (bandeau et OPL en désaccord). L'explication la plus probable est une inversion par le
jury après visionnage (art. 8.1 §9), jamais affichée à l'écran. Ces essais gardent la décision
officielle (`result`) et `reason = unknown`. Le champ `reversed` les marque.

### 3.6 Fiabilité des annotations

| Niveau | Clips | Ce qui est vérifié |
|---|---|---|
| **Revue à la main** (`validated`) | 30 (tous issus de `CNDv4MzYW7c`) | Décision, motif, 3 moments clés, `hip_knee_visible`, `camera_view = oblique` : 15 `good` / 15 `no_lift` |
| **Pré-annotation** (`auto`) | 943 | Décision officielle (OPL) et lumières lues par détection ; **moments clés** et description du mouvement pré-annotés par un modèle Gemini (`src/agy_bench.py`) |

Les clips « revus » sont donc surtout une **référence d'évaluation** ; les 943 autres ont des
labels de décision fiables (OPL) mais des moments clés approximatifs.

Précision de la pré-annotation des moments clés mesurée sur les 30 clips revus :

| Moment | Erreur absolue moyenne | À ±0,5 s |
|---|---|---|
| Début du mouvement | 0,19 s | 100 % |
| Point bas | 0,14 s | 97 % |
| Fin du mouvement | 0,48 s | 60 % |

(Médiane de 47,6 s de calcul par clip.) Accord lumières ↔ décision officielle : 87 à 100 % selon
la vidéo, 96 % au global. L'aligneur a marqué comme « peu sûrs » une grande part
des appariements de `KmJs0mtZOEM` (50/51), `JEVTczyf45w` (36/60) et `8HyLg6L1Nyo` (21/44) : à
traiter avec prudence.

## 4. Données dérivées

### 4.1 Clips vidéo — `data/clips/` (15 Go)

![Planche de contrôle de clips](docs/img/photo_planche_clips.jpg)

*Planche de contrôle : 6 images par clip (ici `SaqKhl6U1s4`, clips 1 à 10).*

| Dossier | Contenu | Fichiers |
|---|---|---|
| `data/clips/<id>_sq_NNN.mp4` | **Clip contexte** : 24 s, 720p, **sans son**, fin 1 s avant les lumières (total ≈ 6,4 h) | 1 073 (dont des clips de passes précédentes) |
| `data/clips/movement/` | Version réduite au mouvement, clips revus (v0) | 30 |
| `data/clips/vlm_inputs/` | Segment mouvement (marges 0,5 s / 1 s), 480p, pour V-JEPA et VLM | 994 |
| `data/clips/vlm_inputs_crop/` | Même segment recadré en carré 256×256 autour de l'athlète | 973 |

Le son est volontairement retiré : la réaction du public précède l'affichage des lumières.

### 4.2 Poses et features — `data/features/` (643 Mo)

| Contenu | Détail |
|---|---|
| `pose/` | Pose 2D (YOLOX-m + RTMPose-m, 17 points COCO) de toutes les personnes, 974 fichiers `.npz` (les 973 essais + 1 clip de test) |
| `pose_cam/` | Recalage de la caméra par clip, 973 fichiers |
| `pose_features.csv` | **973 essais** de `squats_v1.csv` : profondeur, angle du genou, vitesses, remontée… |
| `pose_features__squats_reno_side.csv` | 62 essais de Reno filmés de profil |
| `crop/` | Boîtes de recadrage de l'athlète, 973 fichiers |
| `vjepa2/vitl`, `vitl-diving48`, `vitl-crop` | Embeddings **V-JEPA 2 ViT-L** par clip : modèle de base (114 Mo), variante Diving48 (61 Mo), entrée recadrée (89 Mo) |

![Courbes et squelette d'un essai non terminé](docs/img/photo_pose_courbes_essai_non_termine.jpg)

*`CNDv4MzYW7c_sq_045`, refusé (RRR / YYY, essai non terminé) : hauteur de hanche, profondeur
et vitesse verticale tirées du squelette.*

![Refus pour profondeur vu de profil à Reno](docs/img/photo_pose_reno_refus_profondeur.jpg)

*`9ukzMorOT9g_sq_061` : refus pour profondeur (hanche au-dessus du genou, mesure −0,15). Le plan
fixe de Reno est le seul où la profondeur est lisible en 2D.*

![Pose sur un plan de face (Chemnitz)](docs/img/photo_pose_chemnitz_bas.jpg)

*De face (Chemnitz), le pli de la hanche est masqué : la profondeur ne se lit pas (AUC 0,61).*

### 4.3 Fine-tuning VLM — `data/lora/` (5 Mo)

Deux jeux, chacun en 5 plis groupés par athlète (une athlète n'est jamais à la fois en
entraînement et en test), 12 frames de 448×252 par clip, modèle de base Qwen3.5-9B :

- `fold0` … `fold4` + `folds.csv` : première version, **30 clips** revus à la main ;
- `v1_short/` : **307 clips** (256 `good` / 51 `no_lift`, les mêmes que la comparaison
  squelette / V-JEPA), avec 3 vues par refus.

Les décisions inversées par le jury (motif inconnu) sont exclues de l'entraînement.

### 4.4 Prédictions — `data/predictions/` (1,8 Mo)

Sondes V-JEPA (`vjepa2_probe__*`, une par variante et par type de validation croisée, avec
prédictions hors-pli `*.oof.csv`), baseline squelette (`pose_baseline*`), zero-shot Qwen
(`zeroshot__*`), LoRA (`lora/`), pré-annotation Gemini (`agy_bench*`), et une archive des
résultats sur les 307 clips d'origine.

### 4.5 Modèles et débug

`models/Qwen4-35B-A3B-8bit-extple` (41 Go, VLM utilisé en zero-shot) et `models/lora` (744 Mo).
`data/frames/` (588 Mo) : vignettes de debug, planches de contrôle et rendus de pose.

![Bandeau d'athlète lu par OCR](docs/img/photo_bandeau_ocr.jpg)

*Bandeau lu par OCR pour aligner un verdict sur un essai OPL (nom, pays, essai, charge).*

## 5. Résultats des modèles

### 5.1 Sondes V-JEPA 2 sur les 973 essais

![Sondes V-JEPA 2](docs/img/fig_modeles_vjepa.png)

Régression logistique (C = 0,1) sur la moyenne des embeddings. Deux protocoles :
leave-one-athlete-out (athlète jamais vue) et leave-one-broadcast-out (retransmission jamais vue).

| Protocole | Précision équilibrée | AUC | Rappel des refus |
|---|---|---|---|
| Par athlète | 0,74 | 0,82 | 0,62 |
| Par retransmission | 0,63 | 0,69 | 0,56 |

Détail de la CV par athlète : AUC de 0,87 sur Chemnitz, 0,77 sur Druskininkai et 0,69 sur Reno.
La généralisation à un autre habillage graphique ou à d'autres caméras est le point faible.

### 5.2 Squelette 2D, V-JEPA et fusion (mêmes 973 essais)

![Squelette vs V-JEPA sur 973 essais](docs/img/fig_methodes_973.png)

Source : `data/predictions/pose_baseline.csv` (8 décembre, 15 h 48). Fusion = régression
logistique sur les variables du squelette + le logit hors pli de la sonde V-JEPA, mêmes plis.

| Modèle | AUC CV athlète | AUC CV retransmission |
|---|---|---|
| Squelette seul | 0,69 | 0,66 |
| V-JEPA ViT-L | 0,82 | 0,69 |
| V-JEPA ViT-L recadré | 0,82 | 0,73 |
| Fusion squelette + V-JEPA | 0,82 | 0,74 |
| **Fusion squelette + V-JEPA recadré** | 0,81 | **0,76** |

Le squelette n'ajoute rien quand l'athlète change mais la retransmission est connue. Il aide
quand la retransmission change : la géométrie se transfère mieux que les embeddings. Meilleur
résultat sur une retransmission jamais vue : **AUC 0,76, précision équilibrée 0,71**. Biais
léger : le logit V-JEPA d'un clip d'entraînement vient d'un modèle qui a pu voir le clip de test.

Les règles seules restent faibles sur tout le jeu : la meilleure (« la barre redescend pendant la
remontée ») atteint 0,62 de précision équilibrée. La règle « non terminé » retrouve 24 % des
refus à majorité de cartons jaunes. Sur les 307 premiers clips, le squelette seul atteignait
0,75 en CV par retransmission ([REPORT.md §7.1](REPORT.md)) : ce chiffre ne tient pas sur 973.

Profondeur mesurée contre les cartons rouges « profondeur » (973 essais) : AUC 0,62 en tout,
0,60 à Chemnitz (caméra de face), 0,66 à Druskininkai, 0,71 à Reno (trois-quarts arrière).

Fusion recalculée dans des plis imbriqués (`src/fusion_nested.py`) : biais négligeable, toujours
AUC 0,76 et précision équilibrée 0,71 en CV retransmission. Par motif (`scripts/error_analysis.py`),
rappel en CV retransmission : non terminé 0,88, profondeur 0,25, motif inconnu 0,26 ; faux refus
13 %. La profondeur reste le point faible.

Profondeur sur les 307 premiers clips : de face, AUC 0,61 seulement ; **de profil (Reno), AUC 0,88 à 0,92** pour séparer les
refus de profondeur des essais valides sans réserve.

![Courbes de profondeur à Reno](docs/img/photo_pose_courbes_profondeur.jpg)

### 5.3 VLM zero-shot

![VLM zero-shot](docs/img/fig_vlm_zeroshot.png)

Sur les 30 clips revus (15 / 15), les VLM zero-shot sont **au niveau du hasard** : ils valident
presque tout (1 refus sur 15 retrouvé). Qwen 35B-A3B : 11 s par clip sans réflexion, 65 s avec.

LoRA (Qwen3.5-9B, `v1_short`, pli 0 sur 5) : AUC 0,48 en test (59 clips) et 0,50 en
entraînement. **Aucun signal appris** à ce stade ; un seul pli a été évalué, ce n'est pas un
résultat de référence.

### 5.4 Jeu étendu v2 et v3 (nuit du 9 décembre 2026)

v2 = v1 + 744 essais de Reno (1717 essais, 576 athlètes) ; v3 = v2 + 27 clips annotés par Claude
Sonnet 5.5 à la place de Gemini (1744 essais). Juge = moyenne V-JEPA recadré + squelette. AUC.

| Juge | CV | v1 (972) | v2 (1715) | v2 sur les 972 essais de v1 | v3 (1742) |
|---|---|---|---|---|---|
| vitl-crop | athlète | 0,816 | 0,804 | **0,830** | 0,797 |
| vitl-crop | retransmission | 0,756 | 0,757 | **0,791** | 0,754 |
| vitl-crop-pad0 | athlète | 0,826 | 0,814 | **0,842** | — |
| fusion squelette + vitl + vitl-crop | athlète | 0,834 | 0,819 | — | 0,816 |

- Plus de données de Reno améliore aussi Chemnitz et Druskininkai (mêmes essais, CV retransmission
  0,756 → 0,791). La baisse de l'AUC globale vient des essais de Reno, plus durs (0,77).
- Courbe d'apprentissage (session de Reno laissée dehors) : 0,63 avec 1 session, 0,77 avec 12, plateau
  ensuite ; Chemnitz + Druskininkai valent environ 4 sessions de Reno.

![Courbe d'apprentissage](docs/img/fig_learning_curve__squats_v2.png)

- Caméra inconnue (Reno) : V-JEPA recadré 0,699 sans exemple (plein cadre 0,645) ; 80 essais de Reno
  ajoutés : 0,710 (recadré), 0,713 (plein cadre).
- Par motif (v2, CV athlète) : remontée vue à 94 %, profondeur 44 %, faux refus 21 %.
- v3 : neutre. Les 27 clips ajoutés sont surtout des refus de profondeur (7 sur 9), mal prédits.
- Moments clés par Claude Sonnet 5.5 (planches d'images, consigne avec indice de position) : sur les
  30 clips revus, à ± 0,5 s, début 83 %, bas 77 %, fin 77 % (Gemini : 100 %, 97 %, 60 %) ; accord avec
  Gemini sur 15 clips de Reno : 73 %, 93 %, 87 % (Sonnet place le début 0,4 s plus tard).
- Claude Sonnet 5.5 en **juge** zero-shot (30 clips revus, 15 / 15) : AUC 0,56, précision équilibrée 0,50,
  1 refus retrouvé sur 15. Comme Qwen : un VLM sait localiser les moments, pas arbitrer.

### 5.5 Développé couché et soulevé de terre (13 décembre 2026)

Détail : [REPORT.md](REPORT.md) § 8 et `JOURNAL.md` (13 déc.).

| | Bench | Deadlift |
|---|---|---|
| Jeu | `bench_v1.csv` : 1 170 essais, 383 athlètes, 210 refus | `deadlift_v1.csv` : 1 163 essais, 381 athlètes, 192 refus |
| Moments pour V-JEPA | `bench_v1_moments.csv` (squelette 935, fenêtre fixe 235) | `deadlift_v1_moments.csv` (943 / 220) |
| Clips | `data/clips/<id>_bp_NNN.mp4` | `data/clips/<id>_dl_NNN.mp4` (2 441 clips en tout, 13 Go) |
| Pose 2D | `data/features/pose_lift/` (2 338 clips, 414 Mo) | idem |
| Variables | `data/features/lift_features__bench.csv` | `lift_features__deadlift.csv` |
| V-JEPA 2 | `data/features/vjepa2/vitl/<clip>.npz` | idem |
| AUC n° d'essai seul | 0,785 | 0,785 |
| AUC squelette + contexte (CV athlète / retransmission) | 0,85 / 0,80 | 0,83 / 0,84 |
| AUC V-JEPA 2 + sonde (CV athlète / retransmission) | 0,81 / 0,63 | 0,78 / 0,62 |
| Un arbitre seul (précision équilibrée) | 0,95 | 0,94 |

Prédictions : `data/predictions/lift_eval__<lift>.{csv,oof.csv,gains.csv,variables.csv,summary.json}`,
`vjepa2_probe__vitl__<lift>_v1_moments__cv-{athlete,broadcast}.*`. Figure : `docs/img/lift_auc.png`.

## 6. Limites à garder en tête

- **Déséquilibre** : 22 % de refus ; la précision brute (78 % en prédisant toujours `good`) est
  trompeuse, d'où la précision équilibrée et l'AUC.
- **Labels de motif peu nombreux** : le jaune est un fourre-tout (105 refus) et le bleu est rare
  (11 refus). Les cas de profondeur limite sont surtout des essais valides avec un carton minoritaire.
- **Revue humaine limitée** : 30 clips sur 973, tous d'une seule vidéo. Une partie des champs
  manuels a été pré-remplie par Claude puis validée ; voir `review_log.jsonl`.
- **Moments clés** : approximatifs pour la fin du mouvement (60 % à ±0,5 s).
- **Une athlète peut apparaître dans plusieurs lignes** : toujours valider par athlète
  (jamais par clip) pour éviter la fuite.
- **Trois habillages seulement** : seuils d'incrustation calibrés par retransmission.
- **Inversions du jury** : 37 essais où les lumières trompent, sans motif disponible.
- **Vidéos sources absentes du disque** : seuls les clips et métadonnées sont gardés ; un
  nouveau découpage nécessite de retélécharger.

## 7. Inventaire du disque

| Chemin | Taille | Versionné | Contenu |
|---|---|---|---|
| `data/annotations/` | 7,6 Mo | oui | CSV, JSON, journal de revue |
| `data/raw/` | 256 Ko | non | métadonnées des 20 vidéos |
| `data/clips/` | 15 Go | non | clips contexte, mouvement, entrées VLM |
| `data/features/` | 296 Mo | non | poses, recadrages, embeddings V-JEPA 2 |
| `data/frames/` | 588 Mo | non | vignettes de debug et planches |
| `data/lora/` | 5,3 Mo | non | plis et jeux de fine-tuning |
| `data/predictions/` | 1,8 Mo | non | scores et résumés de tous les modèles |
| `data/sources/` | 4 Ko | oui | catalogue des vidéos candidates |
| `models/` | 42 Go | non | Qwen 35B-A3B (8 bits) et adaptateurs LoRA |
| `src/`, `scripts/`, `configs/` | ~0,4 Mo | oui | pipeline, files d'attente, calibrations par retransmission |

## 8. Régénérer ce document

```bash
cd pl-judge
.venv-mlx/bin/python docs/make_figures.py   # figures docs/img/fig_*.png
```

Les images `docs/img/photo_*.jpg` sont des extraits de vidéos (frames de debug) : elles sont
ignorées par git, conformément à la règle « aucune frame versionnée » du projet.
