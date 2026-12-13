# PL-Judge

Dataset de vidéos de squats de compétition de force athlétique (IPF), annotés avec les
**verdicts réels des arbitres** (lumières + cartons de motif), pour entraîner un modèle
de fondation vidéo et un VLM capables de juger un mouvement et d'expliquer le verdict.

> Statut (13 déc. 2026) : les **trois mouvements** sont couverts. Squat : jeu `squats_v7.csv`
> et juge de profondeur ([PLAN_PROFONDEUR.md](PLAN_PROFONDEUR.md), [DONNEES.md](DONNEES.md)).
> Développé couché et soulevé de terre : 1 170 et 1 163 essais sur 23 vidéos (7 retransmissions),
> juges squelette et V-JEPA 2 évalués ([REPORT.md](REPORT.md), § 8).
> Historique : v0 = prototype sur une seule vidéo (30 squats validés à la main), § 1 à 6 du rapport.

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

Prérequis système : Python ≥ 3.11, `ffmpeg`, `tesseract` (OCR du bandeau, étape 6).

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
| 6a. Lecture du bandeau (OCR) | `src/read_banners.py` | `data/annotations/banners_ocr.csv` |
| 6b. Alignement vidéo ↔ OPL | `src/align.py` | `data/annotations/aligned.csv` |
| 7. Découpage des clips | `src/make_clips.py` | `data/clips/*.mp4` |
| 8. Annotations | `src/build_dataset.py` | `data/annotations/squats_v0.csv` |
| 9. Revue manuelle | `src/review.py` | `data/annotations/squats_v0.csv` (réécrit) |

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

### 3. Résultats OpenPowerlifting

```bash
python -m src.opl_results                                   # défaut : ipf/2503, F, 69 kg, Open, Raw
python -m src.opl_results --meet ipf/2503 --sex F --weight-class 69 --division Open
python -m src.opl_results --source bulk                     # forcer le repli sur le CSV bulk
```

Produit `data/annotations/opl_squats.csv`, avec une ligne par essai de squat :

| Colonne | Sens |
|---|---|
| `athlete`, `country`, `bodyweight_kg`, `place`… | identité et contexte (OPL) |
| `attempt` | 1, 2 ou 3 |
| `load_kg` | charge en valeur absolue |
| `result` | `good` (charge positive), `no_lift` (charge négative), `missing` (champ vide) |
| `opl_value` | valeur brute OPL, pour la traçabilité |
| `notes` | explication de tout `missing` ou de toute incohérence |

Il produit aussi `opl_squats.provenance.json` : commit opl-data épinglé, URL et SHA-256
des fichiers, filtres appliqués, date de récupération.

- **Source principale :** `entries.csv` du dépôt opl-data, lu au commit qui l'a modifié
  en dernier (et non `main`). Le résultat est donc reproductible même si OPL corrige le
  fichier plus tard.
- **Repli :** CSV bulk OPL (~170 Mo), filtré sur fédération + date + nom de compétition.
  Les deux sources ont été comparées sur ipf/2503 : 75/75 essais identiques.
- **Contrôles automatiques :** le max des essais valides doit être égal à `Best3SquatKg`,
  et les charges ne doivent pas diminuer d'un essai à l'autre (règle IPF).
- **Limite :** OPL ne contient ni le groupe (A/B), ni l'ordre de passage, ni le motif des
  refus.

### 4. Détection des verdicts dans l'incrustation

```bash
# a) Calibration : timestamps (s) où le panneau est visible, dont au moins une lumière rouge
python -m src.detect_verdicts calibrate --at 960.5 962 1021 1023 1739.5 1868 --check 950 1100
# b) Scan (~2 fps, ROI seule décodée, front montant affiné à 30 fps)
python -m src.detect_verdicts scan --start 780 --end 3720
```

**Calibration :** elle localise automatiquement le panneau : un rectangle noir contenant
3 disques clairs alignés. Elle écrit `configs/overlay_roi.yaml` avec `validated: false`, à
passer à `true` après revue manuelle, et les images de debug dans `data/frames/calibration/`.

Lecture d'une frame :
- **Panneau visible :** au moins 80 % de fond noir et 3 disques allumés.
- **Lumières :** `W` si le disque est clair et peu saturé, `R` s'il est clair, saturé et
  dominé par le rouge.
- **Cartons :** toute la bande sous les disques est analysée. Chaque tache saturée de
  12 px ou plus est rattachée au disque le plus proche. Sa couleur vient de la teinte
  (moyenne circulaire) et est vérifiée par sa position : chaque couleur a un emplacement
  fixe sous le disque (**rouge −10 px, bleu +1 px, jaune +12 px** par rapport au centre).
  Si la couleur et l'emplacement ne concordent pas, le carton est noté `?`.
- **Seuil de 12 px :** le débordement de chrominance du disque rouge (sous-échantillonnage
  4:2:0) produit des taches de moins de 5 px, que ce seuil élimine.

**Scan :** une apparition, c'est au moins 2 frames consécutives avec le panneau visible.
Les lumières et cartons retenus sont les plus fréquents parmi ses frames, hors frames de
transition. Des contrôles de cohérence remplissent `notes` : point sous une lumière
blanche, lumière rouge sans point, couleur indéterminée, lecture instable.

**Précision du timecode :** `t_verdict` est la première frame où le panneau est visible.
L'affinage à 30 fps cherche dans ±0,5 s autour de la détection grossière, car le filtre
`fps` de ffmpeg peut renvoyer une frame décalée de ±0,25 s. Ce timecode a été vérifié à la
frame près contre un décodage avec timestamps absolus (`-copyts` + `showinfo`). Si
l'affinage échoue, une note le signale.

Sorties :
- `data/annotations/verdicts_detected.csv` : une ligne par apparition, avec `t_verdict`,
  `lights`, `cards`, `card_dx`, `decision` (good si au plus 1 rouge), les taux d'accord
  et `notes`.
- `data/frames/verdicts/verdict_<id>_<t>.png` : vignette annotée de la ROI pour chaque
  détection.
- `--dump-readings` (optionnel) : la lecture brute de chaque frame, pour le debug.

**Partie squat de la vidéo CNDv4MzYW7c :** de 0:15:59 (1er verdict) à 1:01:23 (dernier
verdict). Ensuite vient l'écran « UP NEXT — BENCH PRESS » (~1:01:56) puis le développé
couché (~1:11:30).

### 5. Mapping cartons → motifs

`configs/card_mapping.yaml`, rempli à la main d'après le règlement technique IPF 2025 (FR,
édition du 16 mars 2025 – Rev2, SHA-256 dans le fichier) :

| Carton | Motif court (squat) | Art. 4.1, fautes n° |
|---|---|---|
| rouge (échec n° 1) | `profondeur_insuffisante` | 5 |
| bleu (échec n° 2) | `verrouillage_ou_remontee` (genoux non verrouillés, double rebond, barre qui redescend) | 2, 3 |
| jaune (échec n° 3) | `autre_faute_ou_essai_non_termine` (pas, signaux, aide des suiveurs, coudes sur les cuisses, barre lâchée, non-conformité, **essai non terminé**) | 1, 4, 6, 7, 8, 9 + tableau 2.9 |

Articles utilisés : 2.8 (lampes), 2.9 (cartons et tableau des fautes), 4.1 (fautes au squat),
7.4 (lampes puis carton). Mapping vérifié à la main contre le règlement (2026-12-07).
Les hypothèses d'affichage (couleur du point = carton, emplacement fixe par couleur) restent
`a_verifier: true`, car cette seule vidéo ne permet pas de les démontrer.

Limites :
- **Jaune :** il mélange fautes techniques et essai non terminé. La couleur ne suffit pas à
  trancher, et tout sous-motif doit venir d'une revue vidéo.
- **Règle des 2 lumières sur 3 :** elle n'est pas écrite explicitement dans le texte FR.
  C'est une convention, vérifiée contre OPL à l'étape 6.

### 6. Alignement vidéo ↔ OPL

```bash
python -m src.read_banners      # 6a : OCR du bandeau avant chaque verdict (~2 min)
python -m src.align             # 6b : alignement + taux d'accord
```

**Pourquoi l'OCR :** l'alignement par la seule séquence good / no lift ne suffit pas. Une
recherche exhaustive sur tous les groupes possibles de 17 athlètes en une seule série de rounds
ne trouve aucune solution, même à 4 erreurs près. La raison : la vidéo contient **2 vagues**
(8 puis 9 athlètes) qui font chacune leurs 3 rounds. Avec cette inconnue, le signal binaire
good / no lift ne permet pas d'identifier les athlètes. Le repli OCR est donc nécessaire.

**6a. Bandeau d'athlète** (`configs/lower_third.yaml`) : il s'affiche à l'appel de l'athlète,
jamais pendant l'essai.
- Il est localisé par corrélation avec la bande « VisitMalta … CHEMNITZ 2025 ». Le gabarit
  est recoupé dans la vidéo, aucune image n'est versionnée.
- Pour le verdict n° i, on prend la dernière apparition du bandeau entre les verdicts i-1 et
  i, et on OCRise 6 frames avec un vote.
- Champs lus : pays, nom, et les 3 cases d'essai. Une case verte = valide, rouge = refusé,
  texte blanc sans case = **essai en cours** (sa colonne donne le numéro d'essai), vide = pas
  encore tenté.
- Résultat : 51 bandeaux sur 51, et numéro d'essai + charge lus pour les 51. Les vignettes
  sont dans `data/frames/banners/`.

**6b. Alignement** (`src/align.py`) :
1. **Score d'indices** entre chaque verdict et chaque essai OPL : nom (similarité tolérante à
   l'OCR), pays (code CIO), numéro d'essai et charge. Le résultat good / no lift n'entre
   **pas** dans ce score, pour que le taux d'accord reste une mesure indépendante.
2. **Groupe et vagues :** les athlètes identifiées avec certitude (nom + pays) forment le
   groupe. Une nouvelle vague commence quand un 1er essai suit un 2e ou un 3e essai.
3. **Séquence attendue (règle des rounds) :** dans chaque vague, tous les 1ers essais par
   charge croissante, puis les 2es, puis les 3es.
   - En cas d'égalité de charge, l'ordre dépend du tirage au sort, inconnu : on prend
     l'ordre observé.
   - Si une athlète de l'égalité n'a pas de bandeau lu, toutes les permutations sont
     essayées et on garde la meilleure. Une note le signale.
4. **Alignement de Needleman-Wunsch** tolérant aux trous : verdict manqué, essai absent de la
   vidéo, fausse détection.
   - Un verdict sans bandeau est apparié par sa position.
   - Il ne peut pas prendre un essai déjà vu sur un autre bandeau.
5. **Confiance :** 0,4 × nom + 0,2 × pays + 0,2 × n° d'essai + 0,2 × charge, ou 0,3 si
   l'appariement repose sur la position seule.
   - Les cas ambigus (confiance < 0,8 ou 2e candidat à moins de 0,15) reçoivent une colonne
     `candidates`.
   - Testé en retirant un verdict et 3 bandeaux : un trou propre, des candidats proposés, pas
     d'erreur d'appariement.

Sorties :
- `aligned.csv` : `athlete`, `attempt`, `load_kg`, `opl_result`, `banner_result` (résultat
  affiché plus tard sur le bandeau), `detected_decision`, `agree`, `lights`, `cards`, valeurs
  OCR, `confidence`, `candidates`, `notes`.
- `aligned.summary.json` : taux d'accord, tableau croisé, vagues, trous et désaccords.

**Résultats sur CNDv4MzYW7c :**
- 51/51 verdicts alignés, confiance minimale 0,96.
- Les 8 athlètes absentes de la vidéo forment vraisemblablement le groupe A, dont Berton, l'athlète qui n'a
  qu'un squat dans OPL.
- **Accord lumières (majorité) ↔ OPL : 47/51 = 92,2 %.** Les 4 désaccords vont tous dans le
  même sens : lumières **2 blanches / 1 rouge** (good), mais essai **refusé** dans OPL.
  - Pour 2 d'entre eux, le bandeau suivant confirme le refus (case rouge).
  - L'art. 8.1 §9 permet au jury d'**inverser une décision non unanime** après visionnage du
    replay. C'est l'explication la plus probable, mais elle n'est pas affichée à l'écran.
  - Ces essais auront `result = no_lift` (décision officielle) et `reason = unknown`, avec
    une note : le motif de l'inversion n'est pas connu.
- **Cases vertes / rouges du bandeau ↔ OPL : 34/34.** Le résultat officiel affiché par la
  retransmission concorde toujours avec OPL.

### 7. Découpage des clips

```bash
python -m src.make_clips                  # 51 clips, ~3 min (ré-encodage + vérifications)
python -m src.make_clips --pre 20 --gap 1 # autres bornes que configs/clips.yaml
python -m src.make_clips --only 29        # un seul clip
```

**Bornes** (`configs/clips.yaml`) :
- **Fin :** `t_end = t_verdict − 1 s`. Le panneau des lumières n'apparaît jamais dans le clip.
- **Début :** `t_start = t_verdict − 25 s`, repoussé si besoin après le panneau du verdict
  précédent et après le dernier volet « IPF » de la fenêtre.
- **Pourquoi le volet :** après chaque verdict, la retransmission diffuse le replay de
  l'essai, encadré par deux volets « IPF » (logo sur fond bleu marine, environ 1 s, détectés
  par la part de pixels bleu marine). Sans cette règle, 2 clips (n° 28 et 39) auraient
  commencé dans le volet de sortie du replay de l'athlète précédente. Ils démarrent 0,8 s et
  1 s plus tard.

**Découpe exacte à la frame :** les bornes sont calées sur la grille des frames (30 fps, start
time 0). ffmpeg vise le milieu entre deux frames (`-ss (k − ½)/fps`) et prend un nombre de
frames explicite (`-frames:v n`). L'encodage est libx264 CRF 18, sans son.

**Pourquoi sans son :** la réaction du public ou du commentateur juste avant les lumières
peut trahir le verdict. Le son est réactivable avec `encode.audio: true`.

**Vérifications automatiques** (colonnes de `clips.csv`) :
- Le nombre de frames est exactement celui attendu.
- La première et la dernière frame sont identiques aux frames source n° `frame_start` et
  `frame_start + n − 1`, lues par OpenCV comme référence indépendante de ffmpeg.
  - Écart toléré quand la source contient deux images identiques consécutives.
- Aucun panneau de verdict (`panel_frames = 0`) ni volet de replay (`wipes_in_clip = 0`) dans
  le clip.

Sorties :
- `data/clips/<video_id>_sq_<det_id>.mp4` (ignoré par git).
- `data/annotations/clips.csv` : `clip_id`, `t_start`, `t_end`, `t_verdict`, `frame_start`,
  `start_rule`, contrôles et notes.
- `clips.provenance.json` : configuration, modèle de commande ffmpeg, version d'ffmpeg.
- Planches de contrôle dans `data/frames/clips/` : 6 frames par clip.

**Version réduite au mouvement** (après la revue) :

```bash
python -m src.make_clips --segment movement
```

- Elle découpe de `t_move_start − 0,5 s` à `t_move_end + 0,5 s` (marges dans `movement` de
  `configs/clips.yaml`), sans jamais dépasser le clip context.
- Mêmes vérifications que le clip context.
- Sorties : `data/clips/movement/` et `data/annotations/clips_movement.csv`. Ce manifeste
  contient `bottom_offset_s`, la position de l'image la plus basse dans le clip.
- Les clips sans moments clés numériques (non revus ou `inconnu`) sont ignorés.

**Résultat sur CNDv4MzYW7c :** 51 clips de 23 à 24 s (20,4 min, 361 Mo), tous vérifiés.
Contenu typique : l'arrivée à la barre, parfois précédée de la fiche de l'athlète, puis le
dégagement, la descente, la remontée et le replacement. Le cadrage change en cours d'essai
(face rapproché, plan large, vue du dessus, côté), ce qui servira pour `camera_view` et
`hip_knee_visible` à l'étape 8.

### 8. Annotations : `squats_v0.csv`

```bash
python -m src.build_dataset            # refuse d'écraser un fichier déjà revu (sauf --force)
```

Une ligne par clip. Colonnes :

| Colonne | Contenu |
|---|---|
| `clip_id`, `source_url`, `t_start`, `t_end`, `t_verdict` | clip (s, temps absolu dans la vidéo source) |
| `t_move_start`, `t_bottom`, `t_move_end` | moments clés marqués à la revue (s, vidéo source), ou `unknown` |
| `athlete`, `attempt`, `load_kg`, `lift` | essai OPL aligné (étape 6) |
| `result` | décision **officielle** : OPL, recoupée avec le bandeau (`good` / `no_lift`) |
| `lights`, `cards` | lecture de l'incrustation (étape 4) : `W`/`R` et `-`/`R`/`B`/`Y` par arbitre |
| `reason` | motif dérivé des cartons (étape 5), plusieurs motifs séparés par `\|` |
| `hip_knee_visible` | **vide**, à remplir à la main (`yes` / `no` / `partial`) |
| `camera_view` | `unknown` : le cadrage change pendant le clip, à renseigner à la revue |
| `confidence` | confiance de l'alignement clip ↔ essai OPL |
| `notes` | carton minoritaire, inversion de décision, sources, réserves |

Règles pour `reason` (`configs/card_mapping.yaml`, `regles_reason`) :
- **`good` :** `none`. Un carton rouge minoritaire va dans `notes`.
- **`no_lift` avec une majorité de lumières rouges :** motifs des cartons des arbitres qui
  refusent.
- **`no_lift` avec une majorité de lumières blanches** (décision inversée, art. 8.1 §9) :
  `unknown`, car le motif de l'inversion n'est pas affiché.
- **Carton absent ou illisible sous une lumière rouge :** `unknown`.

**Résultat sur CNDv4MzYW7c :**
- 51 clips : 36 `good` et 15 `no_lift` (29 %).
- `reason` :
  - `none` × 36 ;
  - `autre_faute_ou_essai_non_termine` × 10 (tous des RRR/YYY) ;
  - `unknown` × 4 (les décisions inversées) ;
  - `profondeur_insuffisante` × 1.
- Parmi les `good`, 7 ont un carton rouge minoritaire : ce sont des cas limites. Les 4 autres cartons
  minoritaires appartiennent aux décisions inversées.

### 9. Revue manuelle

```bash
python -m src.review select      # marque 30 clips à revoir (colonne review_status)
python -m src.review serve       # http://127.0.0.1:8765
```

**Sélection** (`select --target 30`) :
- Elle prend tous les refusés (15), les valides avec un carton rouge minoritaire (7), et des
  valides sans carton comme témoins (8), en privilégiant les athlètes les moins représentées.
- Résultat : **30 clips, dont 50 % refusés**.
- Les 21 autres clips sont `not_selected`. Un clip déjà `validated` n'est jamais modifié.

**Outil** : une page HTML locale et un serveur Python de la bibliothèque standard, sans
dépendance de plus. Il n'écoute que sur 127.0.0.1.
- **Lecteur du clip :** ralenti 0,25× / 0,5×, image par image, ±1 s, et temps affiché par
  rapport aux lumières.
- **Mode « Source (bornes) » :** lit la vidéo d'origine autour du clip. Les boutons « Début =
  ici » et « Fin = ici » corrigent les bornes (calées sur la grille des frames).
  - À l'enregistrement, le clip est redécoupé comme à l'étape 7, et l'ancienne borne est
    gardée dans `notes`.
- **Moments clés** (boutons « = ici » ou touches 1 / 2 / 3, en mode clip ou source) :
  - `t_move_start` : l'athlète est immobile après le recul, juste avant le signal de départ ;
  - `t_bottom` : l'image la plus basse, où l'on juge la profondeur. C'est l'image clé pour
    `hip_knee_visible` et pour un VLM ;
  - `t_move_end` : l'athlète est debout, genoux verrouillés (fin du mouvement, pas le
    replacement au rack). Pour un essai raté : reprise de la barre par les suiveurs, ou fin
    du clip si elle n'est pas visible.

  Les trois sont obligatoires pour valider (`inconnu` est accepté), dans cet ordre, et à
  l'intérieur du clip.
- **Formulaire :**
  - `result` ;
  - `reason` : `none`, `unknown`, ou un ou plusieurs motifs, avec en option un sous-motif du
    jaune (`autre_faute_ou_essai_non_termine/essai_non_termine`…) ;
  - `hip_knee_visible` ;
  - `camera_view` (`front`, `oblique`, `side`, `top`, `multi`, `unknown`) ;
  - `notes`.
- **Contrôles bloquants :**
  - un essai `good` a `reason = none` ;
  - un `no_lift` a un motif ou `unknown` ;
  - `hip_knee_visible` et les 3 moments clés sont obligatoires pour valider ;
  - la fin du clip reste au moins 0,5 s avant les lumières.
- **Traçabilité :** chaque enregistrement réécrit `squats_v0.csv` (écriture atomique, statut
  `pending` → `validated`) et ajoute le détail des changements à
  `data/annotations/review_log.jsonl`.
- **Raccourcis :** espace, ← →, `,` `.`, J / K, ⌘/Ctrl+S, ⌘/Ctrl+Entrée (valider et passer au
  suivant).
- **Écriture par script :** ne pas modifier `squats_v0.csv` par script pendant qu'une revue
  est ouverte (le verrou du serveur ne protège que ses propres écritures). Tout script doit
  ajouter une ligne au journal avec un champ `by`.

**Résultat sur CNDv4MzYW7c :** 30 clips validés (15 `good`, 15 `no_lift`), tous en
`camera_view = oblique`, `hip_knee_visible` 17 `yes` / 13 `partial`.
- Motifs des refus : `…/essai_non_termine` × 7, `…/aide_suiveurs` × 1, jaune sans
  sous-motif × 2, `profondeur_insuffisante` × 1, `unknown` × 4 (inversions du jury).
- 30 clips « mouvement » de 3,6 à 6,7 s (`--segment movement`).
- Provenance de chaque champ manuel dans `review_log.jsonl` (`"by": "claude"` pour les
  valeurs pré-remplies par Claude). Détails : [REPORT.md](REPORT.md).


## Développé couché et soulevé de terre (13 déc. 2026)

Même chaîne que le squat, sur les mêmes vidéos : le scan des lumières (`verdicts_all.csv`) couvre
déjà les trois mouvements, séparés par des pauses de plus de 6 min.

| Étape | Commande | Sortie |
|---|---|---|
| Ingestion d'un mouvement | `python -m src.ingest_video <id> --lift bench` (ou `deadlift`) | `data/annotations/videos/<id>/<lift>/` |
| Toutes les vidéos | `scripts/queue_lifts_ingest.sh` | idem, `logs/ingest_<lift>_<id>.log` |
| Fusion | `python -m src.merge_dataset --lift bench` | `data/annotations/bench_v1.csv`, `deadlift_v1.csv` |
| Pose 2D (venv `.venv-mlx`) | `python -m src.lift_pose extract --shard k/3` | `data/features/pose_lift/<clip>.npz` |
| Variables squelette | `python -m src.lift_features features --lift bench` | `data/features/lift_features__bench.csv` |
| Moments pour V-JEPA | `python -m src.lift_features moments --lift bench` | `data/annotations/bench_v1_moments.csv` |
| Évaluation | `python -m src.lift_features evaluate --lift bench` | `data/predictions/lift_eval__bench.*` |
| Planche de contrôle | `python -m src.lift_features sheet --lift bench --clips <id> …` | `data/frames/sheet_bench.jpg` |
| Sonde V-JEPA 2 | `python -m src.vjepa_probe --dataset bench_v1_moments.csv extract` puis `probe --cv athlete` | `data/predictions/vjepa2_probe__vitl__bench_v1_moments__*` |

Différences avec le squat :
- `--lift` choisit la 2e ou la 3e partie du scan des lumières, la colonne OPL (`best3_kg` en plus
  des essais), le préfixe des clips (`_bp_`, `_dl_`) et la section de `configs/card_mapping.yaml`.
- Motifs (règlement IPF 2025, art. 2.9, 4.2 et 4.3) :
  - bench : rouge = barre pas posée sur la poitrine ; bleu = redescente pendant la poussée ou bras
    non verrouillés ; jaune = signaux, fessiers ou tête décollés, pieds, suiveurs, essai non terminé ;
  - deadlift : rouge = verrouillage final (genoux, épaules) ; bleu = redescente ou appui sur les
    cuisses ; jaune = reposer avant le signal, pas de contrôle, pieds, essai non terminé.
- Badges de Reno : seule la couleur du carton est traduite (« YELLOW CARD » → motif jaune).
- Bandeau propre au mouvement si besoin : `configs/broadcasts/<retransmission>/lower_third_<lift>.yaml`
  (Commonwealth : le gabarit cherche la case « BENCH » ou « DEADLIFT »).
- Pas de revue manuelle ni de moments annotés : les moments clés viennent du squelette (début du
  mouvement, point bas ou verrouillage, fin).
- Pose accélérée (`src/fast_det.py`) : YOLOX et RTMPose sur CoreML, résultats identiques au CPU.

## Arborescence

```
pl-judge/
  configs/       overlay_roi.yaml, card_mapping.yaml, lower_third.yaml, clips.yaml
  data/
    raw/         vidéos sources        (ignoré par git)
    frames/      vignettes de debug    (ignoré par git)
    clips/       clips découpés        (ignoré par git)
    annotations/ CSV d'annotations     (versionné)
  src/           scripts du pipeline
  notebooks/     exploration
  REPORT.md      rapport v0 (stats, cas d'échec, pistes)
```
