# PL-Judge v0 — rapport

Prototype sur une vidéo : Mondial IPF Classic 2025 (Chemnitz), femmes −69 kg, groupe B
([CNDv4MzYW7c](https://www.youtube.com/watch?v=CNDv4MzYW7c)), résultats OpenPowerlifting
`ipf/2503`. Le dépôt ne contient que les annotations (URL + timecodes + labels). Le détail
des commandes est dans le [PIPELINE](PIPELINE.md).

## 1. En bref

| | |
|---|---|
| Verdicts de squat détectés dans la vidéo | **51**, tous alignés sur un essai OPL (confiance min. 0,96) |
| Accord détection (majorité des lumières) ↔ OPL | **47/51 = 92,2 %** |
| Accord bandeau (cases vertes/rouges) ↔ OPL | 34/34 |
| Clips validés à la main | **30** : 15 `good`, 15 `no_lift` (**50 % de refus**) |
| Athlètes représentées dans les 30 clips | 17 (1 à 3 clips chacune), charges de 120 à 207,5 kg |
| Clips | 23–24 s (contexte, fin 1 s avant les lumières) et 3,6–6,7 s (mouvement seul) |

## 2. Contenu de `squats_v0.csv` (30 clips validés)

**Lumières :** `RRR` 10, `WRW` 8, `WWW` 8, `WWR` 3, `WRR` 1.
**Cartons vus :** rouge et jaune seulement. **Aucun carton bleu** dans la partie squat de
cette vidéo : le motif `verrouillage_ou_remontee` n'est donc jamais testé.

**Motifs des 15 refus :**

| `reason` | n | Clips |
|---|---|---|
| `autre_faute_ou_essai_non_termine/essai_non_termine` | 7 | 018, 019, 037, 041, 045, 050, 051 |
| `autre_faute_ou_essai_non_termine/aide_suiveurs` | 1 | 015 |
| `autre_faute_ou_essai_non_termine` (sous-motif non visible) | 2 | 047, 049 |
| `profondeur_insuffisante` | 1 | 017 |
| `unknown` (décision inversée par le jury) | 4 | 029, 042, 046, 048 |

Les 15 `good` se répartissent en 7 essais avec un carton rouge minoritaire (cas limites de
profondeur) et 8 témoins `WWW`.

**Champs de revue :** `camera_view = oblique` pour les 30 (vue de face pendant la mise en
place, puis coupe vers un plan oblique avant-gauche pour le mouvement ; exceptions notées :
plan frontal serré pendant la descente pour 032 et 051, plan large lointain pour 044).
`hip_knee_visible` : 17 `yes`, 13 `partial`, 0 `no`.

**Durées médianes** (moments clés) : descente 1,5 s (good) / 1,3 s (no_lift) ; remontée
2,1 s / 2,5 s, plus longue sur les refus (essais bloqués).

**Provenance des annotations manuelles** (`review_log.jsonl`) : 11 clips validés à la main
dans l'outil, 19 pré-remplis par Claude puis validés sur accord explicite dans le chat.
Les moments clés de 24 clips et la visibilité hanche/genou de ces 24 clips viennent de
Claude (méthode au §4.4) ; chaque écriture porte `"by": "claude"` dans le journal.

## 3. Accord détection ↔ OPL

| | OPL `good` | OPL `no_lift` |
|---|---|---|
| détecté `good` (≤ 1 rouge) | 36 | **4** |
| détecté `no_lift` (≥ 2 rouges) | 0 | 11 |

Les 4 désaccords vont dans le même sens : 2 blanches / 1 rouge à l'écran, mais essai refusé
officiellement. Pour 2 d'entre eux, le bandeau suivant affiche une case rouge, donc la
retransmission elle-même confirme le refus. Explication la plus probable : le jury a
inversé une décision non unanime (art. 8.1 §9), ce qui n'est jamais affiché. Ces essais
gardent la décision officielle (`no_lift`) avec `reason = unknown`.

Conséquence : **les lumières ne sont pas la vérité terrain**. Il faut la décision officielle
(OPL ou bandeau), et un modèle entraîné sur les lumières seules apprendrait ~8 % de labels
faux sur les refus.

## 4. Cas d'échec et pièges rencontrés

### 4.1 Détection des verdicts (étape 4)

- **Débordement de chrominance :** le sous-échantillonnage 4:2:0 fait « baver » le disque
  rouge dans la bande des cartons et crée de faux cartons. Corrigé par une taille minimale
  de tache (12 px) et un contrôle de position (chaque couleur a son emplacement).
- **Timecode décalé :** le filtre `fps` de ffmpeg peut renvoyer une image décalée de
  ±0,25 s. Le front montant est donc ré-affiné à 30 fps et vérifié contre un décodage à
  timestamps absolus.
- **Panneau du développé couché :** même position mais sans lumières (1 ou 2 points cyan).
  Le détecteur le rejette à juste titre, mais un pipeline multi-mouvements devra
  reconnaître le type de panneau au lieu de supposer un squat.
- **Hypothèses d'affichage non démontrées :** « couleur du point = carton » et « emplacement
  fixe par couleur » restent `a_verifier: true`. Le bleu n'apparaît jamais.

### 4.2 Alignement avec OPL (étape 6)

- **Séquence good/no lift insuffisante :** aucune solution, même à 4 erreurs près, car la
  vidéo contient 2 vagues (8 puis 9 athlètes) qui font chacune leurs 3 rounds. Il a fallu
  lire le bandeau d'athlète par OCR (51/51 lus).
- **OCR de pixels sombres :** la saturation HSV d'un pixel presque noir est instable et
  faisait lire des cases colorées. Corrigé par une valeur minimale (V ≥ 90).
- **Nom mal lu :** une lecture erronée a créé une 3e vague fictive. Les vagues sont désormais
  déduites des numéros d'essai lus, pas des noms.
- **Égalités de charge :** 8 égalités dans l'ordre de passage, départagées par le tirage au
  sort, absent d'OPL. L'ordre observé est utilisé, avec recherche des permutations si un
  bandeau manque.
- **8 athlètes absentes de la vidéo** (groupe A, vraisemblablement) : gérées comme des trous.

### 4.3 Découpage des clips (étape 7)

- **Replay de l'athlète précédente :** sans détection du volet « IPF » (fond bleu marine),
  2 clips sur 51 (28 et 39) auraient commencé dans le replay d'une autre athlète.
- **Images dupliquées dans la source :** la vérification image par image doit tolérer deux
  images consécutives identiques, sinon elle signale un faux décalage.
- **Fuite de label par le son :** la réaction du public précède les lumières. Clips sans son.

### 4.4 Revue manuelle et moments clés (étape 9)

- **Détection automatique des moments clés** (prototype hors dépôt) : flux optique vertical
  compensé du mouvement de caméra, bas = plus grande descente cumulée. Sur les 6 clips
  annotés à la main :

  | Moment | Erreur typique | Échec |
  |---|---|---|
  | `t_bottom` | ±0,1 s (5/6) | essai raté 015 : bas placé pendant la reprise par les suiveurs |
  | `t_move_start` | ±0,5 s | |
  | `t_move_end` | 0,3–0,8 s trop tôt (fin de vitesse ≠ verrouillage stable) | |

  Il échoue aussi sur les plans larges lointains (044), les coupes en pleine descente
  (032, 051) et les clips où le mouvement est hors de la fenêtre analysée (045). Ces cas ont
  été corrigés sur planches d'images ; tous les autres ont été contrôlés visuellement.
- **Définition des moments clés :** la convention suivie à la revue est « verrouillage
  debout » pour `t_move_end`, pas « barre reposée sur le rack » comme écrit dans l'outil.
  Pour un essai raté : reprise de la barre par les suiveurs, ou fin du clip.
- **`hip_knee_visible` :** la caméra de mouvement est en oblique avant-gauche, d'où le pli de
  la hanche est souvent masqué par les genoux ou les suiveurs. Le champ est subjectif ;
  `partial` y est fréquent.
- **Carton jaune :** c'est un fourre-tout. La vidéo permet de trancher pour les essais
  bloqués (7), pas pour 2 essais terminés en apparence (047, 049 : pas, signal « Rack » ou
  contact des suiveurs restent possibles).
- **Écritures concurrentes :** une validation groupée par script a écrasé un choix fait
  quelques secondes plus tôt dans l'outil (041), corrigé grâce au journal. Les
  scripts ne doivent pas écrire pendant une session de revue ouverte, ou passer par l'API du
  serveur (verrou partagé).

## 5. Limites de la v0

- Une seule vidéo, une catégorie, un groupe : 17 athlètes, un seul jeu de caméras et un
  seul habillage graphique. Les seuils (couleurs, positions, volet) sont calibrés pour cette
  retransmission.
- Peu de diversité de motifs : 1 refus majoritaire pour profondeur, aucun bleu, la plupart
  des refus sont des essais non terminés (faciles à voir). Les cas les plus utiles pour un
  juge, les profondeurs limites, sont surtout des `good` avec carton minoritaire (7).
- 4 refus sur 15 ont un motif inconnu (inversions du jury).
- Une partie des champs manuels vient de Claude (§2) : à garder en tête pour mesurer un
  accord inter-annotateurs.

## 6. Améliorations pour passer à plusieurs vidéos

1. **Configuration par retransmission :** regrouper ROI du panneau, gabarit du bandeau,
   couleurs du volet de replay dans un fichier par chaîne/compétition, avec une calibration
   semi-automatique (quelques timestamps à fournir, comme aujourd'hui).
2. **Type de panneau :** classifier squat / développé couché / soulevé de terre (forme du
   panneau, écran « UP NEXT ») pour découper une vidéo complète au lieu d'une plage fixe.
3. **Alignement sans vagues supposées :** déduire groupe et vagues de l'OCR du bandeau dès
   le départ, et récupérer l'ordre de passage (lot number) depuis les feuilles officielles
   de la compétition quand elles sont publiées, pour les égalités.
4. **Motifs des inversions et des jaunes :** ajouter les feuilles de résultats du jury si
   disponibles ; sinon garder `unknown` et prévoir une double revue.
5. **Moments clés semi-automatiques :** pré-remplir avec le flux optique et une estimation de
   pose (hanche/genou) pour `t_bottom` et la profondeur ; l'humain ne fait plus que corriger.
   La pose donnerait aussi un indicateur objectif pour `hip_knee_visible`.
6. **Échantillonnage ciblé :** sur-échantillonner les profondeurs limites (cartons rouges,
   même minoritaires) et les cartons bleus, rares mais les plus informatifs.
7. **Revue à deux annotateurs** sur un sous-ensemble, avec mesure d'accord, et écriture
   uniquement via l'API du serveur de revue.
8. **Versionner la source :** figer l'identifiant, le format yt-dlp et un hash de chaque
   vidéo, et vérifier au téléchargement que les timecodes tombent toujours juste.

## 7. Baseline « squelette » (pose 2D + géométrie)

But : savoir si le verdict se lit dans la géométrie du corps, sans les pixels, et comparer à la
sonde V-JEPA 2 sur **exactement les mêmes clips et les mêmes plis**. Données : `squats_v1.csv`,
307 clips (256 `good`, 51 `no_lift`), segment « movement » identique à V-JEPA.

**Chaîne** (venv `.venv-mlx`, + `rtmlib onnxruntime matplotlib`) :

| Étape | Script | Sortie |
|---|---|---|
| Pose 2D de toutes les personnes, 30 i/s (8 premiers clips) puis 15 i/s | `src/pose_extract.py` | `data/features/pose/<clip>.npz` |
| Choix de l'athlète, caméra, variables, règles | `src/pose_features.py features` | `data/features/pose_features.csv` |
| Évaluation (mêmes plis que V-JEPA) | `src/pose_features.py evaluate` | `data/predictions/pose_baseline.*` |
| Planches et vidéos d'exemples | `src/pose_features.py render --clips … --video` | `data/frames/pose/` |

YOLOX-m + RTMPose-m (17 points COCO) sur CPU : ~45 s par clip et par processus, ~1 h 30 pour
307 clips avec 4 processus. CoreML a été écarté (points décalés de plus de 200 px).

### 7.1 Résultats

| Méthode | CV athlète : préc. équil. / AUC | CV retransmission : préc. équil. / AUC |
|---|---|---|
| Règle « la hanche redescend pendant la remontée » (seuil fixé a priori) | 0,66 / — | 0,66 / — |
| Squelette + régression logistique (C = 0,1) | 0,67 / 0,71 | 0,69 / **0,75** |
| V-JEPA 2 ViT-L + sonde (C = 0,1) | **0,74 / 0,79** | 0,67 / 0,71 |
| Moyenne des deux probabilités | 0,74 / **0,81** | 0,69 / **0,78** |

- **Les essais ratés se lisent dans la vitesse.** La règle « vitesse de la hanche < −0,5 tibia/s
  pendant la remontée » (aucun apprentissage) attrape 63 % des refus « essai non terminé »
  (cartons jaunes) et ne refuse à tort que **0 %** des essais valides à Chemnitz (14 % à
  Druskininkai, voir 7.3). Sur ces essais, la hanche remonte souvent jusqu'en haut quand même :
  ce sont les suiveurs qui relèvent l'athlète. La « remontée incomplète » ne les voit donc pas.
- **La profondeur ne se lit pas de face ni en oblique.** Le maximum de (y hanche − y genou)
  au point bas ne sépare les clips avec au moins un carton rouge qu'avec une AUC de 0,61 ; le
  raccourcissement apparent de la cuisse, 0,54. Le seuil « centre de hanche sous le centre du
  genou » refuse 88 % des essais valides : la caméra est plus haute que les hanches. Il faut une
  vue de profil (Reno, World Masters) pour tester vraiment la profondeur.
- **Le squelette généralise mieux d'une retransmission à l'autre que V-JEPA** (AUC 0,75 contre
  0,71 en leave-one-broadcast-out), et les deux sont complémentaires (0,81 et 0,78 en moyenne).
  Variables les plus utiles seules : angle du genou en fin d'essai (AUC 0,69), vitesse minimale à
  la remontée (0,67), durée de la remontée (0,65).

> **Note de version.** Ce tableau date du 8/12 à 11:40, avec les prédictions V-JEPA d'origine
> (307 clips). Depuis, `squats_v1.csv` a été régénéré avec toutes les vidéos ingérées (973 clips)
> et les sondes V-JEPA relancées dessus. La comparaison commune est donc à refaire sur ce
> nouvel ensemble. La liste des 307 clips d'origine est gardée dans
> `data/features/pose_v1_307_clips.txt`. Le choix de l'athlète a aussi changé ensuite (indice
> « épaules basses », 7.4). Sur les mêmes 307 clips, la sonde squelette passe à 0,67 / 0,73 en
> CV athlète et 0,66 / 0,72 en CV retransmission, et la règle de redescente à 0,68 : des écarts
> dans le bruit.

### 7.2 Pièges rencontrés

- **Les suiveurs s'accroupissent avec l'athlète** et sont souvent plus grands : « la personne la
  plus grande » ne marche pas. Score par image (mains sur la barre à hauteur d'épaules, position
  centrale entre les suiveurs latéraux, devant les suiveurs arrière), puis Viterbi sur la
  continuité du tronc. L'IoU des boîtes ne suffit pas : celles de l'athlète et du suiveur
  arrière se recouvrent presque entièrement.
- **Le modèle de pose mélange l'athlète et le suiveur arrière** pendant quelques images au point
  bas, quand ils sont dans la même boîte. Un filtre de Hampel sur les trajectoires limite les
  fausses vitesses, sans les supprimer.
- **Échelle.** Une normalisation image par image par le tibia crée de fausses redescentes : de
  face, le tibia se raccourcit au point bas, et la détection du genou ou de la cheville saute.
  On utilise une seule longueur par plan (80e centile).
- **Caméra.** Le recalage ORB de l'arrière-plan montre que les caméras de mouvement sont fixes
  sur les deux retransmissions. Il sert surtout à repérer les coupes et les volets de fin de clip
  (plusieurs images sans arrière-plan commun), que l'histogramme rate. Il faut masquer les logos
  incrustés et les bandeaux, fixes à l'écran. Deux fausses pistes à éviter en relisant les
  planches : le « zoom » au point bas n'est que le recadrage autour de la boîte de l'athlète, et
  à Druskininkai le fond est un écran LED animé.
- **Moments clés automatiques faux** sur quelques clips (ex. `1wQjFCpjhyQ_sq_034` : le segment
  tombe sur la sortie du rack). La pose permet de les repérer (pas de descente dans la fenêtre).

### 7.3 Limites

- Deux correctifs ont été décidés en regardant des clips évalués : la fin de remontée au
  verrouillage des genoux (`1wQjFCpjhyQ_sq_062`) et le masque du haut de l'image. Ce sont des
  corrections de définition, pas des réglages de seuil, mais le risque de sur-ajustement existe.
- Les faux refus restants à Druskininkai (15 essais valides) viennent surtout de la confusion
  athlète / suiveur arrière au point bas (ex. `JEVTczyf45w_sq_013`).
- 10 refus `unknown` (décisions inversées par le jury) : la géométrie ne peut pas les expliquer.

### 7.4 Vue de profil (Reno, World Masters 2026)

Données : `9ukzMorOT9g` (F 57 et 63 kg Masters 1), 62 essais avec moments clés automatiques,
21 athlètes, 46 `good` / 16 `no_lift`. Table : `python -m src.merge_dataset --videos 9ukzMorOT9g
--no-v0 --out squats_reno_side.csv`. Pas de cartons dans cette retransmission, mais le badge écrit
le motif, minoritaires compris : 21 essais citent « NOT DEEP ENOUGH » (9 refus, 12 essais valides
avec un arbitre minoritaire). La caméra est en trois-quarts arrière fixe (vérifié par recalage),
pas en profil strict.

**Choix de l'athlète.** Les indices de face échouent ici : le suiveur latéral tient le bout de la
barre à hauteur d'épaules (« prise de barre » trompée), et le suiveur arrière reste debout au point
bas. Ajout d'un indice général, valable pour toutes les vues : l'athlète porte la barre, les
suiveurs gardent les épaules au-dessus, donc **ses épaules sont les plus basses** du groupe central.
Clips où le genou de la personne choisie ne descend jamais sous 130° (mauvaise personne probable) :
50 % → 0 % à Reno, 8 % → 4 % sur `squats_v1`.

**La profondeur se lit de profil :**

| Badge | n | (y hanche − y genou) / tibia, médiane | angle de cuisse au point bas, médiane |
|---|---|---|---|
| GOOD LIFT | 32 | +0,05 | +8° |
| GOOD LIFT / NOT DEEP ENOUGH (1 arbitre) | 12 | −0,01 | 0° |
| NO LIFT / NOT DEEP ENOUGH (≥ 2 arbitres) | 8 | −0,10 | −12° |

- La mesure suit le nombre d'arbitres qui ont vu un défaut de profondeur (Spearman −0,45 sur ces trois groupes).
- Refus majoritaires pour profondeur contre essais valides sans réserve : AUC 0,88 pour la hauteur
  relative, 0,90 pour l'angle de cuisse, 0,92 pour l'angle minimal du genou (contre 0,61 de face).
- Les 8 refus majoritaires ont tous la hanche au-dessus du genou (max −0,03). La règle naïve
  « centre de hanche sous le centre du genou » les attrape tous, mais refuse aussi 28 % des essais
  valides sans réserve. Exemple : `9ukzMorOT9g_sq_057`, valide à l'unanimité, mesuré à −0,17, soit
  autant que le refus `_061` (−0,15). En 2D, l'erreur de mesure (centres articulaires contre pli de
  la hanche et sommet du genou, trois-quarts plutôt que profil) est du même ordre que l'écart décisif.
- Essais non terminés (5 cartons jaunes) : la règle « non terminé » en attrape 4, sans aucun faux
  refus. Toutes règles réunies : précision équilibrée 0,76 ; régression logistique (CV athlète,
  21 groupes) : 0,72 / AUC 0,72. Échantillon petit : intervalles larges.

## 8. Développé couché et soulevé de terre (13 déc. 2026)

Même chaîne que le squat, appliquée aux deux autres mouvements des **23 vidéos** encore sur le
disque (7 retransmissions : Reno 2026 ×17, Malte 2026, Malte juniors 2024, Commonwealth 2026,
Malaga 2025 ×2, Croatie 2024, Tartu 2023). Commandes : [PIPELINE](PIPELINE.md), section « Développé
couché et soulevé de terre ». Journal détaillé : [JOURNAL.md](JOURNAL.md), 13 déc.

### 8.1 Données

| | Bench (`bench_v1.csv`) | Deadlift (`deadlift_v1.csv`) |
|---|---|---|
| Essais / athlètes | 1 170 / 383 | 1 163 / 381 |
| Accord lumières ↔ OPL (avant fusion) | 1 162 / 1 174 (99,0 %) | 1 147 / 1 164 (98,5 %) |
| Valides / refus | 959 / 210 (18 %) | 968 / 192 (17 %) |
| Refus « jaune seul » | 177 | 138 |
| Refus avec carton rouge / bleu | 5 / 18 | 27 / 27 |
| Décisions inversées par le jury | 10 | 19 |
| Cycle trouvé par le squelette | 81 % | 82 % |

- Motifs : règlement IPF 2025 (art. 2.9, 4.2, 4.3), section `bench` / `deadlift` de
  `configs/card_mapping.yaml`, marquée `a_verifier` (lu sur le texte extrait, pas relu à la main).
- Les refus sont surtout jaunes : au bench, le jaune couvre les signaux (pause), les fessiers, les
  pieds, les suiveurs et l'essai non terminé. Il n'y a pas assez de refus rouges ou bleus pour un
  juge par motif comme la profondeur au squat (§ 7 et `PLAN_PROFONDEUR.md`).
- Pas de revue manuelle : les moments clés (début, point bas ou verrouillage, fin) viennent du
  squelette. Contrôle visuel par planches (`data/frames/lift_sheets/`), pas de mesure d'erreur.

### 8.2 Méthodes

- **Contexte** : numéro d'essai, charge relative au 1er essai, saut de charge, échec de l'essai
  précédent. Tout est connu avant l'essai.
- **Squelette** : pose 2D de toutes les personnes (YOLOX + RTMPose, CoreML), choix de l'athlète par
  Viterbi, ~25 variables par mouvement (bench : hauteur de barre, pause, vitesses, arrêts, angle des
  coudes, asymétrie, hanches, tête, pieds, mains des pareurs ; deadlift : montée, arrêts, tenue,
  redescente, angles du genou et de la hanche au sommet, genou qui se replie, pieds). Arbres boostés
  et régression logistique.
- **V-JEPA 2 ViT-L** gelé + sonde logistique (moyenne temporelle, C = 0,1 fixé d'avance), sur le
  segment du mouvement donné par le squelette (sinon fenêtre fixe), comme au squat.
- **Fusion** : moyenne des rangs « squelette + contexte » et V-JEPA.
- Validation croisée par athlète (10 plis groupés ; V-JEPA : une athlète laissée dehors) et par
  retransmission (une laissée dehors). IC à 95 % par bootstrap sur les athlètes, écarts appariés.
- Script : `src/lift_features.py evaluate` ; sorties `data/predictions/lift_eval__<lift>.*`.

### 8.3 Résultats

AUC refus contre valides, tous les refus (IC 95 %) :

| | Bench, CV athlète | Bench, CV retransmission | Deadlift, CV athlète | Deadlift, CV retransmission |
|---|---|---|---|---|
| N° d'essai seul | 0,785 [0,76 ; 0,81] | 0,785 | 0,785 [0,75 ; 0,81] | 0,785 |
| Contexte | 0,80 [0,77 ; 0,83] | 0,80 | 0,78 [0,75 ; 0,81] | 0,78 |
| Squelette seul | 0,785 | 0,71 | 0,75 | 0,74 |
| **Squelette + contexte** | **0,85 [0,82 ; 0,88]** | 0,80 [0,77 ; 0,84] | **0,83 [0,80 ; 0,87]** | **0,84 [0,80 ; 0,87]** |
| V-JEPA 2 + sonde | 0,81 [0,77 ; 0,85] | 0,63 [0,59 ; 0,68] | 0,78 [0,73 ; 0,82] | 0,62 [0,58 ; 0,67] |
| Fusion | **0,87 [0,84 ; 0,91]** | 0,78 | 0,85 [0,81 ; 0,88] | 0,78 |
| Un arbitre seul (précision équilibrée) | 0,95 | | 0,94 | |

![AUC par mouvement](docs/img/lift_auc.png)

Ce que le squelette ajoute au contexte (écart d'AUC apparié, IC 95 %) :

| | Bench | Deadlift |
|---|---|---|
| CV athlète | +0,05 [+0,03 ; +0,08] | +0,05 [+0,03 ; +0,08] |
| CV retransmission | **+0,00 [−0,02 ; +0,03]** | +0,06 [+0,04 ; +0,09] |

- **Le numéro d'essai fait déjà 0,785** pour les deux mouvements : les 3es essais, plus lourds,
  ratent plus. Comme au squat, l'AUC globale ne doit pas se lire seule.
- **Deadlift : le squelette apporte un gain modeste mais stable**, y compris sur une retransmission
  jamais vue (+0,06). Les variables seules qui ressortent sont celles du règlement : angle du genou
  au sommet pour les refus rouges (verrouillage, AUC 0,65), genou qui se replie pendant la montée
  pour les refus bleus (appui sur les cuisses, 0,65), arrêts pendant la montée (0,61).
- **Bench : le gain ne se transfère pas d'une retransmission à l'autre.** Reno fait 68 % des essais ;
  sans Reno, il reste 380 essais pour apprendre, filmés autrement (multicaméra à Malte, caméra basse
  et pareurs devant l'athlète au Commonwealth). La meilleure variable seule est l'angle du coude en
  fin de poussée (0,76 : bras non verrouillés ou barre pas remontée).
- **V-JEPA reproduit le schéma du squat** : correct au sein d'une retransmission (bench 0,81), il
  s'effondre sur une retransmission inconnue (0,62-0,63, sous le numéro d'essai). Il apprend le
  décor plus que le geste. La fusion aide en CV athlète (bench +0,08 sur le contexte) mais pas en CV
  retransmission.
- **Essais terminés selon le squelette** (barre revenue bras tendus au bench, hanches en haut au
  deadlift ; 98 et 104 refus restent) : mêmes conclusions (bench 0,85 / 0,79 ; deadlift 0,82 / 0,83
  pour squelette + contexte). Le gain ne vient donc pas seulement des barres bloquées.
- Refus rouges et bleus pris à part : intervalles trop larges (5 à 27 refus) pour conclure.
- Distance à l'humain : la meilleure précision équilibrée est 0,76-0,78, contre 0,94-0,95 pour un
  arbitre seul.

### 8.4 Limites

- **Pause au bench** : le squelette 2D à 10 images/s ne la voit que sur 53 % des essais valides
  (barre à moins de 12 % de sa course pendant au moins 0,3 s). La pause, faute fréquente du jaune,
  reste hors de portée.
- **Moments clés automatiques**, non vérifiés essai par essai : 19 % (bench) et 18 % (deadlift) des
  clips n'ont pas de cycle trouvé ; V-JEPA prend alors une fenêtre fixe (`moments_source`).
- **Motifs jaunes indistincts** : le badge de Reno ne donne que la couleur du carton ; « essai non
  terminé » et « pause non respectée » sont mélangés.
- **Correspondance carton → motif** non relue par un humain (`a_verifier: true`).
- **Une retransmission domine** (Reno, masters) : les chiffres par retransmission
  (`lift_eval__<lift>.summary.json`, `par_retransmission`) portent sur 25 à 108 essais ailleurs.

### 8.5 V-JEPA apprend-il le décor ? Deux parades testées (13 déc., matin)

Sur une retransmission inconnue, la sonde V-JEPA tombe à 0,62-0,63. Deux parades usuelles ont été
testées (`src/lift_vjepa.py`), sonde inchangée (moyenne temporelle, C = 0,1).

- **Normalisation par retransmission** (z-score des embeddings par retransmission, sans label),
  sur tous les essais, CV retransmission : bench 0,630 → 0,628 (écart −0,00 [−0,02 ; +0,02]) ;
  deadlift 0,620 → **0,684** (+0,06 [+0,03 ; +0,10]). Au deadlift, les scores étaient très décalés
  d'une retransmission à l'autre (score moyen 0,73 à Reno, 0,03 au Commonwealth) ; la normalisation
  corrige ce décalage. Au bench, le décalage est faible : le problème est le classement à
  l'intérieur de Reno quand Reno est laissée dehors (AUC 0,62 ; 70 % des essais retirés de
  l'entraînement).
- **Recadrage sur l'athlète**, pilote apparié (mêmes clips, mêmes plis) sur 289 essais de bench et
  288 de deadlift (≤ 20 refus et ≤ 30 valides par retransmission). Boîtes tirées du suivi du
  squelette, carré fixe par plan. CV retransmission : bench +0,02 [−0,06 ; +0,09], deadlift
  +0,01 [−0,04 ; +0,06]. CV athlète : −0,04 et −0,05 (le décor aide quand la caméra est connue).

Conclusion : au squat, le recadrage faisait gagner environ 0,08 sur une caméra inconnue. Ici, le
pilote ne montre pas un tel saut : il exclut un gain de cet ordre au deadlift (borne haute +0,06) et
le rend peu probable au bench. Le calcul complet n'a pas été lancé. La normalisation est à garder
pour le deadlift. Ce qui manque surtout, ce sont d'autres caméras que Reno et des moments clés plus
sûrs (19 % de fenêtres fixes), que le recadrage ne corrige pas.
