# PL-Judge v0 — rapport

Prototype sur une vidéo : Mondial IPF Classic 2025 (Chemnitz), femmes −69 kg, groupe B
([CNDv4MzYW7c](https://www.youtube.com/watch?v=CNDv4MzYW7c)), résultats OpenPowerlifting
`ipf/2503`. Le dépôt ne contient que les annotations (URL + timecodes + labels). Le détail
des commandes est dans le [README](README.md).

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
