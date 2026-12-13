# Plan : juge de profondeur

Décidé le 9 décembre 2026, après le bilan critique (JOURNAL.md, 9 déc. 22:55). C'est la feuille de
route des prochains jours. On coche au fur et à mesure et on note les résultats dans JOURNAL.md.

## Pourquoi ce plan

- Le juge actuel (V-JEPA recadré + squelette) a une AUC de 0,81 par athlète, mais ce score vient
  surtout des essais ratés (AUC 0,96).
- Sur les refus pour **profondeur seule**, il ne fait que 0,69. Le numéro d'essai seul fait 0,62.
- Un arbitre seul fait 0,87-0,88 de précision équilibrée face à la décision officielle. C'est la cible.
- Les retransmissions filment surtout de face ou en oblique, et les suiveurs cachent la hanche. Les
  replays des championnats d'Europe ne règlent pas le problème (13 refus pour profondeur seulement).

## Données disponibles (v6, 1985 essais)

- 166 refus pour profondeur, dont 89 à Reno (trois-quarts arrière, la meilleure vue).
- 212 essais valides avec 1 carton profondeur minoritaire (cas limites).
- Cible graduée `n_depth` = nombre d'arbitres qui signalent la profondeur (cartons rouges ; badge
  « NOT DEEP ENOUGH » à Reno) : 0 → 1563, 1 → 258, 2 → 114, 3 → 50.

## Métrique de référence (à utiliser partout)

- **Population** : essais `good` + refus dont le motif contient `profondeur`. Les autres refus
  (essai non terminé, autre faute, motif inconnu) sont exclus : ils ne disent rien de la profondeur.
- **M1** : AUC et précision équilibrée, refus pour profondeur contre valides.
- **M2** : AUC « propre », refus pour profondeur contre valides **sans aucun** carton profondeur.
- **M3** : corrélation de Spearman entre le score et `n_depth` (0 à 3).
- Validation croisée par athlète (10 plis groupés) et par retransmission (une laissée dehors).
- Toujours afficher les bases : numéro d'essai, profondeur mesurée par le squelette (`depth_max`),
  juge actuel (`p_nolift`).
- Script : `src/depth_judge.py eval`.

## Étape 1 : juge de profondeur sur les retransmissions (sans nouvelle donnée)

- [x] 1.1 Évaluation de référence (bases ci-dessus) sur le dernier jeu (`squats_v7.csv`).
- [x] 1.2 Recadrage serré hanche-genou autour du point bas : fenêtre de ± 1 s autour du point bas
      (point bas de la pose, dans ± 0,75 s du moment annoté), carré centré sur le milieu
      hanche-genou, côté = 2,2 × longueur du tibia, lu sur le clip 720p, sortie 256².
      `src/depth_judge.py crop` → `data/clips/depth_crop/`, planche de contrôle.
- [x] 1.3 V-JEPA 2 ViT-L sur ces recadrages : moyenne temporelle et jetons spatiaux réduits à une
      grille 4 × 4 (`data/features/vjepa2/vitl-depth/`).
- [x] 1.4 Sonde linéaire (logistique sur le refus, ridge sur `n_depth`).
- [x] 1.5 Sonde attentive sur les jetons (une requête apprise, perte refus + `n_depth`).
- [x] 1.6 Variantes de recadrage (plus serré 1,6 ×, plus large 3,0 ×), si le temps le permet.
- [x] 1.8 Juge de profondeur officiel = moyenne des rangs (juge actuel, sonde attentive s3,
  angle de cuisse) : `juge_profondeur`, 0,781 (athlète) / 0,745 (compétition inconnue) ;
  scores par essai dans `data/predictions/depth_judge__squats_v7.csv`.
- [x] 1.7 Réentraîner les 2 derniers blocs de V-JEPA (`src/depth_finetune.py`), lancé le 12 déc. à 16 h 58.
  Témoins : mêmes 16 images blocs gelés (`-gel`), et sonde s3 sans décor moyen (`-centre`).
  Résultat (CV retransmission, 1 841 essais) : affinage AUC 0,654, figé 0,655, sonde actuelle 0,681.
  **Pas de gain : piste close.** File arrêtée à la main pendant la CV athlète (pli 7/10).

Pronostic : AUC M1 entre 0,75 et 0,80 au mieux. C'est la limite de ce que montrent les images.


### Résultats de la nuit du 9 au 10 déc. (v7 : 1 841 essais, 174 refus profondeur)

M1 = AUC refus profondeur contre essais valides. IC95 par bootstrap sur les athlètes.

| Modèle | M1 par athlète | M1 par retransmission | M3 (Spearman) |
|---|---|---|---|
| Numéro d'essai seul | 0,620 | — | 0,13 |
| Squelette (angle cuisse) | 0,648 | — | 0,16 |
| Juge actuel (`p_nolift`) | 0,702 | 0,691 | 0,22 |
| V-JEPA recadrage athlète, ridge | 0,711 | 0,666 | 0,21 |
| V-JEPA recadrage hanche-genou s2.2, ridge | 0,734 | 0,645 | 0,28 |
| Sonde attentive s3 + `n_depth` | **0,744** | 0,681 | 0,29 |
| Moyenne des rangs juge actuel + sonde attentive s3 | **0,776** | **0,733** | — |

- Sonde attentive s3 contre juge actuel, par athlète : + 0,041 [− 0,013 ; + 0,098]. Pas significatif seule.
- Combinaison juge + sonde attentive contre juge seul : + 0,074 [+ 0,046 ; + 0,101] par athlète,
  + 0,042 [+ 0,014 ; + 0,070] par retransmission. **Significatif** : le recadrage apporte une information que le juge n'a pas.
- Par retransmission, les sondes linéaires sur recadrage chutent (0,60-0,65) : elles apprennent le décor.
  La sonde attentive résiste mieux (0,68).
- Échelle : s3 ≈ s2.2 > s1.6. Le recadrage très serré perd du contexte.
- Recadrages : 90 % des images avec une pose fiable, point bas pose cohérent dans 95 % des essais ; 188 clips sur 2 107 sous 50 %.

### Résultats de la nuit 1.7 (12 déc., bilan du 13 déc.)

M1 par retransmission (compétition inconnue), 1 841 essais, 174 refus. IC95 bootstrap sur les athlètes (2 000 tirages).

| Modèle | M1 retransmission |
|---|---|
| Sonde s3 actuelle (`_ndepth`) | 0,681 |
| 2 blocs réentraînés, 16 images (`-f16-ft2_ndepth`) | 0,654 |
| Témoin gelé, 16 images (`-f16-ft2-gel_ndepth`) | 0,655 |
| Sonde centrée (`-centre_ndepth`) | 0,613 |

- Affinage − gelé : −0,000 [−0,015 ; +0,014]. Affinage − sonde s3 : −0,027 [−0,072 ; +0,020].
- Centrée − sonde s3 : −0,068 [−0,109 ; −0,026], significatif : le décor moyen aide.
- CV athlète de l'affinage interrompue (pli 7/10). **Conclusion : le réentraînement n'aide pas.**

## Étape 2 : vidéo de profil (le vrai usage)

Un juge utile filmera de profil, au téléphone. Il faut un jeu de test de profil avec une vérité connue.

**Décision du 12 déc. : B.** La vérité reste la décision des arbitres (compétitions filmées de
profil). La révision à la main (outil `src.depth_review`) sert de contrôle, jamais de label.

**Premier test (12 déc.), 62 essais de Reno filmés de profil** (55 dans la population, 9 refus
profondeur ; IC95 très larges) :

| Score | M1 |
|---|---|
| Squelette seul (angle de cuisse) | **0,89** [0,80 ; 0,97] |
| Juge actuel, compétition inconnue | 0,76 [0,52 ; 0,96] |
| Sonde attentive s3, compétition inconnue | 0,52 [0,34 ; 0,70] |
| Juge de profondeur officiel (3 scores), compétition inconnue | 0,87 [0,73 ; 0,97] |

De profil, la géométrie du squelette fait l'essentiel ; le modèle appris sur les retransmissions
ne se transfère pas. Sur les 726 essais de Reno (`profil_fixe`), même tendance : squelette 0,72,
sonde 0,66 (compétition inconnue). **Conséquence pour l'étape 2 : partir du squelette, et
n'ajouter V-JEPA que s'il apporte quelque chose de profil.**

- [x] 2.1 Outil de révision à la main : `python -m src.depth_review serve` → http://127.0.0.1:8771
  (serveur `depth-review` dans `../.claude/launch.json`). Trois files dans
  `data/annotations/depth_review_queues.csv` : `profil` (62), `erreurs` (30), `recadrages` (188).
  Révisions : `data/annotations/depth_review.csv` (+ historique `depth_review_log.jsonl`).
- [x] 2.2 **À la main** : file `profil` révisée (62/62, 12 déc.). Avis humain vs refus pour profondeur :
  AUC **0,84** (38 essais avec marge ou refus, 9 refus) ; l'humain voit 8 refus profondeur sur 9, mais
  appelle aussi « refus » 7 essais validés. Clics hanche/genou : AUC **0,78** (51 essais) ; l'écart
  hanche − genou est minuscule (± 0,5 % de la hauteur d'image), à la limite de la précision du clic.
  13 essais revus avant le curseur n'ont pas de marge.
- [x] 2.3 **À la main** : `erreurs` (30) et `recadrages` (188) révisés. Causes des 30 erreurs : angle de
  caméra 8 (dont 7 des 20 refus ratés), vraie erreur du modèle 8, occlusion 6 (dont 5 des 10 fausses
  alarmes : aides qui cachent), pose/recadrage 6 (cadre l'aide), label douteux 1, autre 1. Recadrages
  à `ok_frac` < 0,5 : **172/188 bons** (le critère `ok_frac` signale surtout de fausses alertes),
  8 mauvaise personne, 7 hanche ou genou hors cadre.
  **Saccades du recadrage** (mesurées sur les 2 107 recadrages, `logs/crop_jitter_s3.csv`) :
  - sauts du cadre (> 25 % du côté en une image, souvent vers un aide) : 9 % des essais (Reno 14 %,
    Commonwealth 64 %). Sur ces essais la sonde tombe au hasard : AUC 0,46 contre 0,69 (écart
    +0,24, IC 95 % [+0,08 ; +0,38]) ; juge 0,68 contre 0,75 ;
  - images dupliquées (vidéos 60 i/s dont 1/3 d'images répétées : Druskininkai, Malaga, Malte) :
    pas d'effet visible (AUC 0,76 sur ces essais) ;
  - micro-tremblement (cadre qui suit la pose à 15 i/s, en escalier) : ~0,4 % du côté, pas d'effet net.
  → **recadrage stabilisé** testé le 12 déc. (`--stable`, `*_s3stab`) : pas de gain significatif
  (sonde, CV retransmission 0,682 → 0,705, IC 95 % de l'écart [−0,017 ; +0,065] ; juge 3 voies
  inchangé). La saccade n'est pas le facteur limitant ; le vrai défaut est la pose qui suit un aide
  ou un arbitre (choix de l'athlète dans `pose_features.athlete_track`). Juge officiel inchangé (s3).
  → **choix de l'athlète corrigé** le 12 déc. (`PL_GROUP_FILTER=1`, variante `s3g`, fichiers `__g`) :
  le repère « groupe » ignore les silhouettes coupées au bord. Clics « profil » : 49 → 56/57 bons.
  Sur les 1 841 essais (174 refus), IC 95 % par bootstrap sur les athlètes :
  - squelette (angle de cuisse) 0,648 → **0,672** (+0,025 [+0,008 ; +0,043]) ;
  - juge 3 voies, CV athlète 0,781 → **0,802** (+0,021 [+0,005 ; +0,037]) ;
    CV retransmission 0,745 → 0,749 (+0,004 [−0,012 ; +0,021]) ;
  - sonde seule : CV athlète +0,023 [−0,002 ; +0,049], CV retransmission −0,026 [−0,052 ; −0,001]
    (baisse sur des retransmissions dont les recadrages n'ont pas changé : effet de l'entraînement) ;
  - Reno (726 essais, 89 refus) : juge +0,049 (athlète) et +0,050 (retransmission), IC > 0 ;
  - 165 essais au choix changé : juge 0,62 → 0,85.
  Décision à prendre : faire de `s3g` le juge officiel (demande l'accord de l'utilisateur).
- [ ] 2.4 Trouver des vidéos de profil jugées par des arbitres (compétitions locales, clubs) ou
  en filmer : il faut les lumières de chaque essai. L'outil servira à les saisir.

### À faire à la main (rappels dans l'agenda)

| Quand | Quoi | Durée |
|---|---|---|
| 12 déc., 15 h | Révision `profil` (62 essais) | ~45 min |
| 12 déc., 16 h | Révision `erreurs` (30) puis `recadrages` (50 suffisent) | ~45 min |
| 13 déc., 8 h 30 | Lire le bilan de la nuit (écrit à 7 h 15 dans JOURNAL.md par une tâche planifiée) | 15 min |

## À ne plus faire (bilan du 9 déc.)

- VLM comme juges (zero-shot ou LoRA).
- Ajouter des retransmissions par défaut (sauf vues de profil ou beaucoup de refus pour profondeur).
- Micro-réglages de la sonde globale (C, mean+max, pad0, diving48, bone_check).
- Présenter « AUC 0,82 » comme résultat principal.

## Rangement (à faire en journée, pas la nuit)

- [x] Commit du code non versionné (12 déc., `c4c344c`).
- Une seule table d'essais + manifeste des versions ; un seul script d'évaluation.
- [x] `queue_reno.sh`, son `caffeinate` et `agy_backfill` arrêtés le 12 déc. (accord de l'utilisateur).
  Reste 28 clips de `c3miZsS-l68` sans moments agy.
- [x] DONNEES.md : volume disque corrigé (`data/raw/` = 60 Go).

## Exécution

- Nuit du 9 au 10 déc. : `scripts/nuit_profondeur.sh` attend la fin de v6 et de v7 (autre session),
  puis enchaîne 1.1 → 1.6 jusqu'à 7 h. Journal `logs/nuit_profondeur.log`.
- Nuit du 12 au 13 déc. : `scripts/nuit_profondeur_17.sh` (lancé à 12 h 40, démarre à 22 h) :
  cache des jetons → sonde centrée → ft2 par retransmission → témoin gelé → ft2 par athlète.
  Arrêt à 7 h. Journal `logs/nuit_profondeur_17.log`. Bilan automatique à 7 h 15 (tâche planifiée
  `pl-judge-bilan-nuit-17`).
