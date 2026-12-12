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
- [ ] 1.7 Réentraîner les 2 derniers blocs de V-JEPA (`src/depth_finetune.py`), nuit du 12 au 13 déc.
  Témoins : mêmes 16 images blocs gelés (`-gel`), et sonde s3 sans décor moyen (`-centre`).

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
- [ ] 2.2 **À la main** : réviser la file `profil` (ça passe avec marge limite / normale / très large, ou refus, ou invisible ; point bas, hanche, genou). Mesure ensuite :
  accord avis humain / arbitres, et hanche sous genou d'après les clics / arbitres.
- [ ] 2.3 **À la main** : réviser `erreurs` (cause) et `recadrages` (qualité) → analyse d'erreurs (point 5).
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
