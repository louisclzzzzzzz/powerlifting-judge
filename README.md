# PL-Judge : juger un essai de force athlétique à partir de la vidéo

**Une même chaîne de vision pour le squat, le développé couché et le soulevé de terre.**
À partir de la vidéo de retransmission d'une compétition, le modèle estime si un essai sera
**validé** ou **refusé** par les arbitres, et sur quelle mesure du geste il s'appuie.

<table>
  <tr>
    <td align="center"><b>Squat</b></td>
    <td align="center"><b>Développé couché</b></td>
    <td align="center"><b>Soulevé de terre</b></td>
  </tr>
  <tr>
    <td><img src="docs/media/squat.gif" width="100%" alt="Squat : squelette de l'athlète et profondeur suivie en direct"></td>
    <td><img src="docs/media/bench.gif" width="100%" alt="Développé couché : squelette et hauteur de barre"></td>
    <td><img src="docs/media/deadlift.gif" width="100%" alt="Soulevé de terre : squelette et hauteur de barre"></td>
  </tr>
</table>

*Même athlète, même compétition (Mondial Masters IPF 2026). En orange : l'athlète choisie
automatiquement parmi les pareurs et les arbitres (en gris). En dessous : le signal suivi
(hanche au squat, barre au couché et au soulevé de terre) et les moments clés trouvés sans
annotation.*

📄 **Rapport exécutif (6 pages, PDF) : [docs/rapport/rapport.pdf](docs/rapport/rapport.pdf)**

---

## En bref

| 43 vidéos | 4 436 essais | 9 compétitions | AUC 0,83 – 0,87 | AUC 0,78 |
|:---:|:---:|:---:|:---:|:---:|
| 155 h de retransmissions | jugés par les arbitres | internationales | athlète jamais vue | compétition jamais vue |

- **Vérité terrain** : les décisions réelles des arbitres, lues dans l'image et recoupées avec
  les résultats officiels. Aucun label n'est annoté à la main.
- **Méthode** : squelette 2D de l'athlète → géométrie du geste + contexte de l'essai +
  représentation vidéo apprise (V-JEPA 2) → fusion.
- **Message principal** : la chaîne fonctionne de la même façon sur les trois mouvements
  (AUC 0,78 sur une compétition jamais vue, pour chacun). **La géométrie du squelette se
  transfère d'une compétition à l'autre ; l'apparence apprise, non** : elle retient le décor.
- **Référence humaine** : un arbitre seul reste nettement meilleur (précision équilibrée 0,88 à
  0,95, contre 0,73 à 0,78 pour le modèle).

## Le problème

En force athlétique (règlement IPF), chaque essai est jugé par **trois arbitres** : lumière
blanche (valide) ou rouge (refus), avec un carton qui donne le motif (profondeur insuffisante au
squat, bras non verrouillés au couché, genoux non verrouillés au soulevé de terre…). Deux
lumières rouges suffisent à refuser.

Juger automatiquement est difficile :

- **Les vidéos ne sont pas faites pour juger** : caméras de face ou en oblique, changements de
  plan, et des pareurs qui masquent souvent la hanche et le genou.
- **Les refus sont rares** (17 à 21 % des essais) : on rapporte l'AUC et la précision
  équilibrée, jamais la précision brute.
- **Une athlète fait plusieurs essais** : la validation croisée se fait par athlète ou par
  compétition, jamais par clip, pour qu'un modèle ne puisse pas reconnaître la personne.

## Les données : la vérité vient des arbitres

![Lecture de la vérité terrain](docs/media/verite_terrain.png)

La décision de chaque essai est lue **dans l'image** : couleur des trois lumières et du carton,
ligne de l'athlète dans le tableau des scores (OCR). Elle est ensuite appariée au résultat
officiel de [OpenPowerlifting](https://www.openpowerlifting.org/) (même athlète, même essai, même
charge). Les lumières lues concordent avec le résultat officiel dans 96 % (squat) à 99 % (couché,
soulevé de terre) des essais. Les désaccords (décisions inversées par le jury, lectures
douteuses) sont écartés de l'apprentissage.

| | Squat | Développé couché | Soulevé de terre |
|---|:---:|:---:|:---:|
| Essais (dont refus) | 2 107 (440) | 1 169 (210) | 1 160 (192) |
| Athlètes | 675 | 383 | 381 |
| Compétitions | 9 | 7 | 7 |
| Part de refus | 21 % | 18 % | 17 % |

Compétitions : championnats du monde IPF (Chemnitz 2025, Druskininkai 2026, Masters Reno 2026,
juniors Malte 2024), championnats d'Europe (2023 à 2026) et Commonwealth 2026. Comme pour les
grands jeux de données vidéo publics, **seules les annotations sont versionnées** (URL
YouTube, instants, labels) : `data/annotations/`.

## La méthode : une chaîne commune aux trois mouvements

![La chaîne de traitement](docs/media/chaine.png)

1. **Détection et pose** : YOLOX trouve toutes les personnes, RTMPose place 17 points du corps.
2. **Choix de l'athlète** par programmation dynamique (Viterbi) : un score « porte la barre » à
   chaque image (debout sous la barre, allongée, bras tendus au centre), plus un coût de
   continuité d'une image à l'autre. Les pareurs, arbitres et chargeurs sont écartés.
3. **Séries temporelles** (mouvement de caméra compensé) : moments clés (début, point bas ou
   verrouillage, fin) et environ 25 variables calquées sur le règlement.
4. **Trois sources d'information** :
   - **géométrie** : profondeur, angles, vitesses, arrêts, pieds, suiveurs → arbres boostés ;
   - **contexte** : numéro d'essai, charge, saut de charge, échec précédent ;
   - **apparence** : le segment du mouvement, recadré, passe dans **V-JEPA 2** ViT-L (Meta),
     figé, puis une sonde logistique.
5. **Fusion** par moyenne des rangs → probabilité de refus.

Les modèles pré-entraînés (YOLOX, RTMPose, V-JEPA 2) ne sont **pas réentraînés** : seules des
têtes légères apprennent sur nos 4 436 essais. Entre les trois mouvements, seuls changent la
règle « qui est l'athlète » et la liste des variables.

**Protocole.** Deux validations croisées : *athlète inconnue* (10 plis groupés par athlète) et
*compétition inconnue* (une compétition laissée de côté à chaque tour : autres caméras, autre
habillage graphique). Intervalles de confiance à 95 % par rééchantillonnage des athlètes.

## Résultats

![AUC par mouvement et par modèle](docs/media/resultats.png)

| AUC | Squat<br>athlète | Squat<br>compét. | Couché<br>athlète | Couché<br>compét. | Soulevé<br>athlète | Soulevé<br>compét. |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Contexte seul (n° d'essai, charge) | 0,68 | 0,68 | 0,80 | 0,80 | 0,78 | 0,78 |
| Squelette + contexte | 0,77 | 0,73 | 0,85 | **0,80** | 0,83 | **0,84** |
| V-JEPA 2 + sonde | 0,81 | 0,72 | 0,81 | 0,63 | 0,78 | 0,62 |
| **Fusion (juge complet)** | **0,83** | **0,78** | **0,87** | 0,78 | **0,85** | 0,78 |
| Meilleure précision équilibrée | 0,73 | | 0,77 | | 0,78 | |
| *Un arbitre seul (référence)* | *0,88* | | *0,95* | | *0,95* | |

Largeur typique des intervalles de confiance : ± 0,03.

**Ce qu'il faut retenir**

1. **Une méthode, trois mouvements, un même niveau** : 0,83 à 0,87 sur des athlètes inconnues,
   et 0,78 pour chacun des trois mouvements sur une compétition jamais vue.
2. **La géométrie se transfère, l'apparence non** : V-JEPA 2 chute de 0,78 – 0,81 à
   0,62 – 0,72 quand la compétition change ; il apprend le décor plus que le geste. Le squelette
   garde son niveau : au soulevé de terre, il ajoute +0,06 d'AUC au contexte même sur une
   compétition inconnue (IC 95 % [+0,04 ; +0,09]).
3. **Les variables parlent le langage des arbitres** : au soulevé de terre, l'angle du genou au
   sommet signale les refus pour verrouillage ; au couché, l'angle du coude en fin de poussée est
   la meilleure variable seule (AUC 0,76) ; au squat filmé de profil, la profondeur mesurée sépare
   les refus pour profondeur des essais valides (AUC 0,88 à 0,92, contre 0,61 de face).
4. **L'humain reste loin devant** : les fautes fines (pause au couché, profondeur limite) se
   jouent à quelques centimètres et dixièmes de seconde.

<p align="center">
  <img src="docs/media/refus_profondeur.gif" width="480" alt="Refus pour profondeur, vu de profil">
</p>

*Squat refusé pour profondeur (badge « NOT DEEP ENOUGH »), vu de profil. La courbe montre la
hauteur de la hanche au-dessus du genou : au point bas, elle reste au-dessus de la ligne
« hanche = genou ». C'est exactement le critère du règlement.*

## Pistes testées et écartées

| Piste | Résultat | Décision |
|---|---|---|
| Grand modèle vision-langage en juge direct (Qwen 35B, Claude Sonnet), sans exemple | Au niveau du hasard (AUC 0,56 ; 1 refus retrouvé sur 15) : valide presque tout | Écarté comme juge ; gardé pour *localiser* les moments clés |
| Même modèle affiné sur nos données (LoRA, Qwen 9B) | AUC 0,48 – 0,50 : aucun signal appris | Écarté |
| Réentraîner les derniers blocs de V-JEPA 2 | Aucun gain sur compétition inconnue (écart 0,000, IC [−0,015 ; +0,014]) | Écarté : modèle laissé figé |
| Zoom serré hanche-genou pour la profondeur au squat | Refus pour profondeur : AUC 0,70 → 0,78 (athlète inconnue), 0,69 → 0,745 (compétition inconnue) | Gardé comme module spécialisé |
| Ajouter des retransmissions filmées de face | Plateau après une dizaine de sessions ; n'aide pas la profondeur | Priorité aux vues de profil |
| Stabiliser le recadrage ; corriger le choix de l'athlète | Recadrage : non significatif. Choix de l'athlète : +0,02 d'AUC, significatif | Choix corrigé retenu |

## Limites et suite

- Une compétition domine (Reno 2026 : deux tiers des essais au couché et au soulevé de terre).
- Les moments clés sont automatiques, non vérifiés essai par essai (cycle trouvé dans 81 – 82 %
  des clips au couché et au soulevé de terre ; au squat, pré-localisés par un modèle
  vision-langage et contrôlés sur 30 clips).
- Le carton « jaune » regroupe des fautes différentes (pause, pieds, signal) : pas de juge par
  motif possible pour l'instant.

**Prochaine étape** : un jeu de test **filmé de profil et jugé par de vrais arbitres**
(compétitions de club), pour mesurer le juge dans son usage réel. Questions de recherche
ouvertes : généralisation entre domaines (forcer les représentations vidéo vers la géométrie
plutôt que le décor), apprentissage à partir de juges en désaccord (cible graduée de 0 à 3
arbitres), mesure fine du geste (pose 3D monoculaire), décision explicable reliée au règlement.

## Organisation du dépôt

| Chemin | Contenu |
|---|---|
| `src/` | Pipeline (téléchargement, lecture des verdicts, OCR, alignement OPL, clips) et modèles (pose, variables, V-JEPA 2, évaluation) |
| `configs/` | Calibrations par retransmission (panneau des lumières, bandeau, tableau des scores) et règlement carton → motif |
| `data/annotations/` | Jeux de données : `squats_v7.csv`, `bench_v1.csv`, `deadlift_v1.csv` (URL + instants + labels) |
| `data/predictions/` | Prédictions hors pli et résumés de tous les modèles |
| `scripts/` | Files de calcul et analyses ponctuelles |
| `docs/rapport/` | Rapport exécutif (LaTeX + PDF) et script des figures |
| [PIPELINE.md](PIPELINE.md) | Construction du jeu de données, commandes étape par étape |
| [REPORT.md](REPORT.md) | Rapport technique détaillé, cas d'échec, résultats par mouvement |
| [DONNEES.md](DONNEES.md) | Photographie des données et des chiffres clés |
| [PLAN_PROFONDEUR.md](PLAN_PROFONDEUR.md) | Feuille de route du juge de profondeur |
| [JOURNAL.md](JOURNAL.md) | Journal de bord daté de toutes les expériences |

**Reproduire.** Deux environnements Python : `.venv` (pipeline de données, `requirements.txt`)
et `.venv-mlx` (modèles : PyTorch, rtmlib, ONNX Runtime/CoreML). Les vidéos ne sont pas fournies :
elles se retéléchargent depuis les URL des annotations (`src/download.py`). Tout tourne sur un
seul ordinateur portable Apple Silicon (environ 1,5 s par clip pour V-JEPA 2).

```bash
# bench ou deadlift : variables du squelette, puis évaluation (CV athlète et compétition)
.venv-mlx/bin/python -m src.lift_features features --lift bench
.venv-mlx/bin/python -m src.lift_features evaluate --lift bench
# squat avec le même protocole
.venv-mlx/bin/python scripts/rapport_squat_meme_protocole.py
# figures du rapport et animations du README
.venv-mlx/bin/python docs/rapport/make_figures_rapport.py
.venv-mlx/bin/python docs/make_readme_media.py
```

## Sources et crédits

- Vidéos : retransmissions publiques sur YouTube des compétitions de l'IPF, de l'EPF et du
  Commonwealth. Les animations et images de ce dépôt sont de courts extraits basse définition,
  à des fins d'illustration scientifique (Mondial Masters IPF 2026, Reno :
  [IzxiCh9mlXI](https://www.youtube.com/watch?v=IzxiCh9mlXI),
  [9ukzMorOT9g](https://www.youtube.com/watch?v=9ukzMorOT9g)).
- Résultats officiels : [OpenPowerlifting](https://www.openpowerlifting.org/), lu à un commit épinglé.
- Règlement : règlement technique IPF 2025.
- Modèles : [YOLOX et RTMPose](https://github.com/Tau-J/rtmlib) (via rtmlib),
  [V-JEPA 2](https://github.com/facebookresearch/vjepa2) (Meta).

Auteur : Louis Cluzel.
