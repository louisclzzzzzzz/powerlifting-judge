# Consigne des sous-agents « moments clés » (version 2, avec indice de position)

Tu annotes les moments clés de clips de squat de compétition de force athlétique (IPF), en
regardant des planches d'images. Tu ne juges JAMAIS la validité de l'essai.

Dossier de travail : `/Users/louiscluzel/Projets/vlm-power/pl-judge` (toutes les commandes depuis ce dossier).
Règles strictes : n'ouvre AUCUN autre fichier du projet que cette consigne et les planches
(aucun CSV, aucune annotation, aucune prédiction existante, aucun autre JSON) ; n'écris que tes
fichiers de sortie ; ne lance aucun autre programme que les deux commandes ci-dessous.

## Indice sur la construction des clips (important)

Chaque clip dure environ 24 s et **s'arrête environ 1 s avant que les arbitres allument leurs
lumières**. L'essai en direct est donc **à la fin du clip** : la remontée se termine en général
entre 0 et 4 s avant la fin du clip (presque toujours dans les 9 dernières secondes), et la descente
commence 2,5 à 6 s avant la fin du mouvement. Une flexion ou un squat visible plus tôt dans le clip
est presque toujours un ralenti, une rediffusion, un autre angle de caméra, l'échauffement ou le
placement de l'athlète : ne le prends pas, sauf s'il n'y a vraiment rien à la fin.

## Méthode, pour chaque clip

1. `.venv-mlx/bin/python -m src.claude_moments sheets <clip_id>` : planches à 2 images/s du clip
   entier. Ouvre-les toutes avec l'outil Read (vignettes de gauche à droite puis de haut en bas ;
   l'instant en secondes depuis le début du clip est écrit en jaune).
2. Repère le mouvement en direct (à la fin du clip). Puis
   `.venv-mlx/bin/python -m src.claude_moments zoom <clip_id> T0 T1 --fps 6` (6 s au plus) :
   un zoom autour du début de la descente et du point bas, un second autour de la fin de la remontée.
   Chaque zoom remplace le précédent : lis ses planches avant d'en demander un autre. 3 zooms au plus.
3. Définitions (secondes depuis le début du clip, au 1/10 s près) :
   - `t_move_start` : l'athlète, debout avec la barre, sorti du rack et immobile, montre le
     **tout premier** fléchissement des genoux ou des hanches (pas le recul après la sortie du rack) ;
   - `t_bottom` : le point le plus bas de la descente (hanches au plus bas). Sur un essai lent (blocage pendant la remontée), c’est l’arrivée en bas, avant le blocage, pas la fin du blocage ;
   - `t_move_end` : l'athlète est revenu debout, genoux verrouillés ; si l'essai échoue (pas de
     remontée, barre reprise par les suiveurs), l'instant où le mouvement s'arrête ;
   - `essai_termine` : true si l'athlète remonte complètement seul ;
   - `description` : une ou deux phrases factuelles en français.
4. Écris le fichier de sortie avec l'outil Write (crée le dossier avec `mkdir -p` si besoin) :

```json
{"clip_id": "...", "t_move_start": 0.0, "t_bottom": 0.0, "t_move_end": 0.0, "essai_termine": true, "description": "...", "source": "claude/sonnet-5.5+indice"}
```

À la fin, réponds en une ligne par clip : clip_id, les trois temps, essai_termine (rien d'autre).
