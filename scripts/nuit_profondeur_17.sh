#!/bin/bash
# Nuit du 12 au 13 déc. 2026 : étape 1.7 de PLAN_PROFONDEUR.md (mieux tenir sur une compétition inconnue).
# Démarre à 22 h, enchaîne les tâches sans intervention, arrête tout à 7 h. Une tâche ratée n'arrête pas la suite.
# Lancement : nohup caffeinate -i bash scripts/nuit_profondeur_17.sh > logs/nuit_profondeur_17.out 2>&1 &
# Journal : logs/nuit_profondeur_17.log (+ un journal par tâche) ; fin : logs/nuit_profondeur_17.done
cd "$(dirname "$0")/.." || exit 1
LOG=logs/nuit_profondeur_17.log
PY="nice -n 10 .venv-mlx/bin/python"
START=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-12 16:25" +%s)   # avancé de 22 h à 16 h 25 à la demande (12 déc.)
DEADLINE=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-13 07:00" +%s)
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

# run <nom> <commande…> : lance la tâche, l'arrête à 7 h, note OK / FAIL / STOP
run() {
  local name=$1; shift
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then note "SAUTÉ $name (7 h passées)"; return 1; fi
  note "début $name"
  "$@" < /dev/null > "logs/nuit_profondeur_17_$name.log" 2>&1 &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
      pkill -TERM -P "$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
      note "STOP $name (7 h)"; return 1
    fi
    sleep 20
  done
  if wait "$pid"; then note "OK $name"; else note "FAIL $name (voir logs/nuit_profondeur_17_$name.log)"; return 1; fi
}

HEAVY="src.vjepa_probe|src.pose_extract|src.vjepa_crop|src.vlm_lora|src.judge |src.fusion_nested|src.vjepa_calib|src.pose_features|scripts/error_analysis"

note "attente de 22 h"
while [ "$(date +%s)" -lt "$START" ]; do sleep 60; done
while pgrep -f "$HEAVY" > /dev/null; do
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then note "7 h atteintes sans démarrer"; touch logs/nuit_profondeur_17.done; exit 0; fi
  note "un calcul lourd d'une autre session tourne, attente 2 min"; sleep 120
done
D=squats_v7.csv
note "début, jeu $D"
J="-m src.depth_judge --dataset $D"
F="-m src.depth_finetune --dataset $D --blocks 2"

# jetons d'entrée des 2 derniers blocs (16 images, recadrage s3) : ~7 min, ~8,5 Go
run cache $PY $F cache
# variante rapide : sonde attentive s3 sans le décor moyen de chaque retransmission (~10 min)
run attn_centre $PY $J --scale 3 attn --center
run eval_centre $PY $J eval
# 1.7 : 2 derniers blocs réentraînés, validation par retransmission (~2 h 30)
run ft2_broadcast $PY $F train --epochs 6 --cv broadcast
run eval_ft2 $PY $J eval
# témoin équitable : même tête, mêmes 16 images, blocs gelés (~1 h 30)
run gel_broadcast $PY $F train --epochs 6 --cv broadcast --freeze
run eval_gel $PY $J eval
# s'il reste du temps : réentraînement validé par athlète (~2 h 45 ; arrêté à 7 h sinon)
run ft2_athlete $PY $F train --epochs 6 --cv athlete
run eval_final $PY $J eval

note "nuit terminée"
touch logs/nuit_profondeur_17.done
