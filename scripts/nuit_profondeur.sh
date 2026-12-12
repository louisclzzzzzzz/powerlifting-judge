#!/bin/bash
# Nuit du 9 au 10 déc. 2026 : étape 1 de PLAN_PROFONDEUR.md (juge de profondeur), jusqu'à 7 h.
# Attend la fin des files v6 et v7 (autre session), puis enchaîne les tâches sans intervention.
# Chaque tâche est arrêtée à 7 h ; une tâche ratée n'arrête pas la suite.
# Lancement : nohup caffeinate -i bash scripts/nuit_profondeur.sh > logs/nuit_profondeur.out 2>&1 &
# Journal : logs/nuit_profondeur.log (+ un journal par tâche) ; fin : logs/nuit_profondeur.done
cd "$(dirname "$0")/.." || exit 1
LOG=logs/nuit_profondeur.log
PY="nice -n 10 .venv-mlx/bin/python"
DEADLINE=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-10 07:00" +%s)
FALLBACK=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-10 03:30" +%s)
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

# run <nom> <commande…> : lance la tâche, l'arrête à 7 h, note OK / FAIL / STOP
run() {
  local name=$1; shift
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then note "SAUTÉ $name (7 h passées)"; return 1; fi
  note "début $name"
  "$@" < /dev/null > "logs/nuit_profondeur_$name.log" 2>&1 &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
      pkill -TERM -P "$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
      note "STOP $name (7 h)"; return 1
    fi
    sleep 20
  done
  if wait "$pid"; then note "OK $name"; else note "FAIL $name (voir logs/nuit_profondeur_$name.log)"; return 1; fi
}

HEAVY="src.vjepa_probe|src.pose_extract|src.vjepa_crop|src.vlm_lora|src.judge|src.fusion_nested|src.vjepa_calib|src.pose_features|scripts/error_analysis"

note "attente de la fin de v6 et v7 (logs/v6.done, logs/v7.done)"
while [ ! -f logs/v7.done ]; do
  if [ "$(date +%s)" -ge "$FALLBACK" ] && [ -f logs/v6.done ] && ! pgrep -f "$HEAVY" > /dev/null; then
    note "v7 pas finie à 3 h 30 mais rien ne tourne : on part sur v6"; break
  fi
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then note "7 h atteintes sans démarrer"; touch logs/nuit_profondeur.done; exit 0; fi
  sleep 60
done
while pgrep -f "$HEAVY" > /dev/null; do
  note "un calcul lourd tourne encore, attente 2 min"; sleep 120
done
if [ -f logs/v7.done ]; then D=squats_v7.csv; else D=squats_v6.csv; fi
note "début, jeu $D"
J="-m src.depth_judge --dataset $D"

# 1.1 évaluation de référence
run eval_base $PY $J eval

for S in 2.2 3 1.6; do
  # 1.2 recadrage (4 processus, pose déjà extraite)
  run crop_s$S bash -c "for k in 0 1 2 3; do $PY $J --scale $S crop --shard \$k/4 --threads 3 & done; wait"
  run sheet_s$S $PY $J --scale $S sheet
  # 1.3 V-JEPA
  run extract_s$S $PY $J --scale $S extract
  # 1.4 sondes linéaires (l'évaluation reprend toutes les variantes disponibles)
  run eval_s$S $PY $J eval
  # 1.5 sonde attentive : d'abord sur le recadrage de référence
  if [ "$S" = "2.2" ]; then
    run attn_s$S $PY $J --scale $S attn
    run eval_attn_s$S $PY $J eval
  fi
done
# s'il reste du temps : sonde attentive sur le recadrage large
run attn_s3 $PY $J --scale 3 attn
run eval_final $PY $J eval

note "nuit terminée"
touch logs/nuit_profondeur.done
