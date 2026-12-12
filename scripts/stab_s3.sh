#!/bin/bash
# 12 déc. 2026, après-midi : recadrage stabilisé s3 (cadre fixe par plan, sans saut vers les aides),
# puis extraction V-JEPA, sonde attentive et évaluation, pour comparer à s3 sur les mêmes essais.
# Ne touche pas aux dossiers s3 (la file de nuit les utilise) : tout va dans *_s3stab.
# Arrêt de sécurité à 21 h 50 pour laisser la machine à scripts/nuit_profondeur_17.sh (22 h).
# Lancement : nohup caffeinate -i bash scripts/stab_s3.sh > logs/stab_s3.out 2>&1 &
cd "$(dirname "$0")/.." || exit 1
LOG=logs/stab_s3.log
PY="nice -n 10 .venv-mlx/bin/python"
DEADLINE=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-12 21:50" +%s)
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

run() {
  local name=$1; shift
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then note "SAUTÉ $name (21 h 50 passées)"; return 1; fi
  note "début $name"
  "$@" < /dev/null > "logs/stab_s3_$name.log" 2>&1 &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
      pkill -TERM -P "$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
      note "STOP $name (21 h 50)"; return 1
    fi
    sleep 15
  done
  if wait "$pid"; then note "OK $name"; else note "FAIL $name (voir logs/stab_s3_$name.log)"; return 1; fi
}

J="-m src.depth_judge --dataset squats_v7.csv --scale 3 --stable"
note "début"
run crop bash -c "for k in 0 1 2 3; do $PY $J crop --shard \$k/4 --threads 3 & done; wait" \
  && run sheet $PY $J sheet \
  && run extract $PY $J extract \
  && run attn $PY $J attn \
  && run eval $PY $J eval
note "fin"
touch logs/stab_s3.done
