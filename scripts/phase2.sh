#!/bin/bash
# Phase 2 : quand agy_backfill a fini, fusion de toutes les vidéos (squats_v1.csv) puis
# V-JEPA 2 (vitl, vitl-diving48) + sonde linéaire, CV par athlète et par retransmission.
cd "$(dirname "$0")/.." || exit 1
LOG=logs/test_queue.log
PY=.venv-mlx/bin/python
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

note "phase 2 : attente de logs/agy_backfill.done"
while [ ! -f logs/agy_backfill.done ]; do sleep 60; done
note "agy_backfill : $(cat logs/agy_backfill.done)"
.venv/bin/python -m src.merge_dataset < /dev/null > logs/merge_v1_p2.log 2>&1 && note "OK merge" || { note "FAIL merge"; exit 1; }
for m in vitl vitl-diving48; do
  note "V-JEPA extract $m"
  $PY -m src.vjepa_probe --dataset squats_v1.csv extract --model $m < /dev/null > "logs/vjepa_extract_${m}_p2.log" 2>&1 \
    || { note "FAIL extract $m"; continue; }
  for cv in athlete broadcast; do
    $PY -m src.vjepa_probe --dataset squats_v1.csv probe --model $m --cv $cv < /dev/null \
      > "logs/vjepa_probe_${m}_${cv}_p2.log" 2>&1 && note "OK probe $m cv=$cv" || note "FAIL probe $m cv=$cv"
  done
done
note "phase 2 done"
