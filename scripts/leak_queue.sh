#!/bin/bash
# Test de fuite : V-JEPA vitl (plein cadre et recadré) sans la seconde qui suit la fin du mouvement.
cd "$(dirname "$0")/.." || exit 1
LOG=logs/leak_queue.log
PY=.venv-mlx/bin/python
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
for v in "" crop; do
  tag=${v:-plein}
  note "extract vitl $tag pad0"
  $PY -m src.vjepa_probe --dataset squats_v1.csv --variant "$v" --pad-after 0 extract --model vitl < /dev/null \
    > "logs/vjepa_extract_vitl_${tag}_pad0.log" 2>&1 || { note "FAIL extract $tag"; continue; }
  for cv in athlete broadcast; do
    $PY -m src.vjepa_probe --dataset squats_v1.csv --variant "$v" --pad-after 0 probe --model vitl --cv $cv < /dev/null \
      > "logs/vjepa_probe_vitl_${tag}_pad0_$cv.log" 2>&1 && note "OK probe $tag pad0 cv=$cv" || note "FAIL probe $tag pad0 cv=$cv"
  done
done
note "leak queue done"
