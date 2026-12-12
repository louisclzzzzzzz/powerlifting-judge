#!/bin/bash
# Tests sur le jeu multi-vidéos squats_v1.csv.
# Phase 1 (tout de suite, 307 clips Chemnitz + Druskininkai) :
#   1. V-JEPA 2 (vitl, vitl-diving48) gelé + sonde linéaire, CV par athlète et par retransmission ;
#   2. LoRA Qwen3.5-9B réponse courte, fold 0 (train + eval).
# Phase 2 (quand agy_backfill a fini : Reno et les autres vidéos ont leurs moments) :
#   fusion → V-JEPA sur le jeu complet (dont leave-one-broadcast-out avec le profil Reno).
cd "$(dirname "$0")/.." || exit 1
LOG=logs/test_queue.log
PY=.venv-mlx/bin/python
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

vjepa() {  # $1 = suffixe de log
  for m in vitl vitl-diving48; do
    note "V-JEPA extract $m"
    $PY -m src.vjepa_probe --dataset squats_v1.csv extract --model $m < /dev/null > "logs/vjepa_extract_${m}_$1.log" 2>&1 \
      || { note "FAIL extract $m"; continue; }
    for cv in athlete broadcast; do
      $PY -m src.vjepa_probe --dataset squats_v1.csv probe --model $m --cv $cv < /dev/null \
        > "logs/vjepa_probe_${m}_${cv}_$1.log" 2>&1 && note "OK probe $m cv=$cv" || note "FAIL probe $m cv=$cv"
    done
  done
}

note "phase 1 start"
vjepa p1
note "LoRA v1_short fold 0 train"
$PY -m src.vlm_lora train --fold 0 --work v1_short --tag lora_v1_short < /dev/null > logs/lora_v1_short_train_fold0.log 2>&1 \
  && note "OK train fold0" || note "FAIL train fold0"
$PY -m src.vlm_lora eval --fold 0 --work v1_short --tag lora_v1_short --max-tokens 60 < /dev/null \
  > logs/lora_v1_short_eval_fold0.log 2>&1 && note "OK eval fold0" || note "FAIL eval fold0"
note "phase 1 done"

note "phase 2 : attente de logs/agy_backfill.done"
while [ ! -f logs/agy_backfill.done ]; do sleep 300; done
.venv/bin/python -m src.merge_dataset < /dev/null >> "$LOG" 2>&1
vjepa p2
note "phase 2 done"
