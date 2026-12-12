#!/bin/bash
# Après scripts/queue_reno.sh : jeu v2 (v1 + nouvelles sessions de Reno) et réévaluation.
# N'écrase rien de la v1 : squats_v2.csv, pose_features__squats_v2.csv, *__squats_v2*.
# Ne calcule que les clips manquants (recadrage, pose, embeddings déjà faits sont réutilisés).
# Journal : logs/reno_post.log
cd "$(dirname "$0")/.." || exit 1
LOG=logs/reno_post.log
PY=.venv-mlx/bin/python
D=squats_v2.csv
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
note "attente de logs/queue_reno.done"
while [ ! -f logs/queue_reno.done ]; do sleep 120; done
# une autre file lourde (fuite) peut encore tourner : on attend qu'elle finisse
while pgrep -f "leak_queue.sh" > /dev/null; do sleep 60; done

.venv/bin/python -m src.merge_dataset --out $D < /dev/null > logs/merge_v2.log 2>&1 \
  && note "OK fusion : $(head -1 logs/merge_v2.log)" || { note "FAIL fusion"; exit 1; }

note "recadrage des nouveaux clips"
for k in 0 1 2 3 4 5; do
  $PY -m src.vjepa_crop --dataset $D --shard $k/6 --threads 2 < /dev/null > logs/crop_v2_shard_$k.log 2>&1 &
done
wait
note "pose des nouveaux clips"
for k in 0 1 2 3; do
  $PY -m src.pose_extract --dataset $D --shard $k/4 --threads 4 < /dev/null > logs/pose_v2_shard_$k.log 2>&1 &
done
wait
$PY -m src.pose_features features --dataset $D < /dev/null > logs/pose_features_v2.log 2>&1 \
  && note "OK variables squelette v2" || note "FAIL variables squelette v2"

for pad in 1 0; do
  $PY -m src.vjepa_probe --dataset $D --variant crop --pad-after $pad extract --model vitl < /dev/null \
    > logs/vjepa_extract_v2_crop_pad$pad.log 2>&1 && note "OK extract crop pad$pad" || { note "FAIL extract crop pad$pad"; continue; }
  for cv in athlete broadcast; do
    $PY -m src.vjepa_probe --dataset $D --variant crop --pad-after $pad probe --model vitl --cv $cv < /dev/null \
      > logs/vjepa_probe_v2_crop_pad${pad}_$cv.log 2>&1 && note "OK probe v2 crop pad$pad cv=$cv" || note "FAIL probe v2 crop pad$pad cv=$cv"
  done
done
for vj in vitl-crop vitl-crop-pad0; do
  $PY -m src.judge --dataset $D evaluate --vjepa $vj < /dev/null > logs/judge_v2_$vj.log 2>&1 \
    && note "OK juge v2 $vj" || note "FAIL juge v2 $vj"
done
note "reno post done"
touch logs/reno_post.done
