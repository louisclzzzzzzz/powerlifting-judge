#!/bin/bash
# Test « recadrage sur l'athlète » : recadrage (6 processus CPU) puis V-JEPA vitl + sondes + calibrage.
cd "$(dirname "$0")/.." || exit 1
LOG=logs/crop_queue.log
PY=.venv-mlx/bin/python
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
note "recadrage : début"
for k in 0 1 2 3 4 5; do
  $PY -m src.vjepa_crop --shard $k/6 --threads 2 < /dev/null > logs/crop_shard_$k.log 2>&1 &
done
wait
note "recadrage : $(ls data/clips/vlm_inputs_crop/*.mp4 | wc -l | tr -d ' ') vidéos"
$PY -m src.vjepa_probe --dataset squats_v1.csv --variant crop extract --model vitl < /dev/null > logs/vjepa_extract_vitl_crop.log 2>&1 \
  && note "OK extract vitl-crop" || { note "FAIL extract vitl-crop"; exit 1; }
for cv in athlete broadcast; do
  $PY -m src.vjepa_probe --dataset squats_v1.csv --variant crop probe --model vitl --cv $cv < /dev/null \
    > logs/vjepa_probe_vitl_crop_$cv.log 2>&1 && note "OK probe vitl-crop cv=$cv" || note "FAIL probe vitl-crop cv=$cv"
done
$PY -m src.vjepa_calib --model vitl --variant=-crop --features mean --C 1.0 --seeds 10 < /dev/null \
  > logs/vjepa_calib_vitl_crop.log 2>&1 && note "OK calib vitl-crop" || note "FAIL calib vitl-crop"
note "crop queue done"
