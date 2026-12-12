#!/bin/bash
# Jeu v4 = v3 + Malaga 2025 (110 essais, moments par Claude Sonnet 5.5). Demandé pour 13 h le 9 déc. 2026.
# squats_v4.csv est déjà fusionné (09:2x) : ce script ne refait PAS la fusion.
# Ne calcule que les clips manquants (recadrage, pose, embeddings de la v3 réutilisés).
# Sorties suffixées __squats_v4 : rien de v1, v2, v3 n'est écrasé. Basse priorité (nice 10).
# Journal : logs/malaga_v4.log ; fin : logs/malaga_v4.done
cd "$(dirname "$0")/.." || exit 1
LOG=logs/malaga_v4.log
PY="nice -n 10 .venv-mlx/bin/python"
D=squats_v4.csv
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

note "attente de 13:00"
while [ "$(date +%Y%m%d%H%M)" -lt 202612091300 ]; do sleep 60; done
# ne pas s'empiler sur un calcul lourd d'une autre session
while pgrep -f "src.vjepa_probe|src.pose_extract|src.vjepa_crop|src.vlm_lora" > /dev/null; do
  note "un calcul lourd tourne déjà, attente 5 min"; sleep 300
done
note "début (13 h)"

for k in 0 1 2 3; do
  $PY -m src.vjepa_crop --dataset $D --shard $k/4 --threads 2 < /dev/null > logs/crop_v4_shard_$k.log 2>&1 &
done
wait
note "recadrage v4 fait"
for k in 0 1 2 3; do
  $PY -m src.pose_extract --dataset $D --shard $k/4 --threads 3 < /dev/null > logs/pose_v4_shard_$k.log 2>&1 &
done
wait
$PY -m src.pose_features features --dataset $D < /dev/null > logs/pose_features_v4.log 2>&1 \
  && note "OK variables squelette v4" || note "FAIL variables squelette v4"

for variant in crop ""; do
  tag=${variant:-plein}
  $PY -m src.vjepa_probe --dataset $D --variant "$variant" extract --model vitl < /dev/null \
    > logs/vjepa_extract_v4_$tag.log 2>&1 && note "OK extract v4 $tag" || { note "FAIL extract v4 $tag"; continue; }
  for cv in athlete broadcast; do
    $PY -m src.vjepa_probe --dataset $D --variant "$variant" probe --model vitl --cv $cv < /dev/null \
      > logs/vjepa_probe_v4_${tag}_$cv.log 2>&1 && note "OK probe v4 $tag cv=$cv" || note "FAIL probe v4 $tag cv=$cv"
  done
done
for vj in vitl-crop vitl; do
  $PY -m src.judge --dataset $D evaluate --vjepa $vj < /dev/null > logs/judge_v4_$vj.log 2>&1 \
    && note "OK juge v4 $vj" || note "FAIL juge v4 $vj"
done
$PY -m src.pose_features evaluate --dataset $D < /dev/null > logs/pose_evaluate_v4.log 2>&1 \
  && note "OK évaluation squelette v4" || note "FAIL évaluation squelette v4"
$PY -m src.fusion_nested --dataset $D --jobs 4 < /dev/null > logs/fusion_nested_v4.log 2>&1 \
  && note "OK fusion imbriquée v4" || note "FAIL fusion imbriquée v4"
$PY scripts/error_analysis.py $D < /dev/null > logs/error_analysis_v4.log 2>&1 \
  && note "OK erreurs par motif v4" || note "FAIL erreurs par motif v4"
# caméra inconnue : Malaga sans exemple, puis 10/20/40/80 exemples ajoutés (toutes retransmissions)
$PY -m src.vjepa_calib --dataset $D --model vitl --variant=-crop --C 1 < /dev/null > logs/vjepa_calib_v4_vitl-crop.log 2>&1 \
  && note "OK calibration v4 vitl-crop" || note "FAIL calibration v4 vitl-crop"

note "malaga v4 terminé"
touch logs/malaga_v4.done
