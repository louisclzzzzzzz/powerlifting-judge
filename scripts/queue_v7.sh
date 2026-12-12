#!/bin/bash
# Jeu v7 = v6 + juniors Malte 2024 (52 essais : 45 valides, 7 refus) + Commonwealth 2026 (70 essais : 60 valides, 10 refus), moments par Claude Sonnet 5.5. Lancé le 9 déc. 2026, après v6.
# squats_v7.csv est déjà fusionné : ce script ne refait PAS la fusion.
# Ne calcule que les clips manquants (recadrage, pose, embeddings de la v3 réutilisés).
# Sorties suffixées __squats_v7 : rien de v1, v2, v3 n'est écrasé. Basse priorité (nice 10).
# Journal : logs/v7.log ; fin : logs/v7.done
cd "$(dirname "$0")/.." || exit 1
LOG=logs/v7.log
PY="nice -n 10 .venv-mlx/bin/python"
D=squats_v7.csv
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

note "attente de la fin de v6"
while [ ! -f logs/v6.done ]; do sleep 60; done
# ne pas s'empiler sur un calcul lourd d'une autre session
while pgrep -f "src.vjepa_probe|src.pose_extract|src.vjepa_crop|src.vlm_lora" > /dev/null; do
  note "un calcul lourd tourne déjà, attente 5 min"; sleep 300
done
note "début v7"

for k in 0 1 2 3; do
  $PY -m src.vjepa_crop --dataset $D --shard $k/4 --threads 2 < /dev/null > logs/crop_v7_shard_$k.log 2>&1 &
done
wait
note "recadrage v7 fait"
for k in 0 1 2 3; do
  $PY -m src.pose_extract --dataset $D --shard $k/4 --threads 3 < /dev/null > logs/pose_v7_shard_$k.log 2>&1 &
done
wait
$PY -m src.pose_features features --dataset $D < /dev/null > logs/pose_features_v7.log 2>&1 \
  && note "OK variables squelette v7" || note "FAIL variables squelette v7"

for variant in crop ""; do
  tag=${variant:-plein}
  $PY -m src.vjepa_probe --dataset $D --variant "$variant" extract --model vitl < /dev/null \
    > logs/vjepa_extract_v7_$tag.log 2>&1 && note "OK extract v7 $tag" || { note "FAIL extract v7 $tag"; continue; }
  for cv in athlete broadcast; do
    $PY -m src.vjepa_probe --dataset $D --variant "$variant" probe --model vitl --cv $cv < /dev/null \
      > logs/vjepa_probe_v7_${tag}_$cv.log 2>&1 && note "OK probe v7 $tag cv=$cv" || note "FAIL probe v7 $tag cv=$cv"
  done
done
for vj in vitl-crop vitl; do
  $PY -m src.judge --dataset $D evaluate --vjepa $vj < /dev/null > logs/judge_v7_$vj.log 2>&1 \
    && note "OK juge v7 $vj" || note "FAIL juge v7 $vj"
done
$PY -m src.pose_features evaluate --dataset $D < /dev/null > logs/pose_evaluate_v7.log 2>&1 \
  && note "OK évaluation squelette v7" || note "FAIL évaluation squelette v7"
$PY -m src.fusion_nested --dataset $D --jobs 4 < /dev/null > logs/fusion_nested_v7.log 2>&1 \
  && note "OK fusion imbriquée v7" || note "FAIL fusion imbriquée v7"
$PY scripts/error_analysis.py $D < /dev/null > logs/error_analysis_v7.log 2>&1 \
  && note "OK erreurs par motif v7" || note "FAIL erreurs par motif v7"
# caméra inconnue : retransmission inconnue, puis 10/20/40/80 exemples ajoutés (toutes retransmissions)
$PY -m src.vjepa_calib --dataset $D --model vitl --variant=-crop --C 1 < /dev/null > logs/vjepa_calib_v7_vitl-crop.log 2>&1 \
  && note "OK calibration v7 vitl-crop" || note "FAIL calibration v7 vitl-crop"

note "v7 terminé"
touch logs/v7.done
