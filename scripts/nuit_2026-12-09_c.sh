#!/bin/bash
# Nuit du 9 décembre 2026, phase C : jeu v3 = v2 + clips dont les moments viennent de Sonnet
# (consigne v2, src/claude_moments.py, réponses dans data/annotations/videos/*/claude_raw_v2/).
# Attend la phase B (logs/nuit_2026-12-09_b.done). Ne calcule que les clips manquants.
# Sorties suffixées __squats_v3 : rien de la v1 ni de la v2 n'est écrasé. Journal : logs/nuit_2026-12-09_c.log
cd "$(dirname "$0")/.." || exit 1
LOG=logs/nuit_2026-12-09_c.log
PY=.venv-mlx/bin/python
D=squats_v3.csv
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

note "attente de logs/nuit_2026-12-09_b.done"
while [ ! -f logs/nuit_2026-12-09_b.done ]; do
  pgrep -f "scripts/nuit_2026-12-09_b.sh" > /dev/null || { note "phase B arrêtée sans .done : arrêt"; exit 1; }
  sleep 120
done

for d in data/annotations/videos/*/claude_raw_v2; do
  v=$(dirname "$d")
  $PY -m src.claude_moments collect --squats "$v/squats.csv" --raw claude_raw_v2 >> "$LOG" 2>&1
done
.venv/bin/python -m src.merge_dataset --claude --out $D < /dev/null > logs/merge_v3.log 2>&1 \
  && note "OK fusion : $(head -1 logs/merge_v3.log)" || { note "FAIL fusion v3"; exit 1; }

for k in 0 1 2 3 4 5; do
  $PY -m src.vjepa_crop --dataset $D --shard $k/6 --threads 2 < /dev/null > logs/crop_v3_shard_$k.log 2>&1 &
done
wait
note "recadrage v3 fait"
for k in 0 1 2 3; do
  $PY -m src.pose_extract --dataset $D --shard $k/4 --threads 4 < /dev/null > logs/pose_v3_shard_$k.log 2>&1 &
done
wait
$PY -m src.pose_features features --dataset $D < /dev/null > logs/pose_features_v3.log 2>&1 \
  && note "OK variables squelette v3" || note "FAIL variables squelette v3"

for variant in crop ""; do
  tag=${variant:-plein}
  $PY -m src.vjepa_probe --dataset $D --variant "$variant" extract --model vitl < /dev/null \
    > logs/vjepa_extract_v3_$tag.log 2>&1 && note "OK extract v3 $tag" || { note "FAIL extract v3 $tag"; continue; }
  for cv in athlete broadcast; do
    $PY -m src.vjepa_probe --dataset $D --variant "$variant" probe --model vitl --cv $cv < /dev/null \
      > logs/vjepa_probe_v3_${tag}_$cv.log 2>&1 && note "OK probe v3 $tag cv=$cv" || note "FAIL probe v3 $tag cv=$cv"
  done
done
for vj in vitl-crop vitl; do
  $PY -m src.judge --dataset $D evaluate --vjepa $vj < /dev/null > logs/judge_v3_$vj.log 2>&1 \
    && note "OK juge v3 $vj" || note "FAIL juge v3 $vj"
done
$PY -m src.pose_features evaluate --dataset $D < /dev/null > logs/pose_evaluate_v3.log 2>&1 \
  && note "OK évaluation squelette v3" || note "FAIL évaluation squelette v3"
$PY -m src.fusion_nested --dataset $D --jobs 8 < /dev/null > logs/fusion_nested_v3.log 2>&1 \
  && note "OK fusion imbriquée v3" || note "FAIL fusion imbriquée v3"
$PY scripts/error_analysis.py $D < /dev/null > logs/error_analysis_v3.log 2>&1 \
  && note "OK erreurs par motif v3" || note "FAIL erreurs par motif v3"

note "phase C terminée"
touch logs/nuit_2026-12-09_c.done
