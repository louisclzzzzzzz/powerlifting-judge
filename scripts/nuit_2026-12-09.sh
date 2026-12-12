#!/bin/bash
# Nuit du 9 décembre 2026 : suite de scripts/reno_post.sh (jeu v2 = v1 + 16 sessions de Reno).
# Attend logs/reno_post.done, puis :
#  1. V-JEPA vitl plein cadre (pad 1) sur les nouveaux clips de squats_v2 + sondes athlète /
#     retransmission : comparer plein cadre et recadré sur le jeu agrandi.
#  2. Juge v2 en plein cadre (judge evaluate --vjepa vitl).
#  3. Explications du juge v2 (Qwen3.5-9B, 60 essais). La page v1 est archivée avant
#     (data/frames/judge/index__squats_v1.html).
# Rien de la v1 n'est écrasé (sorties suffixées __squats_v2). Journal : logs/nuit_2026-12-09.log
cd "$(dirname "$0")/.." || exit 1
LOG=logs/nuit_2026-12-09.log
PY=.venv-mlx/bin/python
D=squats_v2.csv
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

note "attente de logs/reno_post.done"
while [ ! -f logs/reno_post.done ]; do
  pgrep -f "scripts/reno_post.sh" > /dev/null || { note "reno_post.sh ne tourne plus et pas de .done : arrêt"; exit 1; }
  sleep 120
done
note "reno_post fini : $(tail -3 logs/reno_post.log | tr '\n' ' ')"

$PY -m src.vjepa_probe --dataset $D extract --model vitl < /dev/null > logs/vjepa_extract_v2_full.log 2>&1 \
  && note "OK extract plein cadre v2" || note "FAIL extract plein cadre v2"
for cv in athlete broadcast; do
  $PY -m src.vjepa_probe --dataset $D probe --model vitl --cv $cv < /dev/null > logs/vjepa_probe_v2_full_$cv.log 2>&1 \
    && note "OK probe v2 plein cadre cv=$cv" || note "FAIL probe v2 plein cadre cv=$cv"
done
$PY -m src.judge --dataset $D evaluate --vjepa vitl < /dev/null > logs/judge_v2_vitl.log 2>&1 \
  && note "OK juge v2 vitl" || note "FAIL juge v2 vitl"

[ -f data/frames/judge/index.html ] && [ ! -f data/frames/judge/index__squats_v1.html ] \
  && cp data/frames/judge/index.html data/frames/judge/index__squats_v1.html
$PY -m src.judge --dataset $D explain --vjepa vitl-crop --n 60 < /dev/null > logs/judge_explain_v2.log 2>&1 \
  && note "OK explications v2 : $(tail -1 logs/judge_explain_v2.log)" || note "FAIL explications v2"

note "nuit terminée"
touch logs/nuit_2026-12-09.done
