#!/bin/bash
# Nuit du 9 décembre 2026, phase B : analyses sur squats_v2 après scripts/nuit_2026-12-09.sh.
# Fichier séparé : on n'édite pas un script bash en cours d'exécution.
#  1. Squelette : évaluation v2 (règles, logreg, moyenne et fusion avec les sondes V-JEPA v2).
#  2. Fusion imbriquée sans biais v2 (vitl + vitl-crop), puis analyse des erreurs par motif.
#  3. Courbe d'apprentissage (scripts/learning_curve.py) : plus de sessions de Reno, plus d'athlètes.
#  4. Calibration sur une caméra jamais vue (vjepa_calib), vitl et vitl-crop, v2.
#  5. Planches d'images de Malaga et Sheffield (préparer le calibrage de l'incrustation, à la main).
# Sorties suffixées __squats_v2 : rien de la v1 n'est écrasé. Journal : logs/nuit_2026-12-09_b.log
cd "$(dirname "$0")/.." || exit 1
LOG=logs/nuit_2026-12-09_b.log
PY=.venv-mlx/bin/python
D=squats_v2.csv
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

note "attente de logs/nuit_2026-12-09.done"
while [ ! -f logs/nuit_2026-12-09.done ]; do
  pgrep -f "scripts/nuit_2026-12-09.sh" > /dev/null || { note "phase A arrêtée sans .done : arrêt"; exit 1; }
  sleep 120
done

$PY -m src.pose_features evaluate --dataset $D < /dev/null > logs/pose_evaluate_v2.log 2>&1 \
  && note "OK évaluation squelette v2" || note "FAIL évaluation squelette v2"
$PY -m src.fusion_nested --dataset $D --jobs 8 < /dev/null > logs/fusion_nested_v2.log 2>&1 \
  && note "OK fusion imbriquée v2" || note "FAIL fusion imbriquée v2"
$PY scripts/error_analysis.py $D < /dev/null > logs/error_analysis_v2.log 2>&1 \
  && note "OK erreurs par motif v2" || note "FAIL erreurs par motif v2"
$PY scripts/learning_curve.py --dataset $D --jobs 8 < /dev/null > logs/learning_curve_v2.log 2>&1 \
  && note "OK courbe d'apprentissage v2" || note "FAIL courbe d'apprentissage v2"
for v in "" "-crop"; do
  $PY -m src.vjepa_calib --dataset $D --model vitl --variant "$v" --C 1 < /dev/null > "logs/vjepa_calib_v2_vitl$v.log" 2>&1 \
    && note "OK calibration v2 vitl$v" || note "FAIL calibration v2 vitl$v"
done

# planches : 12 images réparties sur chaque nouvelle vidéo téléchargée (pas de calibrage automatique)
out=data/frames/new_broadcasts
mkdir -p "$out"
for id in kB-pq-8VMqM KVWuV0CyXiM Da29HBV-bZY; do
  f="data/raw/$id.mp4"
  [ -f "$f" ] || { note "planche $id : vidéo absente"; continue; }
  dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f" | cut -d. -f1)
  for i in $(seq 1 12); do
    ffmpeg -v error -y -ss $((dur * i / 13)) -i "$f" -frames:v 1 -vf scale=960:-2 "$out/${id}_$(printf %02d $i).jpg" < /dev/null
  done
  ffmpeg -v error -y -pattern_type glob -i "$out/${id}_*.jpg" -vf tile=3x4 -frames:v 1 "$out/${id}_planche.jpg" < /dev/null \
    && note "planche $id → $out/${id}_planche.jpg" || note "FAIL planche $id"
done

note "phase B terminée"
touch logs/nuit_2026-12-09_b.done
