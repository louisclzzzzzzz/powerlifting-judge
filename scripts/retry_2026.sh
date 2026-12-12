#!/usr/bin/env bash
# Reprise des téléchargements du Mondial 2026 refusés par YouTube (« confirm you're not a bot »,
# limite de débit après plusieurs téléchargements rapprochés). Pas de cookies ni de contournement :
# on attend 1 h, puis un téléchargement toutes les 10 min ; en cas de nouveau refus, 1 h de pause.
# Chaque vidéo obtenue passe ensuite dans le pipeline. Journal : logs/queue_2026.log
cd "$(dirname "$0")/.." || exit 1
LOG=logs/queue_2026.log
note() { echo "$(date '+%F %T') [retry] $*" >> "$LOG"; }
SESSIONS="
9amBhA7gpQo M 120
5A8hwM41emk F 69
KmJs0mtZOEM M 59
fXIAIFS6FHE F 76
8HyLg6L1Nyo M 74
mA3bN8JZaGE F 84
SaqKhl6U1s4 M 93
"
# attendre la fin de la file principale
while pgrep -f "queue_2026.sh" > /dev/null; do sleep 60; done
sleep 3600
while read -r id sex wc <&3; do
  [ -z "$id" ] && continue
  for try in 1 2 3; do
    [ -f "data/raw/$id.meta.json" ] && break
    note "DL $id (essai $try)"
    if nice -n 10 .venv/bin/python -m src.download "https://www.youtube.com/watch?v=$id" < /dev/null > "logs/download_$id.log" 2>&1; then
      note "DL OK $id"; break
    fi
    grep -q "not a bot" "logs/download_$id.log" && { note "DL refusé (bot check) $id : pause 1 h"; sleep 3600; } || { note "DL FAIL $id"; break; }
  done
  [ -f "data/raw/$id.meta.json" ] || { note "SKIP $id"; continue; }
  while pgrep -f "src.ingest_video" > /dev/null; do sleep 30; done
  note "INGEST $id ($sex $wc)"
  if .venv/bin/python -m src.ingest_video "$id" --sex "$sex" --weight-class "$wc" --meet ipf/2603 \
       --broadcast druskininkai2026 < /dev/null > "logs/ingest_$id.log" 2>&1; then
    note "OK ingest $id : $(.venv/bin/python -c "import json;s=json.load(open('data/annotations/videos/$id/ingest.summary.json'));print(s['n_clips'],'clips, accord',s['aligned_agreement']['rate'])")"
    .venv-mlx/bin/python -m src.agy_bench annotate --squats "data/annotations/videos/$id/squats.csv" --jobs 3 \
      < /dev/null > "logs/agy_annotate_$id.log" 2>&1 && note "OK agy $id" || note "FAIL agy $id"
  else
    note "FAIL ingest $id"
  fi
  sleep 600
done 3<<< "$SESSIONS"
note "done"
