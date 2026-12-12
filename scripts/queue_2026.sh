#!/usr/bin/env bash
# Mondial Classic Open 2026 (Druskininkai, ipf/2603) : sessions mono-catégorie, multi-caméras.
# Téléchargement séquentiel en arrière-plan + pipeline (ingest_video --broadcast druskininkai2026)
# puis pré-annotation agy, une session à la fois. Journal : logs/queue_2026.log
cd "$(dirname "$0")/.." || exit 1
LOG=logs/queue_2026.log
note() { echo "$(date '+%F %T') $*" >> "$LOG"; }

# id  sexe  catégorie
SESSIONS="
wxxHK8ndIvc M 105
JEVTczyf45w F 63
9amBhA7gpQo M 120
5A8hwM41emk F 69
KmJs0mtZOEM M 59
fXIAIFS6FHE F 76
8HyLg6L1Nyo M 74
mA3bN8JZaGE F 84
SaqKhl6U1s4 M 93
"

(
  while read -r id _ _ <&3; do
    [ -z "$id" ] && continue
    [ -f "data/raw/$id.meta.json" ] && continue
    note "DL $id"
    nice -n 10 .venv/bin/python -m src.download "https://www.youtube.com/watch?v=$id" < /dev/null > "logs/download_$id.log" 2>&1 \
      && note "DL OK $id" || note "DL FAIL $id"
  done 3<<< "$SESSIONS"
  note "DL done"
) &
DLPID=$!

while read -r id sex wc <&3; do
  [ -z "$id" ] && continue
  while [ ! -f "data/raw/$id.meta.json" ]; do
    kill -0 $DLPID 2>/dev/null || break
    sleep 60
  done
  if [ ! -f "data/raw/$id.meta.json" ]; then note "SKIP $id (pas téléchargé)"; continue; fi
  # une seule instance du pipeline à la fois (la file Chemnitz tourne aussi)
  while pgrep -f "src.ingest_video" > /dev/null; do sleep 30; done
  note "INGEST $id ($sex $wc)"
  if .venv/bin/python -m src.ingest_video "$id" --sex "$sex" --weight-class "$wc" --meet ipf/2603 \
       --broadcast druskininkai2026 < /dev/null > "logs/ingest_$id.log" 2>&1; then
    note "OK ingest $id : $(.venv/bin/python -c "import json;s=json.load(open('data/annotations/videos/$id/ingest.summary.json'));print(s['n_clips'],'clips, accord',s['aligned_agreement']['rate'])")"
  else
    note "FAIL ingest $id (voir logs/ingest_$id.log)"; continue
  fi
  note "AGY $id"
  .venv-mlx/bin/python -m src.agy_bench annotate --squats "data/annotations/videos/$id/squats.csv" --jobs 3 \
    < /dev/null > "logs/agy_annotate_$id.log" 2>&1 && note "OK agy $id" || note "FAIL agy $id"
done 3<<< "$SESSIONS"
wait
note "queue done"
