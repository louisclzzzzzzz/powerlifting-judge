#!/usr/bin/env bash
# File de nuit : pour chaque session du Mondial Classic 2025, attendre son téléchargement,
# lancer le pipeline (src.ingest_video), puis la pré-annotation des moments clés (agy).
# Une étape qui échoue n'arrête pas la file. Journal : logs/ingest_queue.log
cd "$(dirname "$0")/.." || exit 1
LOG=logs/ingest_queue.log
note() { echo "$(date '+%F %T') $*" >> "$LOG"; }

# id  sexe  catégorie  [meet  retransmission]
SESSIONS="
E5yr-3fF8KM F 47
FaOpagHT7-M M 59
NWIq5HReOvQ M 74
wQkrGcbSMko M 105
kq6KUshvl1A M 93
"

# Ne pas chevaucher un pipeline lancé à la main.
while pgrep -f "src.ingest_video" > /dev/null; do sleep 30; done
note "queue start"

# La boucle lit la liste sur le descripteur 3 : ffmpeg (lancé par le pipeline) lit stdin
# et avalerait les lignes suivantes.
while read -r id sex wc meet bc <&3; do
  [ -z "$id" ] && continue
  # attendre le téléchargement (ou l'abandon de la file de téléchargement)
  while [ ! -f "data/raw/$id.meta.json" ]; do
    pgrep -f "download_queue.sh" > /dev/null || break
    sleep 60
  done
  if [ ! -f "data/raw/$id.meta.json" ]; then note "SKIP $id (pas téléchargé)"; continue; fi

  note "INGEST $id ($sex $wc)"
  extra=()
  [ -n "$meet" ] && extra+=(--meet "$meet")
  [ -n "$bc" ] && extra+=(--broadcast "$bc")
  if .venv/bin/python -m src.ingest_video "$id" --sex "$sex" --weight-class "$wc" "${extra[@]}" < /dev/null > "logs/ingest_$id.log" 2>&1; then
    note "OK ingest $id : $(.venv/bin/python -c "import json;s=json.load(open('data/annotations/videos/$id/ingest.summary.json'));print(s['n_clips'],'clips, accord',s['aligned_agreement']['rate'])")"
  else
    note "FAIL ingest $id (voir logs/ingest_$id.log)"; continue
  fi

  note "AGY $id"
  if .venv-mlx/bin/python -m src.agy_bench annotate --squats "data/annotations/videos/$id/squats.csv" --jobs 3 \
       < /dev/null > "logs/agy_annotate_$id.log" 2>&1; then
    note "OK agy $id"
  else
    note "FAIL agy $id"
  fi
done 3<<< "$SESSIONS"
note "queue done"
