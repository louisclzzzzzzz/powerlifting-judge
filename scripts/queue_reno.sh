#!/usr/bin/env bash
# Mondial Masters IPF 2026 (Reno, ipf/2605) : 16 sessions Classic de plus, vue de profil fixe.
# Liste : data/sources/reno2026_sessions.txt (id, sexe, catégories, division).
#  - Téléchargement séquentiel, une vidéo toutes les 10 min ; si YouTube demande la vérification
#    anti-robot : pause 1 h, 3 essais. Pas de cookies, pas de contournement.
#  - Ingestion (ingest_video --broadcast reno2026), 2 vidéos à la fois au plus.
#  - Pré-annotation des moments clés (agy, gemini-4-hydrogen-medium) après chaque ingestion ;
#    à la fin, agy_backfill reprend les clips laissés par le quota.
# Journal : logs/queue_reno.log
cd "$(dirname "$0")/.." || exit 1
LOG=logs/queue_reno.log
LIST=data/sources/reno2026_sessions.txt
MODEL=gemini-4-hydrogen-medium
note() { echo "$(date '+%F %T') $*" >> "$LOG"; }
sessions() { grep -v '^#' "$LIST" | grep -v '^[[:space:]]*$'; }

note "file Reno : $(sessions | wc -l | tr -d ' ') sessions"
rm -f logs/queue_reno.dl_done

# ---- téléchargements
(
  sessions | while read -r id _ _ _; do
    for try in 1 2 3; do
      [ -f "data/raw/$id.meta.json" ] && break
      note "DL $id (essai $try)"
      if nice -n 10 .venv/bin/python -m src.download "https://www.youtube.com/watch?v=$id" < /dev/null > "logs/download_$id.log" 2>&1; then
        note "DL OK $id"; break
      fi
      if grep -qi "not a bot\|sign in to confirm\|429" "logs/download_$id.log"; then
        note "DL refusé (anti-robot) $id : pause 1 h"; sleep 3600
      else
        note "DL FAIL $id (voir logs/download_$id.log)"; break
      fi
    done
    [ -f "data/raw/$id.meta.json" ] || note "DL abandon $id"
    sleep 600
  done
  note "DL fini"
  touch logs/queue_reno.dl_done
) &

# ---- ingestion + agy : un ouvrier par moitié de la liste
ingest_one() {
  local id=$1 sex=$2 wcs=$3 div=${4//_/ }
  note "INGEST $id ($sex $wcs $div)"
  # « -- » : certains identifiants YouTube commencent par un tiret (-0uLQyV32dg)
  if .venv/bin/python -m src.ingest_video --sex "$sex" --weight-class "$wcs" --division "$div" \
       --meet ipf/2605 --broadcast reno2026 -- "$id" < /dev/null > "logs/ingest_$id.log" 2>&1; then
    note "OK ingest $id : $(.venv/bin/python -c "import json;s=json.load(open('data/annotations/videos/$id/ingest.summary.json'));print(s['n_clips'],'clips, accord',s['aligned_agreement']['rate'],s['results'])")"
    .venv-mlx/bin/python -m src.agy_bench annotate --squats "data/annotations/videos/$id/squats.csv" \
      --jobs 3 --model "$MODEL" < /dev/null > "logs/agy_annotate_$id.log" 2>&1 && note "OK agy $id" || note "FAIL agy $id"
  else
    note "FAIL ingest $id (voir logs/ingest_$id.log)"
  fi
}
worker() {
  local k=$1 i=0
  sessions | while read -r id sex wcs div; do
    i=$((i + 1))
    [ $((i % 2)) -eq "$k" ] || continue
    [ -f "data/annotations/videos/$id/ingest.summary.json" ] && { note "déjà ingérée $id"; continue; }
    while [ ! -f "data/raw/$id.meta.json" ] && [ ! -f logs/queue_reno.dl_done ]; do sleep 60; done
    [ -f "data/raw/$id.meta.json" ] || { note "SKIP $id (pas téléchargée)"; continue; }
    ingest_one "$id" "$sex" "$wcs" "$div"
  done
}
worker 0 &
worker 1 &
wait
note "ingestion finie, reprise agy (quota)"
.venv-mlx/bin/python scripts/agy_backfill.py --model "$MODEL" < /dev/null >> logs/agy_backfill_reno.log 2>&1
note "file Reno terminée"
touch logs/queue_reno.done
