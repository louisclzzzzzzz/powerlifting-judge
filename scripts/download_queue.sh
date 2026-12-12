#!/usr/bin/env bash
# Téléchargement séquentiel des sessions mono-catégorie du Mondial Classic 2025 (Chemnitz).
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
for id in 1wQjFCpjhyQ saKUqe3Kdh8 E5yr-3fF8KM FaOpagHT7-M NWIq5HReOvQ wQkrGcbSMko kq6KUshvl1A; do
  [ -f "data/raw/$id.mp4" ] && continue
  echo "$(date '+%F %T') START $id"
  nice -n 10 python -m src.download "https://www.youtube.com/watch?v=$id" > "logs/download_$id.log" 2>&1 \
    && echo "$(date '+%F %T') OK $id" || echo "$(date '+%F %T') FAIL $id"
done
