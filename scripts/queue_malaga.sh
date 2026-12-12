#!/bin/bash
# Malaga 2025 (EPF Europe Open Classic, OPL epf/2506) : ingestion de KVWuV0CyXiM (H 93 + 105 kg,
# groupes A), puis pré-annotation agy des deux vidéos. kB-pq-8VMqM est déjà ingérée.
# Lancement : nohup caffeinate -i bash scripts/queue_malaga.sh > logs/queue_malaga.log 2>&1 &
cd "$(dirname "$0")/.."
note() { echo "$(date '+%F %T') $*"; }
note "INGEST KVWuV0CyXiM"
nice -n 10 .venv/bin/python -m src.ingest_video KVWuV0CyXiM --sex M --weight-class 93,105 --meet epf/2506 \
  --broadcast malaga2025 > logs/ingest_malaga_KV.log 2>&1 && note "OK ingest KVWuV0CyXiM" || note "FAIL ingest KVWuV0CyXiM"
for id in kB-pq-8VMqM KVWuV0CyXiM; do
  [ -f "data/annotations/videos/$id/squats.csv" ] || continue
  note "AGY $id"
  .venv-mlx/bin/python -m src.agy_bench annotate --squats "data/annotations/videos/$id/squats.csv" \
    --jobs 3 --model gemini-4-hydrogen-medium < /dev/null > "logs/agy_annotate_$id.log" 2>&1 && note "OK agy $id" || note "FAIL agy $id"
done
note "fini"; touch logs/queue_malaga.done
