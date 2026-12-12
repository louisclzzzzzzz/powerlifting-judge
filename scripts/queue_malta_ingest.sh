#!/usr/bin/env bash
# Ingestion des deux retransmissions de Malte téléchargées le 9 déc. 2026 (accord « vasy »).
#  - 7_90qt_-zOE : EPF Europeans Classic 2026 (epf/2604), F 76 A puis M 105 A, configs/broadcasts/malta2026 ;
#  - vdFOExXQMVQ : IPF Worlds SJr/Jr Classic 2024 (ipf/2407), M SJr 120 et 120+ puis M Jr 120+, configs/broadcasts/maltajr2024.
# Basse priorité (nice 10). Journal : logs/queue_malta_ingest.log ; fin : logs/queue_malta_ingest.done
cd "$(dirname "$0")/.." || exit 1
LOG=logs/queue_malta_ingest.log
note() { echo "$(date '+%F %T') $*" >> "$LOG"; }
note "INGEST 7_90qt_-zOE (EPF 2026 Malte)"
nice -n 10 .venv/bin/python -m src.ingest_video 7_90qt_-zOE --sex F,M --weight-class 76,105 --meet epf/2604 --broadcast malta2026 \
  < /dev/null > logs/ingest_malta2026.log 2>&1 && note "OK ingest 7_90qt_-zOE" || note "FAIL ingest 7_90qt_-zOE"
note "INGEST vdFOExXQMVQ (IPF SJr/Jr 2024 Malte)"
nice -n 10 .venv/bin/python -m src.ingest_video vdFOExXQMVQ --sex M,M,M --weight-class 120,120+,120+ --division Sub-Juniors,Sub-Juniors,Juniors \
  --meet ipf/2407 --broadcast maltajr2024 < /dev/null > logs/ingest_maltajr2024.log 2>&1 && note "OK ingest vdFOExXQMVQ" || note "FAIL ingest vdFOExXQMVQ"
note "fini"
touch logs/queue_malta_ingest.done
