#!/usr/bin/env bash
# Ingestion de la retransmission Commonwealth Classic 2026, Winnipeg, Day 2 S1 (kHoc8AY4bgo), 9 déc. 2026.
# Lumières sans panneau noir : kind floating (src/detect_verdicts.py, FloatingClassifier).
# 26 athlètes vus sur les bandeaux du squat : M 105 SJr + Jr, M 120 Jr, M 120+ Jr + SJr (OPL commonwealthpf/2601).
# Journal : logs/queue_cw_ingest.log ; fin : logs/queue_cw_ingest.done
cd "$(dirname "$0")/.." || exit 1
LOG=logs/queue_cw_ingest.log
note() { echo "$(date '+%F %T') $*" >> "$LOG"; }
note "INGEST kHoc8AY4bgo (Commonwealth 2026)"
nice -n 10 .venv/bin/python -m src.ingest_video kHoc8AY4bgo --sex M,M,M,M,M --weight-class 105,105,120,120+,120+ \
  --division Sub-Juniors,Juniors,Juniors,Juniors,Sub-Juniors --meet commonwealthpf/2601 --broadcast commonwealth2026 \
  < /dev/null > logs/ingest_commonwealth2026.log 2>&1 && note "OK ingest kHoc8AY4bgo" || note "FAIL ingest kHoc8AY4bgo"
touch logs/queue_cw_ingest.done
