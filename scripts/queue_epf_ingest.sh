#!/bin/bash
# Ingestion des retransmissions EPF avec vue de côté (réglages faits le 9 déc. 2026) :
#  - mYEfLA5VBYE : Europe 2023 Tartu (epf/2310), H 120+ ;
#  - EfFKTdSTrMc : Europe 2024 Velika Gorica (epf/2403), F 84 + F 84+ + H 120+.
# Sans pré-annotation agy : les moments clés seront faits par Claude Sonnet (src/claude_moments).
# Basse priorité (nice 10). Lancement : nohup caffeinate -i bash scripts/queue_epf_ingest.sh > logs/queue_epf_ingest.log 2>&1 &
cd "$(dirname "$0")/.."
note() { echo "$(date '+%F %T') $*"; }
note "INGEST mYEfLA5VBYE (Tartu 2023)"
nice -n 10 .venv/bin/python -m src.ingest_video mYEfLA5VBYE --sex M --weight-class 120+ --meet epf/2310 \
  --broadcast tartu2023 > logs/ingest_tartu_mY.log 2>&1 && note "OK ingest mYEfLA5VBYE" || note "FAIL ingest mYEfLA5VBYE"
note "INGEST EfFKTdSTrMc (Croatie 2024)"
nice -n 10 .venv/bin/python -m src.ingest_video EfFKTdSTrMc --sex F,F,M --weight-class 84,84+,120+ --meet epf/2403 \
  --broadcast croatia2024 > logs/ingest_croatia_Ef.log 2>&1 && note "OK ingest EfFKTdSTrMc" || note "FAIL ingest EfFKTdSTrMc"
note "fini"; touch logs/queue_epf_ingest.done
