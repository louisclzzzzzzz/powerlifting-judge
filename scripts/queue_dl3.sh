#!/usr/bin/env bash
# 3 retransmissions candidates, TÉLÉCHARGEMENT SEUL (accord de l'utilisateur le 9 déc. 2026 vers 20 h, « vasy »).
#  - IPF Worlds SJr/Jr Classic 2024 Malte (ipf/2407) : vdFOExXQMVQ (M SJr 120/120+ + Jr 120+), ~3,4 Go ;
#  - EPF Europeans Classic 2026 Malte (epf/2604) : 7_90qt_-zOE (F 76 A + M 105 A), ~4,3 Go ;
#  - Commonwealth Classic 2026 Winnipeg (commonwealthpf/2601) : kHoc8AY4bgo (Day 2 S1), ~3,1 Go.
# Un seul flux YouTube à la fois, 10 min d'écart ; anti-robot → pause 1 h, 3 essais. Pas de cookies.
# Journal : logs/queue_dl3.log ; fin : logs/queue_dl3.done
cd "$(dirname "$0")/.." || exit 1
LOG=logs/queue_dl3.log
note() { echo "$(date '+%F %T') $*" >> "$LOG"; }
first=1
for id in vdFOExXQMVQ 7_90qt_-zOE kHoc8AY4bgo; do
  while pgrep -f "src.download" > /dev/null; do sleep 120; done
  [ $first -eq 1 ] || sleep 600
  first=0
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
done
note "téléchargements finis"
touch logs/queue_dl3.done
