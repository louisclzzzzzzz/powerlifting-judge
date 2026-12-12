#!/usr/bin/env bash
# Retransmissions avec vue de côté sur le squat, TÉLÉCHARGEMENT SEUL (accord de l'utilisateur le 9 déc. 2026).
#  - EPF Europeans Classic 2023 Tartu (OPL epf/2310, à confirmer) : mYEfLA5VBYE (M 120+), ~0,8 Go.
#  - EPF Europeans Classic 2024 Velika Gorica (OPL epf/2403) : EfFKTdSTrMc (F 84/84+ + M 120+), ~3,9 Go.
# Un seul flux YouTube à la fois, 10 min d'écart ; anti-robot → pause 1 h, 3 essais. Pas de cookies.
# Journal : logs/queue_epf_side.log ; fin : logs/queue_epf_side.done
cd "$(dirname "$0")/.." || exit 1
LOG=logs/queue_epf_side.log
note() { echo "$(date '+%F %T') $*" >> "$LOG"; }
first=1
for id in mYEfLA5VBYE EfFKTdSTrMc; do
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
touch logs/queue_epf_side.done
