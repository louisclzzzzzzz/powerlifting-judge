#!/usr/bin/env bash
# Nouvelles retransmissions (4e et 5e) pour la CV par retransmission, TÉLÉCHARGEMENT SEUL.
#  - EPF Europeans Classic 2025 Malaga (OPL epf/2506, vérifié) : kB-pq-8VMqM (F 76 + M 120 A),
#    KVWuV0CyXiM (M 93 + M 105 A). Caméra large oblique avant-gauche.
#  - Sheffield 2025 (OPL ipf/2501, vérifié) : Da29HBV-bZY (session à lire), arrière oblique.
# Attend la fin de la file Reno (logs/queue_reno.done) et qu'aucun autre téléchargement ne tourne :
# un seul flux YouTube à la fois. Une vidéo toutes les 10 min ; anti-robot → pause 1 h, 3 essais.
# Pas de cookies, pas de contournement. L'ingestion demande d'abord de calibrer l'incrustation
# (configs/broadcasts/<retransmission>/) : elle n'est pas lancée ici.
# Journal : logs/queue_new_broadcasts.log
cd "$(dirname "$0")/.." || exit 1
LOG=logs/queue_new_broadcasts.log
note() { echo "$(date '+%F %T') $*" >> "$LOG"; }
note "attente de logs/queue_reno.done"
while [ ! -f logs/queue_reno.done ]; do sleep 300; done
for id in kB-pq-8VMqM KVWuV0CyXiM Da29HBV-bZY; do
  while pgrep -f "src.download" > /dev/null; do sleep 120; done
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
  sleep 600
done
note "téléchargements finis"
touch logs/queue_new_broadcasts.done
