#!/usr/bin/env bash
# Ingestion du développé couché et du soulevé de terre (13 déc. 2026) sur les vidéos encore dans data/raw/.
# Lumières : scan déjà fait pour le squat (verdicts_all.csv). 3 ingestions en parallèle.
# Journal : logs/queue_lifts_ingest.log (+ logs/ingest_<lift>_<vid>.log) ; fin : logs/queue_lifts_ingest.done
cd "$(dirname "$0")/.." || exit 1
LOG=logs/queue_lifts_ingest.log
note() { echo "$(date '+%F %T') $*" >> "$LOG"; }
one() {
  lift=$1; vid=$2
  [ -f "data/annotations/videos/$vid/$lift/lifts.csv" ] && { note "SKIP $lift $vid (déjà fait)"; return; }
  args=$(.venv/bin/python scripts/ingest_lift_args.py "$vid")
  note "START $lift $vid"
  if eval nice -n 10 .venv/bin/python -m src.ingest_video "$vid" $args --lift "$lift" < /dev/null > "logs/ingest_${lift}_${vid}.log" 2>&1; then
    note "OK $lift $vid"
  else
    note "FAIL $lift $vid"
  fi
}
export -f one note; export LOG
# Commonwealth et une vidéo de Reno d'abord (bandeaux propres au mouvement à contrôler tôt)
VIDS="kHoc8AY4bgo RjVXEY8lJvk vdFOExXQMVQ"
for f in data/annotations/videos/*/ingest.summary.json; do
  v=$(basename "$(dirname "$f")"); [ -f "data/raw/$v.mp4" ] || continue
  case " $VIDS " in *" $v "*) ;; *) VIDS="$VIDS $v";; esac
done
note "QUEUE $VIDS"
for v in $VIDS; do echo "bench $v"; echo "deadlift $v"; done | xargs -P 3 -L 1 bash -c 'one "$0" "$1"'
note "FIN"
touch logs/queue_lifts_ingest.done
