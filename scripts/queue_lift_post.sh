#!/usr/bin/env bash
# Après la pose (13 déc. 2026) : fusion, variables squelette, moments, V-JEPA 2 (extraction +
# sonde, CV athlète et retransmission), évaluation. Attend logs/lift_pose.done.
# Journal : logs/queue_lift_post.log ; fin : logs/queue_lift_post.done
cd "$(dirname "$0")/.." || exit 1
log() { echo "$(date '+%F %T') $*" >> logs/queue_lift_post.log; }
while [ ! -f logs/lift_pose.done ]; do sleep 60; done
log "pose terminée"
for l in bench deadlift; do
  .venv/bin/python -m src.merge_dataset --lift $l >> logs/queue_lift_post.log 2>&1 || log "FAIL merge $l"
  .venv-mlx/bin/python -m src.lift_features features --lift $l >> logs/queue_lift_post.log 2>&1 || log "FAIL features $l"
  .venv-mlx/bin/python -m src.lift_features moments --lift $l >> logs/queue_lift_post.log 2>&1 || log "FAIL moments $l"
  log "variables $l ok"
done
for l in bench deadlift; do
  .venv-mlx/bin/python -m src.lift_features evaluate --lift $l > logs/lift_eval_$l.log 2>&1 || log "FAIL evaluate $l"
  log "évaluation $l ok"
done
for l in bench deadlift; do
  .venv-mlx/bin/python -m src.vjepa_probe --dataset ${l}_v1_moments.csv extract --model vitl --force \
    > logs/lift_vjepa_extract_$l.log 2>&1 || log "FAIL vjepa extract $l"
  log "extraction V-JEPA $l ok"
  for cv in athlete broadcast; do
    .venv-mlx/bin/python -m src.vjepa_probe --dataset ${l}_v1_moments.csv probe --model vitl --cv $cv \
      > logs/lift_vjepa_probe_${l}_$cv.log 2>&1 || log "FAIL vjepa probe $l $cv"
  done
  log "sonde V-JEPA $l ok"
done
touch logs/queue_lift_post.done
log "fin"
