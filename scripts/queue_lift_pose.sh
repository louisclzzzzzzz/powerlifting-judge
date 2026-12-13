#!/usr/bin/env bash
# Pose 2D des clips bench + deadlift (13 déc. 2026), 3 processus, au fil de l'ingestion.
# Journal : logs/lift_pose_<k>.log ; fin : logs/lift_pose.done
cd "$(dirname "$0")/.." || exit 1
for k in 0 1 2; do
  .venv-mlx/bin/python -m src.lift_pose extract --shard $k/3 --threads 2 --watch logs/queue_lifts_ingest.done \
    < /dev/null > logs/lift_pose_$k.log 2>&1 &
done
wait
touch logs/lift_pose.done
