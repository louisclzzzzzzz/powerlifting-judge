#!/bin/bash
# 12 déc. 2026 : choix de l'athlète corrigé (PL_GROUP_FILTER=1, silhouettes coupées au bord écartées du
# repère « central »). Variables squelette, recadrage s3g, extraction V-JEPA, sonde attentive, évaluation,
# tout en fichiers suffixés « g » : rien de la référence ni de la file de nuit n'est écrasé.
# Lancement : nohup caffeinate -i bash scripts/athlete_g.sh > logs/athlete_g.out 2>&1 &
cd "$(dirname "$0")/.." || exit 1
export PL_GROUP_FILTER=1
LOG=logs/athlete_g.log
PY="nice -n 10 .venv-mlx/bin/python"
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
run() {
  local name=$1; shift
  note "début $name"
  if "$@" < /dev/null > "logs/athlete_g_$name.log" 2>&1; then note "OK $name"; else note "FAIL $name"; return 1; fi
}
J="-m src.depth_judge --dataset squats_v7.csv --scale 3"
note "début"
run features $PY -m src.pose_features features --dataset squats_v7.csv \
  && run crop bash -c "for k in 0 1 2 3; do $PY $J crop --shard \$k/4 --threads 2 & done; wait" \
  && run extract $PY $J extract \
  && run attn $PY $J attn \
  && run eval $PY $J eval
note "fin"
touch logs/athlete_g.done
