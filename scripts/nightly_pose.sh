#!/bin/bash
# Nuit du 8 au 9 déc. 2026 : pose sur tout squats_v1 (973 clips), puis variables, évaluation,
# comparaison et fusion avec V-JEPA. Résultats de la veille (307 clips) archivés dans
# data/predictions/archive_307_2026-12-08/.
set -u
cd /Users/louiscluzel/Projets/vlm-power/pl-judge
PY=.venv-mlx/bin/python
ts() { date "+%Y-%m-%d %H:%M:%S"; }

# 1. attendre la fin de la sonde V-JEPA (CPU partagé), au plus tard 23:00
echo "$(ts) attente de src.vjepa_probe"
while pgrep -f "src.vjepa_probe" >/dev/null && [ "$(date +%H%M)" -lt 2300 ]; do sleep 300; done
echo "$(ts) départ (sonde V-JEPA encore active : $(pgrep -f src.vjepa_probe >/dev/null && echo oui || echo non))"

# 2. pose 2D sur les clips manquants (les .npz existants sont gardés)
for k in 0 1 2 3; do
  $PY -m src.pose_extract --dataset squats_v1.csv --shard $k/4 --threads 4 > logs/nightly_extract_$k.log 2>&1 &
done
wait
echo "$(ts) pose : $(ls data/features/pose/*.npz | wc -l) fichiers"

# 3. variables + évaluation (règles, squelette, V-JEPA, moyenne, fusion)
$PY -m src.pose_features features --dataset squats_v1.csv
$PY -m src.pose_features evaluate --dataset squats_v1.csv
echo "$(ts) terminé"
