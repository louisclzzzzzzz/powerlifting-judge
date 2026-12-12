#!/usr/bin/env bash
# File d'expériences de nuit (lancée après le fold 0 du LoRA de base).
# Chaque étape écrit son log dans logs/night/, et une ligne datée dans logs/night/status.txt.
# Une étape qui échoue n'arrête pas la file.
cd "$(dirname "$0")/.." || exit 1
source .venv-mlx/bin/activate
mkdir -p logs/night
S=logs/night/status.txt

step() {  # step <nom> <commande...>
  local name=$1; shift
  echo "$(date '+%F %T') START $name" >> "$S"
  if "$@" > "logs/night/$name.log" 2>&1; then
    echo "$(date '+%F %T') OK    $name" >> "$S"
  else
    echo "$(date '+%F %T') FAIL  $name (exit $?)" >> "$S"
  fi
}

# Attendre la fin de la chaîne zero-shot / fold 0 en cours.
while pgrep -f "python.* -m src.vlm_lora" > /dev/null; do sleep 30; done
echo "$(date '+%F %T') queue start" >> "$S"

# A. LoRA de base : folds 1 à 4 (le fold 0 est déjà fait), puis le résumé des 5 folds.
for f in 1 2 3 4; do
  step "base_train_fold$f" python -m src.vlm_lora train --fold $f
  step "base_eval_fold$f" python -m src.vlm_lora eval --fold $f
done
step base_report python -m src.vlm_lora report

# B. Autres encodeurs V-JEPA 2 : SSv2 (mouvements fins) et ViT-g 384 px.
for m in vitl-ssv2 vitg-384; do
  step "vjepa_extract_$m" python -m src.vjepa_probe extract --model $m
  step "vjepa_probe_$m" python -m src.vjepa_probe probe --model $m
done

# C. LoRA qui adapte aussi l'encodeur d'images (même folds, même données).
T=lora_qwen35-9b_vision
for f in 0 1 2 3 4; do
  step "vision_train_fold$f" python -m src.vlm_lora train --fold $f --train-vision --tag $T
  step "vision_eval_fold$f" python -m src.vlm_lora eval --fold $f --tag $T
done
step vision_report python -m src.vlm_lora report --tag $T

echo "$(date '+%F %T') queue done" >> "$S"
