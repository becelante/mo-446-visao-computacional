#!/usr/bin/env bash
# Etapas 2-4: train on the train split, pick epoch by val S, tune post-processing on val.
# Run inside the `torch` conda env. Choose runs by name (default: all): bash train.sh vit vit_selfcorr cnn sift
set -euo pipefail
cd "$(dirname "$0")"
OPTS="--epochs ${EPOCHS:-30} --workers ${WORKERS:-8}"

(( $# )) || set -- vit vit_selfcorr cnn sift
for name in "$@"; do
  case $name in
    vit)          out=ViT/checkpoints;   python ViT/train.py $OPTS ;;
    vit_selfcorr) out=runs/vit_selfcorr; python ViT/train.py $OPTS --self-corr --out $out ;;
    cnn)          out=CNN/checkpoints;   python CNN/train.py $OPTS ;;
    sift)         python SIFT/tune.py --workers ${WORKERS:-8}; continue ;;  # classical baseline: no weights, tuned on val
    *) echo "unknown run: $name" >&2; exit 2 ;;
  esac
  python tune.py --run-dir $out
done
