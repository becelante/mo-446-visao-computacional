#!/usr/bin/env bash
# Etapa 4: ablation of ViT + self-correlation, one component changed at a time. Compare val S with runs/vit_selfcorr;
# ViT/checkpoints is the variant without self-correlation, CNN/checkpoints the architecture swap (train.sh).
# Choose variants by name (default: no_jpeg bce_only): bash ablation.sh no_flip
set -uo pipefail
cd "$(dirname "$0")"
OPTS="--epochs ${EPOCHS:-30} --workers ${WORKERS:-8}"

declare -A FLAGS=([no_jpeg]="--no-jpeg" [no_flip]="--no-flip" [bce_only]="--dice-weight 0" [no_supplemental]="--no-supplemental")
FAILED=""
(( $# )) || set -- no_jpeg bce_only
for name in "$@"; do
  [[ -n "${FLAGS[$name]:-}" ]] || { echo "unknown variant: $name" >&2; exit 2; }
  { python ViT/train.py $OPTS --self-corr ${FLAGS[$name]} --out "ablation/vit_$name" &&
    python tune.py --run-dir "ablation/vit_$name"; } || FAILED="$FAILED $name"
done
grep -H '"val_S"' {CNN,ViT}/checkpoints/postproc.json runs/*/postproc.json ablation/vit_*/postproc.json 2>/dev/null
[[ -z "$FAILED" ]] || { echo "FAILED:$FAILED" >&2; exit 1; }
