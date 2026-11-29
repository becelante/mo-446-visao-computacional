#!/bin/bash
#SBATCH --job-name=forgery_test_all
#SBATCH --output=/home/gustavo.barros/slurm/forgery_test_all_%j.out
#SBATCH --error=/home/gustavo.barros/slurm/forgery_test_all_%j.err
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --mem=40G
#SBATCH --partition=rtx8000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=gustavoubar@gmail.com
#SBATCH --mail-type=BEGIN,END,FAIL

source ~/miniconda3/bin/activate
conda activate torch
set -e
export HF_HUB_OFFLINE=1
cd "$SLURM_SUBMIT_DIR"  # submit from the "Trabalho 3" folder: sbatch slurm/test_all.sh
mkdir -p resultados_teste
# Test partition, once per model, with the post-processing tuned on validation (postproc.json).
for pair in cnn:CNN/checkpoints vit:ViT/checkpoints vit_selfcorr:runs/vit_selfcorr; do
    name=${pair%%:*}; run=${pair#*:}
    echo "== $name ($run)"
    python predict.py --run-dir "$run" --split test --out "resultados_teste/$name.csv"
    python score.py "resultados_teste/$name.csv"
done
