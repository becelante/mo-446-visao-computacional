#!/bin/bash
#SBATCH --job-name=forgery_predict
#SBATCH --output=/home/gustavo.barros/slurm/forgery_predict_%j.out
#SBATCH --error=/home/gustavo.barros/slurm/forgery_predict_%j.err
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --mem=40G
#SBATCH --partition=rtx8000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=gustavoubar@gmail.com
#SBATCH --mail-type=BEGIN,END,FAIL
# Etapa 5: run ONCE, after train_cnn and train_vit finished (picks the best by validation S).

source ~/miniconda3/bin/activate
conda activate torch
set -e
export HF_HUB_OFFLINE=1
cd "$SLURM_SUBMIT_DIR"  # submit from the "Trabalho 3" folder: sbatch slurm/<job>.sh
python predict.py --split test --out predicoes_teste.csv
python score.py predicoes_teste.csv
