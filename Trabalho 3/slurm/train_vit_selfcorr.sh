#!/bin/bash
#SBATCH --job-name=forgery_train_vit_selfcorr
#SBATCH --output=/home/gustavo.barros/slurm/forgery_train_vit_selfcorr_%j.out
#SBATCH --error=/home/gustavo.barros/slurm/forgery_train_vit_selfcorr_%j.err
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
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
cd "$SLURM_SUBMIT_DIR"  # submit from the "Trabalho 3" folder: sbatch slurm/<job>.sh
bash train.sh vit_selfcorr
