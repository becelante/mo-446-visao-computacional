#!/bin/bash
#SBATCH --job-name=forgery_prepare
#SBATCH --output=/home/gustavo.barros/slurm/forgery_prepare_%j.out
#SBATCH --error=/home/gustavo.barros/slurm/forgery_prepare_%j.err
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --mem=40G
#SBATCH --partition=rtx8000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=gustavoubar@gmail.com
#SBATCH --mail-type=BEGIN,END,FAIL
# Run ONCE before the others (or run these lines on the login node if compute nodes have no internet):
# caches the pretrained weights and writes splits/*.csv.

source ~/miniconda3/bin/activate
conda activate torch
set -e
cd "$SLURM_SUBMIT_DIR"  # submit from the "Trabalho 3" folder: sbatch slurm/<job>.sh
python -c "import timm; timm.create_model('convnextv2_tiny.fcmae_ft_in22k_in1k', pretrained=True)"
python -c "from transformers import SegformerForSemanticSegmentation as S; S.from_pretrained('nvidia/mit-b2')"
python -c "from common.dataset import collect_samples, make_splits; make_splits(collect_samples())"
