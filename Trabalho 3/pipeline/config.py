"""
Configuração do Trabalho 3: caminhos, partição, modelos, treino e grades de ajuste na validação.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "recodai-luc-scientific-image-forgery-detection"
SPLITS = ROOT / "splits"
RUNS = ROOT / "runs"
EDA = ROOT / "eda"
VAL = ROOT / "resultados_val"
TEST = ROOT / "resultados_teste"
KAGGLE = ROOT / "kaggle" / "upload"
PREDICTIONS = ROOT / "predicoes_teste.csv"
TABLES = ROOT / "relatorio" / "tabelas.tex"

SEED = 42
VAL_FRAC = 0.15
TEST_FRAC = 0.15
IMG_SIZE = 512
STRIDE = 8
WORKERS = 8

TRAIN = dict(epochs=30, batch_size=4, backbone_lr_mult=0.1, bce_weight=1.0, dice_weight=1.0, jpeg=True,
             flip=True, supplemental=True, amp=True, thr=0.5, min_area=100, max_steps=0)

MODELS = {
    "cnn": dict(model="CNN", lr=1e-3, weight_decay=0.05, backbone="convnextv2_tiny.fcmae_ft_in22k_in1k",
                channels=512, drop_path=0.2),
    "vit": dict(model="ViT", lr=6e-4, weight_decay=0.01, checkpoint="nvidia/mit-b2", self_corr=False),
    "vit_selfcorr": dict(model="ViT", lr=6e-4, weight_decay=0.01, checkpoint="nvidia/mit-b2", self_corr=True),
}

ABLATIONS = {
    "vit_no_jpeg": ("vit_selfcorr", dict(jpeg=False)),
    "vit_bce_only": ("vit_selfcorr", dict(dice_weight=0.0)),
}

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
MIN_AREAS = (0, 50, 100, 250, 500, 1000, 2500)

SIFT_GRID = {
    "ratio": (0.4, 0.5, 0.6, 0.7),
    "mirror": (False, True),
    "min_inliers": (4, 5, 6, 8, 12, 20),
    "mask": ("hull", "dense"),
    "instances": ("separate", "single"),
}

KAGGLE_MODELS = ("vit", "vit_selfcorr")

EXTRAS = ROOT / "extras"
PERTURBATIONS = (("original", None), ("jpeg", 90), ("jpeg", 70), ("jpeg", 50), ("escala", 0.75), ("escala", 0.5),
                 ("ruido", 5), ("ruido", 10), ("ruido", 20))
VISUALIZED = 6

def run_dir(name):
    return RUNS / name if name in MODELS else RUNS / "ablacao" / name

def run_config(name):
    if name in MODELS:
        return {**TRAIN, **MODELS[name], "img_size": IMG_SIZE, "seed": SEED}
    base, changes = ABLATIONS[name]
    return {**run_config(base), **changes}
