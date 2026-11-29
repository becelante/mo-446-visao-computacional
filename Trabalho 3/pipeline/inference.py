"""
Monta e carrega os modelos treinados (sem internet) e gera os mapas de probabilidade na resolução original.
"""
import json
import time
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from pipeline import config
from pipeline.dataset import get_transforms

def device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def build_model(cfg, pretrained=False):
    if cfg["model"] == "CNN":
        from pipeline.cnn import ConvNeXtV2UperNet
        return ConvNeXtV2UperNet(cfg["backbone"], pretrained, cfg["channels"], drop_path_rate=cfg.get("drop_path", 0.2))
    from pipeline.vit import SegFormerB2
    return SegFormerB2(cfg.get("checkpoint", "nvidia/mit-b2"), pretrained, self_corr=cfg.get("self_corr", False))

def load_run(run_dir):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "args.json").read_text())
    model = build_model(cfg)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    pp_file = run_dir / "postproc.json"
    pp = json.loads(pp_file.read_text()) if pp_file.exists() else {"thr": cfg["thr"], "min_area": cfg["min_area"]}
    pp.setdefault("instances", "cc")
    return model.to(device()).eval(), cfg, pp

def best_run():
    runs = [(json.loads((config.run_dir(n) / "postproc.json").read_text())["val_S"], n) for n in config.MODELS
            if (config.run_dir(n) / "postproc.json").exists()]
    if not runs:
        raise FileNotFoundError(f"nenhum postproc.json em {config.RUNS}: rode o 4_ajuste_validacao.py antes")
    return max(runs)[1]

_transforms = get_transforms()

@torch.no_grad()
def prob_map(model, img_rgb):
    h, w = img_rgb.shape[:2]
    logit = model(torch.from_numpy(_transforms(image=img_rgb)["image"].transpose(2, 0, 1))[None].to(device()))
    assert torch.isfinite(logit).all(), "saída não finita"
    return F.interpolate(logit, (h, w), mode="bilinear", align_corners=False)[0, 0].sigmoid()

def predict_probs(model, img_paths):
    for p in img_paths:
        t0 = time.perf_counter()
        prob = prob_map(model, cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
        if device() == "cuda":
            torch.cuda.synchronize()
        yield p, prob, time.perf_counter() - t0
