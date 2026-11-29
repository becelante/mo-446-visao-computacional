"""
Etapa 4: escolha do pós-processamento de cada rede só na validação.

Testa limiar (config.THRESHOLDS) x área mínima (config.MIN_AREAS) x modo de instância com a métrica oficial e grava
runs/<modelo>/postproc.json com a melhor combinação e a grade inteira. Depois avalia cada rede na validação com o
pós-processamento escolhido, em resultados_val/<modelo>.metrics.json. Passos já feitos são pulados.
"""
import json

import numpy as np

from pipeline import config
from pipeline.dataset import load_instances, load_split
from pipeline.inference import load_run, predict_probs
from pipeline.metrics import MODES, annotate, official_score, to_instances
from pipeline.step_5_test import predict

def tune(run_dir, samples):
    model, _, _ = load_run(run_dir)
    labels, shapes = [], []
    preds = {(i, t, m): [] for i in MODES for t in config.THRESHOLDS for m in config.MIN_AREAS}
    for (_, mask_path, _), (_, prob, _) in zip(samples, predict_probs(model, [s[0] for s in samples])):
        h, w = prob.shape
        labels.append(annotate(load_instances(mask_path, h, w)))
        shapes.append(json.dumps([h, w]))
        for t in config.THRESHOLDS:
            binary = (prob > t).cpu().numpy().astype(np.uint8)
            for m in config.MIN_AREAS:
                for i in MODES:
                    preds[(i, t, m)].append(annotate(to_instances(binary, m, i)))
    grid = {f"{i}_{t}_{m}": official_score(labels, shapes, ann) for (i, t, m), ann in preds.items()}
    best = max(grid, key=grid.get)
    i, t, m = best.split("_")
    res = {"instances": i, "thr": float(t), "min_area": int(m), "val_S": grid[best], "grid": grid}
    (run_dir / "postproc.json").write_text(json.dumps(res, indent=2))
    print(f"{run_dir.name}: {i}, limiar {t}, área {m}, S de validação {grid[best]:.4f}")

def run():
    config.VAL.mkdir(exist_ok=True)
    val = load_split("val")
    for name in [*config.MODELS, *config.ABLATIONS]:
        run_dir = config.run_dir(name)
        if not (run_dir / "postproc.json").exists():
            tune(run_dir, val)
        if not (config.VAL / f"{name}.metrics.json").exists():
            predict(run_dir, val, config.VAL / f"{name}.csv")
