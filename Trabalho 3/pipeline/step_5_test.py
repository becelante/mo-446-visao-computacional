"""
Etapa 5: avaliação no teste, uma única vez, no fim.

A rede de maior S na validação gera predicoes_teste.csv (formato de submissão do Kaggle, com a coluna `image` a
mais para achar a verdade, já que a versão autêntica e a forjada de um caso têm o mesmo case_id). Cada rede e o
SIFT também são avaliados, em resultados_teste/. Arquivos que já existem não são refeitos, para que o teste não
seja usado de novo.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from pipeline import config, step_2_baselines
from pipeline.dataset import load_instances, load_split, mask_path_of
from pipeline.inference import best_run, device, load_run, predict_probs
from pipeline.metrics import Evaluator, annotate, csv_metrics

def predict(run_dir, samples, out):
    model, _, pp = load_run(run_dir)
    ev = Evaluator(pp["thr"], pp["min_area"], device(), pp["instances"])
    rows, infer_s, t0 = [], [], time.time()
    for (img_path, mask_path, case_id), (_, prob, dt) in zip(samples, predict_probs(model, [s[0] for s in samples])):
        infer_s.append(dt)
        ann = ev.update(prob, load_instances(mask_path, *prob.shape))
        rows.append({"case_id": case_id, "annotation": ann, "image": Path(img_path).relative_to(config.DATA).as_posix()})
    pd.DataFrame(rows).to_csv(out, index=False)
    gpu = torch.cuda.get_device_name(0) if device() == "cuda" else "cpu"
    cost = {"images": len(rows), "inference_s_per_image": float(np.mean(infer_s)),
            "total_s_per_image": (time.time() - t0) / len(rows), "hardware": gpu}
    m = {**ev.compute(), "postproc": pp, "run": Path(run_dir).name, "cost": cost}
    Path(out).with_suffix(".metrics.json").write_text(json.dumps(m, indent=2))
    print(f"{Path(run_dir).name} -> {out}: S {m['S']:.4f}")
    return m

def score_csv(csv):
    sub = pd.read_csv(csv, dtype=str, keep_default_na=False)
    labels, shapes = [], []
    for rel in sub["image"]:
        w, h = Image.open(config.DATA / rel).size
        labels.append(annotate(load_instances(mask_path_of(rel), h, w)))
        shapes.append(json.dumps([h, w]))
    return csv_metrics(labels, shapes, sub["annotation"])

def run():
    config.TEST.mkdir(exist_ok=True)
    test = load_split("test")
    if not config.PREDICTIONS.exists():
        predict(config.run_dir(best_run()), test, config.PREDICTIONS)
    for name in config.MODELS:
        if not (config.TEST / f"{name}.metrics.json").exists():
            predict(config.run_dir(name), test, config.TEST / f"{name}.csv")
    if not (config.TEST / "sift.metrics.json").exists():
        step_2_baselines.test(test)
    print(json.dumps(score_csv(config.PREDICTIONS), indent=2))
