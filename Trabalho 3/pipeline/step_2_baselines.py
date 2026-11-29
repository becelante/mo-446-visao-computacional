"""
Etapa 2: baselines.

  tudo autêntico          prevê "authentic" para todas as imagens (S = fração de autênticas)
  imagem inteira forjada  prevê uma única região que cobre a imagem toda
  SIFT                    autocorrespondência SIFT (pipeline/sift.py), com a grade de config.SIFT_GRID
                          escolhida na validação e aplicada uma vez no teste

Grava resultados_val/ e resultados_teste/: sift.metrics.json, sift.csv e baselines.json.
"""
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import config, sift
from pipeline.dataset import load_split
from pipeline.metrics import csv_metrics, official_score

def trivial(labels, shapes):
    whole = [f"[1, {np.prod(json.loads(s))}]" for s in shapes]
    return {"all_authentic": official_score(labels, shapes, ["authentic"] * len(labels)),
            "all_forged_full_image": official_score(labels, shapes, whole)}

def save_predictions(samples, predictions, out):
    rows = [{"case_id": cid, "annotation": ann, "image": Path(img).relative_to(config.DATA).as_posix()}
            for (img, _, cid), ann in zip(samples, predictions)]
    pd.DataFrame(rows).to_csv(out, index=False)

def tune(samples, out=config.VAL, workers=os.cpu_count()):
    names = ["_".join(map(str, c)) for c in sift.COMBOS]
    print(f"SIFT na validação: {len(samples)} imagens, {len(names)} combinações")
    t0 = time.time()
    with Pool(workers, initializer=sift.init_worker) as pool:
        labels, shapes, preds, secs = zip(*pool.imap(sift.grid_worker, samples, chunksize=4))
    grid = {n: official_score(labels, shapes, [p[c] for p in preds]) for c, n in enumerate(names)}
    best = max(range(len(names)), key=lambda c: grid[names[c]])
    chosen = [p[best] for p in preds]
    cost = {"tune_s_per_image": float(np.mean(secs)), "tune_wall_min": (time.time() - t0) / 60, "workers": workers,
            "hardware": sift.cpu_name()}
    res = {**csv_metrics(labels, shapes, chosen), "postproc": dict(zip(config.SIFT_GRID, sift.COMBOS[best])),
           "val_S": grid[names[best]], "cost": cost, "grid": grid}
    (out / "sift.metrics.json").write_text(json.dumps(res, indent=2))
    save_predictions(samples, chosen, out / "sift.csv")
    (out / "baselines.json").write_text(json.dumps(trivial(labels, shapes), indent=2))
    print(f"SIFT: {res['postproc']}, S de validação {res['val_S']:.4f}")

def test(samples, params_dir=config.VAL, out=config.TEST, workers=os.cpu_count()):
    params = json.loads((params_dir / "sift.metrics.json").read_text())["postproc"]
    t0 = time.time()
    with Pool(workers, initializer=sift.init_worker, initargs=(params,)) as pool:
        labels, shapes, preds, secs = zip(*pool.imap(sift.predict_worker, samples, chunksize=4))
    cost = {"images": len(samples), "inference_s_per_image": float(np.mean(secs)),
            "total_s_per_image": (time.time() - t0) / len(samples), "workers": workers, "hardware": sift.cpu_name()}
    res = {**csv_metrics(labels, shapes, preds), "postproc": params, "cost": cost}
    (out / "sift.metrics.json").write_text(json.dumps(res, indent=2))
    save_predictions(samples, preds, out / "sift.csv")
    (out / "baselines.json").write_text(json.dumps(trivial(labels, shapes), indent=2))
    print(f"SIFT: S de teste {res['S']:.4f}")

def run():
    config.VAL.mkdir(exist_ok=True)
    if (config.VAL / "sift.metrics.json").exists():
        print("SIFT já ajustado na validação:", config.VAL / "sift.metrics.json")
        return
    tune(load_split("val"))
