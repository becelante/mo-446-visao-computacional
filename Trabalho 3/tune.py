"""Etapa 4: choose post-processing (pixel threshold, min area, instance mode) on the VALIDATION split only.

    python tune.py --run-dir CNN/checkpoints

Writes <run-dir>/postproc.json with the best setting, its val S and the whole grid.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.dataset import collect_samples, load_instances, make_splits
from common.infer import load_run, predict_probs
from common.metrics import MODES, annotate, to_instances
from common.recodai_f1 import score

p = argparse.ArgumentParser()
p.add_argument("--run-dir", required=True)
p.add_argument("--thrs", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
p.add_argument("--areas", type=int, nargs="+", default=[0, 50, 100, 250, 500, 1000, 2500])
a = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
model, args, _ = load_run(a.run_dir, device)
_, val_s, _ = make_splits(collect_samples(args["data_root"]), args["val_frac"], args["test_frac"],
                          args["seed"], args["split_dir"])

labels, shapes = [], []
preds = {(i, t, m): [] for i in MODES for t in a.thrs for m in a.areas}
paths = [s[0] for s in val_s]
for (img_path, mask_path, _), (_, prob, _) in zip(val_s, predict_probs(model, paths, args["img_size"], device)):
    h, w = prob.shape
    labels.append(annotate(load_instances(mask_path, h, w)))
    shapes.append(json.dumps([h, w]))
    for t in a.thrs:
        binary = (prob > t).cpu().numpy().astype(np.uint8)
        for m in a.areas:
            for i in MODES:
                preds[(i, t, m)].append(annotate(to_instances(binary, m, i)))

sol = pd.DataFrame({"row_id": range(len(labels)), "annotation": labels, "shape": shapes})
grid = {}
for (i, t, m), ann in preds.items():
    key = f"{i}_{t}_{m}"
    grid[key] = score(sol.copy(), pd.DataFrame({"row_id": sol.row_id, "annotation": ann}), "row_id")
    print(f"{i:6s} thr {t:.2f} min_area {m:5d}: val S {grid[key]:.4f}")

best = max(grid, key=grid.get)
i, t, m = best.split("_")
res = {"instances": i, "thr": float(t), "min_area": int(m), "val_S": grid[best], "grid": grid}
Path(a.run_dir, "postproc.json").write_text(json.dumps(res, indent=2))
print(f"best: {i} thr {t} min_area {m} val S {grid[best]:.4f} -> {Path(a.run_dir, 'postproc.json')}")
