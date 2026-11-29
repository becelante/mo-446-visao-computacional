"""Etapa 2: tune the SIFT baseline on the VALIDATION split only (there are no weights to train).

    python SIFT/tune.py --workers 8

Scores every combination of model.GRID with the official metric and writes resultados_val/sift.metrics.json:
the metrics of the best combination, its parameters ("postproc") and the S of the whole grid.
"""
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # for `common`
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.dataset import DEFAULT_ROOT, DEFAULT_SPLIT_DIR, collect_samples, load_instances, make_splits  # noqa: E402
from common.metrics import annotate, csv_metrics  # noqa: E402
from common.recodai_f1 import score  # noqa: E402
from model import GRID, CopyMoveSIFT, cpu_name  # noqa: E402

COMBOS = list(itertools.product(*GRID.values()))
NAMES = ["_".join(map(str, c)) for c in COMBOS]


def init():
    cv2.setNumThreads(1)  # parallelism comes from the worker processes


def evaluate(sample):
    """Ground truth and the prediction of every combination for one image, from a single SIFT pass."""
    img_path, mask_path, _ = sample
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    t0 = time.perf_counter()
    det, cache, preds = CopyMoveSIFT(img), {}, []
    for ratio, mirror, min_inliers, mask, instances in COMBOS:
        keep = det.kept(ratio, mirror, min_inliers)
        key = (ratio, mirror, keep, mask, instances)  # many combinations give the same masks
        if key not in cache:
            cache[key] = annotate(det.masks(ratio, mirror, keep, mask, instances))
        preds.append(cache[key])
    return annotate(load_instances(mask_path, h, w)), json.dumps([h, w]), preds, time.perf_counter() - t0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=str(DEFAULT_ROOT))
    p.add_argument("--split-dir", default=str(DEFAULT_SPLIT_DIR))
    p.add_argument("--out", default=str(HERE.parent / "resultados_val" / "sift.metrics.json"))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()

    _, val_s, _ = make_splits(collect_samples(a.data_root), split_dir=a.split_dir)
    print(f"validation: {len(val_s)} images, {len(COMBOS)} combinations, {a.workers} workers")
    rows, t0 = [], time.time()
    with Pool(a.workers, initializer=init) as pool:
        for i, r in enumerate(pool.imap(evaluate, val_s, chunksize=4), 1):
            rows.append(r)
            if i % 50 == 0 or i == len(val_s):
                print(f"  {i}/{len(val_s)}", flush=True)
    labels, shapes, preds, secs = zip(*rows)

    sol = pd.DataFrame({"row_id": range(len(labels)), "annotation": labels, "shape": shapes})
    grid = {}
    for c, name in enumerate(NAMES):
        sub = pd.DataFrame({"row_id": sol.row_id, "annotation": [pr[c] for pr in preds]})
        grid[name] = score(sol.copy(), sub, "row_id")
        print(f"{name:28s} val S {grid[name]:.4f}")

    best = max(range(len(COMBOS)), key=lambda c: grid[NAMES[c]])
    params = dict(zip(GRID, COMBOS[best]))
    metrics = csv_metrics(pd.DataFrame({"label": labels, "prediction": [pr[best] for pr in preds], "shape": shapes}))
    cost = {"tune_s_per_image": float(np.mean(secs)), "tune_wall_min": (time.time() - t0) / 60,
            "workers": a.workers, "hardware": cpu_name()}
    res = {**metrics, "postproc": params, "val_S": grid[NAMES[best]], "cost": cost, "grid": grid}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"best: {params} val S {grid[NAMES[best]]:.4f} "
          f"(baseline authentic {metrics['baseline_authentic_S']:.4f}) -> {a.out}")
