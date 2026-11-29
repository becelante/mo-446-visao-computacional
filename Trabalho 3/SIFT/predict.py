"""Etapa 5: SIFT baseline on a local split, with the parameters tuned on validation (run ONCE on test).

    python SIFT/predict.py --split test --out resultados_teste/sift.csv
    python score.py resultados_teste/sift.csv

Same CSV format as predict.py (case_id, annotation, image), plus <out>.metrics.json.
"""
import argparse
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
from model import GRID, CopyMoveSIFT, cpu_name  # noqa: E402

PARAMS = None


def init(params):
    global PARAMS
    PARAMS = params
    cv2.setNumThreads(1)  # parallelism comes from the worker processes


def run(sample):
    img_path, mask_path, _ = sample
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    t0 = time.perf_counter()
    pred = annotate(CopyMoveSIFT(img).predict(**PARAMS))
    return pred, time.perf_counter() - t0, annotate(load_instances(mask_path, h, w)), json.dumps([h, w])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--params", default=str(HERE.parent / "resultados_val" / "sift.metrics.json"),
                   help="written by SIFT/tune.py")
    p.add_argument("--data-root", default=str(DEFAULT_ROOT))
    p.add_argument("--split-dir", default=str(DEFAULT_SPLIT_DIR))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()

    tuned = json.loads(Path(a.params).read_text())
    params = {k: tuned["postproc"][k] for k in GRID}
    print(f"SIFT baseline {params} (val S {tuned['val_S']:.4f})")
    parts = make_splits(collect_samples(a.data_root), split_dir=a.split_dir)
    samples = parts[["val", "test"].index(a.split) + 1]

    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(params,)) as pool:
        preds, secs, labels, shapes = zip(*pool.imap(run, samples, chunksize=4))
    rows = [{"case_id": cid, "annotation": ann, "image": Path(img).relative_to(a.data_root).as_posix()}
            for (img, _, cid), ann in zip(samples, preds)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)

    cost = {"images": len(rows), "inference_s_per_image": float(np.mean(secs)),
            "total_s_per_image": (time.time() - t0) / max(len(rows), 1), "workers": a.workers, "hardware": cpu_name()}
    m = {**csv_metrics(pd.DataFrame({"label": labels, "prediction": preds, "shape": shapes})),
         "postproc": params, "cost": cost}
    Path(a.out).with_suffix(".metrics.json").write_text(json.dumps(m, indent=2))
    print(f"wrote {a.out}\n" + json.dumps(m, indent=2))
