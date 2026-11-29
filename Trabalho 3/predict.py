"""Generate predictions in the Kaggle submission format.

Local test partition (Etapa 5, run ONCE at the end):
    python predict.py --split test --out predicoes_teste.csv
Kaggle notebook (Etapa 6, internet off):
    python predict.py --run-dir <weights dir> --images /kaggle/input/<comp>/test_images --out submission.csv

--run-dir auto (default) picks the architecture with the best validation S (from tune.py).
In --split mode the CSV has an extra `image` column, because authentic and forged versions of a
case share the same case_id; score.py uses it to find the ground truth.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.dataset import collect_samples, load_instances, make_splits
from common.infer import best_run, load_run, predict_probs
from common.metrics import Evaluator, annotate, to_instances

p = argparse.ArgumentParser()
p.add_argument("--run-dir", default="auto")
p.add_argument("--split", choices=["val", "test"], help="local partition from splits/*.csv")
p.add_argument("--images", help="folder of images to predict (e.g. Kaggle test_images)")
p.add_argument("--out", required=True)
p.add_argument("--data-root", help="override args.json (e.g. running away from the cluster)")
p.add_argument("--split-dir", help="override args.json")
a = p.parse_args()
assert bool(a.split) != bool(a.images), "use exactly one of --split / --images"

device = "cuda" if torch.cuda.is_available() else "cpu"
run_dir = best_run() if a.run_dir == "auto" else Path(a.run_dir)
model, args, pp = load_run(run_dir, device)
args.update({k: v for k, v in (("data_root", a.data_root), ("split_dir", a.split_dir)) if v})
print(f"model {args['model']} from {run_dir} | thr {pp['thr']} min_area {pp['min_area']} instances {pp['instances']}")

if a.split:
    parts = make_splits(collect_samples(args["data_root"]), args["val_frac"], args["test_frac"],
                        args["seed"], args["split_dir"])
    samples = parts[["val", "test"].index(a.split) + 1]
    ev = Evaluator(pp["thr"], pp["min_area"], device, pp["instances"])
else:
    samples = [(p, None, p.stem) for p in sorted(Path(a.images).glob("*.png"))]

rows, infer_s, t0 = [], [], time.time()
for (img_path, mask_path, case_id), (_, prob, dt) in zip(
        samples, predict_probs(model, [s[0] for s in samples], args["img_size"], device)):
    infer_s.append(dt)
    if a.split:
        ann = ev.update(prob, load_instances(mask_path, *prob.shape))
        rows.append({"case_id": case_id, "annotation": ann,
                     "image": Path(img_path).relative_to(args["data_root"]).as_posix()})
    else:
        binary = (prob > pp["thr"]).cpu().numpy().astype(np.uint8)
        rows.append({"case_id": case_id, "annotation": annotate(to_instances(binary, pp["min_area"], pp["instances"]))})

pd.DataFrame(rows).to_csv(a.out, index=False)
gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
cost = {"images": len(rows), "inference_s_per_image": float(np.mean(infer_s)),
        "total_s_per_image": (time.time() - t0) / max(len(rows), 1), "hardware": gpu}
print(f"wrote {a.out} | {json.dumps(cost)}")

if a.split:  # full metric set incl. pixel AUC / image AUC (needs probabilities, not in the CSV)
    m = {**ev.compute(), "postproc": pp, "run_dir": str(run_dir), "cost": cost}
    Path(a.out).with_suffix(".metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps({k: m[k] for k in ("S", "baseline_authentic_S", "localization_oF1", "image", "pixel")}, indent=2))
