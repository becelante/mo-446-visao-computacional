"""Compute S with the official RecodAI metric from a predictions CSV (case_id, annotation, image).

    python score.py predicoes_teste.csv

Ground truth is rebuilt from the competition masks and encoded with the official rle_encode.
Also prints the 'authentic' baseline, localization oF1 and image-level detection metrics.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image

from common.dataset import DEFAULT_ROOT, load_instances
from common.metrics import annotate, csv_metrics

p = argparse.ArgumentParser()
p.add_argument("csv")
p.add_argument("--data-root", default=str(DEFAULT_ROOT))
a = p.parse_args()

root = Path(a.data_root)
sub = pd.read_csv(a.csv, dtype=str, keep_default_na=False)
labels, shapes = [], []
for rel in sub["image"]:
    img = root / rel
    w, h = Image.open(img).size
    if img.parent.name == "forged":
        mask = root / "train_masks" / f"{img.stem}.npy"
    elif img.parent.name == "supplemental_images":
        mask = root / "supplemental_masks" / f"{img.stem}.npy"
    else:
        mask = None
    labels.append(annotate(load_instances(mask, h, w)))
    shapes.append(json.dumps([h, w]))

m = csv_metrics(pd.DataFrame({"label": labels, "prediction": sub["annotation"], "shape": shapes}))
print(json.dumps(m, indent=2))
