"""Per-image error analysis of a predictions CSV (from predict.py --split val|test).

python analise_erros.py resultados_teste/*.csv     -> resultados_teste/<name>.erros.json + per-image CSV

Error types (PDF, Etapa 7): false positives on authentic images, missed regions, fragmented masks.
A ground-truth region (connected component of the union of the instance masks) counts as missed
when the prediction covers less than 10% of it.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from common.dataset import DEFAULT_ROOT, load_instances
from common.recodai_f1 import oF1_score, rle_decode

MISSED = 0.10
IMG_SIZE, STRIDE = 512, 8


def gt_mask_path(root, rel):
    img = root / rel
    if img.parent.name == "forged":
        return root / "train_masks" / f"{img.stem}.npy"
    if img.parent.name == "supplemental_images":
        return root / "supplemental_masks" / f"{img.stem}.npy"
    return None


def analyse(csv, root=Path(DEFAULT_ROOT)):
    sub = pd.read_csv(csv, dtype=str, keep_default_na=False)
    imgs, regs = [], []
    for case_id, ann, rel in sub[["case_id", "annotation", "image"]].itertuples(index=False):
        w, h = Image.open(root / rel).size
        gt = load_instances(gt_mask_path(root, rel), h, w)
        preds = [] if ann == "authentic" else [rle_decode(r, (h, w)) for r in ann.split(";")]
        pred = np.max(preds, 0).astype(np.uint8) if preds else np.zeros((h, w), np.uint8)
        n_pred_cc = cv2.connectedComponents(pred, connectivity=8)[0] - 1
        row = dict(case_id=case_id, image=rel, label="forged" if len(gt) else "authentic", h=h, w=w,
                   mpix=h * w / 1e6, aspect=max(h, w) / min(h, w), pred_forged=bool(preds),
                   pred_area_frac=float(pred.mean()), pred_components=n_pred_cc)
        if len(gt):
            union = gt.max(0)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
            row["gt_components"] = n - 1
            row["score"] = float(oF1_score(preds, list(gt))) if preds else 0.0
            inter = (pred & union).sum()
            row["pix_precision"] = inter / max(pred.sum(), 1)
            row["pix_recall"] = inter / union.sum()
            for k in range(1, n):
                area = int(stats[k, cv2.CC_STAT_AREA])
                cover = float(pred[lab == k].mean())
                regs.append(dict(case_id=case_id, area=area, cover=cover, missed=cover < MISSED,
                                 side_cells=np.sqrt(area * IMG_SIZE ** 2 / (h * w)) / STRIDE))
        else:
            row["score"] = float(not preds)
        imgs.append(row)
    return pd.DataFrame(imgs), pd.DataFrame(regs)


def summary(df, reg):
    a, f = df[df.label == "authentic"], df[df.label == "forged"]
    det = f[f.pred_forged]
    bins = pd.cut(reg.side_cells, [0, 3, 10, np.inf], labels=["<3", "3-10", ">10"], right=False)
    size = pd.cut(df.mpix, [0, 0.26, 1, np.inf], labels=["<=0.26MP", "0.26-1MP", ">1MP"])
    return {
        "S": df.score.mean(),
        "fp_authentic": {"n": int(a.pred_forged.sum()), "of": len(a), "rate": a.pred_forged.mean(),
                         "mean_area_frac": a[a.pred_forged].pred_area_frac.mean()},
        "fn_forged": {"n": int((~f.pred_forged).sum()), "of": len(f), "rate": (~f.pred_forged).mean()},
        "missed_regions": {"n": int(reg.missed.sum()), "of": len(reg), "rate": reg.missed.mean(),
                           "rate_in_detected": reg[reg.case_id.isin(det.case_id)].missed.mean(),
                           "rate_by_side_cells": reg.groupby(bins, observed=False).missed.mean().to_dict(),
                           "n_by_side_cells": reg.groupby(bins, observed=False).size().to_dict()},
        "fragmented": {"rate_in_detected": (det.pred_components > det.gt_components).mean(),
                       "mean_pred_components": det.pred_components.mean(),
                       "mean_gt_components": det.gt_components.mean()},
        "detected_forged": {"oF1_mean": det.score.mean(), "oF1_ge_0.5": (det.score >= 0.5).mean(),
                            "pix_precision": det.pix_precision.mean(), "pix_recall": det.pix_recall.mean()},
        "S_by_image_size": df.groupby(size, observed=False).score.mean().to_dict(),
        "n_by_image_size": df.groupby(size, observed=False).size().to_dict(),
        "S_aspect_gt_3": df[df.aspect > 3].score.mean(), "S_aspect_le_3": df[df.aspect <= 3].score.mean(),
    }


if __name__ == "__main__":
    for csv in map(Path, sys.argv[1:]):
        df, reg = analyse(csv)
        s = summary(df, reg)
        df.to_csv(csv.with_suffix(".por_imagem.csv"), index=False)
        csv.with_suffix(".erros.json").write_text(json.dumps(s, indent=2, default=float))
        print(csv.name, json.dumps(s, indent=1, default=float))
