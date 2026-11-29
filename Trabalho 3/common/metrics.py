"""Validation metrics: official RecodAI oF1 score S (via the unmodified Kaggle code) plus
pixel-level and image-level detection metrics, all at the original image resolution."""
import json

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from common.recodai_f1 import evaluate_single_image, rle_encode, score

NBINS = 1000  # pixel AUC from probability histograms (exact up to 1e-3 binning, no 100M-pixel sort)


MODES = ("cc", "single")  # one instance per connected component / one instance holding all of them


def to_instances(mask, min_area, mode="cc"):
    """Post-processing: drop components smaller than min_area, then split into instances."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_area]
    if mode == "single":
        return [np.isin(lab, keep).astype(np.uint8)] if keep else []
    return [(lab == k).astype(np.uint8) for k in keep]


def annotate(instances):
    """Submission-format annotation: 'authentic' or the official RLE of each instance."""
    return rle_encode(list(instances)) if len(instances) else "authentic"


def binary_stats(tp, fp, fn, tn):
    return {
        "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "iou": tp / max(tp + fp + fn, 1),
        "confusion_matrix": [[tn, fp], [fn, tp]],  # rows: true (authentic/neg, forged/pos), cols: pred
    }


def csv_metrics(df):
    """df columns: label, prediction, shape (submission format). S, baseline, localization, image metrics."""
    df = df.reset_index(drop=True).assign(row_id=lambda d: d.index)
    sol = df[["row_id", "label", "shape"]].rename(columns={"label": "annotation"})
    sub = df[["row_id", "prediction"]].rename(columns={"prediction": "annotation"})
    S = score(sol.copy(), sub.copy(), row_id_column_name="row_id")

    y_true = (df["label"] != "authentic").to_numpy()
    y_pred = (df["prediction"] != "authentic").to_numpy()
    loc = [evaluate_single_image(r.label, r.prediction, r.shape) for r in df[y_true & y_pred].itertuples()]
    img = binary_stats(*(int(v) for v in [(y_true & y_pred).sum(), (~y_true & y_pred).sum(),
                                          (y_true & ~y_pred).sum(), (~y_true & ~y_pred).sum()]))
    return {
        "S": S,
        "baseline_authentic_S": float((~y_true).mean()),
        "localization_oF1": float(np.mean(loc)) if loc else 0.0,
        "image": img,
    }


class Evaluator:
    """mode=None reports the better of MODES (validation); pass the tuned mode for the test split."""

    def __init__(self, thr=0.5, min_area=100, device="cpu", mode=None):
        self.thr, self.min_area, self.mode = thr, min_area, mode
        self.pos_hist = torch.zeros(NBINS + 1, dtype=torch.long, device=device)
        self.neg_hist = torch.zeros(NBINS + 1, dtype=torch.long, device=device)
        self.pix = np.zeros(4, np.int64)  # tp, fp, fn, tn
        self.rows, self.img_score = [], []

    def update(self, prob, gt_inst):
        """prob: (H, W) float tensor at original resolution; gt_inst: (N, H, W) uint8, N=0 if authentic.
        Returns the predicted annotation (submission format) of self.mode."""
        h, w = prob.shape
        gt_t = torch.from_numpy(gt_inst.max(0) if len(gt_inst) else np.zeros((h, w), np.uint8)).to(prob.device).bool()
        bins = (prob * NBINS).long().clamp_(0, NBINS)
        self.pos_hist += torch.bincount(bins[gt_t], minlength=NBINS + 1)
        self.neg_hist += torch.bincount(bins[~gt_t], minlength=NBINS + 1)

        pred_inst = to_instances((prob > self.thr).cpu().numpy().astype(np.uint8), self.min_area)
        pred = np.max(pred_inst, 0).astype(bool) if pred_inst else np.zeros((h, w), bool)
        gt = gt_t.cpu().numpy()
        self.pix += [(pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum(), (~pred & ~gt).sum()]

        row = {"label": annotate(gt_inst), "cc": annotate(pred_inst), "shape": json.dumps([h, w]),
               "single": annotate([pred.astype(np.uint8)] if pred_inst else [])}
        self.rows.append(row)
        self.img_score.append(prob.max().item())
        return row.get(self.mode)

    def compute(self):
        df = pd.DataFrame(self.rows)
        by_mode = {k: csv_metrics(df[["label", k, "shape"]].rename(columns={k: "prediction"})) for k in MODES}
        mode = self.mode or max(MODES, key=lambda k: by_mode[k]["S"])
        m = {**by_mode[mode], "instances": mode, "S_by_mode": {k: v["S"] for k, v in by_mode.items()}}
        y_true = np.array([r["label"] != "authentic" for r in self.rows])
        m["image"]["auc"] = roc_auc_score(y_true, self.img_score) if 0 < y_true.sum() < len(y_true) else float("nan")

        pix = binary_stats(*(int(v) for v in self.pix))
        pos, neg = self.pos_hist.flip(0).cpu().numpy(), self.neg_hist.flip(0).cpu().numpy()
        tpr = np.concatenate([[0], np.cumsum(pos) / max(pos.sum(), 1)])
        fpr = np.concatenate([[0], np.cumsum(neg) / max(neg.sum(), 1)])
        pix["auc"] = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
        m["pixel"] = pix
        return m
