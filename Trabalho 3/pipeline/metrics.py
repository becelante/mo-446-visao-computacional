"""
Pós-processamento e métricas, sempre na resolução original da imagem.

O escore S vem da métrica oficial (recodai_f1.py, sem modificações). As complementares pedidas no enunciado
são a detecção por imagem (acurácia, precisão, revocação, F1, matriz de confusão) e a localização (oF1 médio
nas forjadas detectadas); as de pixel e as AUCs são diagnósticos a mais. As instâncias saem de dois modos:
"cc", uma por componente conexo, ou "single", uma máscara com todos.
"""
import json

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from pipeline.recodai_f1 import evaluate_single_image, rle_encode, score

NBINS = 1000
MODES = ("cc", "single")

def to_instances(mask, min_area, mode="cc"):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_area]
    if mode == "single":
        return [np.isin(lab, keep).astype(np.uint8)] if keep else []
    return [(lab == k).astype(np.uint8) for k in keep]

def annotate(instances):
    return rle_encode(list(instances)) if len(instances) else "authentic"

def binary_stats(tp, fp, fn, tn):
    return {
        "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "iou": tp / max(tp + fp + fn, 1),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }

def official_score(labels, shapes, predictions):
    sol = pd.DataFrame({"row_id": range(len(labels)), "annotation": list(labels), "shape": list(shapes)})
    return score(sol, pd.DataFrame({"row_id": sol.row_id, "annotation": list(predictions)}), "row_id")

def csv_metrics(labels, shapes, predictions):
    df = pd.DataFrame({"label": list(labels), "prediction": list(predictions), "shape": list(shapes)})
    y_true, y_pred = (df.label != "authentic").to_numpy(), (df.prediction != "authentic").to_numpy()
    loc = [evaluate_single_image(r.label, r.prediction, r.shape) for r in df[y_true & y_pred].itertuples()]
    counts = [(y_true & y_pred).sum(), (~y_true & y_pred).sum(), (y_true & ~y_pred).sum(), (~y_true & ~y_pred).sum()]
    return {
        "S": official_score(labels, shapes, predictions),
        "baseline_authentic_S": float((~y_true).mean()),
        "localization_oF1": float(np.mean(loc)) if loc else 0.0,
        "image": binary_stats(*map(int, counts)),
    }

class Evaluator:
    def __init__(self, thr=0.5, min_area=100, device="cpu", mode=None):
        self.thr, self.min_area, self.mode = thr, min_area, mode
        self.pos_hist = torch.zeros(NBINS + 1, dtype=torch.long, device=device)
        self.neg_hist = torch.zeros(NBINS + 1, dtype=torch.long, device=device)
        self.pix = np.zeros(4, np.int64)
        self.rows, self.img_score = [], []

    def update(self, prob, gt_inst):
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
        by_mode = {k: csv_metrics(df.label, df["shape"], df[k]) for k in MODES}
        mode = self.mode or max(MODES, key=lambda k: by_mode[k]["S"])
        m = {**by_mode[mode], "instances": mode, "S_by_mode": {k: v["S"] for k, v in by_mode.items()}}
        y_true = (df.label != "authentic").to_numpy()
        m["image"]["auc"] = roc_auc_score(y_true, self.img_score) if 0 < y_true.sum() < len(y_true) else float("nan")
        pix = binary_stats(*map(int, self.pix))
        pos, neg = self.pos_hist.flip(0).cpu().numpy(), self.neg_hist.flip(0).cpu().numpy()
        tpr = np.concatenate([[0], np.cumsum(pos) / max(pos.sum(), 1)])
        fpr = np.concatenate([[0], np.cumsum(neg) / max(neg.sum(), 1)])
        pix["auc"] = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
        m["pixel"] = pix
        return m
