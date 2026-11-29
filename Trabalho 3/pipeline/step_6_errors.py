"""
Análise de erros, por imagem, de cada CSV de predição em resultados_val/ e resultados_teste/.

Para cada <modelo>.csv grava <modelo>.erros.json (resumo) e <modelo>.por_imagem.csv. Tipos de erro do enunciado:
falsos positivos em autênticas, regiões perdidas (a predição cobre menos de 10% de um componente conexo da
verdade) e máscaras fragmentadas (mais componentes previstos que na verdade).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from pipeline import config
from pipeline.dataset import load_instances, mask_path_of
from pipeline.recodai_f1 import oF1_score, rle_decode

MISSED = 0.10

def analyse(csv):
    sub = pd.read_csv(csv, dtype=str, keep_default_na=False)
    imgs, regs = [], []
    for case_id, ann, rel in sub[["case_id", "annotation", "image"]].itertuples(index=False):
        w, h = Image.open(config.DATA / rel).size
        gt = load_instances(mask_path_of(rel), h, w)
        preds = [] if ann == "authentic" else [rle_decode(r, (h, w)) for r in ann.split(";")]
        pred = np.max(preds, 0).astype(np.uint8) if preds else np.zeros((h, w), np.uint8)
        row = dict(case_id=case_id, image=rel, label="forged" if len(gt) else "authentic", h=h, w=w,
                   mpix=h * w / 1e6, aspect=max(h, w) / min(h, w), pred_forged=bool(preds),
                   pred_area_frac=float(pred.mean()), pred_components=cv2.connectedComponents(pred, connectivity=8)[0] - 1)
        if not len(gt):
            row["score"] = float(not preds)
            imgs.append(row)
            continue
        union = gt.max(0)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
        inter = (pred & union).sum()
        row.update(gt_components=n - 1, score=float(oF1_score(preds, list(gt))) if preds else 0.0,
                   pix_precision=inter / max(pred.sum(), 1), pix_recall=inter / union.sum())
        for k in range(1, n):
            area, cover = int(stats[k, cv2.CC_STAT_AREA]), float(pred[lab == k].mean())
            regs.append(dict(case_id=case_id, area=area, cover=cover, missed=cover < MISSED,
                             side_cells=np.sqrt(area * config.IMG_SIZE ** 2 / (h * w)) / config.STRIDE))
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

def write(csv):
    csv = Path(csv)
    df, reg = analyse(csv)
    df.to_csv(csv.with_suffix(".por_imagem.csv"), index=False)
    csv.with_suffix(".erros.json").write_text(json.dumps(summary(df, reg), indent=2, default=float))
    print(f"{csv}: S {df.score.mean():.4f}")

def run():
    for d in (config.VAL, config.TEST):
        for csv in sorted(d.glob("*.csv")):
            if not csv.name.endswith(".por_imagem.csv"):
                write(csv)
