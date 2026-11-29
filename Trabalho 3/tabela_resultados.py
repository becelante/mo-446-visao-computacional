"""Collect resultados_val/*.metrics.json and resultados_teste/*.metrics.json into one table.

python tabela_resultados.py   ->  prints markdown and writes resultados.csv
"""
import json
from pathlib import Path

import pandas as pd

NAMES = {"sift": "Baseline SIFT", "cnn": "ConvNeXtV2 + UperNet", "vit": "SegFormer-B2",
         "vit_selfcorr": "SegFormer-B2 + autocorrelação",
         "vit_no_jpeg": "↳ autocorr. sem JPEG", "vit_bce_only": "↳ autocorr. só BCE"}


def row(f):
    m = json.loads(f.read_text())
    pp, px, im = m["postproc"], m.get("pixel", {}), m["image"]  # SIFT has no probabilities: no pixel metrics or AUC
    (tn, fp), (fn, tp) = im["confusion_matrix"]
    post = (f"{pp['instances']}, thr {pp['thr']}, área {pp['min_area']}" if "thr" in pp else
            f"{pp['instances']}, razão {pp['ratio']}, inliers {pp['min_inliers']}, máscara {pp['mask']}")
    return {"split": f.parent.name.replace("resultados_", ""), "modelo": NAMES.get(f.name.split(".")[0], f.stem),
            "S (oF1)": m["S"], "oF1 localização": m["localization_oF1"], "baseline autêntica": m["baseline_authentic_S"],
            "pixel F1": px.get("f1", "–"), "pixel IoU": px.get("iou", "–"), "pixel AUC": px.get("auc", "–"),
            "pixel prec.": px.get("precision", "–"), "pixel rec.": px.get("recall", "–"), "img acc.": im["accuracy"],
            "img AUC": im.get("auc", "–"), "img prec.": im["precision"], "img rec.": im["recall"], "img F1": im["f1"],
            "img TN/FP/FN/TP": f"{tn}/{fp}/{fn}/{tp}", "pós-proc.": post,
            "s/imagem": m["cost"].get("inference_s_per_image", "–")}


rows = [row(f) for d in ("resultados_val", "resultados_teste") for f in sorted(Path(d).glob("*.metrics.json"))]
order = list(NAMES.values())
df = pd.DataFrame(rows)
df["_o"] = df.modelo.map(order.index)
df = df.sort_values(["split", "_o"], ascending=[False, True]).drop(columns="_o")
df.to_csv("resultados.csv", index=False)
for split, g in df.groupby("split", sort=False):
    print(f"\n### {split}\n")
    g = g.drop(columns="split")
    cells = [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in r] for r in g.itertuples(index=False)]
    print("| " + " | ".join(g.columns) + " |\n|" + "---|" * len(g.columns))
    print("\n".join("| " + " | ".join(c) + " |" for c in cells))
