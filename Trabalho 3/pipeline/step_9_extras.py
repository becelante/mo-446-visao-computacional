"""
Extras do enunciado, em extras/, ambos na validação (o teste continua usado uma única vez):

  robustez   S do modelo final e do baseline SIFT com a imagem comprimida em JPEG, reduzida ou com ruído gaussiano
             (config.PERTURBATIONS), mantendo o pós-processamento escolhido antes -> robustez.json, robustez.png
  mapas      o que o modelo aprendeu, em config.VISUALIZED imagens: a probabilidade prevista, a maior similaridade
             que a autocorrelação acha para cada posição em outro ponto da imagem e o quanto o módulo altera as
             features -> mapas.png
"""
import json
import os
from multiprocessing import Pool

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from pipeline import config, sift
from pipeline.dataset import load_instances, load_split
from pipeline.inference import best_run, device, load_run, prob_map
from pipeline.metrics import Evaluator, annotate, csv_metrics

def label(kind, value):
    return kind if value is None else f"{kind}_{value}"

def perturb(img, kind, value, seed):
    if kind == "jpeg":
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, value])[1], cv2.IMREAD_COLOR)
    if kind == "escala":
        return cv2.resize(img, None, fx=value, fy=value, interpolation=cv2.INTER_AREA)
    if kind == "ruido":
        return np.clip(img + np.random.default_rng(seed).normal(0, value, img.shape), 0, 255).astype(np.uint8)
    return img

def summary(m):
    return {"S": m["S"], "localization_oF1": m["localization_oF1"], "image": m["image"]}

def robustness_net(run_dir, samples):
    model, _, pp = load_run(run_dir)
    evs = {label(k, v): Evaluator(pp["thr"], pp["min_area"], device(), pp["instances"]) for k, v in config.PERTURBATIONS}
    for i, (img_path, mask_path, _) in enumerate(samples):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        for k, v in config.PERTURBATIONS:
            x = perturb(img, k, v, i)
            evs[label(k, v)].update(prob_map(model, cv2.cvtColor(x, cv2.COLOR_BGR2RGB)),
                                    load_instances(mask_path, *x.shape[:2]))
        if (i + 1) % 100 == 0:
            print(f"  {run_dir.name}: {i + 1}/{len(samples)}", flush=True)
    return {n: summary(ev.compute()) for n, ev in evs.items()}

def sift_worker(item):
    i, (img_path, mask_path, _) = item
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    out = []
    for k, v in config.PERTURBATIONS:
        x = perturb(img, k, v, i)
        h, w = x.shape[:2]
        out.append((annotate(load_instances(mask_path, h, w)), json.dumps([h, w]),
                    annotate(sift.CopyMoveSIFT(x).predict(**sift._params))))
    return out

def robustness_sift(samples, params, workers=os.cpu_count()):
    with Pool(workers, initializer=sift.init_worker, initargs=(params,)) as pool:
        rows = pool.map(sift_worker, enumerate(samples), chunksize=4)
    res = {}
    for j, (k, v) in enumerate(config.PERTURBATIONS):
        labels, shapes, preds = zip(*[r[j] for r in rows])
        res[label(k, v)] = summary(csv_metrics(labels, shapes, preds))
    return res

def plot_robustness(res, out):
    axes = {"jpeg": ("Compressão JPEG", "qualidade", 100), "escala": ("Redução", "fator", 1.0),
            "ruido": ("Ruído gaussiano", "desvio padrão", 0)}
    names = {"sift": "Baseline SIFT", "vit_selfcorr": "SegFormer-B2 + autocorrelação"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for a, (kind, (title, xlabel, x0)) in zip(ax, axes.items()):
        for model, r in res.items():
            xs = [x0] + [v for k, v in config.PERTURBATIONS if k == kind]
            ys = [r["original"]["S"]] + [r[label(kind, v)]["S"] for v in xs[1:]]
            a.plot(xs, ys, "o-", label=names.get(model, model))
        a.set(xlabel=xlabel, title=title)
        a.grid(alpha=0.3)
    ax[0].set_ylabel("S na validação")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out / "robustez.png", dpi=120)
    plt.close(fig)

def pick(samples, n=config.VISUALIZED):
    per_image = config.VAL / "vit_selfcorr.por_imagem.csv"
    if not per_image.exists():
        return samples[:n]
    df = pd.read_csv(per_image, dtype={"case_id": str})
    forged = df[df.label == "forged"]
    chosen = list(forged[forged.pred_forged].nlargest(n - 3, "score").image)
    chosen += list(forged[~forged.pred_forged].head(2).image) + list(df[df.label == "authentic"].head(1).image)
    by_rel = {s[0].relative_to(config.DATA).as_posix(): s for s in samples}
    return [by_rel[r] for r in chosen if r in by_rel] or samples[:n]

@torch.no_grad()
def maps(run_dir, samples, out):
    model, _, _ = load_run(run_dir)
    if model.corr is None:
        return
    feats = {}
    hook = model.corr.register_forward_hook(lambda m, inp, outp: feats.update(f=inp[0]))
    chosen = pick(samples)
    fig, ax = plt.subplots(len(chosen), 4, figsize=(14, 3.2 * len(chosen)), squeeze=False)
    titles = ("imagem e verdade (verde)", "probabilidade prevista", "maior similaridade fora da vizinhança",
              "contribuição da autocorrelação")
    for row, (img_path, mask_path, cid) in zip(ax, chosen):
        img = cv2.cvtColor(cv2.imread(str(img_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        prob = prob_map(model, img).cpu().numpy()
        sim = model.corr.similarity(feats["f"])
        contribution = model.corr.out(sim).norm(dim=1)[0].cpu().numpy()
        gt = load_instances(mask_path, *img.shape[:2])
        shown = img.copy()
        if len(gt):
            contours, _ = cv2.findContours(gt.max(0), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(shown, contours, -1, (0, 255, 0), max(2, img.shape[1] // 300))
        size = img.shape[1::-1]
        panels = (shown, prob, cv2.resize(sim[0, 0].cpu().numpy(), size), cv2.resize(contribution, size))
        for a, p, t, scale in zip(row, panels, titles, (None, (0, 1), None, None)):
            a.imshow(p, cmap=None if p.ndim == 3 else "magma", vmin=scale and scale[0], vmax=scale and scale[1])
            a.set_title(f"{t}\n{cid}" if t == titles[0] else t, fontsize=9)
            a.axis("off")
    hook.remove()
    fig.tight_layout()
    fig.savefig(out / "mapas.png", dpi=110)
    plt.close(fig)

def run():
    config.EXTRAS.mkdir(exist_ok=True)
    val = load_split("val")
    final = best_run()
    if not (config.EXTRAS / "robustez.json").exists():
        params = json.loads((config.VAL / "sift.metrics.json").read_text())["postproc"]
        res = {final: robustness_net(config.run_dir(final), val), "sift": robustness_sift(val, params)}
        (config.EXTRAS / "robustez.json").write_text(json.dumps(res, indent=2))
    res = json.loads((config.EXTRAS / "robustez.json").read_text())
    plot_robustness(res, config.EXTRAS)
    maps(config.run_dir(final), val, config.EXTRAS)
    for n, r in res.items():
        print(n, {k: round(v["S"], 3) for k, v in r.items()})
