"""
Etapa 1: análise exploratória dos dados de treino, em eda/.

  imagens.csv   uma linha por imagem: tamanho, cor, intensidade, estatísticas da máscara e partição
  regioes.csv   uma linha por região conexa de cada máscara forjada (lado medido em células de 8 px a 512)
  pares.csv     pares autêntica/forjada do mesmo case_id: onde diferem e se a máscara cobre a diferença
  resumo.txt    as tabelas, a organização das máscaras e o oF1 máximo com pixels perfeitos na validação
  *.png         tamanhos, máscaras, regiões, distância entre origem e cópia e exemplos
"""
from collections import Counter

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline import config
from pipeline.dataset import collect_samples, load_instances, make_splits
from pipeline.metrics import to_instances
from pipeline.recodai_f1 import oF1_score

def image_row(img_path, mask_path, case_id, source):
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    h, w = img.shape[:2]
    ch = 1 if img.ndim == 2 else img.shape[2]
    bgr = img if ch == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR if ch == 1 else cv2.COLOR_BGRA2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    row = dict(case_id=case_id, source=source, label="forged" if mask_path is not None else "authentic",
               h=h, w=w, aspect=w / h, mpix=h * w / 1e6, channels=ch,
               is_gray=bool(ch == 1 or (np.abs(bgr[..., 0].astype(int) - bgr[..., 2]).max() <= 2)),
               mean=float(gray.mean()), std=float(gray.std()), white_frac=float((gray > 245).mean()))
    regions = []
    inst = load_instances(mask_path, h, w)
    row["n_masks"] = len(inst)
    if not len(inst):
        row["forged_frac"], row["n_regions"] = 0.0, 0
        return row, regions
    union = inst.max(0)
    row["forged_frac"] = float(union.mean())
    n, _, stats, cent = cv2.connectedComponentsWithStats(union, connectivity=8)
    row["n_regions"] = n - 1
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        cells = np.sqrt(area * (config.IMG_SIZE / h) * (config.IMG_SIZE / w)) / config.STRIDE
        regions.append(dict(case_id=case_id, source=source, area=area, area_frac=area / (h * w),
                            bbox_w=int(stats[k, cv2.CC_STAT_WIDTH]), bbox_h=int(stats[k, cv2.CC_STAT_HEIGHT]),
                            cx=cent[k, 0] / w, cy=cent[k, 1] / h, side_cells=cells))
    if n > 2:
        a, b = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:2] + 1
        row["copy_dist"] = float(np.hypot(*(cent[a] - cent[b])) / np.hypot(h, w))
    return row, regions

def pair_check(samples):
    by_case = {}
    for img, mask, cid in samples:
        by_case.setdefault(cid, {})["forged" if mask is not None else "authentic"] = (img, mask)
    rows = []
    for cid, d in by_case.items():
        if len(d) < 2:
            continue
        a = cv2.imread(str(d["authentic"][0]), cv2.IMREAD_COLOR)
        f = cv2.imread(str(d["forged"][0]), cv2.IMREAD_COLOR)
        if a.shape != f.shape:
            rows.append(dict(case_id=cid, same_size=False))
            continue
        diff = np.abs(a.astype(int) - f).max(2) > 10
        mask = load_instances(d["forged"][1], *a.shape[:2]).max(0) > 0
        rows.append(dict(case_id=cid, same_size=True, diff_frac=float(diff.mean()), mask_frac=float(mask.mean()),
                         diff_in_mask=float(diff[mask].mean()) if mask.any() else np.nan,
                         diff_outside=float(diff[~mask].mean())))
    return pd.DataFrame(rows)

def mask_organisation(val):
    forged = [s for s in val if s[1] is not None]
    masks, comps, cc, single = Counter(), Counter(), [], []
    for img, mask_path, _ in forged:
        h, w = cv2.imread(str(img), cv2.IMREAD_UNCHANGED).shape[:2]
        gt = load_instances(mask_path, h, w)
        union = gt.max(0)
        masks[len(gt)] += 1
        for g in gt:
            comps[len(to_instances(g, 1))] += 1
        pred = to_instances(union, 100)
        cc.append(oF1_score(pred, list(gt)) if pred else 0.0)
        single.append(oF1_score([union], list(gt)))
    return ["\n== Organização das máscaras (forjadas da validação) ==",
            f"forjadas: {len(forged)}",
            f"máscaras por imagem: {dict(sorted(masks.items()))}",
            f"componentes conexos por máscara: {dict(sorted(comps.items()))}",
            f"oF1 máximo com pixels perfeitos, uma instância por componente: {np.mean(cc):.3f}",
            f"oF1 máximo com pixels perfeitos, máscara única:               {np.mean(single):.3f}"]

def summary(df, reg, pairs, val):
    f = df[df.label == "forged"]
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    txt = ["== Contagens ==", df.groupby(["source", "label"]).size().to_string(),
           "\n== Partição (imagens x classe) ==", df.groupby(["split", "label"]).size().unstack(fill_value=0).to_string(),
           "\n== Tamanho / cor por classe ==",
           df.groupby("label")[["h", "w", "mpix", "aspect", "mean", "std", "white_frac"]].describe().T.round(3).to_string(),
           f"\ncinza: {df.is_gray.mean():.1%} | canais: {df.channels.value_counts().to_dict()}",
           f"tamanhos distintos: {df.groupby(['h', 'w']).ngroups} | mais comuns: "
           f"{df.groupby(['h', 'w']).size().nlargest(5).to_dict()}",
           "\n== Máscaras (forjadas) ==",
           f.groupby("source")[["forged_frac", "n_masks", "n_regions", "copy_dist"]].describe().T.round(3).to_string(),
           f"\nmáscaras por imagem: {f.n_masks.value_counts().sort_index().to_dict()}",
           f"regiões por imagem: {f.n_regions.value_counts().sort_index().to_dict()}",
           f"imagens com >=2 regiões: {(f.n_regions >= 2).mean():.1%}",
           "\n== Regiões ==", reg[["area", "area_frac", "bbox_w", "bbox_h", "side_cells"]].describe().T.round(3).to_string(),
           f"\nregiões < 1 célula: {(reg.side_cells < 1).mean():.1%} | < 3 células: {(reg.side_cells < 3).mean():.1%}"]
    ok = pairs[pairs.same_size]
    txt += ["\n== Pares autêntica/forjada do mesmo case_id ==", f"pares: {len(pairs)} | mesmo tamanho: {len(ok)}",
            ok[["diff_frac", "mask_frac", "diff_in_mask", "diff_outside"]].describe().T.round(4).to_string(),
            "diff_outside ~0: só a região da máscara mudou. diff_in_mask ~0.5: a máscara marca origem e cópia, "
            "mas só a cópia muda."]
    return "\n".join(txt + mask_organisation(val))

def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(config.EDA / name, dpi=120)
    plt.close(fig)

def figures(df, reg):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for lab, g in df.groupby("label"):
        ax[0].scatter(g.w, g.h, s=6, alpha=0.5, label=lab)
    ax[0].set(xlabel="largura", ylabel="altura", title="Tamanho das imagens")
    ax[0].legend()
    ax[1].hist(df.aspect, bins=50)
    ax[1].set(xlabel="largura / altura", title="Proporção (o modelo redimensiona para 1:1)")
    ax[2].hist(np.log10(df.mpix), bins=50)
    ax[2].set(xlabel="log10 megapixels", title="Resolução")
    save_figure(fig, "tamanhos.png")
    f = df[df.label == "forged"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(f.forged_frac * 100, bins=50)
    ax[0].set(xlabel="% da imagem forjada", title="Área forjada por imagem")
    for a, col, title in ((ax[1], "n_masks", "Máscaras por imagem"), (ax[2], "n_regions", "Regiões por imagem")):
        vc = f[col].value_counts().sort_index()
        a.bar(vc.index.astype(str), vc.values)
        a.set(xlabel="máscaras (canais do .npy)" if col == "n_masks" else "componentes conexos", title=title)
    save_figure(fig, "mascaras.png")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(np.log10(reg.area), bins=50)
    ax[0].set(xlabel="log10 área (px, resolução original)", title="Tamanho das regiões")
    ax[1].hist(reg.side_cells.clip(upper=40), bins=40)
    ax[1].axvline(1, color="r", ls="--", label="1 célula (8 px a 512)")
    ax[1].set(xlabel="lado em células de 8 px após redimensionar para 512", title="Regiões vistas pela autocorrelação")
    ax[1].legend()
    h = ax[2].hist2d(reg.cx, reg.cy, bins=20, range=[[0, 1], [0, 1]], cmap="viridis")
    ax[2].invert_yaxis()
    fig.colorbar(h[3], ax=ax[2])
    ax[2].set(xlabel="x", ylabel="y", title="Posição das regiões (centróide)")
    save_figure(fig, "regioes.png")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(f.copy_dist.dropna(), bins=40)
    ax.set(xlabel="distância / diagonal", title="Distância entre origem e cópia")
    save_figure(fig, "distancia_copia.png")

def examples(df, samples, n=6, seed=0):
    paths = {(cid, m is not None): (img, m) for img, m, cid in samples}
    pick = df[df.label == "forged"].sample(min(n, (df.label == "forged").sum()), random_state=seed)
    fig, ax = plt.subplots(2, len(pick), figsize=(3 * len(pick), 6), squeeze=False)
    for j, cid in enumerate(pick.case_id):
        img_path, mask_path = paths[(cid, True)]
        img = cv2.cvtColor(cv2.imread(str(img_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        inst = load_instances(mask_path, *img.shape[:2])
        over = img.copy()
        for k, m in enumerate(inst):
            over[m > 0] = (0.5 * over[m > 0] + 0.5 * np.array(plt.cm.tab10(k)[:3]) * 255).astype(np.uint8)
        ax[0, j].imshow(img)
        ax[1, j].imshow(over)
        ax[0, j].set_title(f"{cid}  {img.shape[1]}x{img.shape[0]}", fontsize=8)
        ax[1, j].set_title(f"{len(inst)} máscara(s)", fontsize=8)
    for a in ax.flat:
        a.axis("off")
    save_figure(fig, "exemplos.png")

def run(samples=None):
    config.EDA.mkdir(exist_ok=True)
    samples = samples or collect_samples()
    rows, regs = [], []
    for i, (img, mask, cid) in enumerate(samples):
        r, g = image_row(img, mask, cid, "supplemental" if img.parent.name == "supplemental_images" else "train")
        rows.append(r)
        regs += g
        if i % 500 == 0:
            print(f"{i}/{len(samples)}", flush=True)
    df, reg = pd.DataFrame(rows), pd.DataFrame(regs)
    main = [s for s in samples if s[0].parent.name != "supplemental_images"]
    parts = make_splits(main)
    split = {cid: k for k, part in zip(("train", "val", "test"), parts) for _, _, cid in part}
    df["split"] = df.case_id.map(split).where(df.source == "train", "train (supl.)")
    pairs = pair_check(main)
    df.to_csv(config.EDA / "imagens.csv", index=False)
    reg.to_csv(config.EDA / "regioes.csv", index=False)
    pairs.to_csv(config.EDA / "pares.csv", index=False)
    txt = summary(df, reg, pairs, parts[1])
    print(txt)
    (config.EDA / "resumo.txt").write_text(txt, encoding="utf8")
    figures(df, reg)
    examples(df, samples)
    print("figuras e tabelas em", config.EDA)
