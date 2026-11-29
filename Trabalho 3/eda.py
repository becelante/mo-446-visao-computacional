"""Exploratory analysis of the RecodAI/LUC training data.

python eda.py [--root DIR] [--out eda] [--split-dir splits]

Writes to --out:
  imagens.csv      one row per image: size, colour, intensity, mask statistics, split
  regioes.csv      one row per connected region of each forged mask
  resumo.txt       the tables printed on screen
  *.png            figures (sizes, masks, region sizes, copy distance, examples)
"""
import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.dataset import DEFAULT_ROOT, DEFAULT_SPLIT_DIR, collect_samples, load_instances, make_splits

IMG_SIZE, STRIDE = 512, 8  # model input and the self-correlation feature stride


def image_row(img_path, mask_path, case_id, source):
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    h, w = img.shape[:2]
    ch = 1 if img.ndim == 2 else img.shape[2]
    bgr = img if ch == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR if ch == 1 else cv2.COLOR_BGRA2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    row = dict(case_id=case_id, source=source, label="forged" if mask_path is not None else "authentic",
               h=h, w=w, aspect=w / h, mpix=h * w / 1e6, channels=ch,
               is_gray=bool(ch == 1 or (np.abs(bgr[..., 0].astype(int) - bgr[..., 2]).max() <= 2)),
               mean=float(gray.mean()), std=float(gray.std()),
               white_frac=float((gray > 245).mean()))  # blank background in figures and blots
    regions = []
    inst = load_instances(mask_path, h, w)
    row["n_masks"] = len(inst)
    if len(inst):
        union = inst.max(0)
        row["forged_frac"] = float(union.mean())
        n, lab, stats, cent = cv2.connectedComponentsWithStats(union, connectivity=8)
        row["n_regions"] = n - 1
        for k in range(1, n):
            area = int(stats[k, cv2.CC_STAT_AREA])
            # side of the region after resizing to IMG_SIZE, in self-correlation cells
            cells = np.sqrt(area * (IMG_SIZE / h) * (IMG_SIZE / w)) / STRIDE
            regions.append(dict(case_id=case_id, source=source, area=area, area_frac=area / (h * w),
                                bbox_w=int(stats[k, cv2.CC_STAT_WIDTH]), bbox_h=int(stats[k, cv2.CC_STAT_HEIGHT]),
                                cx=cent[k, 0] / w, cy=cent[k, 1] / h, side_cells=cells))
        if n > 2:  # distance between the two largest regions (source and copy), as a fraction of the diagonal
            a, b = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:2] + 1
            row["copy_dist"] = float(np.hypot(*(cent[a] - cent[b])) / np.hypot(h, w))
    else:
        row["forged_frac"], row["n_regions"] = 0.0, 0
    return row, regions


def pair_check(samples):
    """Authentic and forged versions share the case_id: where do they differ, and does the mask cover it?"""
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


def examples(df, samples, out, n=6, seed=0):
    paths = {(cid, m is not None): (img, m) for img, m, cid in samples}
    pick = df[df.label == "forged"].sample(min(n, (df.label == "forged").sum()), random_state=seed)
    fig, ax = plt.subplots(2, len(pick), figsize=(3 * len(pick), 6), squeeze=False)
    for j, cid in enumerate(pick.case_id):
        img_path, mask_path = paths[(cid, True)]
        img = cv2.cvtColor(cv2.imread(str(img_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        inst = load_instances(mask_path, *img.shape[:2])
        over = img.copy()
        for k, m in enumerate(inst):
            color = np.array(plt.cm.tab10(k)[:3]) * 255
            over[m > 0] = (0.5 * over[m > 0] + 0.5 * color).astype(np.uint8)
        ax[0, j].imshow(img), ax[1, j].imshow(over)
        ax[0, j].set_title(f"{cid}  {img.shape[1]}x{img.shape[0]}", fontsize=8)
        ax[1, j].set_title(f"{len(inst)} máscara(s)", fontsize=8)
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out / "exemplos.png", dpi=120)


def figures(df, reg, out):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for lab, g in df.groupby("label"):
        ax[0].scatter(g.w, g.h, s=6, alpha=0.5, label=lab)
    ax[0].set(xlabel="largura", ylabel="altura", title="Tamanho das imagens")
    ax[0].legend()
    ax[1].hist(df.aspect, bins=50)
    ax[1].set(xlabel="largura / altura", title="Proporção (o modelo redimensiona para 1:1)")
    ax[2].hist(np.log10(df.mpix), bins=50)
    ax[2].set(xlabel="log10 megapixels", title="Resolução")
    fig.tight_layout()
    fig.savefig(out / "tamanhos.png", dpi=120)

    f = df[df.label == "forged"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(f.forged_frac * 100, bins=50)
    ax[0].set(xlabel="% da imagem forjada", title="Área forjada por imagem")
    vc = f.n_masks.value_counts().sort_index()
    ax[1].bar(vc.index.astype(str), vc.values)
    ax[1].set(xlabel="máscaras (canais do .npy)", title="Máscaras por imagem")
    vc = f.n_regions.value_counts().sort_index()
    ax[2].bar(vc.index.astype(str), vc.values)
    ax[2].set(xlabel="componentes conexos", title="Regiões por imagem")
    fig.tight_layout()
    fig.savefig(out / "mascaras.png", dpi=120)

    if len(reg):
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        ax[0].hist(np.log10(reg.area), bins=50)
        ax[0].set(xlabel="log10 área (px, resolução original)", title="Tamanho das regiões")
        ax[1].hist(reg.side_cells.clip(upper=40), bins=40)
        ax[1].axvline(1, color="r", ls="--", label="1 célula (8 px a 512)")
        ax[1].set(xlabel=f"lado em células de {STRIDE} px após resize p/ {IMG_SIZE}", title="Regiões vistas pela autocorrelação")
        ax[1].legend()
        h = ax[2].hist2d(reg.cx, reg.cy, bins=20, range=[[0, 1], [0, 1]], cmap="viridis")
        ax[2].invert_yaxis()
        fig.colorbar(h[3], ax=ax[2])
        ax[2].set(xlabel="x", ylabel="y", title="Posição das regiões (centróide)")
        fig.tight_layout()
        fig.savefig(out / "regioes.png", dpi=120)

    if f.copy_dist.notna().any():
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(f.copy_dist.dropna(), bins=40)
        ax.set(xlabel="distância / diagonal", title="Distância entre origem e cópia")
        fig.tight_layout()
        fig.savefig(out / "distancia_copia.png", dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--out", default="eda")
    ap.add_argument("--split-dir", default=str(DEFAULT_SPLIT_DIR))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    samples = collect_samples(args.root, use_supplemental=True)
    supp = {p for p, _, _ in samples if p.parent.name == "supplemental_images"}
    rows, regs = [], []
    for i, (img, mask, cid) in enumerate(samples):
        r, g = image_row(img, mask, cid, "supplemental" if img in supp else "train")
        rows.append(r)
        regs += g
        if i % 500 == 0:
            print(f"{i}/{len(samples)}", flush=True)
    df, reg = pd.DataFrame(rows), pd.DataFrame(regs)

    try:  # the split the models use (needs splits/ or creates it with the same seed)
        main_samples = [s for s in samples if s[0] not in supp]
        tr, va, te = make_splits(main_samples, split_dir=args.split_dir)
        split = {cid: k for k, part in zip(("train", "val", "test"), (tr, va, te)) for _, _, cid in part}
        df["split"] = df.case_id.map(split).where(df.source == "train", "train (supl.)")
    except ValueError as e:
        print("split ignorado:", e)
        df["split"] = "?"
    pairs = pair_check([s for s in samples if s[0] not in supp])

    df.to_csv(out / "imagens.csv", index=False)
    reg.to_csv(out / "regioes.csv", index=False)
    pairs.to_csv(out / "pares.csv", index=False)

    f = df[df.label == "forged"]
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    txt = [
        "== Contagens ==", df.groupby(["source", "label"]).size().to_string(),
        "\n== Split (casos x classe) ==", df.groupby(["split", "label"]).size().unstack(fill_value=0).to_string(),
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
    ]
    if len(reg):
        txt += [
            "\n== Regiões ==", reg[["area", "area_frac", "bbox_w", "bbox_h", "side_cells"]].describe().T.round(3).to_string(),
            f"\nregiões < 1 célula ({STRIDE} px a {IMG_SIZE}): {(reg.side_cells < 1).mean():.1%} | "
            f"< 3 células: {(reg.side_cells < 3).mean():.1%}",
        ]
    if len(pairs):
        ok = pairs[pairs.same_size]
        txt += [
            "\n== Pares autêntica/forjada do mesmo case_id ==",
            f"pares: {len(pairs)} | mesmo tamanho: {len(ok)}",
            ok[["diff_frac", "mask_frac", "diff_in_mask", "diff_outside"]].describe().T.round(4).to_string()
            if len(ok) else "",
            "diff_outside ~0: só a região da máscara mudou. diff_in_mask ~0.5: a máscara marca origem e cópia, mas só a cópia muda.",
        ]
    txt = "\n".join(txt)
    print(txt)
    (out / "resumo.txt").write_text(txt, encoding="utf8")

    figures(df, reg, out)
    examples(df, samples, out)
    print("figuras e tabelas em", out.resolve())


if __name__ == "__main__":
    main()
