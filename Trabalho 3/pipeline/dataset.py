"""
Dados da competição, partição 70/15/15 e aumentação.

Estrutura esperada em recodai-luc-scientific-image-forgery-detection/: train_images/{authentic,forged}/<id>.png,
train_masks/<id>.npy (N, H, W), um canal por região duplicada, e supplemental_images/ + supplemental_masks/.
A partição é agrupada por case_id (a versão autêntica e a forjada de um caso ficam juntas), estratificada pela
classe e com semente fixa; as listas ficam em splits/ e são reusadas por todos os passos.
"""
import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from pipeline import config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def collect_samples(root=config.DATA):
    root = Path(root)
    samples = [(p, None, p.stem) for p in sorted((root / "train_images" / "authentic").glob("*.png"))]
    samples += [(p, root / "train_masks" / f"{p.stem}.npy", p.stem)
                for p in sorted((root / "train_images" / "forged").glob("*.png"))]
    samples += [(p, root / "supplemental_masks" / f"{p.stem}.npy", p.stem)
                for p in sorted((root / "supplemental_images").glob("*.png"))]
    if not samples:
        raise FileNotFoundError(f"nenhuma imagem em {root}/train_images: baixe os dados da competição (ver README)")
    return samples

def make_splits(samples, split_dir=config.SPLITS):
    files = {k: Path(split_dir) / f"{k}.csv" for k in ("train", "val", "test")}
    if all(f.exists() for f in files.values()):
        ids = {k: set(pd.read_csv(f, dtype=str)["case_id"]) for k, f in files.items()}
    else:
        classes = {}
        for _, mask, cid in samples:
            classes.setdefault(cid, set()).add("forged" if mask is not None else "authentic")
        strata = {}
        for cid, cls in sorted(classes.items()):
            strata.setdefault(tuple(sorted(cls)), []).append(cid)
        rng = random.Random(config.SEED)
        ids = {"train": set(), "val": set(), "test": set()}
        for cids in strata.values():
            rng.shuffle(cids)
            n_test, n_val = round(len(cids) * config.TEST_FRAC), round(len(cids) * config.VAL_FRAC)
            ids["test"] |= set(cids[:n_test])
            ids["val"] |= set(cids[n_test:n_test + n_val])
            ids["train"] |= set(cids[n_test + n_val:])
        Path(split_dir).mkdir(parents=True, exist_ok=True)
        for k, f in files.items():
            pd.DataFrame({"case_id": sorted(ids[k], key=int)}).to_csv(f, index=False)
    return tuple([s for s in samples if s[2] in ids[k]] for k in ("train", "val", "test"))

def load_split(name):
    return make_splits(collect_samples())[("train", "val", "test").index(name)]

def mask_path_of(rel, root=config.DATA):
    img = Path(root) / rel
    if img.parent.name == "forged":
        return Path(root) / "train_masks" / f"{img.stem}.npy"
    if img.parent.name == "supplemental_images":
        return Path(root) / "supplemental_masks" / f"{img.stem}.npy"
    return None

def load_instances(mask_path, h, w):
    if mask_path is None:
        return np.zeros((0, h, w), np.uint8)
    m = np.load(mask_path)
    m = ((m[None] if m.ndim == 2 else m) > 0).astype(np.uint8)
    if m.shape[1:] != (h, w):
        m = np.stack([cv2.resize(x, (w, h), interpolation=cv2.INTER_NEAREST) for x in m])
    return m

def get_transforms(img_size=config.IMG_SIZE):
    return A.Compose([A.Resize(img_size, img_size), A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])

def augment(img, mask, jpeg, flip):
    if jpeg:
        quality = [cv2.IMWRITE_JPEG_QUALITY, random.randint(75, 100)]
        img = cv2.imdecode(cv2.imencode(".jpg", img, quality)[1], cv2.IMREAD_COLOR)
    for axis in (0, 1) if flip else ():
        if random.random() < 0.5:
            img, mask = np.flip(img, axis), np.flip(mask, axis)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)

class ForgeryDataset(Dataset):
    def __init__(self, samples, train=True, jpeg=True, flip=True):
        self.samples = samples
        self.tf = get_transforms()
        self.train, self.jpeg, self.flip = train, jpeg, flip

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        img_path, mask_path, _ = self.samples[i]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        inst = load_instances(mask_path, h, w)
        mask = inst.max(0) if len(inst) else np.zeros((h, w), np.uint8)
        if self.train:
            img, mask = augment(img, mask, self.jpeg, self.flip)
        out = self.tf(image=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), mask=mask)
        x = torch.from_numpy(out["image"].transpose(2, 0, 1)).float()
        y = torch.from_numpy(out["mask"]).unsqueeze(0).float()
        return x, y, i
