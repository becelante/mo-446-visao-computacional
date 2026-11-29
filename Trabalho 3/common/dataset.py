"""Dataset for the RecodAI LUC scientific image forgery detection data.

Layout:
  train_images/{authentic,forged}/<id>.png
  train_masks/<id>.npy          (N, H, W) uint8 — one channel per duplicated region, forged only
  supplemental_images/<id>.png + supplemental_masks/<id>.npy  (all forged)

Split (T3 protocol): grouped by case_id (authentic and forged versions of a case share the id,
so they always land in the same partition), stratified by image class, fixed seed, and the
case_id list of each partition saved to splits/{train,val,test}.csv. If those CSVs exist they
are reused, so every run sees the same partitions.
"""
import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT / "recodai-luc-scientific-image-forgery-detection"
DEFAULT_SPLIT_DIR = PROJECT / "splits"


def collect_samples(root=DEFAULT_ROOT, use_supplemental=True):
    """Return list of (image_path, mask_path_or_None, case_id)."""
    root = Path(root)
    samples = []
    for p in sorted((root / "train_images" / "authentic").glob("*.png")):
        samples.append((p, None, p.stem))
    for p in sorted((root / "train_images" / "forged").glob("*.png")):
        samples.append((p, root / "train_masks" / f"{p.stem}.npy", p.stem))
    if use_supplemental:
        for p in sorted((root / "supplemental_images").glob("*.png")):
            samples.append((p, root / "supplemental_masks" / f"{p.stem}.npy", p.stem))
    if not samples:
        raise FileNotFoundError(f"no images in {root}/train_images: download the competition data there")
    return samples


def make_splits(samples, val_frac=0.15, test_frac=0.15, seed=42, split_dir=DEFAULT_SPLIT_DIR):
    """Split by case_id, stratified by the classes present in the case. Returns (train, val, test)."""
    split_dir = Path(split_dir)
    files = {k: split_dir / f"{k}.csv" for k in ("train", "val", "test")}
    if all(f.exists() for f in files.values()):
        ids = {k: set(pd.read_csv(f, dtype=str)["case_id"]) for k, f in files.items()}
        n = sum(map(len, ids.values()))
        for k, frac in (("val", val_frac), ("test", test_frac)):
            if abs(len(ids[k]) / n - frac) > 0.01:
                raise ValueError(f"{files[k]} has {len(ids[k]) / n:.1%} of the cases, expected {frac:.0%}: "
                                 "the run and the saved split differ. Move the old splits/ and retrain.")
    else:
        classes = {}
        for _, mask, cid in samples:
            classes.setdefault(cid, set()).add("forged" if mask is not None else "authentic")
        strata = {}
        for cid, cls in sorted(classes.items()):
            strata.setdefault(tuple(sorted(cls)), []).append(cid)
        rng = random.Random(seed)
        ids = {"train": set(), "val": set(), "test": set()}
        for cids in strata.values():
            rng.shuffle(cids)
            n_test, n_val = round(len(cids) * test_frac), round(len(cids) * val_frac)
            ids["test"] |= set(cids[:n_test])
            ids["val"] |= set(cids[n_test:n_test + n_val])
            ids["train"] |= set(cids[n_test + n_val:])
        split_dir.mkdir(parents=True, exist_ok=True)
        for k, f in files.items():
            pd.DataFrame({"case_id": sorted(ids[k], key=int)}).to_csv(f, index=False)
        print(f"saved splits to {split_dir}")
    return tuple([s for s in samples if s[2] in ids[k]] for k in ("train", "val", "test"))


def load_instances(mask_path, h, w):
    """(N, h, w) uint8 instance masks; N=0 for authentic images."""
    if mask_path is None:
        return np.zeros((0, h, w), np.uint8)
    m = np.load(mask_path)
    m = (m[None] if m.ndim == 2 else m) > 0
    m = m.astype(np.uint8)
    if m.shape[1:] != (h, w):
        m = np.stack([cv2.resize(x, (w, h), interpolation=cv2.INTER_NEAREST) for x in m])
    return m


def get_transforms(img_size):
    return A.Compose([A.Resize(img_size, img_size), A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])


def augment(img, mask, jpeg, flip):
    """Training only. img is BGR. Python `random` is seeded per worker by torch, so runs are repeatable."""
    if jpeg:  # single compression at the original resolution, quality ~ U{75..100}
        quality = [cv2.IMWRITE_JPEG_QUALITY, random.randint(75, 100)]
        img = cv2.imdecode(cv2.imencode(".jpg", img, quality)[1], cv2.IMREAD_COLOR)
    for axis in (0, 1) if flip else ():
        if random.random() < 0.5:
            img, mask = np.flip(img, axis), np.flip(mask, axis)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


class ForgeryDataset(Dataset):
    def __init__(self, samples, img_size=512, train=True, jpeg=True, flip=True):
        self.samples = samples
        self.tf = get_transforms(img_size)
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
