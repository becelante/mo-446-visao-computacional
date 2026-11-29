"""Self-check of the SIFT baseline on synthetic copy-moves (no dataset needed): python SIFT/test_sift.py"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # for `common`
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common.recodai_f1 import oF1_score  # noqa: E402
from model import CopyMoveSIFT  # noqa: E402

rng = np.random.default_rng(0)


def texture(h=480, w=640):
    """Smooth random texture: plenty of distinctive keypoints, and no repeated structure."""
    x = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 2.5)
    x = (x - x.min()) / (x.max() - x.min()) * 255
    return cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def copy_move(img, angle=0.0, scale=1.0, flip=False):
    """Paste a disc of the image elsewhere, rotated / scaled / mirrored. Returns image and [source, target]."""
    h, w = img.shape[:2]
    src = np.zeros((h, w), np.uint8)
    cv2.circle(src, (160, 160), 70, 1, -1)
    A = cv2.getRotationMatrix2D((160, 160), angle, scale)
    if flip:  # mirror about the vertical axis through the disc centre, then rotate
        A = A @ np.array([[-1, 0, 320], [0, 1, 0], [0, 0, 1]], np.float64)
    A[:, 2] += (300, 140)  # move the copy to (460, 300)
    copy = cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_LINEAR)
    dst = cv2.warpAffine(src, A, (w, h), flags=cv2.INTER_NEAREST)
    out = img.copy()
    out[dst > 0] = copy[dst > 0]
    return out, [src, dst]


def of1(pred, gt):
    return oF1_score(pred, gt) if pred else 0.0


SETTING = dict(ratio=0.6, mirror=False, min_inliers=8, mask="dense", instances="separate")

img = texture()
assert CopyMoveSIFT(img).predict(**SETTING) == [], "authentic texture flagged as forged"

for kw, need in [(dict(), 0.9), (dict(angle=30), 0.8), (dict(angle=-15, scale=1.2), 0.75)]:
    forged, gt = copy_move(img, **kw)
    det = CopyMoveSIFT(forged)
    dense, hull = of1(det.predict(**SETTING), gt), of1(det.predict(**{**SETTING, "mask": "hull"}), gt)
    print(f"copy {kw or 'translated'}: oF1 dense {dense:.3f} hull {hull:.3f}")
    assert dense >= need and hull >= 0.5, kw

forged, gt = copy_move(img, flip=True)
det = CopyMoveSIFT(forged)
plain, mirror = of1(det.predict(**SETTING), gt), of1(det.predict(**{**SETTING, "mirror": True}), gt)
print(f"mirrored copy: oF1 without mirror matching {plain:.3f}, with {mirror:.3f}")
assert mirror >= 0.75 and mirror > plain

single = det.predict(**{**SETTING, "mirror": True, "instances": "single"})
assert len(single) == 1 and of1(single, [np.maximum(*gt)]) >= 0.75, "single mode joins source and target"
print("ok")
