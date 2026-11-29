"""Load a trained run (offline) and produce full-resolution probability maps."""
import json
import time
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from common.dataset import PROJECT, get_transforms


def load_run(run_dir, device):
    """Rebuild the model from <run_dir>/args.json + best.pt; returns (model, args, postproc)."""
    run_dir = Path(run_dir)
    args = json.loads((run_dir / "args.json").read_text())
    if args["model"] == "CNN":
        from CNN.model import ConvNeXtV2UperNet
        model = ConvNeXtV2UperNet(args["backbone"], pretrained=False, channels=args["channels"])
    else:
        from ViT.model import SegFormerB2
        model = SegFormerB2(pretrained=False, self_corr=args.get("self_corr", False))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    pp_file = run_dir / "postproc.json"
    pp = json.loads(pp_file.read_text()) if pp_file.exists() else {"thr": args["thr"], "min_area": args["min_area"]}
    pp.setdefault("instances", "cc")
    return model.to(device).eval(), args, pp


def best_run(candidates=tuple(PROJECT / d for d in ("CNN/checkpoints", "ViT/checkpoints", "runs/vit_selfcorr"))):
    """Model selection across architectures by validation S (written by tune.py)."""
    runs = [(json.loads((c / "postproc.json").read_text())["val_S"], c)
            for c in map(Path, candidates) if (c / "postproc.json").exists()]
    if not runs:
        raise FileNotFoundError("no postproc.json found: run tune.py first")
    return max(runs)[1]


@torch.no_grad()
def predict_probs(model, img_paths, img_size, device):
    """Yields (path, prob (H, W) tensor at original resolution, seconds incl. pre-processing)."""
    tf = get_transforms(img_size)
    for p in img_paths:
        t0 = time.perf_counter()
        img = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        x = torch.from_numpy(tf(image=img)["image"].transpose(2, 0, 1))[None].to(device)
        logit = model(x)
        # NaN > thr is False, so an overflow would silently become "authentic"
        assert torch.isfinite(logit).all(), f"non-finite output for {p}"
        prob = F.interpolate(logit, (h, w), mode="bilinear", align_corners=False)[0, 0].sigmoid()
        if device == "cuda":
            torch.cuda.synchronize()
        yield p, prob, time.perf_counter() - t0
