"""Etapa 6: export trained runs to TorchScript so the Kaggle notebook needs neither timm nor transformers.

    python export_kaggle.py ViT/checkpoints runs/vit_selfcorr     # -> kaggle/upload/
"""
import json
import shutil
import sys
from pathlib import Path

import torch

from common.dataset import PROJECT
from common.infer import load_run

out = PROJECT / "kaggle" / "upload"
out.mkdir(parents=True, exist_ok=True)
shutil.copy(PROJECT / "common" / "recodai_f1.py", out)  # official rle_encode
for run in map(Path, sys.argv[1:]):
    name = run.parent.name if run.name == "checkpoints" else run.name
    model, args, pp = load_run(run, "cuda")
    s = args["img_size"]
    x = torch.randn(1, 3, s, s, device="cuda")
    with torch.no_grad():
        ts = torch.jit.trace(model, x, check_trace=False)
        assert torch.allclose(ts(x), model(x), atol=1e-3), f"{name}: traced model differs"
    ts.save(str(out / f"{name}.ts"))
    (out / f"{name}.json").write_text(json.dumps({"thr": pp["thr"], "min_area": pp["min_area"],
                                                    "instances": pp["instances"], "img_size": s}))
    print(name, "thr", pp["thr"], "min_area", pp["min_area"])
