"""
Etapa 6: exporta as redes de config.KAGGLE_MODELS para TorchScript em kaggle/upload/, com o pós-processamento
escolhido na validação e o rle_encode oficial, para o notebook do Kaggle rodar sem internet, timm ou transformers.
"""
import json
import shutil

import torch

from pipeline import config
from pipeline.inference import device, load_run

def export(run_dir, out=config.KAGGLE):
    name = run_dir.name
    model, cfg, pp = load_run(run_dir)
    x = torch.randn(1, 3, cfg["img_size"], cfg["img_size"], device=device())
    with torch.no_grad():
        ts = torch.jit.trace(model, x, check_trace=False)
        assert torch.allclose(ts(x), model(x), atol=1e-3), f"{name}: o modelo traçado difere do original"
    ts.save(str(out / f"{name}.ts"))
    (out / f"{name}.json").write_text(json.dumps({"thr": pp["thr"], "min_area": pp["min_area"],
                                                    "instances": pp["instances"], "img_size": cfg["img_size"]}))
    print(f"{name}: limiar {pp['thr']}, área {pp['min_area']}, instâncias {pp['instances']} -> {out}")

def run():
    config.KAGGLE.mkdir(parents=True, exist_ok=True)
    shutil.copy(config.ROOT / "pipeline" / "recodai_f1.py", config.KAGGLE)
    for name in config.KAGGLE_MODELS:
        export(config.run_dir(name))
