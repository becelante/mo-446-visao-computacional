"""
Etapa 3: treino das redes de config.MODELS e da ablação de config.ABLATIONS, com BCE + Dice, AdamW com taxa 10x
menor no encoder pré-treinado e OneCycle. A cada época calcula o S oficial na validação (limiar 0,5, área 100,
melhor modo de instância) e guarda o melhor modelo em runs/<modelo>/best.pt. Modelos já treinados são pulados.
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from pipeline import config
from pipeline.dataset import ForgeryDataset, collect_samples, load_instances, make_splits
from pipeline.inference import build_model, device
from pipeline.losses import BCEDiceLoss
from pipeline.metrics import Evaluator

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def param_groups(model, cfg):
    groups = {}
    for name, p in model.named_parameters():
        groups.setdefault((name.startswith(model.backbone_prefix), p.ndim <= 1 or name.endswith(".bias")), []).append(p)
    return [{"params": ps, "lr": cfg["lr"] * (cfg["backbone_lr_mult"] if bb else 1.0),
             "weight_decay": 0.0 if no_wd else cfg["weight_decay"]} for (bb, no_wd), ps in groups.items()]

@torch.no_grad()
def evaluate(model, loader, criterion, samples, cfg, amp):
    model.eval()
    ev = Evaluator(cfg["thr"], cfg["min_area"], device())
    tot_loss, n = 0.0, 0
    for x, y, idx in loader:
        x, y = x.to(device(), non_blocking=True), y.to(device(), non_blocking=True)
        with torch.autocast("cuda", enabled=amp):
            logits = model(x)
        tot_loss += criterion(logits.float(), y).item() * x.size(0)
        n += x.size(0)
        for logit, i in zip(logits.float(), idx.tolist()):
            img_path, mask_path, _ = samples[i]
            w, h = Image.open(img_path).size
            prob = F.interpolate(logit[None], (h, w), mode="bilinear", align_corners=False)[0, 0].sigmoid()
            ev.update(prob, load_instances(mask_path, h, w))
    return {"loss": tot_loss / max(n, 1), **ev.compute()}

def train(cfg, out, train_s, val_s, workers=config.WORKERS):
    torch.backends.cudnn.benchmark = True
    amp = device() == "cuda" and cfg["amp"]
    seed_everything(cfg["seed"])
    model = build_model(cfg, pretrained=True).to(device())
    if not cfg["supplemental"]:
        train_s = [s for s in train_s if s[0].parent.name != "supplemental_images"]
    loader = lambda s, tr: DataLoader(ForgeryDataset(s, tr, cfg["jpeg"], cfg["flip"]), cfg["batch_size"], shuffle=tr,
                                      num_workers=workers, pin_memory=True, drop_last=tr, persistent_workers=workers > 0)
    train_dl, val_dl = loader(train_s, True), loader(val_s, False)
    criterion = BCEDiceLoss(cfg["bce_weight"], cfg["dice_weight"])
    opt = torch.optim.AdamW(param_groups(model, cfg))
    steps = cfg["max_steps"] or len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups],
                                                total_steps=cfg["epochs"] * steps, pct_start=0.05, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=amp)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(cfg, indent=2))
    (out / "metrics.jsonl").write_text("")
    best, t_start = -1.0, time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, run_loss = time.time(), 0.0
        for step, (x, y, _) in enumerate(train_dl, 1):
            x, y = x.to(device(), non_blocking=True), y.to(device(), non_blocking=True)
            with torch.autocast("cuda", enabled=amp):
                loss = criterion(model(x).float(), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"perda não finita na época {epoch}, passo {step}; treine com amp=False")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item()
            if step % 50 == 0:
                print(f"  época {epoch} passo {step}/{steps} perda {run_loss / step:.4f}", flush=True)
            if step >= steps:
                break
        m = evaluate(model, val_dl, criterion, val_s, cfg, amp)
        m.update(epoch=epoch, train_loss=run_loss / step, time_s=time.time() - t0)
        print(f"época {epoch}: perda {m['train_loss']:.4f} / {m['loss']:.4f} | S {m['S']:.4f} | "
              f"oF1 loc. {m['localization_oF1']:.4f} | {m['time_s']:.0f} s", flush=True)
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(m) + "\n")
        torch.save(model.state_dict(), out / "last.pt")
        if m["S"] > best:
            best = m["S"]
            torch.save(model.state_dict(), out / "best.pt")
    print(f"{out.name}: {(time.time() - t_start) / 60:.1f} min, melhor S de validação {best:.4f}")

def run():
    train_s, val_s, _ = make_splits(collect_samples())
    for name in [*config.MODELS, *config.ABLATIONS]:
        out = config.run_dir(name)
        if (out / "best.pt").exists():
            print(f"{name} já treinado: {out}")
            continue
        print(f"== {name} ==")
        train(config.run_config(name), out, train_s, val_s)
