"""Shared train / validation loop used by CNN/train.py and ViT/train.py."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from common.dataset import DEFAULT_ROOT, DEFAULT_SPLIT_DIR, ForgeryDataset, collect_samples, load_instances, make_splits
from common.losses import BCEDiceLoss
from common.metrics import Evaluator


def base_args(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-root", default=str(DEFAULT_ROOT))
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--bce-weight", type=float, default=1.0)
    p.add_argument("--dice-weight", type=float, default=1.0)
    p.add_argument("--no-supplemental", action="store_true", help="drop supplemental images from training only")
    p.add_argument("--no-jpeg", action="store_true", help="ablation: no JPEG augmentation")
    p.add_argument("--no-flip", action="store_true", help="ablation: no flip augmentation")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--out", default=None, help="checkpoint dir (default: <model folder>/checkpoints)")
    p.add_argument("--backbone-lr-mult", type=float, default=0.1, help="encoder LR = lr * mult")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15, help="held out, never used here")
    p.add_argument("--seed", type=int, default=42, help="split and training seed")
    p.add_argument("--split-dir", default=str(DEFAULT_SPLIT_DIR), help="reused if CSVs already exist")
    p.add_argument("--thr", type=float, default=0.5, help="pixel probability threshold")
    p.add_argument("--min-area", type=int, default=100, help="min instance area (px, original res)")
    p.add_argument("--max-steps", type=int, default=0, help="debug: stop each epoch after N steps")
    return p


def seed_everything(seed):
    """Call before building the model. Fixes init, data order and augmentation; GPU kernels are not bit-exact."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def param_groups(model, lr, weight_decay, backbone_lr_mult=0.1):
    """Lower LR for the pretrained encoder, no weight decay on norms/biases."""
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_bb = name.startswith(model.backbone_prefix)
        no_wd = p.ndim <= 1 or name.endswith(".bias")
        key = (is_bb, no_wd)
        groups.setdefault(key, []).append(p)
    return [
        {"params": ps, "lr": lr * (backbone_lr_mult if bb else 1.0), "weight_decay": 0.0 if nwd else weight_decay}
        for (bb, nwd), ps in groups.items()
    ]


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp, samples, thr, min_area):
    model.eval()
    ev = Evaluator(thr, min_area, device)
    tot_loss, n = 0.0, 0
    for x, y, idx in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=amp):
            logits = model(x)
        tot_loss += criterion(logits.float(), y).item() * x.size(0)
        n += x.size(0)
        for logit, i in zip(logits.float(), idx.tolist()):
            img_path, mask_path, _ = samples[i]
            w, h = Image.open(img_path).size  # header only
            prob = F.interpolate(logit[None], (h, w), mode="bilinear", align_corners=False)[0, 0].sigmoid()
            ev.update(prob, load_instances(mask_path, h, w))
    return {"loss": tot_loss / max(n, 1), **ev.compute()}


def run(model, args, model_dir):
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and not args.no_amp

    samples = collect_samples(args.data_root)
    train_s, val_s, test_s = make_splits(samples, args.val_frac, args.test_frac, args.seed, args.split_dir)
    if args.no_supplemental:  # val/test stay identical so ablations are comparable
        train_s = [s for s in train_s if s[0].parent.name != "supplemental_images"]
    print(f"images: train={len(train_s)}  val={len(val_s)}  test={len(test_s)} (test not used)")
    train_ds = ForgeryDataset(train_s, args.img_size, True, jpeg=not args.no_jpeg, flip=not args.no_flip)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True,
                          num_workers=args.workers, pin_memory=True, drop_last=True,
                          persistent_workers=args.workers > 0)
    val_dl = DataLoader(ForgeryDataset(val_s, args.img_size, False), args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)

    model = model.to(device)
    criterion = BCEDiceLoss(args.bce_weight, args.dice_weight)
    opt = torch.optim.AdamW(param_groups(model, args.lr, args.weight_decay, args.backbone_lr_mult))
    steps_per_epoch = args.max_steps or len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=args.epochs * steps_per_epoch,
        pct_start=0.05, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=amp)

    out = Path(args.out) if args.out else Path(model_dir) / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    # predict.py / tune.py rebuild the model from this
    (out / "args.json").write_text(json.dumps({**vars(args), "model": Path(model_dir).name}, indent=2))
    (out / "metrics.jsonl").write_text("")
    (out / "postproc.json").unlink(missing_ok=True)  # tuned for the previous weights
    best, t_start = -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run_loss = time.time(), 0.0
        for step, (x, y, _) in enumerate(train_dl, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=amp):
                logits = model(x)
            loss = criterion(logits.float(), y)
            if not torch.isfinite(loss):  # BatchNorm statistics are already contaminated: no recovery
                raise FloatingPointError(f"non-finite loss at epoch {epoch} step {step}; retry with --no-amp")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item()
            if step % 50 == 0:
                print(f"  ep {epoch} step {step}/{steps_per_epoch} loss {run_loss / step:.4f}", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        m = evaluate(model, val_dl, criterion, device, amp, val_s, args.thr, args.min_area)
        m.update(epoch=epoch, train_loss=run_loss / step, time_s=time.time() - t0)
        im, px = m["image"], m["pixel"]
        print(f"epoch {epoch}: train_loss {m['train_loss']:.4f} | val_loss {m['loss']:.4f} | "
              f"S {m['S']:.4f} (baseline authentic {m['baseline_authentic_S']:.4f}) {m['S_by_mode']} loc_oF1 {m['localization_oF1']:.4f} | "
              f"{m['time_s']:.0f}s\n"
              f"  image: acc {im['accuracy']:.4f} prec {im['precision']:.4f} rec {im['recall']:.4f} "
              f"f1 {im['f1']:.4f} auc {im['auc']:.4f} cm [[TN,FP],[FN,TP]]={im['confusion_matrix']}\n"
              f"  pixel: acc {px['accuracy']:.4f} prec {px['precision']:.4f} rec {px['recall']:.4f} "
              f"f1 {px['f1']:.4f} iou {px['iou']:.4f} auc {px['auc']:.4f} cm={px['confusion_matrix']}", flush=True)
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(m) + "\n")
        torch.save(model.state_dict(), out / "last.pt")
        if m["S"] > best:  # model selection on the official competition score
            best = m["S"]
            torch.save(model.state_dict(), out / "best.pt")
            print(f"  new best S {best:.4f} -> {out / 'best.pt'}")
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"total training time {(time.time() - t_start) / 60:.1f} min on {gpu}; best val S {best:.4f}")
