"""
Testes rápidos. Sem os dados: perda, pós-processamento, autocorrelação e o SIFT em cópias sintéticas. Com os dados
baixados, também roda cada etapa em poucas imagens (1 época de 2 passos, numa pasta temporária), sem tocar nos
resultados do repositório.
"""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline import config
from pipeline.losses import BCEDiceLoss
from pipeline.metrics import Evaluator, to_instances
from pipeline.recodai_f1 import oF1_score
from pipeline.selfcorr import SelfCorrelation
from pipeline.sift import CopyMoveSIFT

def test_loss():
    loss = BCEDiceLoss()
    y = torch.zeros(2, 1, 8, 8)
    y[0, :, :4] = 1
    perfect = (y * 2 - 1) * 20
    assert loss(perfect, y) < 0.01 and loss(-perfect, y) > 1.5

def test_postprocessing():
    m = np.zeros((64, 64), np.uint8)
    m[5:20, 5:20] = m[40:55, 40:55] = 1
    noisy = m.copy()
    noisy[60, 60] = 1
    assert [len(to_instances(noisy, 10, k)) for k in ("cc", "single")] == [2, 1]
    ev = Evaluator(min_area=10)
    ev.update(torch.from_numpy(noisy).float() * 0.9, m[None])
    ev.update(torch.zeros(64, 64), np.zeros((0, 64, 64), np.uint8))
    r = ev.compute()
    assert r["instances"] == "single" and r["S"] == 1 and abs(r["S_by_mode"]["cc"] - (1 + 1 / 3) / 2) < 1e-6

def test_selfcorr():
    f = torch.randn(2, 16, 32, 32)
    sc = SelfCorrelation(16)
    assert torch.equal(sc(f), f)
    sc(f).sum().backward()
    assert sc.out[-1].weight.grad.abs().sum() > 0

def copy_move(img, angle=0.0, flip=False):
    h, w = img.shape[:2]
    src = np.zeros((h, w), np.uint8)
    cv2.circle(src, (160, 160), 70, 1, -1)
    A = cv2.getRotationMatrix2D((160, 160), angle, 1.0)
    if flip:
        A = A @ np.array([[-1, 0, 320], [0, 1, 0], [0, 0, 1]], np.float64)
    A[:, 2] += (300, 140)
    dst = cv2.warpAffine(src, A, (w, h), flags=cv2.INTER_NEAREST)
    out = img.copy()
    out[dst > 0] = cv2.warpAffine(img, A, (w, h))[dst > 0]
    return out, [src, dst]

def test_sift():
    x = cv2.GaussianBlur(np.random.default_rng(0).random((480, 640)).astype(np.float32), (0, 0), 2.5)
    img = cv2.cvtColor(((x - x.min()) / (x.max() - x.min()) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    setting = dict(ratio=0.6, mirror=False, min_inliers=8, mask="dense", instances="separate")
    assert CopyMoveSIFT(img).predict(**setting) == []
    for kw in (dict(), dict(angle=30)):
        forged, gt = copy_move(img, **kw)
        assert oF1_score(CopyMoveSIFT(forged).predict(**setting), gt) > 0.75
    forged, gt = copy_move(img, flip=True)
    assert CopyMoveSIFT(forged).predict(**setting) == []
    assert oF1_score(CopyMoveSIFT(forged).predict(**{**setting, "mirror": True}), gt) > 0.75

def smoke_pipeline():
    from pipeline import (step_1_eda, step_2_baselines, step_3_train, step_4_tune, step_5_test, step_6_errors,
                          step_7_tables, step_8_kaggle, step_9_extras)
    from pipeline.dataset import collect_samples, make_splits
    samples = collect_samples()
    train_s, val_s, test_s = make_splits(samples)
    ids = [{s[2] for s in p} for p in (train_s, val_s, test_s)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "case_id vazou entre partições"
    pick = lambda s: [x for x in s if x[1] is None][:3] + [x for x in s if x[1] is not None][:3]
    train_s, val_s, test_s = pick(train_s), pick(val_s), pick(test_s)
    tmp = Path(tempfile.mkdtemp())
    config.EDA, config.TABLES = tmp / "eda", tmp / "tabelas.tex"
    step_1_eda.run(train_s + val_s + test_s)
    step_2_baselines.tune(val_s, tmp, workers=2)
    step_2_baselines.test(test_s, tmp, tmp, workers=2)
    for name in ("cnn", "vit_selfcorr"):
        run = tmp / name
        step_3_train.train({**config.run_config(name), "epochs": 1, "max_steps": 2, "batch_size": 2}, run, train_s,
                           val_s, workers=2)
        step_4_tune.tune(run, val_s)
        step_5_test.predict(run, test_s, tmp / f"{name}.csv")
        step_6_errors.write(tmp / f"{name}.csv")
        step_8_kaggle.export(run, tmp)
    params = json.loads((tmp / "sift.metrics.json").read_text())["postproc"]
    res = {"vit_selfcorr": step_9_extras.robustness_net(tmp / "vit_selfcorr", test_s[:2]),
           "sift": step_9_extras.robustness_sift(test_s[:2], params, workers=2)}
    step_9_extras.plot_robustness(res, tmp)
    step_9_extras.maps(tmp / "vit_selfcorr", val_s, tmp)
    step_7_tables.run()
    print("arquivos gerados em", tmp)

if __name__ == "__main__":
    for t in (test_loss, test_postprocessing, test_selfcorr, test_sift):
        t()
        print("ok", t.__name__)
    if (config.DATA / "train_images").exists():
        smoke_pipeline()
        print("ok smoke_pipeline")
    else:
        print("dados não baixados: pulando smoke_pipeline")
