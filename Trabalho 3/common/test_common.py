"""Self-check: python -m common.test_common (from the "Trabalho 3" folder, with the data downloaded)."""
import tempfile

import numpy as np
import torch

from common.dataset import collect_samples, make_splits
from common.losses import BCEDiceLoss
from common.metrics import Evaluator, to_instances
from common.selfcorr import SelfCorrelation

loss = BCEDiceLoss()
y = torch.zeros(2, 1, 8, 8)
y[0, :, :4] = 1  # image 0 forged, image 1 authentic (empty mask)
perfect = (y * 2 - 1) * 20  # confident correct logits
assert loss(perfect, y) < 0.01, "perfect prediction should give ~0 loss (incl. empty mask)"
assert loss(-perfect, y) > 1.5, "inverted prediction should give high loss"

# one mask holding two equal regions: 'single' is right, 'cc' gets 1/3 (PDF oF1 formula); small blob dropped in both
m = np.zeros((64, 64), np.uint8)
m[5:20, 5:20] = m[40:55, 40:55] = 1
noisy = m.copy()
noisy[60, 60] = 1
assert [len(to_instances(noisy, 10, k)) for k in ("cc", "single")] == [2, 1]
assert (to_instances(noisy, 10, "single")[0] == m).all() and to_instances(noisy * 0, 10, "single") == []
ev = Evaluator(min_area=10)
ev.update(torch.from_numpy(noisy).float() * 0.9, m[None])
ev.update(torch.zeros(64, 64), np.zeros((0, 64, 64), np.uint8))
r = ev.compute()
assert r["instances"] == "single" and r["S"] == 1 and abs(r["S_by_mode"]["cc"] - (1 + 1 / 3) / 2) < 1e-6

f = torch.randn(2, 16, 32, 32)
sc = SelfCorrelation(16)
assert torch.equal(sc(f), f), "self-correlation must start as identity"
sc(f).sum().backward()
assert sc.out[-1].weight.grad.abs().sum() > 0, "and still be trainable"

samples = collect_samples()
split_dir = tempfile.mkdtemp()
parts = make_splits(samples, split_dir=split_dir)
assert sum(map(len, parts)) == len(samples)
ids = [{s[2] for s in p} for p in parts]
assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "case id leaked between partitions"
try:
    make_splits(samples, val_frac=0.10, split_dir=split_dir)
    raise SystemExit("stale split was accepted")
except ValueError:
    pass
print("ok")
