"""How the ground-truth masks are organised, and the best oF1 reachable with perfect pixels (validation only, CPU)."""
from collections import Counter

import numpy as np
from PIL import Image

from common.dataset import collect_samples, load_instances, make_splits
from common.metrics import to_instances
from common.recodai_f1 import oF1_score

val = [s for s in make_splits(collect_samples())[1] if s[1]]
masks, comps, cc, single = Counter(), Counter(), [], []
for img, mask_path, _ in val:
    w, h = Image.open(img).size
    gt = load_instances(mask_path, h, w)
    union = gt.max(0)
    masks[len(gt)] += 1
    for g in gt:
        comps[len(to_instances(g, 1))] += 1
    pred = to_instances(union, 100)
    cc.append(oF1_score(pred, list(gt)) if pred else 0.0)
    single.append(oF1_score([union], list(gt)))
print("forjadas na validacao:", len(val))
print("mascaras por imagem:", sorted(masks.items()))
print("componentes por mascara:", sorted(comps.items()))
print("teto oF1, pixels perfeitos + componentes conexas: %.3f" % np.mean(cc))
print("teto oF1, pixels perfeitos + mascara unica:       %.3f" % np.mean(single))
