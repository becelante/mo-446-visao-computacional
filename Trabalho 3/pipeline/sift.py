"""
Baseline clássico: detecção de cópia-colagem por autocorrespondência SIFT, como em Amerini et al.,
"A SIFT-based forensic method for copy-move attack detection and transformation recovery" (IEEE TIFS 2011).

1. Pontos SIFT (descritores RootSIFT) da imagem reduzida a MAX_SIDE px e da imagem espelhada. O limiar de
   contraste baixo (CONTRAST) acha pontos também em regiões lisas.
2. Autocorrespondência pelo teste 2NN generalizado (g2NN): nas distâncias ordenadas d_1 <= d_2 <= ... de um
   descritor aos demais, os k vizinhos antes do primeiro salto d_k / d_(k+1) < razão são casamentos, o que acha
   regiões copiadas mais de uma vez. Vizinhos a menos de MIN_DIST px são ignorados.
3. Um RANSAC afim sequencial separa os casamentos em até MAX_RELATIONS relações origem -> destino (rotação,
   escala e, com mirror=True, reflexão). Cada par entra nos dois sentidos.
4. Duas máscaras por relação: "hull", o fecho convexo dos inliers dilatado em HULL_GROW * sqrt(área), ou
   "dense", os pixels numa janela DENSE_GROW em volta do fecho cujo conteúdo reaparece pela afim
   (|I(x) - I(A^-1 x)| < DENSE_THR, média 5x5).

Os parâmetros de config.SIFT_GRID (razão, espelho, mínimo de inliers, máscara, modo de instância) são escolhidos
na validação; uma única passada do SIFT por imagem avalia a grade inteira.
"""
import itertools
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from pipeline import config
from pipeline.dataset import load_instances
from pipeline.metrics import annotate

MAX_SIDE = 1024
N_FEATURES = 5000
CONTRAST = 0.005
K = 8
MIN_DIST = 10
EPS = 0.02
RANSAC_THR = 3.0
MAX_RELATIONS = 4
HULL_GROW = 0.15
DENSE_GROW = 0.5
DENSE_THR = 12
MIN_SUPPORT = min(config.SIFT_GRID["min_inliers"])
COMBOS = list(itertools.product(*config.SIFT_GRID.values()))

_sift = None
_params = None

def cpu_name():
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "cpu"

def _features(gray):
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=N_FEATURES, contrastThreshold=CONTRAST)
    kps, desc = _sift.detectAndCompute(gray, None)
    if desc is None or len(kps) < 3:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    desc = np.sqrt(desc / (desc.sum(1, keepdims=True) + 1e-7))
    return np.float32([k.pt for k in kps]), desc.astype(np.float32)

def _neighbours(p_q, d_q, p_t, d_t):
    idx = np.full((len(d_q), K), -1, np.int64)
    dist = np.full((len(d_q), K), np.inf, np.float32)
    if len(d_q) == 0 or len(d_t) < 2:
        return idx, dist
    k = min(len(d_t), K + 5)
    raw_i = np.full((len(d_q), k), -1, np.int64)
    raw_d = np.full((len(d_q), k), np.inf, np.float32)
    for i, ms in enumerate(cv2.BFMatcher(cv2.NORM_L2).knnMatch(d_q, d_t, k=k)):
        for c, m in enumerate(ms):
            raw_i[i, c], raw_d[i, c] = m.trainIdx, m.distance
    bad = (raw_i < 0) | (np.linalg.norm(p_t[raw_i.clip(0)] - p_q[:, None], axis=2) < MIN_DIST)
    order = np.argsort(bad, axis=1, kind="stable")[:, :K]
    n = order.shape[1]
    idx[:, :n], dist[:, :n] = np.take_along_axis(raw_i, order, 1), np.take_along_axis(raw_d, order, 1)
    bad = np.take_along_axis(bad, order, 1)
    idx[:, :n][bad], dist[:, :n][bad] = -1, np.inf
    return idx, dist

def _g2nn(idx, dist, ratio):
    d = dist + EPS
    with np.errstate(invalid="ignore"):
        rho = d[:, :-1] / d[:, 1:]
    jump = np.where(idx[:, 1:] >= 0, rho, 1.0) < ratio
    first = jump.argmax(1) + 1
    take = jump.any(1)[:, None] & (np.arange(K) < first[:, None]) & (idx >= 0)
    q, c = np.nonzero(take)
    return q, idx[q, c]

def _unique_pairs(P, Q):
    a, b = np.round(P).astype(int), np.round(Q).astype(int)
    swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
    key = np.where(swap[:, None], np.hstack([b, a]), np.hstack([a, b]))
    first = np.unique(key, axis=0, return_index=True)[1] if len(key) else []
    return P[first], Q[first]

def _plausible(A):
    s = np.linalg.svd(A[:, :2], compute_uv=False)
    return s[1] >= 0.5 and s[0] <= 2.0 and s[0] <= 2.0 * s[1]

def _one_direction(s, d, ids):
    uniq, cnt = np.unique(ids, return_counts=True)
    both = np.isin(ids, uniq[cnt > 1])
    if not both.any():
        return s, d, ids
    e = d[both] - s[both]
    proj = np.zeros(len(ids))
    proj[both] = e @ np.linalg.svd(e, full_matrices=False)[2][0]
    rows = ~both | (proj > 0)
    return s[rows], d[rows], ids[rows]

def _relations(P, Q):
    m = len(P)
    src, dst = np.vstack([P, Q]).astype(np.float32), np.vstack([Q, P]).astype(np.float32)
    pid = np.r_[np.arange(m), np.arange(m)]
    alive = np.ones(2 * m, bool)
    rels = []
    for _ in range(MAX_RELATIONS):
        if len(np.unique(pid[alive])) < MIN_SUPPORT:
            break
        A, inl = cv2.estimateAffine2D(src[alive], dst[alive], method=cv2.RANSAC, ransacReprojThreshold=RANSAC_THR,
                                      maxIters=2000, confidence=0.995)
        if A is None:
            break
        sel = np.flatnonzero(alive)[inl.ravel() > 0]
        alive[np.isin(pid, pid[sel])] = False
        s, d, ids = _one_direction(src[sel], dst[sel], pid[sel])
        n = len(np.unique(ids))
        if n < MIN_SUPPORT:
            break
        if _plausible(A):
            rels.append((A, s, d, n))
    return rels

def _region(pts, shape, grow):
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(pts).astype(np.int32)), 1)
    r = max(3, round(grow * np.sqrt(m.sum())))
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))

def _merge(masks):
    out = []
    for m in masks:
        for k, o in enumerate(out):
            if np.logical_and(m, o).sum() > 0.5 * min(m.sum(), o.sum()):
                out[k] = np.maximum(o, m)
                break
        else:
            out.append(m)
    return out

class CopyMoveSIFT:
    def __init__(self, img_bgr):
        self.h, self.w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        s = MAX_SIDE / max(self.h, self.w)
        if s < 1:
            gray = cv2.resize(gray, (round(self.w * s), round(self.h * s)), interpolation=cv2.INTER_AREA)
        self.gray = gray.astype(np.float32)
        self.pts, desc = _features(gray)
        self.pts_m, desc_m = _features(cv2.flip(gray, 1))
        self.pts_m[:, 0] = gray.shape[1] - 1 - self.pts_m[:, 0]
        self.nn = _neighbours(self.pts, desc, self.pts, desc)
        self.nn_m = _neighbours(self.pts, desc, self.pts_m, desc_m)
        self._rels, self._regions = {}, {}

    def relations(self, ratio, mirror):
        if (ratio, mirror) not in self._rels:
            q, t = _g2nn(*self.nn, ratio)
            P, Q = self.pts[q], self.pts[t]
            if mirror:
                q, t = _g2nn(*self.nn_m, ratio)
                P, Q = np.vstack([P, self.pts[q]]), np.vstack([Q, self.pts_m[t]])
            self._rels[(ratio, mirror)] = _relations(*_unique_pairs(P, Q))
        return self._rels[(ratio, mirror)]

    def kept(self, ratio, mirror, min_inliers):
        return tuple(i for i, r in enumerate(self.relations(ratio, mirror)) if r[3] >= min_inliers)

    def _dense(self, A, src, dst):
        g = self.gray
        h, w = g.shape
        out = []
        for M, pts in ((cv2.invertAffineTransform(A), src), (A, dst)):
            warped = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=-1000)
            same = (cv2.blur(np.abs(g - warped), (5, 5)) < DENSE_THR).astype(np.uint8)
            same &= _region(pts, (h, w), DENSE_GROW)
            same = cv2.morphologyEx(same, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            same = cv2.morphologyEx(same, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            _, lab = cv2.connectedComponents(same, connectivity=8)
            ij = np.round(pts).astype(int)
            hit = lab[ij[:, 1].clip(0, h - 1), ij[:, 0].clip(0, w - 1)]
            mask = np.isin(lab, hit[hit > 0]).astype(np.uint8)
            hull = _region(pts, (h, w), HULL_GROW)
            out.append(mask if mask.sum() >= 0.25 * hull.sum() else hull)
        return out

    def masks(self, ratio, mirror, keep, mask, instances):
        if not keep:
            return []
        regions = []
        for i in keep:
            key = (ratio, mirror, i, mask)
            if key not in self._regions:
                A, src, dst, _ = self.relations(ratio, mirror)[i]
                self._regions[key] = (self._dense(A, src, dst) if mask == "dense" else
                                      [_region(p, self.gray.shape, HULL_GROW) for p in (src, dst)])
            regions += self._regions[key]
        regions = [np.max(regions, 0)] if instances == "single" else _merge(regions)
        if self.gray.shape != (self.h, self.w):
            regions = [cv2.resize(r, (self.w, self.h), interpolation=cv2.INTER_NEAREST) for r in regions]
        return regions

    def predict(self, ratio, mirror, min_inliers, mask, instances):
        return self.masks(ratio, mirror, self.kept(ratio, mirror, min_inliers), mask, instances)

def init_worker(params=None):
    global _params
    _params = params
    cv2.setNumThreads(1)

def _read(sample):
    img_path, mask_path, _ = sample
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    return img, annotate(load_instances(mask_path, h, w)), json.dumps([h, w])

def grid_worker(sample):
    img, label, shape = _read(sample)
    t0 = time.perf_counter()
    det, cache, preds = CopyMoveSIFT(img), {}, []
    for ratio, mirror, min_inliers, mask, instances in COMBOS:
        keep = det.kept(ratio, mirror, min_inliers)
        key = (ratio, mirror, keep, mask, instances)
        if key not in cache:
            cache[key] = annotate(det.masks(ratio, mirror, keep, mask, instances))
        preds.append(cache[key])
    return label, shape, preds, time.perf_counter() - t0

def predict_worker(sample):
    img, label, shape = _read(sample)
    t0 = time.perf_counter()
    pred = annotate(CopyMoveSIFT(img).predict(**_params))
    return label, shape, pred, time.perf_counter() - t0
