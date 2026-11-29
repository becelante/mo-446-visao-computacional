"""Classical baseline (Etapa 2): copy-move detection by SIFT self-matching, after Amerini et al.,
"A SIFT-based forensic method for copy-move attack detection and transformation recovery" (IEEE TIFS 2011).
Nothing is learned: the few free parameters (GRID) are chosen on the validation split by SIFT/tune.py.

1. SIFT keypoints with RootSIFT descriptors, of the image and of its mirror image (mirrored copies).
2. Self-matching with the generalized 2NN test (g2NN): the sorted distances d_1 <= d_2 <= ... from one
   descriptor to the others are scanned for the first jump d_k / d_(k+1) < ratio, and the k neighbours
   before the jump are matches. Plain 2NN keeps only d_1, so it misses regions copied more than once.
   Neighbours closer than MIN_DIST px are skipped: a point always resembles its own surroundings.
3. Sequential RANSAC splits the matches into copy relations, each an affine map (rotation, scale and,
   with mirror=True, reflection) from a source region onto a target region. Every pair enters in both
   directions, so the consistent orientation is always available.
4. Two masks per relation (source, target): "hull" = dilated convex hull of the inliers; "dense" = pixels
   around the hull that match their image under the affine map, |I(x) - I(A^-1 x)| small.
"""
import platform
from pathlib import Path

import cv2
import numpy as np

# Fixed: they set the cost and the resolution of the single SIFT pass.
MAX_SIDE = 1024     # working resolution (longest side); masks are resized back to the original
N_FEATURES = 5000   # strongest keypoints kept
CONTRAST = 0.005    # SIFT contrast threshold (OpenCV default 0.04): smooth regions need low-contrast keypoints
K = 8               # neighbours scanned by g2NN
MIN_DIST = 10       # px: closer pairs are the same structure, not a copy
EPS = 0.02          # added to the distances, so several exact copies (d = 0) do not look like a jump
RANSAC_THR = 3.0    # px
MAX_RELATIONS = 4   # copy relations searched per image
HULL_GROW = 0.15    # hull dilation, as a fraction of sqrt(hull area)
DENSE_GROW = 0.5    # search window of the dense mask, same unit
DENSE_THR = 12      # mean |I(x) - I(A^-1 x)| (grey levels, 5x5 window) below which a pixel is copied

# Tuned on validation (SIFT/tune.py).
GRID = {
    "ratio": (0.4, 0.5, 0.6, 0.7),        # g2NN ratio
    "mirror": (False, True),              # also match against the mirror image
    "min_inliers": (4, 5, 6, 8, 12, 20),  # RANSAC inliers for a relation to count (3 always fit an affine)
    "mask": ("hull", "dense"),
    "instances": ("separate", "single"),  # one mask per region / one mask with all regions
}
MIN_SUPPORT = min(GRID["min_inliers"])

_sift = None


def cpu_name():
    """CPU model, for the cost table (SIFT runs on the CPU only)."""
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "cpu"


def _features(gray):
    """Keypoint positions (N, 2) and RootSIFT descriptors (N, 128)."""
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=N_FEATURES, contrastThreshold=CONTRAST)
    kps, desc = _sift.detectAndCompute(gray, None)
    if desc is None or len(kps) < 3:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    desc = np.sqrt(desc / (desc.sum(1, keepdims=True) + 1e-7))  # L2 on RootSIFT = Hellinger on SIFT
    return np.float32([k.pt for k in kps]), desc.astype(np.float32)


def _neighbours(p_q, d_q, p_t, d_t):
    """K nearest train descriptors of each query, skipping points closer than MIN_DIST (itself included).
    Returns (idx, dist), both (len(d_q), K); missing neighbours have idx -1 and dist inf."""
    idx = np.full((len(d_q), K), -1, np.int64)
    dist = np.full((len(d_q), K), np.inf, np.float32)
    if len(d_q) == 0 or len(d_t) < 2:
        return idx, dist
    k = min(len(d_t), K + 5)  # slack for itself and its close neighbours
    raw_i = np.full((len(d_q), k), -1, np.int64)
    raw_d = np.full((len(d_q), k), np.inf, np.float32)
    for i, ms in enumerate(cv2.BFMatcher(cv2.NORM_L2).knnMatch(d_q, d_t, k=k)):
        for c, m in enumerate(ms):
            raw_i[i, c], raw_d[i, c] = m.trainIdx, m.distance
    bad = (raw_i < 0) | (np.linalg.norm(p_t[raw_i.clip(0)] - p_q[:, None], axis=2) < MIN_DIST)
    order = np.argsort(bad, axis=1, kind="stable")[:, :K]  # valid neighbours first, in distance order
    n = order.shape[1]
    idx[:, :n], dist[:, :n] = np.take_along_axis(raw_i, order, 1), np.take_along_axis(raw_d, order, 1)
    bad = np.take_along_axis(bad, order, 1)
    idx[:, :n][bad], dist[:, :n][bad] = -1, np.inf
    return idx, dist


def _g2nn(idx, dist, ratio):
    """(query, train) index pairs accepted by g2NN at this ratio."""
    d = dist + EPS
    with np.errstate(invalid="ignore"):
        rho = d[:, :-1] / d[:, 1:]
    rho = np.where(idx[:, 1:] >= 0, rho, 1.0)  # no next neighbour to compare with: no jump
    jump = rho < ratio
    first = jump.argmax(1) + 1  # number of neighbours before the first jump
    take = jump.any(1)[:, None] & (np.arange(K) < first[:, None]) & (idx >= 0)
    q, c = np.nonzero(take)
    return q, idx[q, c]


def _unique_pairs(P, Q):
    """One row per unordered pair of locations (SIFT repeats a keypoint with several orientations)."""
    a, b = np.round(P).astype(int), np.round(Q).astype(int)
    swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
    key = np.where(swap[:, None], np.hstack([b, a]), np.hstack([a, b]))
    first = np.unique(key, axis=0, return_index=True)[1] if len(key) else []
    return P[first], Q[first]


def _plausible(A):
    """Close to a similarity (rotation, uniform scale, reflection), with scale in [1/2, 2]."""
    s = np.linalg.svd(A[:, :2], compute_uv=False)
    return s[1] >= 0.5 and s[0] <= 2.0 and s[0] <= 2.0 * s[1]


def _relations(P, Q):
    """Sequential RANSAC on the matched pairs. Returns [(A, src, dst, n_inliers)], A maps src onto dst."""
    m = len(P)
    src, dst = np.vstack([P, Q]).astype(np.float32), np.vstack([Q, P]).astype(np.float32)
    pid = np.r_[np.arange(m), np.arange(m)]
    alive = np.ones(2 * m, bool)
    rels = []
    for _ in range(MAX_RELATIONS):
        if len(np.unique(pid[alive])) < MIN_SUPPORT:
            break
        A, inl = cv2.estimateAffine2D(src[alive], dst[alive], method=cv2.RANSAC,
                                      ransacReprojThreshold=RANSAC_THR, maxIters=2000, confidence=0.995)
        if A is None:
            break
        sel = np.flatnonzero(alive)[inl.ravel() > 0]
        alive[np.isin(pid, pid[sel])] = False
        s, d, ids = src[sel], dst[sel], pid[sel]
        # An involution (e.g. a mirror copy across the axis between the two regions) takes each pair in
        # both directions. Keep the one along the main displacement, so that each side is one region.
        uniq, cnt = np.unique(ids, return_counts=True)
        both = np.isin(ids, uniq[cnt > 1])
        if both.any():
            e = d[both] - s[both]
            u = np.linalg.svd(e, full_matrices=False)[2][0]
            proj = np.zeros(len(ids))
            proj[both] = e @ u
            rows = ~both | (proj > 0)
            s, d, ids = s[rows], d[rows], ids[rows]
        n = len(np.unique(ids))
        if n < MIN_SUPPORT:
            break
        if _plausible(A):
            rels.append((A, s, d, n))
    return rels


def _region(pts, shape, grow):
    """Convex hull of pts, dilated by grow * sqrt(hull area) (at least 3 px)."""
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(pts).astype(np.int32)), 1)
    r = max(3, round(grow * np.sqrt(m.sum())))
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))


def _merge(masks):
    """Union of masks that mostly overlap (the same region found by two relations)."""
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
    """One SIFT pass over an image. predict() then evaluates any setting of GRID cheaply."""

    def __init__(self, img_bgr):
        self.h, self.w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        s = MAX_SIDE / max(self.h, self.w)
        if s < 1:
            gray = cv2.resize(gray, (round(self.w * s), round(self.h * s)), interpolation=cv2.INTER_AREA)
        self.gray = gray.astype(np.float32)
        self.pts, desc = _features(gray)
        self.pts_m, desc_m = _features(cv2.flip(gray, 1))
        self.pts_m[:, 0] = gray.shape[1] - 1 - self.pts_m[:, 0]  # back to the coordinates of the image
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
        """Indices of the relations with at least min_inliers inliers."""
        return tuple(i for i, r in enumerate(self.relations(ratio, mirror)) if r[3] >= min_inliers)

    def _dense(self, A, src, dst):
        """Source and target masks: pixels near the inliers whose content reappears under A."""
        g = self.gray
        h, w = g.shape
        out = []
        for M, pts in ((cv2.invertAffineTransform(A), src), (A, dst)):
            warped = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=-1000)  # I(M^-1 x)
            same = (cv2.blur(np.abs(g - warped), (5, 5)) < DENSE_THR).astype(np.uint8)
            same &= _region(pts, (h, w), DENSE_GROW)
            same = cv2.morphologyEx(same, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            same = cv2.morphologyEx(same, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            _, lab = cv2.connectedComponents(same, connectivity=8)
            ij = np.round(pts).astype(int)
            hit = lab[ij[:, 1].clip(0, h - 1), ij[:, 0].clip(0, w - 1)]
            mask = np.isin(lab, hit[hit > 0]).astype(np.uint8)  # components that hold inliers
            hull = _region(pts, (h, w), HULL_GROW)
            out.append(mask if mask.sum() >= 0.25 * hull.sum() else hull)  # dense failed: fall back
        return out

    def masks(self, ratio, mirror, keep, mask, instances):
        """Instance masks (uint8, original resolution) of the relations `keep`."""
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
        """Instance masks at the original resolution; [] means authentic."""
        return self.masks(ratio, mirror, self.kept(ratio, mirror, min_inliers), mask, instances)
