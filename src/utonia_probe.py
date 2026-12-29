"""
Shared helpers for Universal Utonia Linear Probe semantic readout (Occam's Razor).

Maps SemanticKITTI raw labels to our unified 7 static urban classes and provides the exact
closed-form 64D -> 1386D associative linear readout (zero PCA loss on the projection direction
and zero GPU re-extraction required).
"""
from __future__ import annotations

import numpy as np


PROBE_CLASS_IDS = np.array([0, 1, 2, 3, 4, 5, 7], dtype=np.uint8)
PROBE_ID_TO_IDX = {int(c): i for i, c in enumerate(PROBE_CLASS_IDS.tolist())}

CLASS_NAMES = {
    0: "Road / Ground",
    1: "Sidewalk / Terrain",
    2: "Building / Facade",
    3: "Vegetation / Trees",
    4: "Poles / Streetlights",
    5: "Vehicles (Parked)",
    6: "Moving Objects",
    7: "Fence / Structures",
}

MOVING_RAW_IDS = np.array([252, 253, 254, 255, 256, 257, 258, 259], dtype=np.uint32)

# Lookup table from SemanticKITTI semantic ID (low 16 bits) -> unified static class ID (or -1 ignore)
_LUT = np.full(65536, -1, dtype=np.int16)
for _cid, _raw_ids in [
    (0, [40, 44, 49, 60]),                                   # Road / Ground
    (1, [48, 72]),                                           # Sidewalk / Terrain
    (2, [50]),                                               # Building / Facade
    (3, [70, 71]),                                           # Vegetation / Trees
    (4, [80, 81]),                                           # Poles / Streetlights
    (5, [10, 11, 13, 15, 16, 18, 20, 30, 31, 32]),           # Vehicles / Objects (Parked)
    (7, [51, 52, 99]),                                       # Fence / Structures
]:
    for _r in _raw_ids:
        _LUT[_r] = _cid

_LUT_DENSE = np.full(65536, -1, dtype=np.int16)
for _r in range(65536):
    if _LUT[_r] >= 0:
        _LUT_DENSE[_r] = PROBE_ID_TO_IDX[int(_LUT[_r])]


def decode_semkitti_labels(label_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (sem_class_id_or_neg1, dense_probe_idx_or_neg1, is_gt_moving)."""
    raw = np.fromfile(label_path, dtype=np.uint32)
    sem_raw = raw & 0xFFFF
    return _LUT[sem_raw], _LUT_DENSE[sem_raw], np.isin(sem_raw, MOVING_RAW_IDS)


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def predict_probe_from_64d(
    feat_64: np.ndarray,
    pca_mean: np.ndarray,
    pca_comp: np.ndarray,
    pca_var: float,
    W: np.ndarray,
    b: np.ndarray,
    chunk: int = 200000,
) -> np.ndarray:
    """
    Exact closed-form associative linear readout from unit-sphere 64D PCA features
    through a linear probe (W, b) trained in the full 1386D L2-normalized Utonia space.
    """
    mu = np.asarray(pca_mean, dtype=np.float32)
    P = np.asarray(pca_comp, dtype=np.float32)   # (64, 1386)
    Wm = np.asarray(W, dtype=np.float32)         # (7, 1386)
    bv = np.asarray(b, dtype=np.float32)         # (7,)

    mu2 = float(np.dot(mu, mu))
    a = float(np.sqrt(max(0.05, float(pca_var) * max(0.05, 1.0 - mu2))))
    Pmu = (P @ mu).astype(np.float32)            # (64,)
    PW = (P @ Wm.T).astype(np.float32)           # (64, 7)
    muW = (mu @ Wm.T).astype(np.float32)         # (7,)

    N = feat_64.shape[0]
    C = Wm.shape[0]
    logits = np.empty((N, C), dtype=np.float32)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        f = np.asarray(feat_64[s:e], dtype=np.float32)
        norm_hat = np.sqrt(np.maximum(1e-6, a * a + mu2 + 2.0 * a * (f @ Pmu)))
        logits[s:e] = (a * (f @ PW) + muW[None, :]) / norm_hat[:, None] + bv[None, :]
    return logits


def adapt_probe_sfda(
    feat_64: np.ndarray,
    logits: np.ndarray,
    conf: np.ndarray,
    alpha: float = 1.5,
    min_count: int = 200,
    conf_thr: float = 0.90,
    prob_thr: float = 0.80,
) -> tuple[np.ndarray, list[int]]:
    """
    1-step Confidence-Weighted Test-Time Prototype Adaptation (Source-Free) in 64D space.
    Uses only voxels with high multi-view consensus confidence AND high probe probability.
    """
    probs = softmax_rows(logits)
    N, C = logits.shape
    mu_target = np.zeros((C, feat_64.shape[1]), dtype=np.float32)
    adapted_classes = []
    for c in range(C):
        m = (conf >= conf_thr) & (probs[:, c] >= prob_thr)
        cnt = int(m.sum())
        if cnt < min_count:
            continue
        w = (conf[m] * probs[m, c]).astype(np.float32)
        fc = np.asarray(feat_64[m], dtype=np.float32)
        proto = np.sum(fc * w[:, None], axis=0)
        nrm = float(np.linalg.norm(proto))
        if nrm > 1e-6:
            mu_target[c] = proto / nrm
            adapted_classes.append(c)
    if not adapted_classes:
        return logits, adapted_classes
    out = logits.copy()
    f32 = np.asarray(feat_64, dtype=np.float32)
    out[:, adapted_classes] += float(alpha) * (f32 @ mu_target[adapted_classes].T)
    return out, adapted_classes


def diffuse_dynamic_log_odds(
    xyz: np.ndarray,
    feat: np.ndarray,
    knn_idx: np.ndarray,
    free_hits: np.ndarray,
    occ_hits: np.ndarray,
    hit_count: np.ndarray,
    t_first: np.ndarray,
    t_last: np.ndarray,
    t_span: np.ndarray | None,
    p_movable: np.ndarray,
    voxel_size: float,
    p_miss: float = 0.70,
    p_hit: float = 0.90,
    pi_mv: float = 0.10,
    pi_bg: float = 1e-4,
    mu: float = 3.0,
    n_iters: int = 6,
    sigma_t: float = 2.0,
    chunk: int = 100000,
    l_vis_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Existence-Conditioned OctoMap Binary Bayes Filter (Hornung et al., AURO 2013) +
    Law of Total Probability semantic motion prior, globally regularized via Convex
    4D Spatio-Temporal MRF Energy Minimization:
        l* = argmin_l ||l - l0||^2 + mu * sum W_ij (l_i - l_j)^2
           <=> (I + mu * L_rw) l* = l0  (solved via Jacobi relaxation).
    """
    def _logit(p):
        p_c = np.clip(p, 1e-5, 1.0 - 1e-5)
        return np.log(p_c / (1.0 - p_c))

    l_free = float(_logit(p_miss))  # +0.8473 for OctoMap p_miss=0.70
    l_occ = float(_logit(p_hit))    # +2.1972 for p_hit=0.90

    # Law of Total Probability: P(D_i=1 | f_i) = pi_{m|v} P(v|f_i) + pi_{m|~v} (1 - P(v|f_i))
    p_v = np.clip(np.asarray(p_movable, dtype=np.float32), 1e-5, 1.0 - 1e-5)
    l_prior = _logit(float(pi_mv) * p_v + float(pi_bg) * (1.0 - p_v)).astype(np.float32)

    fh = np.asarray(free_hits, dtype=np.float32)
    oh = np.asarray(occ_hits, dtype=np.float32)
    hc = np.asarray(hit_count, dtype=np.float32)
    if l_vis_override is not None:
        # True time-ordered Bidirectional Clamped OctoMap log-odds: max(L_fwd, L_bwd)
        l_vis = np.clip(np.asarray(l_vis_override, dtype=np.float32), -10.0, 5.5)
    else:
        # Fallback: time-collapsed existence-conditioned OctoMap log-odds
        n_reocc = np.maximum(0.0, np.maximum(oh, hc) - 1.0)
        l_vis = np.clip(l_free * fh - l_occ * n_reocc, -10.0, 5.5)
    l0 = np.clip(l_vis + l_prior, -12.0, 12.0).astype(np.float32)

    has_t = oh > 0
    t_mid = np.where(has_t, 0.5 * (np.asarray(t_first, dtype=np.float32) + np.asarray(t_last, dtype=np.float32)), -1000.0)

    N = len(xyz)
    K = knn_idx.shape[1]
    sigma_s = float(np.clip(3.6 * float(voxel_size), 0.65, 1.10))
    inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s)
    inv_2t2 = 1.0 / (2.0 * float(sigma_t) * float(sigma_t))

    W = np.empty((N, K), dtype=np.float32)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        ni = knn_idx[s:e]
        dn = xyz[ni] - xyz[s:e, None, :]
        ws = np.exp(-np.sum(dn * dn, axis=-1) * inv_2s2)
        cos = np.sum(feat[ni] * feat[s:e, None, :], axis=-1)
        wf = np.maximum(0.0, cos) ** 4
        ti = t_mid[s:e, None]
        tj = t_mid[ni]
        both_t = (ti > -500.0) & (tj > -500.0)
        wt = np.where(both_t, np.exp(-((ti - tj) ** 2) * inv_2t2), 0.5)
        W[s:e] = ws * wf * wt
    W_sum = np.maximum(W.sum(axis=1), 1e-6)

    # Exact Jacobi relaxation for (I + mu * L_rw) l = l0
    lam = float(mu) / (1.0 + float(mu))
    keep_w = 1.0 / (1.0 + float(mu))
    cur = l0.copy()
    for _ in range(int(n_iters)):
        nxt = np.empty_like(cur)
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            avg = np.sum(W[s:e] * cur[knn_idx[s:e]], axis=1) / W_sum[s:e]
            nxt[s:e] = keep_w * l0[s:e] + lam * avg
        cur = nxt

    p_dyn_post = (1.0 / (1.0 + np.exp(-np.clip(cur, -20.0, 20.0)))).astype(np.float32)
    return cur > 0.0, p_dyn_post
