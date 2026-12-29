"""
Self-calibrating automatic hyperparameter engine for urban/campus LiDAR semantic mapping.

Derives spatial radii, ground elevation baseline, sensor-noise-normalized flatness/planarity
thresholds, and morphological barrier-vs-parked-vehicle separation boundaries directly from
each incoming dataset's own geometry and voxel density — without per-dataset manual tuning.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def weighted_otsu_1d(
    values: np.ndarray,
    weights: np.ndarray,
    lo: float,
    hi: float,
    default: float,
) -> float:
    """Weighted 1D Otsu threshold maximizing between-class variance w0*w1*(mu0-mu1)^2."""
    vals = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    valid = np.isfinite(vals) & np.isfinite(w) & (w > 0)
    vals = vals[valid]
    w = w[valid]
    if vals.size < 2:
        return float(np.clip(default, lo, hi))

    order = np.argsort(vals)
    vals = vals[order]
    w = w[order]

    uniq_vals, inv = np.unique(vals, return_inverse=True)
    if uniq_vals.size < 2:
        return float(np.clip(default, lo, hi))

    uniq_w = np.zeros(uniq_vals.size, dtype=np.float64)
    np.add.at(uniq_w, inv, w)
    total_w = float(uniq_w.sum())
    if total_w <= 0:
        return float(np.clip(default, lo, hi))

    cw = np.cumsum(uniq_w)[:-1]
    cw_right = total_w - cw
    cm = np.cumsum(uniq_w * uniq_vals)[:-1]
    total_m = float((uniq_w * uniq_vals).sum())
    mu0 = cm / np.maximum(cw, 1e-12)
    mu1 = (total_m - cm) / np.maximum(cw_right, 1e-12)
    bcv = (cw / total_w) * (cw_right / total_w) * ((mu0 - mu1) ** 2)

    best_idx = int(np.argmax(bcv))
    if bcv[best_idx] <= 1e-12:
        return float(np.clip(default, lo, hi))

    best_t = 0.5 * (uniq_vals[best_idx] + uniq_vals[best_idx + 1])
    return float(np.clip(best_t, lo, hi))


def calibrate_spatial_scales(voxel_size: float, knn_dists: np.ndarray) -> dict:
    """Derive scale-free spatial radii from voxel size and measured kNN spacing."""
    vs = float(voxel_size)
    d1_med = float(np.median(knn_dists[:, 1]))
    d5_med = float(np.median(knn_dists[:, 5]))

    sigma_bilateral = float(np.clip(1.45 * d5_med, 1.8 * vs, 3.5 * vs))
    noise_nbr_r = float(np.clip(2.2 * d5_med, 2.5 * vs, 5.0 * vs))
    link_r = float(np.clip(max(np.sqrt(3.0) * vs, 1.45 * d1_med), 1.60 * vs, 2.15 * vs))
    pole_std_xy_max = float(np.clip(1.15 * vs, 0.22, 0.38))
    dyn_nbr_r = float(np.clip(2.4 * d5_med, 3.0 * vs, 5.0 * vs))
    dyn_cc_r = float(np.clip(3.2 * d5_med, 4.0 * vs, 6.5 * vs))

    return {
        "voxel_size": vs,
        "d1_med": d1_med,
        "d5_med": d5_med,
        "sigma_bilateral": sigma_bilateral,
        "noise_nbr_r": noise_nbr_r,
        "link_r": link_r,
        "pole_std_xy_max": pole_std_xy_max,
        "dyn_nbr_r": dyn_nbr_r,
        "dyn_cc_r": dyn_cc_r,
    }


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    cutoff = 0.5 * cw[-1]
    return float(v[np.searchsorted(cw, cutoff)])


def calibrate_semantic_thresholds(cluster_stats: list[dict]) -> dict:
    """
    Auto-calibrate ground baseline, sensor surface-noise reference (plan_ref/sph_ref/flat_ref),
    Road-vs-Sidewalk height split, and Building-vs-Vegetation flatness cut from cluster stats.
    """
    if not cluster_stats:
        return {
            "hag_ground_base": 0.0,
            "plan_ref": 0.55,
            "sph_ref": 0.06,
            "flat_ref": 0.49,
            "road_rel_hag_cut": 0.12,
            "flatness_cut": 0.15,
            "ground_cluster_ids": [],
        }

    # Horizontal ground seed clusters
    g_seed = [s for s in cluster_stats if s["nz_med"] >= 0.85]
    if not g_seed:
        g_seed = sorted(cluster_stats, key=lambda s: -s["nz_med"])[:2]
    g_seed.sort(key=lambda s: s["hag_med"])

    hag_ground_base = float(g_seed[0]["hag_med"])
    for s in cluster_stats:
        s["rel_hag"] = max(0.0, float(s["hag_med"]) - hag_ground_base)
        s["flatness"] = float(s["plan_med"]) - float(s["sph_med"])

    # Collect all horizontal ground/sidewalk clusters relative to dataset ground baseline
    g_all = [s for s in cluster_stats if s["rel_hag"] < 0.60 and s["nz_med"] >= 0.78]
    if not g_all:
        g_all = g_seed[:1]

    # Reference surface quality on lowest crisp ground clusters (captures sensor/pose noise floor)
    ref_set = [s for s in g_all if s["rel_hag"] < 0.25]
    if not ref_set:
        ref_set = g_seed
    ref_w = np.array([s["count"] for s in ref_set], dtype=np.float64)
    plan_ref = _weighted_median(np.array([s["plan_med"] for s in ref_set], dtype=np.float64), ref_w)
    sph_ref = _weighted_median(np.array([s["sph_med"] for s in ref_set], dtype=np.float64), ref_w)
    flat_ref = max(plan_ref - sph_ref, 0.15)

    # Road vs. Sidewalk split via weighted Otsu on rel_hag of ground clusters
    g_vals = np.array([s["rel_hag"] for s in g_all], dtype=np.float64)
    g_wts = np.array([s["count"] for s in g_all], dtype=np.float64)
    road_rel_hag_cut = weighted_otsu_1d(g_vals, g_wts, lo=0.06, hi=0.26, default=0.12)

    # Building vs. Vegetation split via weighted Otsu on flatness=(plan_med - sph_med) of elevated clusters
    elev = [s for s in cluster_stats if s["rel_hag"] >= 1.15]
    lo_flat = 0.03
    hi_flat = max(0.18, 0.55 * flat_ref)
    if elev:
        e_vals = np.array([s["flatness"] for s in elev], dtype=np.float64)
        e_wts = np.array([s["count"] for s in elev], dtype=np.float64)
        flatness_cut = weighted_otsu_1d(e_vals, e_wts, lo=lo_flat, hi=hi_flat, default=0.30 * flat_ref)
    else:
        flatness_cut = float(np.clip(0.30 * flat_ref, lo_flat, hi_flat))

    return {
        "hag_ground_base": float(hag_ground_base),
        "plan_ref": float(plan_ref),
        "sph_ref": float(sph_ref),
        "flat_ref": float(flat_ref),
        "road_rel_hag_cut": float(road_rel_hag_cut),
        "flatness_cut": float(flatness_cut),
        "ground_cluster_ids": [int(s["k"]) for s in g_all],
    }


def analyze_component_morphology(
    pts_xyz: np.ndarray,
    abs_nz: np.ndarray,
    planarity: np.ndarray,
    comp_labels: np.ndarray,
    voxel_size: float,
    min_size: int = 20,
) -> list[dict]:
    """Compute rotation-invariant 2D OBB and curvature-invariant ribbon thickness per component."""
    sizes = np.bincount(comp_labels)
    valid_cids = np.flatnonzero(sizes >= min_size)
    if valid_cids.size == 0:
        return []

    cell_sz = max(2.0 * float(voxel_size), 0.35)
    cell_area = cell_sz * cell_sz

    # Sort indices by component id for fast slicing
    order = np.argsort(comp_labels, kind="mergesort")
    cl_sorted = comp_labels[order]
    starts = np.searchsorted(cl_sorted, valid_cids, side="left")
    ends = np.searchsorted(cl_sorted, valid_cids, side="right")

    results = []
    for cid, st, en in zip(valid_cids, starts, ends):
        idx = order[st:en]
        p2 = pts_xyz[idx, :2]
        n = int(idx.size)
        if n < 3:
            continue
        p2c = p2 - p2.mean(axis=0)
        cov = (p2c.T @ p2c) / n
        _, evecs = np.linalg.eigh(cov)
        proj = p2c @ evecs  # col 0 = minor axis, col 1 = major axis
        W_obb = float(proj[:, 0].max() - proj[:, 0].min())
        L_obb = float(proj[:, 1].max() - proj[:, 1].min())
        aspect = float(L_obb / max(W_obb, 0.30))

        # Unique 2D occupied cells -> curvature-invariant effective ribbon width
        gx = np.floor(p2[:, 0] / cell_sz).astype(np.int64)
        gy = np.floor(p2[:, 1] / cell_sz).astype(np.int64)
        gx -= gx.min()
        gy -= gy.min()
        ny_span = int(gy.max()) + 1
        occ_cells = int(np.unique(gx * ny_span + gy).size)
        occ_area = occ_cells * cell_area
        eff_width = float(occ_area / max(L_obb, 0.50))
        fill_2d = float(occ_area / max(L_obb * W_obb, cell_area))

        frac_horiz = float((abs_nz[idx] > 0.65).mean())
        plan_med = float(np.median(planarity[idx]))

        results.append({
            "cid": int(cid),
            "count": n,
            "L_obb": L_obb,
            "W_obb": W_obb,
            "aspect": aspect,
            "eff_width": eff_width,
            "fill_2d": fill_2d,
            "frac_horiz": frac_horiz,
            "plan_med": plan_med,
        })
    return results


def _cc_labels(pts: np.ndarray, radius: float) -> np.ndarray:
    if len(pts) == 0:
        return np.empty(0, dtype=np.int32)
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=float(radius), output_type="ndarray")
    if len(pairs) == 0:
        return np.arange(len(pts), dtype=np.int32)
    adj = csr_matrix(
        (np.ones(len(pairs), dtype=np.uint8), (pairs[:, 0], pairs[:, 1])),
        shape=(len(pts), len(pts)),
    )
    _, labels = connected_components(adj, directed=False)
    return labels.astype(np.int32)


def separate_barriers_from_vehicles(
    xyz: np.ndarray,
    sem_labels: np.ndarray,
    cluster_ids: np.ndarray,
    cluster_stats: list[dict],
    abs_nz: np.ndarray,
    planarity: np.ndarray,
    voxel_size: float,
    link_r: float,
) -> tuple[np.ndarray, dict]:
    """
    Two-stage self-calibrating morphological separation of continuous barriers/guardrails/fences
    (-> class 7: Urban Structures) from parked vehicles / parking lots (-> class 5).
    """
    sem_out = sem_labels.copy()
    stats_by_k = {int(s["k"]): s for s in cluster_stats}

    # Stage 1: Per-cluster continuous-barrier screening before clusters merge
    cluster_barriers = []
    cluster_barriers_vox = 0
    veh_clusters = sorted({int(k) for k in np.unique(cluster_ids[sem_out == 5])})
    for k in veh_clusters:
        st = stats_by_k.get(k)
        if st is None:
            continue
        if not (st["nz_med"] < 0.35 and st["plan_med"] >= 0.36):
            continue
        idx_k = np.flatnonzero((sem_out == 5) & (cluster_ids == k))
        if idx_k.size < 30:
            continue
        cl_k = _cc_labels(xyz[idx_k], link_r)
        morph_k = analyze_component_morphology(
            xyz[idx_k], abs_nz[idx_k], planarity[idx_k], cl_k, voxel_size, min_size=20
        )
        ribbon_vox = sum(
            c["count"] for c in morph_k
            if c["L_obb"] > 20.0 and (c["eff_width"] < 2.4 or c["fill_2d"] < 0.28 or c["aspect"] > 6.0 or c["frac_horiz"] < 0.18)
        )
        if ribbon_vox / max(idx_k.size, 1) >= 0.45:
            sem_out[idx_k] = 7
            cluster_barriers.append(int(k))
            cluster_barriers_vox += int(idx_k.size)

    # Stage 2: Instance-level auto-calibrated barrier guard on remaining Vehicles (class 5)
    veh_idx = np.flatnonzero(sem_out == 5)
    barrier_len_cut = 22.0
    instance_barriers_moved = 0
    num_veh_comps = 0

    if veh_idx.size >= 20:
        v_xyz = xyz[veh_idx]
        v_nz = abs_nz[veh_idx]
        v_plan = planarity[veh_idx]
        v_comp = _cc_labels(v_xyz, link_r)
        morph = analyze_component_morphology(v_xyz, v_nz, v_plan, v_comp, voxel_size, min_size=20)
        num_veh_comps = len(morph)

        long_cands = [c for c in morph if c["L_obb"] >= 3.0]
        has_long_gt20 = any(c["L_obb"] > 20.0 for c in morph)
        if has_long_gt20 and len(long_cands) >= 2:
            log_lens = np.log(np.array([c["L_obb"] for c in long_cands], dtype=np.float64))
            wts = np.array([c["count"] for c in long_cands], dtype=np.float64)
            log_cut = weighted_otsu_1d(log_lens, wts, lo=np.log(18.0), hi=np.log(32.0), default=np.log(22.0))
            barrier_len_cut = float(np.exp(log_cut))
        else:
            barrier_len_cut = 22.0

        move_cids = []
        for c in morph:
            if c["L_obb"] <= barrier_len_cut:
                continue
            is_barrier_ribbon = (
                (c["eff_width"] < 2.2)
                or (c["fill_2d"] < 0.28)
                or (c["aspect"] > 6.5)
                or (c["L_obb"] > 90.0)
                or (c["L_obb"] > 30.0 and c["plan_med"] >= 0.35)
                or (c["frac_horiz"] < 0.18 and c["plan_med"] >= 0.34)
            )
            if is_barrier_ribbon:
                move_cids.append(c["cid"])

        if move_cids:
            move_mask = np.isin(v_comp, np.array(move_cids, dtype=np.int32))
            sem_out[veh_idx[move_mask]] = 7
            instance_barriers_moved = int(move_mask.sum())

    info = {
        "barrier_len_cut": float(barrier_len_cut),
        "cluster_barriers_reclassified": cluster_barriers,
        "cluster_barriers_voxels": int(cluster_barriers_vox),
        "instance_barriers_moved": int(instance_barriers_moved),
        "remaining_vehicle_voxels": int((sem_out == 5).sum()),
        "num_vehicle_components": int(num_veh_comps),
    }
    return sem_out, info
