"""
Step 3: Bilateral spatial-feature refinement + automatic urban semantic segmentation
from fused Utonia voxel features, with quantitative Ours-vs-Naive comparison and
compact WebGL binary export.
"""
import argparse
import json
import os
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import uniform_filter
from sklearn.cluster import MiniBatchKMeans

from dataset_io import load_keyframes_meta
from auto_calibrate import (
    calibrate_spatial_scales,
    calibrate_semantic_thresholds,
    separate_barriers_from_vehicles,
)
from utonia_probe import (
    PROBE_CLASS_IDS,
    adapt_probe_sfda,
    diffuse_dynamic_log_odds,
    predict_probe_from_64d,
    softmax_rows,
)


URBAN_CLASSES = [
    {"id": 0, "name": "Road / Ground", "color": "#4f627d"},
    {"id": 1, "name": "Sidewalk / Terrain", "color": "#cbd5e1"},
    {"id": 2, "name": "Building / Facade", "color": "#fb923c"},
    {"id": 3, "name": "Vegetation / Trees", "color": "#22c55e"},
    {"id": 4, "name": "Poles / Streetlights", "color": "#facc15"},
    {"id": 5, "name": "Vehicles (Parked)", "color": "#f472b6"},
    {"id": 6, "name": "Moving Objects", "color": "#ef4444"},
    {"id": 7, "name": "Fence / Structures", "color": "#a855f7"},
]


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def compute_height_above_ground(xyz: np.ndarray, cell_size: float = 2.0, robust_pct: float = 0.0):
    """Estimate smooth local ground elevation via 2D grid min (or low percentile) Z + fill."""
    xmin, ymin = xyz[:, 0].min(), xyz[:, 1].min()
    gx = np.floor((xyz[:, 0] - xmin) / cell_size).astype(np.int32)
    gy = np.floor((xyz[:, 1] - ymin) / cell_size).astype(np.int32)
    nx = int(gx.max()) + 1
    ny = int(gy.max()) + 1

    grid = np.full((nx, ny), np.inf, dtype=np.float32)
    if robust_pct > 0.0:
        flat = gx.astype(np.int64) * ny + gy.astype(np.int64)
        order = np.argsort(flat)
        fs = flat[order]
        zs = xyz[order, 2]
        starts = np.concatenate(([0], np.flatnonzero(np.diff(fs)) + 1))
        ends = np.concatenate((starts[1:], [len(fs)]))
        for st, en in zip(starts, ends):
            g_id = fs[st]
            ci, cj = int(g_id // ny), int(g_id % ny)
            grid[ci, cj] = np.percentile(zs[st:en], robust_pct) if (en - st) >= 5 else zs[st:en].min()
        # Apply gentle 5x5 grey_erosion? No, keep cell percentile; also cap using global p15 flat floor
        finite_vals = grid[np.isfinite(grid)]
        if finite_vals.size > 0:
            floor_lo = float(np.percentile(finite_vals, 5))
            grid = np.where(np.isfinite(grid), np.maximum(grid, floor_lo - 0.5), np.inf)
    else:
        np.minimum.at(grid, (gx, gy), xyz[:, 2])

    # Fill empty cells from nearest valid cell via KDTree on populated cells
    valid_ij = np.argwhere(np.isfinite(grid))
    if len(valid_ij) < nx * ny:
        tree2 = cKDTree(valid_ij)
        empty_ij = np.argwhere(~np.isfinite(grid))
        if len(empty_ij) > 0:
            _, nn = tree2.query(empty_ij)
            grid[empty_ij[:, 0], empty_ij[:, 1]] = grid[valid_ij[nn, 0], valid_ij[nn, 1]]

    # Smooth gently to suppress curb pits & small noise
    grid_smooth = uniform_filter(grid, size=3, mode="nearest")
    # Also ensure ground never exceeds local minimum + 0.15m
    ground_z = np.minimum(grid_smooth[gx, gy], grid[gx, gy] + 0.35)
    hag = np.maximum(0.0, xyz[:, 2] - ground_z).astype(np.float32)
    return hag, ground_z.astype(np.float32)


def compute_local_geometry(xyz: np.ndarray, knn_idx: np.ndarray, chunk: int = 80000):
    """Compute surface verticality |nz|, planarity, linearity, sphericity, and XY spread from kNN."""
    N = len(xyz)
    abs_nz = np.zeros(N, dtype=np.float32)
    planarity = np.zeros(N, dtype=np.float32)
    linearity = np.zeros(N, dtype=np.float32)
    sphericity = np.zeros(N, dtype=np.float32)
    std_xy = np.zeros(N, dtype=np.float32)

    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        pts = xyz[knn_idx[s:e]]  # (C, K, 3)
        mu = pts.mean(axis=1, keepdims=True)
        d = pts - mu
        cov = np.einsum("cki,ckj->cij", d, d) / pts.shape[1]
        evals, evecs = np.linalg.eigh(cov)  # ascending: l3, l2, l1
        evals = np.maximum(evals, 1e-8)
        l3, l2, l1 = evals[:, 0], evals[:, 1], evals[:, 2]
        abs_nz[s:e] = np.abs(evecs[:, 2, 0])
        linearity[s:e] = (l1 - l2) / l1
        planarity[s:e] = (l2 - l3) / l1
        sphericity[s:e] = l3 / l1
        std_xy[s:e] = np.sqrt(np.maximum(cov[:, 0, 0] + cov[:, 1, 1], 0.0))

    return abs_nz, planarity, linearity, sphericity, std_xy


def bilateral_smooth(feat: np.ndarray, xyz: np.ndarray, knn_idx: np.ndarray, conf: np.ndarray,
                     sigma_s: float = 0.55, chunk: int = 80000) -> np.ndarray:
    """One-pass bilateral spatial-feature graph smoothing preserving semantic edges."""
    N, D = feat.shape
    out = np.empty_like(feat)
    inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s)
    c_pos = np.clip(conf, 0.05, 1.0)

    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        ni = knn_idx[s:e]  # (C, K)
        fn = feat[ni]      # (C, K, D)
        fc = feat[s:e]     # (C, D)
        dn = xyz[ni] - xyz[s:e, None, :]
        dist2 = np.sum(dn * dn, axis=-1)
        w_s = np.exp(-dist2 * inv_2s2)
        cos = np.sum(fn * fc[:, None, :], axis=-1)
        w_f = np.maximum(0.0, cos) ** 2
        w = w_s * w_f * c_pos[ni]
        agg = np.sum(fn * w[:, :, None], axis=1) + fc * 0.5
        out[s:e] = l2_normalize(agg)
    return out


def bilateral_smooth_logits(logits: np.ndarray, feat: np.ndarray, xyz: np.ndarray, knn_idx: np.ndarray,
                            conf: np.ndarray, sigma_s: float = 0.55, chunk: int = 80000) -> np.ndarray:
    """One-pass bilateral spatial-feature smoothing of Zero-PCA 1386D probe logits."""
    N, C = logits.shape
    out = np.empty((N, C), dtype=np.float32)
    inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s)
    c_pos = np.clip(conf, 0.05, 1.0)

    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        ni = knn_idx[s:e]
        fn = feat[ni]
        fc = feat[s:e]
        dn = xyz[ni] - xyz[s:e, None, :]
        dist2 = np.sum(dn * dn, axis=-1)
        w_s = np.exp(-dist2 * inv_2s2)
        cos = np.sum(fn * fc[:, None, :], axis=-1)
        w_f = np.maximum(0.0, cos) ** 2
        w = w_s * w_f * c_pos[ni]
        w_sum = np.sum(w, axis=1, keepdims=True) + 0.5
        out[s:e] = (np.sum(logits[ni] * w[:, :, None], axis=1) + logits[s:e] * 0.5) / w_sum
    return out


def auto_assign_urban_classes(cluster_ids: np.ndarray, hag: np.ndarray, abs_nz: np.ndarray,
                              planarity: np.ndarray, linearity: np.ndarray, sphericity: np.ndarray,
                              intensity: np.ndarray, num_clusters: int):
    """
    Automatically map unsupervised Utonia clusters to interpretable urban semantic classes
    using each cluster's geometric signature (no manual cluster ID hardcoding!).
    """
    cluster_to_class = np.full(num_clusters, 7, dtype=np.uint8)
    stats = []
    for k in range(num_clusters):
        m = cluster_ids == k
        if m.sum() == 0:
            continue
        st = dict(
            k=int(k),
            count=int(m.sum()),
            hag_med=float(np.median(hag[m])),
            hag_p90=float(np.percentile(hag[m], 90)),
            nz_med=float(np.median(abs_nz[m])),
            plan_med=float(np.median(planarity[m])),
            lin_med=float(np.median(linearity[m])),
            sph_med=float(np.median(sphericity[m])),
            int_med=float(np.median(intensity[m])),
        )
        stats.append(st)

    # Self-calibrate ground baseline, sensor flatness reference, and Otsu cuts from this dataset
    sem_cal = calibrate_semantic_thresholds(stats)
    hag_base = sem_cal["hag_ground_base"]
    road_cut = sem_cal["road_rel_hag_cut"]
    flat_cut = sem_cal["flatness_cut"]
    ground_ids = set(sem_cal["ground_cluster_ids"])

    # Assign ground clusters (split Road vs Sidewalk/Plaza by auto-calibrated rel_hag cut)
    ground_cands = [s for s in stats if s["k"] in ground_ids]
    ground_cands.sort(key=lambda s: (s["rel_hag"], s["int_med"]))
    for i, s in enumerate(ground_cands):
        if i == 0 or s["rel_hag"] <= road_cut:
            cluster_to_class[s["k"]] = 0  # Road / Ground
        else:
            cluster_to_class[s["k"]] = 1  # Sidewalk / Plaza
    assigned = set(ground_ids)

    veh_lo = max(0.20, road_cut)
    for s in stats:
        k = s["k"]
        if k in assigned:
            continue
        rel_hag = s["rel_hag"]
        flatness = s["flatness"]
        # True flat vertical building walls / facades / pylons: sensor-normalized flatness cut
        if rel_hag >= 1.15 and s["nz_med"] < 0.48 and flatness >= flat_cut and s["plan_med"] >= 0.28:
            cluster_to_class[k] = 2  # Building / Facade
        # True thin vertical poles at cluster level (strictly linear, non-spherical, vertical)
        elif s["lin_med"] >= 0.50 and s["sph_med"] < 0.18 and s["nz_med"] < 0.35 and rel_hag >= 1.4:
            cluster_to_class[k] = 4  # Poles / Streetlights
        # Tree canopies / roadside trees & foliage (below sensor-calibrated wall flatness or angled)
        elif rel_hag >= 1.35 and (flatness < flat_cut or s["nz_med"] >= 0.48):
            cluster_to_class[k] = 3  # Vegetation / Trees
        # Parked vehicles / cars / road-height compact objects
        elif veh_lo <= rel_hag <= 1.65 and (s["hag_p90"] - hag_base) <= 2.75 and s["nz_med"] < 0.72:
            cluster_to_class[k] = 5  # Vehicles (Parked)
        # Ground-adjacent low curb / sidewalk transitions
        elif rel_hag < 0.65 and s["nz_med"] >= 0.70:
            cluster_to_class[k] = 1  # Sidewalk / Plaza
        else:
            cluster_to_class[k] = 7  # Urban Structures

    sem_labels = cluster_to_class[cluster_ids]
    return sem_labels, cluster_to_class, stats, sem_cal


def spatial_consistency(labels: np.ndarray, knn_idx: np.ndarray, sample_size: int = 120000) -> float:
    N = len(labels)
    if N > sample_size:
        idx = np.linspace(0, N - 1, sample_size, dtype=int)
    else:
        idx = np.arange(N)
    nbrs = labels[knn_idx[idx, 1:]]  # exclude self
    return float((nbrs == labels[idx, None]).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_id", default="boreas")
    parser.add_argument("--outputs_root", default="./outputs")
    parser.add_argument("--web_data_root", default="./data")
    parser.add_argument("--num_clusters", type=int, default=20)
    parser.add_argument("--knn", type=int, default=16)
    parser.add_argument("--max_web_points", type=int, default=1600000)
    parser.add_argument("--robust_ground_pct", type=float, default=0.0)
    parser.add_argument("--seg_mode", choices=["probe", "geom"], default="probe")
    parser.add_argument("--dyn_mode", choices=["time_collapsed", "bidirectional"], default="time_collapsed")
    parser.add_argument("--probe_path", default="./weights/universal_linear_probe.npz")
    parser.add_argument("--sfda_alpha", type=float, default=0.0)
    parser.add_argument("--cluster_geom_refine", action="store_true",
                        help="Unify OOD vertical architectural facade clusters (c2c==2) split between Building/Vegetation/Fence")
    parser.add_argument("--force_pca_probe", action="store_true",
                        help="Force 64D PCA approximate readout even when Zero-PCA logits_fused exist")
    args = parser.parse_args()

    args.outputs_dir = os.path.join(args.outputs_root, args.dataset_id)
    args.web_data_dir = os.path.join(args.web_data_root, args.dataset_id)
    os.makedirs(args.web_data_dir, exist_ok=True)
    t0 = time.time()

    data = np.load(os.path.join(args.outputs_dir, "fused_map.npz"), allow_pickle=False)
    xyz = data["xyz"].astype(np.float32)
    feat_fused = data["feat_fused"].astype(np.float32)
    feat_naive = data["feat_naive"].astype(np.float32)
    has_direct_logits = ("logits_fused" in data.files) and ("logits_naive" in data.files) and (not args.force_pca_probe)
    logits_fused_raw = data["logits_fused"].astype(np.float32) if has_direct_logits else None
    logits_naive_raw = data["logits_naive"].astype(np.float32) if has_direct_logits else None
    probe_cids_file = data["probe_class_ids"].astype(np.uint8) if "probe_class_ids" in data.files else None
    pca_rgb = data["pca_rgb"]
    conf = data["confidence"].astype(np.float32)
    shift = data["fusion_shift"].astype(np.float32)
    intensity = data["intensity"]
    hit_count = data["hit_count"]
    voxel_size = float(data["voxel_size"])
    model_name = str(data["model_name"])
    pca_var = float(data["pca_explained_var"]) if "pca_explained_var" in data.files else 0.739

    kf_meta = load_keyframes_meta(args.outputs_dir)
    T_all = kf_meta["T_all"]
    route_len = kf_meta["route_length_m"]
    keyframe_count = int(len(T_all))

    print(f"Loaded fused map: {len(xyz):,} voxels ({voxel_size}m)")

    # Conservative dynamic ghost cleanup: drop isolated single-hit voxels far above ground
    # Load per-voxel dynamic visibility stats if available
    dyn_path = os.path.join(args.outputs_dir, "dynamic_stats.npz")
    has_dyn = os.path.isfile(dyn_path)
    if has_dyn:
        dyn_data = np.load(dyn_path, allow_pickle=False)
        free_hits = dyn_data["free_hits"].astype(np.int32)
        occ_hits = dyn_data["occ_hits"].astype(np.int32)
        t_first = dyn_data["t_first"].astype(np.int32) if "t_first" in dyn_data.files else np.zeros(len(xyz), dtype=np.int32)
        t_last = dyn_data["t_last"].astype(np.int32) if "t_last" in dyn_data.files else np.zeros(len(xyz), dtype=np.int32)
        t_span = dyn_data["t_span"].astype(np.int32)
        dyn_score = dyn_data["dyn_score"].astype(np.float32)
        l_vis_bi = dyn_data["L_vis_bi"].astype(np.float32) if "L_vis_bi" in dyn_data.files else None
        print(f"Loaded dynamic_stats.npz | free>=3: {(free_hits>=3).sum():,} | bidirectional={l_vis_bi is not None}")
    else:
        free_hits = np.zeros(len(xyz), dtype=np.int32)
        occ_hits = np.zeros(len(xyz), dtype=np.int32)
        t_first = np.zeros(len(xyz), dtype=np.int32)
        t_last = np.zeros(len(xyz), dtype=np.int32)
        t_span = np.zeros(len(xyz), dtype=np.int32)
        dyn_score = np.zeros(len(xyz), dtype=np.float32)
        l_vis_bi = None

    hag_raw, _ = compute_height_above_ground(xyz, cell_size=2.0)
    print("Building cKDTree for local geometry & bilateral graph...")
    k_query = max(args.knn, 20)
    tree = cKDTree(xyz)
    dists, knn_idx = tree.query(xyz, k=args.knn, workers=-1)

    # Filter isolated floating noise using auto-calibrated spatial neighbor radius,
    # BUT preserve voxels flagged as moving candidates (free_hits >= 3 & hag >= 0.28)!
    scales_pre = calibrate_spatial_scales(voxel_size, dists)
    nbr_dist_med = np.median(dists[:, 1:6], axis=1)
    keep = ~((hit_count == 1) & (hag_raw > 0.45) & (nbr_dist_med > scales_pre["noise_nbr_r"]) & ~((free_hits >= 3) & (hag_raw >= 0.28)))
    dropped = int((~keep).sum())
    if dropped > 0:
        print(f"Ghost/noise filter dropped {dropped:,} isolated single-view voxels ({dropped/len(xyz)*100:.2f}%)")
        xyz = xyz[keep]
        feat_fused = feat_fused[keep]
        feat_naive = feat_naive[keep]
        if has_direct_logits:
            logits_fused_raw = logits_fused_raw[keep]
            logits_naive_raw = logits_naive_raw[keep]
        pca_rgb = pca_rgb[keep]
        conf = conf[keep]
        shift = shift[keep]
        intensity = intensity[keep]
        hit_count = hit_count[keep]
        free_hits = free_hits[keep]
        occ_hits = occ_hits[keep]
        t_first = t_first[keep]
        t_last = t_last[keep]
        t_span = t_span[keep]
        dyn_score = dyn_score[keep]
        if l_vis_bi is not None:
            l_vis_bi = l_vis_bi[keep]
        tree = cKDTree(xyz)
        dists_all, knn_idx_all = tree.query(xyz, k=k_query, workers=-1)
    else:
        dists_all, knn_idx_all = tree.query(xyz, k=k_query, workers=-1)
    dists = dists_all[:, :args.knn]
    knn_idx = knn_idx_all[:, :args.knn]
    knn_idx_dyn = knn_idx_all[:, :20]

    scales = calibrate_spatial_scales(voxel_size, dists)
    hag, ground_z = compute_height_above_ground(xyz, cell_size=2.0, robust_pct=args.robust_ground_pct)
    abs_nz, planarity, linearity, sphericity, std_xy = compute_local_geometry(xyz, knn_idx)
    print(f"Geometry stats: HAG p50={np.median(hag):.2f}m p95={np.percentile(hag,95):.2f}m | |nz| p50={np.median(abs_nz):.2f}")

    # Bilateral spatial-feature smoothing (1 pass) with auto-calibrated sigma_s
    print(f"Running bilateral spatial-feature smoothing (sigma_s={scales['sigma_bilateral']:.3f}m)...")
    feat_smooth = bilateral_smooth(feat_fused, xyz, knn_idx, conf, sigma_s=scales["sigma_bilateral"])

    # Jointly fit MiniBatchKMeans on smoothed fused features for fair Ours-vs-Naive comparison
    print(f"Clustering 64D Utonia voxel features into K={args.num_clusters} clusters...")
    km = MiniBatchKMeans(
        n_clusters=args.num_clusters,
        batch_size=8192,
        n_init=10,
        random_state=42,
    )
    # Fit on a representative subset if huge
    fit_idx = np.linspace(0, len(xyz) - 1, min(350000, len(xyz)), dtype=int)
    km.fit(feat_smooth[fit_idx])
    clusters_ours = km.predict(feat_smooth).astype(np.uint8)
    clusters_naive = km.predict(l2_normalize(feat_naive)).astype(np.uint8)

    _, c2c, cstats, sem_cal = auto_assign_urban_classes(
        clusters_ours, hag, abs_nz, planarity, linearity, sphericity, intensity, args.num_clusters
    )
    rel_hag = np.maximum(0.0, hag - sem_cal["hag_ground_base"]).astype(np.float32)

    barrier_cal = {
        "barrier_len_cut": 0.0,
        "cluster_barriers_reclassified": [],
        "cluster_barriers_voxels": 0,
        "instance_barriers_moved": 0,
        "remaining_vehicle_voxels": 0,
        "num_vehicle_components": 0,
    }
    seg_mode_label = "utonia_linear_probe" if args.seg_mode == "probe" else "auto_calibrated_geom"
    sfda_adapted = []

    if args.seg_mode == "probe":
        if has_direct_logits:
            c_ids = probe_cids_file if probe_cids_file is not None else PROBE_CLASS_IDS
            print(f"Applying Zero-PCA Direct 1386D Universal Linear Probe (bilateral logit smoothing, sfda_alpha={args.sfda_alpha:.2f})...")
            logits_ours = bilateral_smooth_logits(logits_fused_raw, feat_fused, xyz, knn_idx, conf, sigma_s=scales["sigma_bilateral"])
            logits_naive = logits_naive_raw
            seg_mode_label = "utonia_zero_pca_1386d_probe"
        else:
            probe = np.load(args.probe_path, allow_pickle=False)
            pca_m = np.load(os.path.join(args.outputs_dir, "pca_model.npz"), allow_pickle=False)
            W_p = probe["W"].astype(np.float32)
            b_p = probe["b"].astype(np.float32)
            c_ids = probe["class_ids"].astype(np.uint8) if "class_ids" in probe.files else PROBE_CLASS_IDS
            pca_mean = pca_m["mean"].astype(np.float32)
            pca_comp = pca_m["components"].astype(np.float32)
            print(f"Applying Universal Utonia Linear Probe (closed-form 64D->1386D, sfda_alpha={args.sfda_alpha:.2f})...")
            logits_ours = predict_probe_from_64d(feat_smooth, pca_mean, pca_comp, pca_var, W_p, b_p)
            logits_naive = predict_probe_from_64d(l2_normalize(feat_naive), pca_mean, pca_comp, pca_var, W_p, b_p)

        if args.sfda_alpha > 0.0:
            logits_ours, sfda_adapted = adapt_probe_sfda(feat_smooth, logits_ours, conf, alpha=args.sfda_alpha)
        sem_ours = c_ids[np.argmax(logits_ours, axis=1)]
        veh_col = int(np.where(c_ids == 5)[0][0])
        p_movable = softmax_rows(logits_ours)[:, veh_col].astype(np.float32)
        sem_naive = c_ids[np.argmax(logits_naive, axis=1)]

        if args.cluster_geom_refine:
            # Principled Cluster-Geometry Consensus for OOD architectural facades (e.g. tall walls seen by Livox +52 deg FOV):
            # When an unsupervised Utonia cluster is strictly classified by self-calibrated Otsu geometry as a flat vertical
            # facade (c2c==2), unify probe voxels within that cluster that were split among {Building(2), Vegetation(3), Fence(7)}.
            facade_clusters = [int(k) for k in range(args.num_clusters) if int(c2c[k]) == 2]
            if facade_clusters:
                in_facade = np.isin(clusters_ours, facade_clusters)
                ambig = np.isin(sem_ours, [2, 3, 7])
                reassigned = in_facade & ambig & (sem_ours != 2)
                n_re = int(reassigned.sum())
                bldg_before = int((sem_ours[in_facade] == 2).sum())
                sem_ours[reassigned] = 2
                bldg_after = int((sem_ours[in_facade] == 2).sum())
                print(
                    f"Cluster-Geometry Facade Consensus (clusters={facade_clusters}): "
                    f"reassigned {n_re:,} split voxels -> Building ({bldg_before:,} -> {bldg_after:,} / {int(in_facade.sum()):,}, "
                    f"{bldg_before/max(1,int(in_facade.sum()))*100:.1f}% -> {bldg_after/max(1,int(in_facade.sum()))*100:.1f}%)"
                )
                seg_mode_label = seg_mode_label + "+cluster_geom"

        barrier_cal["remaining_vehicle_voxels"] = int((sem_ours == 5).sum())
    else:
        sem_ours = c2c[clusters_ours]
        sem_naive = c2c[clusters_naive]

        # Geometric pole/streetlight refinement (applied identically to both Ours & Naive for fair comparison)
        pole_mask = (
            (rel_hag >= 1.0)
            & (linearity >= 0.52)
            & (sphericity <= 0.16)
            & (abs_nz <= 0.32)
            & (planarity <= 0.35)
            & (std_xy < scales["pole_std_xy_max"])
        )
        sem_ours[pole_mask & (sem_ours > 1)] = 4
        sem_naive[pole_mask & (sem_naive > 1)] = 4
        print(f"Geometric pole refinement tagged {int((sem_ours == 4).sum()):,} voxels ({(sem_ours == 4).mean()*100:.2f}%)")

        # Two-stage self-calibrating barrier/guardrail vs. parked-vehicle morphological separation
        sem_ours, barrier_cal = separate_barriers_from_vehicles(
            xyz, sem_ours, clusters_ours, cstats, abs_nz, planarity, voxel_size, scales["link_r"]
        )
        sem_naive, _ = separate_barriers_from_vehicles(
            xyz, sem_naive, clusters_naive, cstats, abs_nz, planarity, voxel_size, scales["link_r"]
        )
        print(
            f"Barrier separation: link_r={scales['link_r']:.3f}m, len_cut={barrier_cal['barrier_len_cut']:.1f}m | "
            f"cluster_barriers={barrier_cal['cluster_barriers_reclassified']} ({barrier_cal['cluster_barriers_voxels']:,} vox), "
            f"instance_moved={barrier_cal['instance_barriers_moved']:,} vox"
        )
        p_movable = np.where(sem_ours == 5, 0.85, np.where(np.isin(sem_ours, [0, 1]), 0.01, 0.15)).astype(np.float32)

    auto_calibration = {
        "voxel_size": round(scales["voxel_size"], 4),
        "d1_med": round(scales["d1_med"], 4),
        "d5_med": round(scales["d5_med"], 4),
        "sigma_bilateral": round(scales["sigma_bilateral"], 4),
        "noise_nbr_r": round(scales["noise_nbr_r"], 4),
        "link_r": round(scales["link_r"], 4),
        "pole_std_xy_max": round(scales["pole_std_xy_max"], 4),
        "dyn_nbr_r": round(scales["dyn_nbr_r"], 4),
        "dyn_cc_r": round(scales["dyn_cc_r"], 4),
        "hag_ground_base": round(sem_cal["hag_ground_base"], 4),
        "plan_ref": round(sem_cal["plan_ref"], 4),
        "sph_ref": round(sem_cal["sph_ref"], 4),
        "flat_ref": round(sem_cal["flat_ref"], 4),
        "road_rel_hag_cut": round(sem_cal["road_rel_hag_cut"], 4),
        "flatness_cut": round(sem_cal["flatness_cut"], 4),
        "ground_cluster_ids": sem_cal["ground_cluster_ids"],
        "barrier_len_cut": round(barrier_cal["barrier_len_cut"], 2),
        "cluster_barriers_reclassified": barrier_cal["cluster_barriers_reclassified"],
        "cluster_barriers_voxels": barrier_cal["cluster_barriers_voxels"],
        "instance_barriers_moved": barrier_cal["instance_barriers_moved"],
        "remaining_vehicle_voxels": barrier_cal["remaining_vehicle_voxels"],
        "num_vehicle_components": barrier_cal["num_vehicle_components"],
    }
    print("\n=== Auto-Calibrated Hyperparameters ===")
    print(f"  Spatial Scales : vs={scales['voxel_size']:.2f}m | d1={scales['d1_med']:.3f}m d5={scales['d5_med']:.3f}m | sigma_bi={scales['sigma_bilateral']:.3f}m | link_r={scales['link_r']:.3f}m | pole_xy<{scales['pole_std_xy_max']:.3f}m")
    print(f"  Ground & Flat  : hag_base={sem_cal['hag_ground_base']:.2f}m | road_cut=+{sem_cal['road_rel_hag_cut']:.3f}m | plan_ref={sem_cal['plan_ref']:.2f} sph_ref={sem_cal['sph_ref']:.2f} flat_cut={sem_cal['flatness_cut']:.3f}")
    print(f"  Barrier / Dyn  : barrier_len_cut={barrier_cal['barrier_len_cut']:.1f}m | dyn_nbr_r={scales['dyn_nbr_r']:.3f}m dyn_cc_r={scales['dyn_cc_r']:.3f}m")

    # Pre-dynamic semantic consistency (Ours vs Naive)
    pre_dyn_ours_cons = spatial_consistency(sem_ours, knn_idx)
    pre_dyn_naive_cons = spatial_consistency(sem_naive, knn_idx)

    # Moving Object Detection: Exact Bayes Visibility + Utonia Semantic Mobility Prior
    # diffused on the 4D Spatio-Temporal Utonia Feature Graph (zero class if/else rules!)
    is_moving = np.zeros(len(xyz), dtype=bool)
    moving_cluster_count = 0
    moving_focus = None
    if has_dyn:
        use_bi = (args.dyn_mode == "bidirectional") and (l_vis_bi is not None)
        mode_lbl = "Bidirectional Clamped OctoMap (p_hit=0.85, p_miss=0.75, L_min=-3.0)" if use_bi else "Time-Collapsed Existence-Conditioned OctoMap (p_hit=0.90, p_miss=0.70)"
        print(f"Running {mode_lbl} + Convex MRF (mu=3.0)...")
        mov_raw, p_dyn_post = diffuse_dynamic_log_odds(
            xyz=xyz,
            feat=feat_smooth,
            knn_idx=knn_idx_dyn,
            free_hits=free_hits,
            occ_hits=occ_hits,
            hit_count=hit_count,
            t_first=t_first,
            t_last=t_last,
            t_span=t_span,
            p_movable=p_movable,
            voxel_size=voxel_size,
            p_miss=0.70,
            p_hit=0.90,
            pi_mv=0.10,
            pi_bg=1e-4,
            mu=3.0,
            n_iters=6,
            sigma_t=2.0,
            l_vis_override=(l_vis_bi if use_bi else None),
        )
        dyn_score = p_dyn_post  # export posterior probability to WebGL Mode 8
        raw_idx = np.flatnonzero(mov_raw)
        print(f"4D diffused moving voxels (raw): {len(raw_idx):,} ({len(raw_idx)/len(xyz)*100:.2f}%)")

        if len(raw_idx) >= 5:
            r_xyz = xyz[raw_idx]
            pairs = cKDTree(r_xyz).query_pairs(r=1.4, output_type="ndarray")
            if len(pairs) > 0:
                M_r = len(raw_idx)
                adj = csr_matrix(
                    (np.ones(len(pairs), dtype=np.uint8), (pairs[:, 0], pairs[:, 1])),
                    shape=(M_r, M_r),
                )
                _, comp_labels = connected_components(adj, directed=False)
                comp_sizes = np.bincount(comp_labels)
                valid_comps = np.flatnonzero(comp_sizes >= 5)
                moving_cluster_count = int(len(valid_comps))
                if moving_cluster_count > 0:
                    keep_comp = np.isin(comp_labels, valid_comps)
                    is_moving[raw_idx[keep_comp]] = True
                    best_comp = valid_comps[np.argmax(comp_sizes[valid_comps])]
                    moving_focus = r_xyz[comp_labels == best_comp].mean(axis=0).astype(float)
                    top_comps = valid_comps[np.argsort(-comp_sizes[valid_comps])[:5]]
                    print(f"Kept {moving_cluster_count} moving object clusters ({is_moving.sum():,} voxels, {is_moving.mean()*100:.2f}%):")
                    for ci in top_comps:
                        pts_c = r_xyz[comp_labels == ci]
                        c_med = np.median(pts_c, axis=0)
                        span_c = pts_c.max(axis=0) - pts_c.min(axis=0)
                        print(f"  cluster #{int(ci):3d}: {int(comp_sizes[ci]):5,d} vox | center=({c_med[0]:6.1f},{c_med[1]:6.1f},{c_med[2]:4.1f}) | extent=({span_c[0]:.1f}x{span_c[1]:.1f}x{span_c[2]:.1f}m)")

    sem_ours[is_moving] = 6
    sem_naive[is_moving] = 6

    # Metrics: Ours (Multi-View Spherical Consensus + Bilateral) vs Naive Mean
    ours_cons = pre_dyn_ours_cons
    naive_cons = pre_dyn_naive_cons
    flip_rate = float((sem_ours != sem_naive).mean())

    # Also measure raw Utonia cluster consistency
    ours_clu_cons = spatial_consistency(clusters_ours, knn_idx)
    naive_clu_cons = spatial_consistency(clusters_naive, knn_idx)

    print("\n=== Multi-View Fusion vs. Naive Mean ===")
    print(f"Semantic Label Spatial Consistency : Naive={naive_cons*100:.2f}% -> Ours={ours_cons*100:.2f}% (+{(ours_cons-naive_cons)*100:.2f}%)")
    print(f"20-Cluster Spatial Consistency     : Naive={naive_clu_cons*100:.2f}% -> Ours={ours_clu_cons*100:.2f}% (+{(ours_clu_cons-naive_clu_cons)*100:.2f}%)")
    print(f"Voxels Corrected (label flipped)   : {flip_rate*100:.2f}%")
    print(f"Mean Multi-View Consensus Conf     : {conf.mean():.3f}")

    print("\n=== Auto Semantic Class Distribution ===")
    class_summary = []
    for c in URBAN_CLASSES:
        cnt = int((sem_ours == c["id"]).sum())
        class_summary.append({"id": c["id"], "name": c["name"], "color": c["color"], "count": cnt})
        print(f"  [{c['id']}] {c['name']:24s}: {cnt:8,d} ({cnt/len(xyz)*100:5.1f}%)")

    # Subsample slightly only if > max_web_points (preserves crisp density in WebGL)
    if len(xyz) > args.max_web_points:
        print(f"Subsampling {len(xyz):,} -> {args.max_web_points:,} for smooth 60 FPS WebGL...")
        rng = np.random.default_rng(42)
        pick = rng.choice(len(xyz), args.max_web_points, replace=False)
        pick.sort()
        xyz_w = xyz[pick]
        sem_w = sem_ours[pick]
        clu_w = clusters_ours[pick]
        pca_w = pca_rgb[pick]
        conf_w = conf[pick]
        shift_w = shift[pick]
        hag_w = hag[pick]
        int_w = intensity[pick]
        hit_w = hit_count[pick]
        dyn_w = dyn_score[pick]
    else:
        xyz_w, sem_w, clu_w, pca_w, conf_w, shift_w, hag_w, int_w, hit_w, dyn_w = (
            xyz, sem_ours, clusters_ours, pca_rgb, conf, shift, hag, intensity, hit_count, dyn_score
        )

    # Quantize scalar channels to uint8
    conf_min = float(np.percentile(conf_w, 2))
    conf_max = float(np.percentile(conf_w, 98))
    conf_u8 = np.clip((conf_w - conf_min) / max(conf_max - conf_min, 1e-6) * 255.0, 0, 255).astype(np.uint8)

    shift_max = float(max(np.percentile(shift_w, 98), 0.05))
    shift_u8 = np.clip(shift_w / shift_max * 255.0, 0, 255).astype(np.uint8)

    height_max = float(max(np.percentile(hag_w, 99.5), 10.0))
    hag_u8 = np.clip(hag_w / height_max * 255.0, 0, 255).astype(np.uint8)

    max_views_cap = 12
    views_u8 = np.clip(hit_w.astype(np.float32) / max_views_cap * 255.0, 0, 255).astype(np.uint8)
    dyn_u8 = np.clip(dyn_w * 255.0, 0, 255).astype(np.uint8)

    # Write columnar binary buffer (matches app.js byte-for-byte!)
    bin_path = os.path.join(args.web_data_dir, "map_points.bin")
    with open(bin_path, "wb") as f:
        f.write(xyz_w.astype(np.float32).tobytes())
        f.write(sem_w.astype(np.uint8).tobytes())
        f.write(clu_w.astype(np.uint8).tobytes())
        f.write(pca_w.astype(np.uint8).tobytes())
        f.write(conf_u8.tobytes())
        f.write(shift_u8.tobytes())
        f.write(hag_u8.tobytes())
        f.write(int_w.astype(np.uint8).tobytes())
        f.write(views_u8.tobytes())
        f.write(dyn_u8.tobytes())
    bin_bytes = os.path.getsize(bin_path)

    # Compute smart camera presets centered on the densest urban corridor
    traj_xyz = T_all[:, :3, 3]
    cx, cy = float(traj_xyz[:, 0].mean()), float(traj_xyz[:, 1].mean())
    gz = float(np.median(ground_z))
    span = float(max(traj_xyz[:, 0].max() - traj_xyz[:, 0].min(), traj_xyz[:, 1].max() - traj_xyz[:, 1].min()))

    # Street-level preset: pick a point ~1/3 along trajectory looking forward along travel direction
    s_i = min(len(traj_xyz) // 3, len(traj_xyz) - 10)
    p_s = traj_xyz[s_i]
    p_fwd = traj_xyz[min(s_i + 15, len(traj_xyz) - 1)]
    d_xy = p_fwd[:2] - p_s[:2]
    d_xy = d_xy / max(np.linalg.norm(d_xy), 1e-6)
    d_perp = np.array([-d_xy[1], d_xy[0]])

    # Detail preset: ~2/3 along trajectory elevated slightly
    d_i = min((2 * len(traj_xyz)) // 3, len(traj_xyz) - 5)
    p_d = traj_xyz[d_i]

    presets = {
        "overview": {
            "pos": [cx - span * 0.65, cy - span * 0.65, gz + max(65.0, span * 0.48)],
            "target": [cx, cy, gz + 2.0],
        },
        "top": {
            "pos": [cx, cy - 1.0, gz + max(130.0, span * 0.95)],
            "target": [cx, cy, gz],
        },
        "street": {
            "pos": [float(p_s[0] - d_xy[0] * 14.0 + d_perp[0] * 4.0), float(p_s[1] - d_xy[1] * 14.0 + d_perp[1] * 4.0), float(p_s[2] + 5.0)],
            "target": [float(p_fwd[0]), float(p_fwd[1]), float(p_fwd[2] + 1.5)],
        },
        "moving": {
            "pos": [
                float(moving_focus[0] - 20.0),
                float(moving_focus[1] - 20.0),
                float(moving_focus[2] + 16.0),
            ] if moving_focus is not None else [cx - 25.0, cy - 25.0, gz + 20.0],
            "target": [
                float(moving_focus[0]),
                float(moving_focus[1]),
                float(moving_focus[2]),
            ] if moving_focus is not None else [cx, cy, gz + 1.5],
        },
        "detail": {
            "pos": [float(p_d[0] + 24.0), float(p_d[1] - 24.0), float(p_d[2] + 18.0)],
            "target": [float(p_d[0]), float(p_d[1]), float(p_d[2] + 1.5)],
        },
    }

    manifest = {
        "dataset_id": args.dataset_id,
        "title": kf_meta["title"],
        "dataset": kf_meta["subtitle"],
        "model_name": model_name,
        "pca_explained_var": pca_var,
        "voxel_size": voxel_size,
        "voxel_count": int(len(xyz_w)),
        "total_fused_voxels": int(len(xyz)),
        "moving_voxel_count": int(is_moving.sum()),
        "moving_cluster_count": int(moving_cluster_count),
        "keyframe_count": keyframe_count,
        "route_length_m": route_len,
        "binary_bytes": int(bin_bytes),
        "center": [cx, cy, gz],
        "ground_z": gz,
        "height_max_m": height_max,
        "conf_min": conf_min,
        "conf_max": conf_max,
        "shift_max": shift_max,
        "max_views_cap": max_views_cap,
        "metrics": {
            "avg_views": float(hit_count.mean()),
            "multi_view_pct": float((hit_count >= 2).mean() * 100.0),
            "mean_confidence": float(conf.mean()),
            "ours_consistency": ours_cons,
            "naive_consistency": naive_cons,
            "ours_cluster_consistency": ours_clu_cons,
            "naive_cluster_consistency": naive_clu_cons,
            "label_flip_rate": flip_rate,
        },
        "classes": class_summary,
        "cluster_stats": cstats,
        "seg_mode": seg_mode_label,
        "dyn_mode": args.dyn_mode,
        "sfda_alpha": float(args.sfda_alpha),
        "sfda_adapted_classes": sfda_adapted,
        "auto_calibration": auto_calibration,
        "trajectory": traj_xyz[::2].round(2).tolist(),
        "camera_presets": presets,
    }

    with open(os.path.join(args.web_data_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nExported WebGL data to {args.web_data_dir} ({bin_bytes/1e6:.1f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
