"""
Step 2: Extract outdoor Utonia point features per keyframe and fuse them into a
city-scale voxel map using View-Diverse Quality-Weighted Spherical Consensus (IRLS),
alongside a Naive Mean baseline for direct quantitative comparison.
"""
import argparse
import json
import os
import time
import numpy as np
import torch
from sklearn.decomposition import PCA
from tqdm import tqdm

from dataset_io import load_keyframes_meta, read_scan


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


def scan_to_gravity_aligned_local(xyz_vel: np.ndarray, T_vel_to_world: np.ndarray):
    """
    Transform raw Velodyne points into a gravity-aligned Z-up local frame centered
    at the ego sensor (0, 0, 0), matching Utonia's outdoor LiDAR expectation:
    road plane parallel to XY, sky in +Z.
    """
    p_world = xyz_vel @ T_vel_to_world[:3, :3].T + T_vel_to_world[:3, 3]
    sensor_pos = T_vel_to_world[:3, 3]
    p_local = (p_world - sensor_pos).astype(np.float32)
    return p_local, p_world.astype(np.float32)


def extract_features_utonia(model, p_local: np.ndarray, scale: float = 0.2):
    zeros = np.zeros_like(p_local, dtype=np.float32)
    with torch.inference_mode():
        feat = model.embed(p_local, zeros, zeros, scale=scale, center=False)
    if isinstance(feat, torch.Tensor):
        feat = feat.detach().float().cpu().numpy()
    else:
        feat = np.asarray(feat, dtype=np.float32)
    return feat


def compute_point_quality(p_local: np.ndarray, voxel_keys_int64: np.ndarray):
    """
    Physical LiDAR observation quality weight:
    - Range sweet-spot: penalize near ego edge (<2.5m) & far sparse points (>12m)
    - Local scan completeness: points supported by neighbors inside the same voxel
    """
    r = np.linalg.norm(p_local, axis=1)
    w_near = np.clip(r / 2.5, 0.15, 1.0)
    w_far = np.exp(-np.square(np.maximum(0.0, r - 12.0)) / (2.0 * 18.0 * 18.0))
    w_range = w_near * w_far

    # Local completeness within scan
    _, inv, counts = np.unique(voxel_keys_int64, return_inverse=True, return_counts=True)
    w_dens = np.clip(counts[inv] / 4.0, 0.30, 1.0).astype(np.float32)
    return (w_range * w_dens).astype(np.float32), r.astype(np.float32)


def hash_voxel_coords(ijk: np.ndarray) -> np.ndarray:
    """Pack integer 3D voxel indices (offset to positive uint21 each) into int64 key."""
    # Offset by 1M so coords in [-200km, +200km] stay non-negative
    ox = (ijk[:, 0].astype(np.int64) + 1048576) & 0x1FFFFF
    oy = (ijk[:, 1].astype(np.int64) + 1048576) & 0x1FFFFF
    oz = (ijk[:, 2].astype(np.int64) + 1048576) & 0x1FFFFF
    return (ox << 42) | (oy << 21) | oz


def unhash_voxel_keys(keys: np.ndarray) -> np.ndarray:
    ox = ((keys >> 42) & 0x1FFFFF) - 1048576
    oy = ((keys >> 21) & 0x1FFFFF) - 1048576
    oz = (keys & 0x1FFFFF) - 1048576
    return np.column_stack([ox, oy, oz]).astype(np.int32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_id", default="boreas")
    parser.add_argument("--outputs_root", default="./outputs")
    parser.add_argument("--model", default="utonia", choices=["utonia", "utonia_small", "utonia_tiny", "concerto_large_outdoor"])
    parser.add_argument("--scale", type=float, default=None, help="Override Utonia Perceptual Granularity Rescale")
    parser.add_argument("--voxel_size", type=float, default=None)
    parser.add_argument("--pca_dim", type=int, default=64)
    parser.add_argument("--calib_frames", type=int, default=32)
    parser.add_argument("--max_views", type=int, default=5, help="Top-K view-diverse reservoir slots per voxel")
    parser.add_argument("--max_points_per_scan", type=int, default=45000)
    parser.add_argument("--probe_path", default="", help="Optional Universal 1386D Linear Probe .npz for Zero-PCA direct logit fusion")
    parser.add_argument("--reuse_pca", action="store_true", help="Reuse existing pca_model.npz in outputs_dir if present")
    args = parser.parse_args()

    probe_W = probe_b = probe_cids = None
    C_probe = 0
    if args.probe_path and os.path.isfile(args.probe_path):
        pr = np.load(args.probe_path, allow_pickle=False)
        probe_W = pr["W"].astype(np.float32)
        probe_b = pr["b"].astype(np.float32)
        probe_cids = pr["class_ids"].astype(np.uint8) if "class_ids" in pr.files else np.array([0, 1, 2, 3, 4, 5, 7], dtype=np.uint8)
        C_probe = int(probe_W.shape[0])
        print(f"Zero-PCA direct 1386D probe enabled: {args.probe_path} ({C_probe} classes)")

    os.environ.setdefault("HF_HOME", "./cache/hf")
    args.outputs_dir = os.path.join(args.outputs_root, args.dataset_id)

    kf_meta = load_keyframes_meta(args.outputs_dir)
    files = kf_meta["files"]
    T_all = kf_meta["T_all"]
    lidar_dir = kf_meta["scan_dir"]
    scan_fmt = kf_meta["scan_format"]
    min_r = kf_meta["min_range"]
    max_r = kf_meta["max_range"]
    if args.voxel_size is None:
        args.voxel_size = kf_meta["voxel_size"]
    if args.scale is None:
        args.scale = kf_meta["utonia_scale"]
    num_kf = len(files)
    print(f"Dataset={args.dataset_id} ({scan_fmt}) | kf={num_kf} | voxel={args.voxel_size}m | scale={args.scale}")

    print(f"Loading {args.model} via point_transformer_v3...")
    import point_transformer_v3 as ptv3
    model = ptv3.load(args.model)
    model.eval()
    t0_test = time.time()

    # Helper to load & filter a keyframe
    rng = np.random.default_rng(42)

    def load_scan(k: int):
        xyz, inten = read_scan(os.path.join(lidar_dir, str(files[k])), scan_fmt)
        r = np.linalg.norm(xyz, axis=1)
        mask = np.isfinite(r) & (r >= min_r) & (r <= max_r)
        xyz, inten = xyz[mask], inten[mask]
        if len(xyz) > args.max_points_per_scan:
            idx = rng.choice(len(xyz), args.max_points_per_scan, replace=False)
            xyz, inten = xyz[idx], inten[idx]
        p_local, p_world = scan_to_gravity_aligned_local(xyz, T_all[k])
        # Clip extreme height outliers (sky noise / sensor glitches)
        h_mask = (p_local[:, 2] >= -15.0) & (p_local[:, 2] <= 45.0)
        return p_local[h_mask], p_world[h_mask], inten[h_mask]

    # Stage 5A: Shared 64D PCA subspace calibration (or reuse existing)
    pca_path = os.path.join(args.outputs_dir, "pca_model.npz")
    if args.reuse_pca and os.path.isfile(pca_path):
        pm = np.load(pca_path, allow_pickle=False)
        pca_mean = pm["mean"].astype(np.float32)
        pca_comp = pm["components"].astype(np.float32)
        exp_var = float(pm["explained_variance_ratio"].sum())
        raw_dim = int(pm["raw_dim"])
        print(f"Stage 5A: Reused {pca_path} | raw_dim={raw_dim} | PCA-{args.pca_dim} explained var={exp_var*100:.1f}%")
    else:
        calib_idx = np.linspace(0, num_kf - 1, min(args.calib_frames, num_kf), dtype=int)
        print(f"Stage 5A: Calibrating {args.pca_dim}D PCA subspace on {len(calib_idx)} keyframes...")
        samples = []
        infer_times = []
        for k in tqdm(calib_idx, desc="PCA calib"):
            p_local, _, _ = load_scan(int(k))
            ts = time.time()
            feat = extract_features_utonia(model, p_local, scale=args.scale)
            infer_times.append(time.time() - ts)
            if not np.all(np.isfinite(feat)):
                raise RuntimeError(f"Non-finite features detected on frame {k}!")
            feat_n = l2_normalize(feat)
            # Subsample to ~2000 pts/frame for fast accurate PCA
            pick = rng.choice(len(feat_n), min(2000, len(feat_n)), replace=False)
            samples.append(feat_n[pick])

        X_cal = np.concatenate(samples, axis=0)
        raw_dim = X_cal.shape[1]
        pca = PCA(n_components=args.pca_dim, random_state=42)
        pca.fit(X_cal)
        exp_var = float(pca.explained_variance_ratio_.sum())
        print(
            f"Raw feature dim={raw_dim} | median infer={np.median(infer_times)*1000:.1f}ms/scan | "
            f"PCA-{args.pca_dim} explained var={exp_var*100:.1f}%"
        )
        pca_mean = pca.mean_.astype(np.float32)
        pca_comp = pca.components_.astype(np.float32)
        np.savez(
            pca_path,
            mean=pca_mean,
            components=pca_comp,
            explained_variance_ratio=pca.explained_variance_ratio_,
            raw_dim=np.array(raw_dim),
        )

    # Stage 5B: Streaming Multi-View Reservoir + Quality Weighting + Naive Mean Baseline
    print(f"Stage 5B: Processing {num_kf} keyframes into {args.voxel_size}m voxels (K={args.max_views} views/voxel)...")
    K = args.max_views
    D = args.pca_dim

    # Dynamic table indexed by dense voxel id
    key_to_id = {}
    cap = 250000
    n_vox = 0

    def alloc_arrays(new_cap):
        return (
            np.zeros((new_cap, K, D), dtype=np.float16),   # res_feat
            np.zeros((new_cap, K), dtype=np.float32),      # res_w
            np.zeros((new_cap, K, 3), dtype=np.float16),   # res_dir
            np.full((new_cap, K), -100, dtype=np.int16),   # res_t
            np.zeros((new_cap,), dtype=np.uint8),          # res_len
            np.zeros((new_cap, D), dtype=np.float32),      # naive_sum
            np.zeros((new_cap,), dtype=np.uint16),         # hit_count
            np.zeros((new_cap, 3), dtype=np.float64),      # xyz_sum
            np.zeros((new_cap,), dtype=np.float64),        # int_sum
            np.zeros((new_cap,), dtype=np.uint32),         # pt_count
            np.full((new_cap,), 999.0, dtype=np.float32),  # min_range
            np.zeros((new_cap, K, C_probe), dtype=np.float16) if C_probe > 0 else None,  # res_logits
            np.zeros((new_cap, C_probe), dtype=np.float32) if C_probe > 0 else None,     # naive_logits_sum
        )

    res_feat, res_w, res_dir, res_t, res_len, naive_sum, hit_count, xyz_sum, int_sum, pt_count, min_range, res_logits, naive_logits_sum = alloc_arrays(cap)

    def grow(min_needed):
        nonlocal cap, res_feat, res_w, res_dir, res_t, res_len, naive_sum, hit_count, xyz_sum, int_sum, pt_count, min_range, res_logits, naive_logits_sum
        new_cap = max(int(cap * 1.6), min_needed + 100000)
        nf, nw, nd, nt, nl, nns, nh, nxyz, nint, npt, nmr, nrl, nnls = alloc_arrays(new_cap)
        nf[:n_vox] = res_feat[:n_vox]
        nw[:n_vox] = res_w[:n_vox]
        nd[:n_vox] = res_dir[:n_vox]
        nt[:n_vox] = res_t[:n_vox]
        nl[:n_vox] = res_len[:n_vox]
        nns[:n_vox] = naive_sum[:n_vox]
        nh[:n_vox] = hit_count[:n_vox]
        nxyz[:n_vox] = xyz_sum[:n_vox]
        nint[:n_vox] = int_sum[:n_vox]
        npt[:n_vox] = pt_count[:n_vox]
        nmr[:n_vox] = min_range[:n_vox]
        if C_probe > 0:
            nrl[:n_vox] = res_logits[:n_vox]
            nnls[:n_vox] = naive_logits_sum[:n_vox]
        res_feat, res_w, res_dir, res_t, res_len, naive_sum, hit_count, xyz_sum, int_sum, pt_count, min_range, res_logits, naive_logits_sum = (
            nf, nw, nd, nt, nl, nns, nh, nxyz, nint, npt, nmr, nrl, nnls
        )
        cap = new_cap

    t_start = time.time()
    inv_vs = 1.0 / args.voxel_size

    for kf in tqdm(range(num_kf), desc="Extract & fuse"):
        p_local, p_world, inten = load_scan(kf)
        if len(p_local) == 0:
            continue
        sensor_pos = T_all[kf, :3, 3].astype(np.float32)

        raw_feat = extract_features_utonia(model, p_local, scale=args.scale)
        feat_n = l2_normalize(raw_feat)
        # Project to shared 64D subspace and re-normalize onto unit sphere S^{63}
        f64 = l2_normalize((feat_n - pca_mean) @ pca_comp.T).astype(np.float32)

        ijk = np.floor(p_world * inv_vs).astype(np.int32)
        vkeys = hash_voxel_coords(ijk)
        pw, pr = compute_point_quality(p_local, vkeys)

        # Group points within this scan by voxel (1 observation per voxel per scan!)
        order = np.argsort(vkeys)
        vkeys_s = vkeys[order]
        split_idx = np.flatnonzero(np.diff(vkeys_s)) + 1
        starts = np.concatenate(([0], split_idx))
        uniq_keys = vkeys_s[starts]
        M = len(uniq_keys)

        # Fast vectorized reduction with np.add.reduceat
        f64_s = f64[order]
        pw_s = pw[order]
        xyz_s = p_world[order].astype(np.float64)
        int_s = inten[order].astype(np.float64)
        pr_s = pr[order]

        w_sum_scan = np.add.reduceat(pw_s, starts)
        f_obs = l2_normalize(np.add.reduceat(f64_s * pw_s[:, None], starts))
        if C_probe > 0:
            # Exact Zero-PCA 1386D linear probe readout directly from L2-normalized raw Utonia features!
            l_pt = (feat_n @ probe_W.T + probe_b[None, :]).astype(np.float32)
            l_obs = (np.add.reduceat(l_pt[order] * pw_s[:, None], starts) / np.maximum(w_sum_scan[:, None], 1e-8)).astype(np.float32)
        xyz_sum_scan = np.add.reduceat(xyz_s, starts)
        int_sum_scan = np.add.reduceat(int_s, starts)
        cnt_scan = np.diff(np.concatenate((starts, [len(vkeys_s)]))).astype(np.uint32)
        w_obs = np.clip(w_sum_scan / np.maximum(1.0, np.sqrt(cnt_scan)) * 0.85, 0.05, 1.5).astype(np.float32)
        min_r_scan = np.minimum.reduceat(pr_s, starts)
        mean_xyz_scan = (xyz_sum_scan / cnt_scan[:, None]).astype(np.float32)
        dir_obs = l2_normalize(mean_xyz_scan - sensor_pos[None, :]).astype(np.float32)

        # Map unique keys to dense ids
        vids = np.empty(M, dtype=np.int32)
        new_count = 0
        for i, key in enumerate(uniq_keys.tolist()):
            vid = key_to_id.get(key)
            if vid is None:
                vid = n_vox + new_count
                key_to_id[key] = vid
                new_count += 1
            vids[i] = vid

        if n_vox + new_count > cap:
            grow(n_vox + new_count)
        n_vox += new_count

        # Update accumulators (vectorized!)
        naive_sum[vids] += f_obs
        if C_probe > 0:
            naive_logits_sum[vids] += l_obs
        hit_count[vids] = np.minimum(hit_count[vids].astype(np.int32) + 1, 65535).astype(np.uint16)
        xyz_sum[vids] += xyz_sum_scan
        int_sum[vids] += int_sum_scan
        pt_count[vids] += cnt_scan
        min_range[vids] = np.minimum(min_range[vids], min_r_scan)

        # Reservoir update:
        # 1) Unfilled slots -> fill directly
        cur_len = res_len[vids]
        unfilled = cur_len < K
        if np.any(unfilled):
            uv = vids[unfilled]
            sl = cur_len[unfilled]
            res_feat[uv, sl] = f_obs[unfilled].astype(np.float16)
            res_w[uv, sl] = w_obs[unfilled]
            res_dir[uv, sl] = dir_obs[unfilled].astype(np.float16)
            res_t[uv, sl] = np.int16(kf)
            if C_probe > 0:
                res_logits[uv, sl] = l_obs[unfilled].astype(np.float16)
            res_len[uv] = sl + 1

        # 2) Full slots -> replace lowest-weight slot when new observation is better AND view-diverse
        full = ~unfilled
        if np.any(full):
            fv = vids[full]
            fd = dir_obs[full]
            fw = w_obs[full]
            ff = f_obs[full]

            # View diversity check: dot product against existing directions
            dots = np.sum(res_dir[fv].astype(np.float32) * fd[:, None, :], axis=-1)  # (Nf, K)
            max_dot = dots.max(axis=1)
            dt_min = np.min(kf - res_t[fv].astype(np.int32), axis=1)
            diverse = (max_dot < 0.965) | (dt_min >= 6)

            min_slot = np.argmin(res_w[fv], axis=1)
            min_w = res_w[fv, min_slot]
            # If diverse, allow slightly lower weight threshold (0.92x); if redundant view, require 1.15x better quality
            replace_ok = np.where(diverse, fw > min_w * 0.92, fw > min_w * 1.15)
            if np.any(replace_ok):
                rv = fv[replace_ok]
                rs = min_slot[replace_ok]
                res_feat[rv, rs] = ff[replace_ok].astype(np.float16)
                res_w[rv, rs] = fw[replace_ok]
                res_dir[rv, rs] = fd[replace_ok].astype(np.float16)
                res_t[rv, rs] = np.int16(kf)
                if C_probe > 0:
                    res_logits[rv, rs] = l_obs[full][replace_ok].astype(np.float16)

    elapsed = time.time() - t_start
    print(f"Extraction + streaming fusion done in {elapsed:.1f}s | raw voxels={n_vox:,}")

    # Trim arrays
    res_feat = res_feat[:n_vox]
    res_w = res_w[:n_vox]
    res_len = res_len[:n_vox]
    naive_sum = naive_sum[:n_vox]
    hit_count = hit_count[:n_vox]
    xyz_mean = (xyz_sum[:n_vox] / np.maximum(1, pt_count[:n_vox])[:, None]).astype(np.float32)
    int_mean = np.clip(int_sum[:n_vox] / np.maximum(1, pt_count[:n_vox]), 0, 255).astype(np.uint8)
    min_range = min_range[:n_vox]

    # Stage 5C: Spherical Cosine-Consensus IRLS (robust multi-view fusion!)
    print("Stage 5C: Running Spherical Cosine-Consensus IRLS across stored multi-view reservoirs...")
    fused = np.zeros((n_vox, D), dtype=np.float32)
    conf = np.zeros((n_vox,), dtype=np.float32)
    logits_fused = np.zeros((n_vox, C_probe), dtype=np.float32) if C_probe > 0 else None

    chunk = 100000
    for s in range(0, n_vox, chunk):
        e = min(s + chunk, n_vox)
        F = res_feat[s:e].astype(np.float32)       # (C, K, D)
        W = res_w[s:e].copy()                      # (C, K)
        # Ensure empty slots have 0 weight
        L = res_len[s:e]
        slot_idx = np.arange(K)[None, :]
        valid_mask = slot_idx < L[:, None]
        W = np.where(valid_mask, W, 0.0)

        w_sum = np.maximum(W.sum(axis=1, keepdims=True), 1e-8)
        mu = np.sum(F * W[:, :, None], axis=1)
        mu = l2_normalize(mu)

        # 4 IRLS iterations: suppress outlier/dynamic/occluded views using cosine Huber-like weights
        Wt = W
        for _ in range(4):
            sims = np.sum(F * mu[:, None, :], axis=-1)  # (C, K)
            rob = np.maximum(0.02, np.maximum(0.0, sims - 0.2) / 0.8) ** 1.5
            Wt = W * rob
            mu_new = np.sum(F * Wt[:, :, None], axis=1)
            mu = l2_normalize(mu_new)

        final_sims = np.sum(F * mu[:, None, :], axis=-1)
        conf[s:e] = (np.sum(W * final_sims, axis=1) / w_sum[:, 0]).astype(np.float32)
        fused[s:e] = mu
        if C_probe > 0:
            Lg = res_logits[s:e].astype(np.float32)  # (C, K, C_probe)
            wt_sum = np.maximum(Wt.sum(axis=1, keepdims=True), 1e-8)
            logits_fused[s:e] = np.sum(Lg * Wt[:, :, None], axis=1) / wt_sum

    naive_feat = l2_normalize(naive_sum)
    fusion_shift = (1.0 - np.sum(fused * naive_feat, axis=1)).astype(np.float32)

    # Stats
    avg_views = float(hit_count.mean())
    multi_pct = float((hit_count >= 2).mean() * 100.0)
    print(f"Avg views/voxel: {avg_views:.2f} | >=2 views: {multi_pct:.1f}%")
    print(f"Consensus confidence: mean={conf.mean():.3f}, p10={np.percentile(conf,10):.3f}, p90={np.percentile(conf,90):.3f}")
    print(f"Fusion shift vs Naive Mean: mean={fusion_shift.mean():.4f}, p90={np.percentile(fusion_shift,90):.4f}, max={fusion_shift.max():.4f}")

    # Save top-3 PCA RGB directly from fused 64D features (already ordered by variance!)
    rgb_raw = fused[:, :3].copy()
    p_lo = np.percentile(rgb_raw, 2, axis=0)
    p_hi = np.percentile(rgb_raw, 98, axis=0)
    pca_rgb = np.clip((rgb_raw - p_lo) / np.maximum(p_hi - p_lo, 1e-6), 0.0, 1.0)
    pca_rgb_u8 = (pca_rgb * 255).astype(np.uint8)

    out_path = os.path.join(args.outputs_dir, "fused_map.npz")
    save_kwargs = dict(
        xyz=xyz_mean,
        feat_fused=fused.astype(np.float16),
        feat_naive=naive_feat.astype(np.float16),
        pca_rgb=pca_rgb_u8,
        confidence=conf,
        fusion_shift=fusion_shift,
        intensity=int_mean,
        hit_count=hit_count,
        min_range=min_range,
        voxel_size=np.array(args.voxel_size),
        model_name=np.array(args.model),
        pca_explained_var=np.array(exp_var),
    )
    if C_probe > 0:
        logits_naive = (naive_logits_sum[:n_vox] / np.maximum(hit_count[:, None].astype(np.float32), 1.0)).astype(np.float32)
        save_kwargs["logits_fused"] = logits_fused.astype(np.float16)
        save_kwargs["logits_naive"] = logits_naive.astype(np.float16)
        save_kwargs["probe_class_ids"] = probe_cids
    np.savez(out_path, **save_kwargs)
    print(f"Saved {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
