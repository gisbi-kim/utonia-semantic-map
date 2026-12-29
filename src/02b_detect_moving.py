"""
Step 2b: Detect moving/dynamic objects across all Boreas 128-beam keyframes using
Spherical Range-Image Free-Space Visibility Violation (Removert-style) + temporal span.
Saves per-voxel free_hits, occ_hits, t_first, t_last, t_span, dyn_score to dynamic_stats.npz.
"""
import argparse
import os
import time
import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree
from tqdm import tqdm

from dataset_io import load_keyframes_meta, read_scan


def project_spherical(xyz: np.ndarray, el_min: float, el_max: float, H: int, W: int):
    r = np.linalg.norm(xyz, axis=1)
    valid = np.isfinite(r) & (r > 1e-3)
    xy = np.hypot(xyz[:, 0], xyz[:, 1])
    el = np.arctan2(xyz[:, 2], xy)
    az = np.arctan2(xyz[:, 1], xyz[:, 0])
    in_fov = valid & (el >= el_min) & (el < el_max)
    u = np.floor((az + np.pi) / (2.0 * np.pi) * W).astype(np.int32)
    u = np.clip(u, 0, W - 1)
    v = np.floor((el - el_min) / (el_max - el_min) * H).astype(np.int32)
    v = np.clip(v, 0, H - 1)
    return r, v, u, in_fov, el


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_id", default="boreas")
    parser.add_argument("--outputs_root", default="./outputs")
    parser.add_argument("--H", type=int, default=None)
    parser.add_argument("--W", type=int, default=720)
    parser.add_argument("--query_radius", type=float, default=None)
    parser.add_argument("--min_range", type=float, default=2.5)
    parser.add_argument("--max_range", type=float, default=None)
    parser.add_argument("--occ_tol", type=float, default=0.45)
    parser.add_argument("--free_margin", type=float, default=0.85)
    args = parser.parse_args()

    args.outputs_dir = os.path.join(args.outputs_root, args.dataset_id)
    t0 = time.time()
    fused = np.load(os.path.join(args.outputs_dir, "fused_map.npz"), allow_pickle=False)
    xyz = fused["xyz"].astype(np.float32)
    N = len(xyz)
    print(f"[{args.dataset_id}] Loaded {N:,} fused map voxels")

    kf_meta = load_keyframes_meta(args.outputs_dir)
    files = kf_meta["files"]
    T_all = kf_meta["T_all"]
    lidar_dir = kf_meta["scan_dir"]
    scan_fmt = kf_meta["scan_format"]
    if args.H is None:
        args.H = max(32, min(128, kf_meta["sensor_beams"]))
    if args.max_range is None:
        args.max_range = float(kf_meta["max_range"])
    if args.query_radius is None:
        args.query_radius = float(args.max_range) + 2.0
    scan_max_r = max(75.0, float(args.max_range) + 15.0)
    num_kf = len(files)
    print(f"Range check: voxel max_range={args.max_range:.1f}m | query_radius={args.query_radius:.1f}m | scan_max_r={scan_max_r:.1f}m")

    # Auto-measure elevation FOV from 5 sample scans
    els = []
    for k in np.linspace(0, num_kf - 1, min(5, num_kf), dtype=int):
        pts, _ = read_scan(os.path.join(lidar_dir, str(files[k])), scan_fmt)
        r = np.linalg.norm(pts, axis=1)
        m = np.isfinite(r) & (r >= 1.5) & (r <= 65.0)
        pts = pts[m]
        el = np.arctan2(pts[:, 2], np.hypot(pts[:, 0], pts[:, 1]))
        els.append(el)
    all_el = np.concatenate(els)
    el_min = float(np.percentile(all_el, 0.5))
    el_max = float(np.percentile(all_el, 99.5))
    print(f"Auto FOV elevation: [{np.degrees(el_min):.2f}°, {np.degrees(el_max):.2f}°] | grid={args.H}x{args.W}")

    # Build 2D XY tree for fast per-frame radius query
    tree_xy = cKDTree(xyz[:, :2])

    occ_hits = np.zeros(N, dtype=np.uint16)
    free_hits = np.zeros(N, dtype=np.uint16)
    t_first = np.full(N, 65535, dtype=np.uint16)
    t_last = np.zeros(N, dtype=np.uint16)
    occ_frames: list[np.ndarray] = []
    free_frames: list[np.ndarray] = []

    H, W = args.H, args.W
    for k in tqdm(range(num_kf), desc="Visibility check"):
        pts, _ = read_scan(os.path.join(lidar_dir, str(files[k])), scan_fmt)
        r_pts = np.linalg.norm(pts, axis=1)
        m_pts = np.isfinite(r_pts) & (r_pts >= 1.5) & (r_pts <= scan_max_r)
        pts = pts[m_pts]

        r, v, u, in_fov, _ = project_spherical(pts, el_min, el_max, H, W)
        R_scan = np.full((H, W), np.inf, dtype=np.float32)
        np.minimum.at(R_scan, (v[in_fov], u[in_fov]), r[in_fov])

        valid = np.isfinite(R_scan)
        row_active = valid.mean(axis=1) > 0.10
        # Wrap horizontally by 1 col for azimuth seam-free clearance
        valid_pad = np.pad(valid.astype(np.uint8), ((0, 0), (1, 1)), mode="wrap")
        all_valid_3x3 = minimum_filter(valid_pad, size=3, mode="nearest")[:, 1:-1] > 0
        all_valid_1x3 = minimum_filter(valid_pad, size=(1, 3), mode="nearest")[:, 1:-1] > 0

        R_pad = np.pad(R_scan, ((0, 0), (1, 1)), mode="wrap")
        R_min3x3 = minimum_filter(R_pad, size=3, mode="nearest")[:, 1:-1]
        R_min1x3 = minimum_filter(R_pad, size=(1, 3), mode="nearest")[:, 1:-1]

        # Query nearby map voxels and transform into sensor frame k
        T = T_all[k]
        p_sensor = T[:3, 3]
        R_T = T[:3, :3].T  # inverse rotation

        idx = np.asarray(tree_xy.query_ball_point(p_sensor[:2], r=args.query_radius), dtype=np.int32)
        if idx.size == 0:
            occ_frames.append(np.empty(0, dtype=np.int32))
            free_frames.append(np.empty(0, dtype=np.int32))
            continue

        pv_world = xyz[idx]
        pv_sens = (pv_world - p_sensor.astype(np.float32)) @ R_T.T.astype(np.float32)
        rv, vv, uv, fov_v, el_v = project_spherical(pv_sens, el_min, el_max, H, W)
        rng_ok = fov_v & (rv >= args.min_range) & (rv <= args.max_range)
        if not np.any(rng_ok):
            occ_frames.append(np.empty(0, dtype=np.int32))
            free_frames.append(np.empty(0, dtype=np.int32))
            continue

        idx_ok = idx[rng_ok]
        rv_ok = rv[rng_ok]
        vv_ok = vv[rng_ok]
        uv_ok = uv[rng_ok]
        el_v_ok = el_v[rng_ok]

        # Occupancy hit: ray ends right at this voxel
        r_ref = R_scan[vv_ok, uv_ok]
        is_occ = valid[vv_ok, uv_ok] & (np.abs(rv_ok - r_ref) <= args.occ_tol)
        if np.any(is_occ):
            oi = idx_ok[is_occ]
            occ_hits[oi] = np.minimum(occ_hits[oi].astype(np.int32) + 1, 65535).astype(np.uint16)
            t_first[oi] = np.minimum(t_first[oi], np.uint16(k))
            t_last[oi] = np.maximum(t_last[oi], np.uint16(k))
            occ_frames.append(oi.astype(np.int32))
        else:
            occ_frames.append(np.empty(0, dtype=np.int32))

        # Free-space violation: conservative 3x3 near-range (<=28m),
        # full-FOV Open-Sky Free-to-Infinity (<=26m on active rings, essential for cars below 1.7m sensor horizon),
        # and azimuth-only 1x3 far-range (>28m).
        is_free_near = all_valid_3x3[vv_ok, uv_ok] & (rv_ok < R_min3x3[vv_ok, uv_ok] - args.free_margin)
        is_free_sky = row_active[vv_ok] & (rv_ok <= 26.0) & np.isinf(R_min3x3[vv_ok, uv_ok])
        is_free_far = all_valid_1x3[vv_ok, uv_ok] & (rv_ok < R_min1x3[vv_ok, uv_ok] - (args.free_margin + 0.35))
        is_free = np.where(rv_ok <= 28.0, is_free_near | is_free_sky, is_free_far)
        if np.any(is_free):
            fi = idx_ok[is_free]
            free_hits[fi] = np.minimum(free_hits[fi].astype(np.int32) + 1, 65535).astype(np.uint16)
            free_frames.append(fi.astype(np.int32))
        else:
            free_frames.append(np.empty(0, dtype=np.int32))

    # Rigid-body kinematic Ego Swept-Volume non-interpenetration:
    # Voxels physically swept by the ego sensor along its interpolated trajectory are guaranteed free space.
    pts_traj = T_all[:, :3, 3]
    seg_pts = []
    for i in range(len(pts_traj) - 1):
        d = float(np.linalg.norm(pts_traj[i + 1] - pts_traj[i]))
        n_s = max(1, int(np.ceil(d / 1.0)))
        for t in np.linspace(0.0, 1.0, n_s, endpoint=False):
            seg_pts.append(pts_traj[i] * (1.0 - t) + pts_traj[i + 1] * t)
    seg_pts.append(pts_traj[-1])
    seg_pts = np.asarray(seg_pts, dtype=np.float32)
    dxy_t, nn_t = cKDTree(seg_pts[:, :2]).query(xyz[:, :2], k=1, workers=-1)
    dz_t = xyz[:, 2] - seg_pts[nn_t, 2]
    ego_swept = (dxy_t < 1.25) & (dz_t > -1.25) & (dz_t < 0.45)
    free_hits[ego_swept] = np.minimum(free_hits[ego_swept].astype(np.int32) + 4, 65535).astype(np.uint16)
    print(f"Kinematic ego swept-volume free-space tagged {int(ego_swept.sum()):,} voxels")

    # Bidirectional Clamped OctoMap Binary Bayes (Hornung et al., AURO 2013 Eq. 5):
    # Ablation winner for stop-and-go highway recall: p_hit=0.85, p_miss=0.75, [L_min, L_max]=[-3.0, +5.5]
    l_occ = float(np.log(0.85 / 0.15))   # +1.7346
    l_free = float(np.log(0.75 / 0.25))  # +1.0986
    L_min, L_max = -3.0, 5.5
    L_fwd = np.zeros(N, dtype=np.float32)
    for k in range(len(occ_frames)):
        oi = occ_frames[k]
        fi = free_frames[k]
        if oi.size > 0:
            L_fwd[oi] = np.clip(L_fwd[oi] - l_occ, L_min, L_max)
        if fi.size > 0:
            L_fwd[fi] = np.clip(L_fwd[fi] + l_free, L_min, L_max)
    L_bwd = np.zeros(N, dtype=np.float32)
    for k in range(len(occ_frames) - 1, -1, -1):
        oi = occ_frames[k]
        fi = free_frames[k]
        if oi.size > 0:
            L_bwd[oi] = np.clip(L_bwd[oi] - l_occ, L_min, L_max)
        if fi.size > 0:
            L_bwd[fi] = np.clip(L_bwd[fi] + l_free, L_min, L_max)
    L_fwd[ego_swept] = L_max
    L_bwd[ego_swept] = L_max
    L_vis_bi = np.maximum(L_fwd, L_bwd).astype(np.float32)
    never_free = (free_hits == 0) & (~ego_swept)
    L_vis_bi[never_free] = np.minimum(L_vis_bi[never_free], -l_occ)

    t_span = np.where(occ_hits > 0, t_last.astype(np.int32) - t_first.astype(np.int32), 0).astype(np.int32)
    dyn_score = (free_hits.astype(np.float32) / (free_hits.astype(np.float32) + 2.5 * occ_hits.astype(np.float32) + 1.0)).astype(np.float32)

    out_path = os.path.join(args.outputs_dir, "dynamic_stats.npz")
    np.savez(
        out_path,
        free_hits=free_hits,
        occ_hits=occ_hits,
        t_first=t_first,
        t_last=t_last,
        t_span=t_span.astype(np.int16),
        dyn_score=dyn_score,
        ego_swept=ego_swept,
        L_fwd=L_fwd,
        L_bwd=L_bwd,
        L_vis_bi=L_vis_bi,
    )

    dt = time.time() - t0
    m_f3 = free_hits >= 3
    m_ds = m_f3 & (dyn_score >= 0.45)
    print(f"\nDone in {dt:.1f}s | saved {out_path}")
    print(f"Observed by >=1 occ ray : {(occ_hits >= 1).sum():,} ({(occ_hits >= 1).mean()*100:.1f}%)")
    print(f"free_hits >= 3           : {m_f3.sum():,} ({m_f3.mean()*100:.2f}%)")
    print(f"free>=3 & dyn>=0.45      : {m_ds.sum():,} ({m_ds.mean()*100:.2f}%)")
    if m_ds.any():
        sp = t_span[m_ds]
        print(f"Candidate t_span quantiles [p10,p50,p90]: [{np.percentile(sp,10):.0f}, {np.percentile(sp,50):.0f}, {np.percentile(sp,90):.0f}] keyframes")
        print(f"Candidate t_span <= 10   : {(sp <= 10).sum():,}")


if __name__ == "__main__":
    main()
