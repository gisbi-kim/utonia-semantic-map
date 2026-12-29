"""
Prepare Oxford Spires (Bodleian Library Gothic Quad, 64-beam Hesai QT64) using
the verified rock-solid gt-tum.txt trajectory (avoiding VILENS-SLAM divergence after frame 489!).
Uses SLERP + linear interpolation onto exact .pcd timestamps and verifies alignment numerically.
"""
import argparse
import os
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from dataset_io import read_scan


SEQ = "2024-05-20-bodleian-library-02"


def parse_pcd_ts(fname: str) -> float:
    stem = os.path.splitext(os.path.basename(fname))[0]
    parts = stem.replace("cloud_", "").split("_")
    return float(parts[0]) + float(parts[1]) * 1e-9


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.median(cKDTree(b).query(a, k=1)[0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", default="./datasets/OxfordSpires/2024-05-20-bodleian-library-02")
    parser.add_argument("--out_dir", default="./outputs/oxford_spires")
    parser.add_argument("--kf_dist", type=float, default=1.5)
    parser.add_argument("--max_keyframes", type=int, default=220)
    args = parser.parse_args()

    gt_tum = os.path.join(args.dataset_dir, "sequences", SEQ, "processed", "trajectory", "gt-tum.txt")
    clouds_root = os.path.join(args.dataset_dir, "clouds")
    os.makedirs(args.out_dir, exist_ok=True)

    # Load verified GT TUM poses: t, x, y, z, qx, qy, qz, qw
    gt = np.loadtxt(gt_tum, dtype=np.float64)
    order = np.argsort(gt[:, 0])
    gt = gt[order]
    _, uniq = np.unique(gt[:, 0], return_index=True)
    gt = gt[uniq]
    ts_gt = gt[:, 0]
    pos_gt = gt[:, 1:4]
    rots_gt = Rotation.from_quat(gt[:, 4:8])
    slerp = Slerp(ts_gt, rots_gt)
    print(f"Loaded {len(gt):,} GT poses (z range [{pos_gt[:,2].min():.2f}, {pos_gt[:,2].max():.2f}] m)")

    pcd_files = sorted([
        os.path.relpath(os.path.join(r, fn), clouds_root)
        for r, _, fs in os.walk(clouds_root)
        for fn in fs if fn.endswith(".pcd")
    ])
    pcd_ts = np.array([parse_pcd_ts(f) for f in pcd_files], dtype=np.float64)
    in_range = (pcd_ts >= ts_gt[0]) & (pcd_ts <= ts_gt[-1])
    valid_files = [f for f, ok in zip(pcd_files, in_range) if ok]
    valid_ts = pcd_ts[in_range]
    print(f"Matched {len(valid_files)}/{len(pcd_files)} .pcd clouds inside GT timestamp range")

    # SLERP + linear interpolate exact pose at each cloud timestamp
    interp_R = slerp(valid_ts).as_matrix()
    interp_t = np.column_stack([
        np.interp(valid_ts, ts_gt, pos_gt[:, 0]),
        np.interp(valid_ts, ts_gt, pos_gt[:, 1]),
        np.interp(valid_ts, ts_gt, pos_gt[:, 2]),
    ])
    T_all = np.zeros((len(valid_files), 4, 4), dtype=np.float64)
    T_all[:, 3, 3] = 1.0
    T_all[:, :3, :3] = interp_R
    T_all[:, :3, 3] = interp_t

    steps = np.linalg.norm(np.diff(T_all[:, :3, 3], axis=0), axis=1)
    print(f"GT-matched trajectory: total={steps.sum():.1f}m | max_step={steps.max():.2f}m | p95_step={np.percentile(steps,95):.2f}m")

    # Select keyframes spaced by args.kf_dist
    sel_i = [0]
    last_p = T_all[0, :3, 3]
    route_len = 0.0
    for i in range(1, len(valid_files)):
        d = float(np.linalg.norm(T_all[i, :3, 3] - last_p))
        if d >= args.kf_dist:
            sel_i.append(i)
            route_len += d
            last_p = T_all[i, :3, 3]
    if len(sel_i) > args.max_keyframes:
        pick = np.linspace(0, len(sel_i) - 1, args.max_keyframes, dtype=int)
        sel_i = [sel_i[j] for j in pick]
        route_len = float(np.sum(np.linalg.norm(np.diff(T_all[sel_i, :3, 3], axis=0), axis=1)))

    kept_files = [valid_files[i] for i in sel_i]
    T_world = T_all[sel_i].copy()

    # Center origin near (0,0) and courtyard floor near z=0
    origins = T_world[:, :3, 3]
    shift = np.array([origins[:, 0].mean(), origins[:, 1].mean(), np.median(origins[:, 2]) - 1.5], dtype=np.float64)
    T_world[:, :3, 3] -= shift

    gzs = []
    for k in np.linspace(0, len(kept_files) - 1, min(15, len(kept_files)), dtype=int):
        xyz, _ = read_scan(os.path.join(clouds_root, kept_files[k]), "pcd")
        r = np.linalg.norm(xyz, axis=1)
        xyz = xyz[(r >= 1.5) & (r <= 40.0)]
        T = T_world[k]
        pw = xyz @ T[:3, :3].T + T[:3, 3]
        dxy = np.linalg.norm(pw[:, :2] - T[:2, 3], axis=1)
        low = pw[(dxy < 10.0) & (pw[:, 2] < T[2, 3] - 0.5)]
        if len(low) > 50:
            gzs.append(float(np.percentile(low[:, 2], 15)))
    g_med = float(np.median(gzs)) if gzs else 0.0
    T_world[:, 2, 3] -= g_med
    z_dot = float(np.mean(T_world[:, 2, 2]))

    # Verify consecutive chamfer across 5 pairs
    chams = []
    for k in np.linspace(5, len(kept_files) - 3, 5, dtype=int):
        p0, _ = read_scan(os.path.join(clouds_root, kept_files[k]), "pcd")
        p1, _ = read_scan(os.path.join(clouds_root, kept_files[k + 1]), "pcd")
        p0 = p0[(np.linalg.norm(p0, axis=1) > 2) & (np.linalg.norm(p0, axis=1) < 35)][::6]
        p1 = p1[(np.linalg.norm(p1, axis=1) > 2) & (np.linalg.norm(p1, axis=1) < 35)][::6]
        w0 = p0 @ T_world[k, :3, :3].T + T_world[k, :3, 3]
        w1 = p1 @ T_world[k + 1, :3, :3].T + T_world[k + 1, :3, 3]
        chams.append(chamfer(w0, w1))

    print(f"Selected {len(kept_files)} keyframes | route={route_len:.1f}m | Z·Z={z_dot:.4f} | ground std={np.std(gzs):.2f}m | mean chamfer={np.mean(chams):.4f}m")

    np.savez(
        os.path.join(args.out_dir, "keyframes.npz"),
        files=np.array(kept_files),
        T_world_lidar=T_world,
        scan_dir=np.array(clouds_root),
        scan_format=np.array("pcd"),
        dataset_id=np.array("oxford_spires"),
        title=np.array("Oxford Spires Bodleian Quad Map"),
        subtitle=np.array(f"{SEQ} (64ch Hesai QT64 + GT TUM)"),
        route_length_m=np.array(route_len),
        min_range=np.array(1.5),
        max_range=np.array(45.0),
        voxel_size=np.array(0.18),
        utonia_scale=np.array(0.25),
        sensor_beams=np.array(64),
    )
    print(f"Saved {os.path.join(args.out_dir, 'keyframes.npz')}")


if __name__ == "__main__":
    main()
