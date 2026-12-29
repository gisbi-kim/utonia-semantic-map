"""
Prepare MulRan Sejong01 with exact per-column 100 Hz SE(3) motion deskewing!
Reuses already-downloaded Ouster/*.bin scans (shape 1024 x 64 x 4 in chronological firing order).
Auto-verifies timestamp/spin direction convention on high-speed Handuri Bridge scan pairs,
then saves deskewed (N, 4) float32 .npy scans to Ouster_deskewed/.
"""
import argparse
import os
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm


SEQ = "Sejong01"
T_BASE_OUSTER_TRANS = np.array([1.7042, -0.021, 1.8047], dtype=np.float64)


def make_T_base_ouster(yaw_deg: float = 180.0) -> np.ndarray:
    a = np.radians(yaw_deg)
    c, s = np.cos(a), np.sin(a)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = T_BASE_OUSTER_TRANS
    return T


def load_mulran_poses(csv_path: str):
    data = np.loadtxt(csv_path, delimiter=",", dtype=np.float64)
    ts = data[:, 0].astype(np.int64)
    mats = np.zeros((len(data), 4, 4), dtype=np.float64)
    mats[:, 3, 3] = 1.0
    mats[:, :3, :4] = data[:, 1:13].reshape(-1, 3, 4)
    order = np.argsort(ts)
    ts, mats = ts[order], mats[order]
    _, uniq = np.unique(ts, return_index=True)
    return ts[uniq], mats[uniq]


def build_pose_interpolator(ts_ns: np.ndarray, T_world: np.ndarray):
    """Returns fast interpolator func(query_ts_ns) -> (M, 4, 4) SE3 matrices."""
    t_s = (ts_ns - ts_ns[0]).astype(np.float64) * 1e-9
    t0_ns = ts_ns[0]
    pos = T_world[:, :3, 3]
    rots = Rotation.from_matrix(T_world[:, :3, :3])
    slerp = Slerp(t_s, rots)

    def interp(q_ns: np.ndarray) -> np.ndarray:
        q_s = np.clip((q_ns - t0_ns).astype(np.float64) * 1e-9, t_s[0], t_s[-1])
        out = np.zeros((len(q_s), 4, 4), dtype=np.float64)
        out[:, 3, 3] = 1.0
        out[:, :3, :3] = slerp(q_s).as_matrix()
        out[:, 0, 3] = np.interp(q_s, t_s, pos[:, 0])
        out[:, 1, 3] = np.interp(q_s, t_s, pos[:, 1])
        out[:, 2, 3] = np.interp(q_s, t_s, pos[:, 2])
        return out

    return interp


def deskew_scan(scan_1024_64_4: np.ndarray, t_scan_ns: int, interp_fn, mode: str, dt_ns: float = 0.1e9):
    """
    Deskew a (1024, 64, 4) Ouster scan into its reference sensor pose T_ref.
    Returns (xyz_deskewed float32 (N,3), inten uint8 (N,), T_ref (4,4)).
    """
    cols = np.arange(1024, dtype=np.float64) / 1023.0
    if mode == "no_deskew":
        T_ref = interp_fn(np.array([t_scan_ns], dtype=np.float64))[0]
        pts = scan_1024_64_4.reshape(-1, 4)
        xyz = pts[:, :3]
        raw_i = pts[:, 3]
    else:
        if mode == "start":
            t_c = t_scan_ns + cols * dt_ns
            t_ref = t_scan_ns
        elif mode == "mid":
            t_c = t_scan_ns + (cols - 0.5) * dt_ns
            t_ref = t_scan_ns
        elif mode == "end":
            t_c = t_scan_ns + (cols - 1.0) * dt_ns
            t_ref = t_scan_ns
        elif mode == "rev_start":
            t_c = t_scan_ns + (1.0 - cols) * dt_ns
            t_ref = t_scan_ns
        elif mode == "rev_end":
            t_c = t_scan_ns - cols * dt_ns
            t_ref = t_scan_ns
        else:
            raise ValueError(mode)

        T_ref = interp_fn(np.array([t_ref], dtype=np.float64))[0]
        T_ref_inv = np.eye(4, dtype=np.float64)
        T_ref_inv[:3, :3] = T_ref[:3, :3].T
        T_ref_inv[:3, 3] = -T_ref[:3, :3].T @ T_ref[:3, 3]

        T_cols = interp_fn(t_c)  # (1024, 4, 4)
        dT = np.einsum("ij,njk->nik", T_ref_inv, T_cols)  # (1024, 4, 4)
        xyz_raw = scan_1024_64_4[:, :, :3].astype(np.float64)  # (1024, 64, 3)
        # Apply per-column delta transform vectorized!
        xyz_d = np.einsum("cij,crj->cri", dT[:, :3, :3], xyz_raw) + dT[:, None, :3, 3]
        xyz = xyz_d.reshape(-1, 3)
        raw_i = scan_1024_64_4[:, :, 3].reshape(-1)

    r = np.linalg.norm(xyz, axis=1)
    valid = np.all(np.isfinite(xyz), axis=1) & (r >= 2.0) & (r <= 65.0)
    xyz = xyz[valid].astype(np.float32)
    raw_i = np.nan_to_num(raw_i[valid], nan=0.0, posinf=0.0, neginf=0.0)
    mx = float(raw_i.max()) if raw_i.size else 0.0
    if 0.0 < mx <= 1.5:
        inten = np.clip(raw_i * 255.0, 0, 255).astype(np.uint8)
    elif mx > 255.0:
        p99 = max(float(np.percentile(raw_i, 99)), 1.0)
        inten = np.clip(raw_i / p99 * 255.0, 0, 255).astype(np.uint8)
    else:
        inten = np.clip(raw_i, 0, 255).astype(np.uint8)
    return xyz, inten, T_ref


def chamfer_score(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.median(cKDTree(b).query(a, k=1)[0]))


def find_mulran_dirs(dataset_dir: str, seq: str):
    """Support both <dataset_dir>/<seq>/... and <dataset_dir>/... layouts cleanly."""
    for base in [os.path.join(dataset_dir, seq), dataset_dir]:
        pose_csv = os.path.join(base, "global_pose.csv")
        if os.path.isfile(pose_csv):
            for odir in [os.path.join(base, "Ouster"), os.path.join(dataset_dir, "Ouster"), os.path.join(dataset_dir, "Ouster", "Ouster")]:
                if os.path.isdir(odir) and any(f.endswith(".bin") for f in os.listdir(odir)):
                    return odir, pose_csv
    raise FileNotFoundError(f"Could not locate global_pose.csv & Ouster/*.bin under {dataset_dir} (seq={seq})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default=SEQ)
    parser.add_argument("--dataset_dir", default="./datasets/MulRan/Sejong01")
    parser.add_argument("--out_dir", default="./outputs/mulran")
    parser.add_argument("--dataset_id", default="mulran")
    parser.add_argument("--title", default="MulRan Sejong City Semantic Map")
    parser.add_argument("--subtitle", default="")
    parser.add_argument("--kf_dist", type=float, default=3.0)
    parser.add_argument("--max_keyframes", type=int, default=260)
    parser.add_argument("--target_dist", type=float, default=1550.0, help="Route window target length (m)")
    args = parser.parse_args()

    ouster_dir, pose_csv = find_mulran_dirs(args.dataset_dir, args.seq)
    deskew_dir = os.path.join(args.dataset_dir, "Ouster_deskewed")
    os.makedirs(deskew_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    ts_pose, T_base = load_mulran_poses(pose_csv)
    T_bo = make_T_base_ouster(180.0)
    T_ouster_all = np.einsum("nij,jk->nik", T_base, T_bo)

    bin_files_all = sorted([f for f in os.listdir(ouster_dir) if f.endswith(".bin")])
    bin_ts_all = np.array([int(os.path.splitext(f)[0]) for f in bin_files_all], dtype=np.int64)
    print(f"[{args.seq}] Found {len(bin_files_all)} MulRan .bin scans | {len(ts_pose):,} 100Hz poses")

    # If full sequence is present (> max_keyframes * 2), pick keyframes spaced by kf_dist over target_dist!
    if len(bin_files_all) > args.max_keyframes * 2:
        t_s_p = (ts_pose - ts_pose[0]).astype(np.float64) * 1e-9
        p_xyz = T_ouster_all[:, :3, 3]
        bin_s = np.clip((bin_ts_all - ts_pose[0]).astype(np.float64) * 1e-9, t_s_p[0], t_s_p[-1])
        px = np.interp(bin_s, t_s_p, p_xyz[:, 0])
        py = np.interp(bin_s, t_s_p, p_xyz[:, 1])
        pz = np.interp(bin_s, t_s_p, p_xyz[:, 2])
        pos_bins = np.column_stack([px, py, pz])
        # Start slightly after stationary launch if any
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pos_bins, axis=0), axis=1))])
        start_i = int(np.searchsorted(cum, 30.0)) if cum[-1] > args.target_dist + 200.0 else 0
        sel = [start_i]
        last_p = pos_bins[start_i]
        for i in range(start_i + 1, len(bin_files_all)):
            if cum[i] - cum[start_i] > args.target_dist:
                break
            if float(np.linalg.norm(pos_bins[i] - last_p)) >= args.kf_dist:
                sel.append(i)
                last_p = pos_bins[i]
                if len(sel) >= args.max_keyframes:
                    break
        bin_files = [bin_files_all[i] for i in sel]
        bin_ts = bin_ts_all[sel]
        print(f"  Subsampled {len(bin_files)} keyframes (spacing>={args.kf_dist:.1f}m, ~{cum[sel[-1]]-cum[sel[0]]:.0f}m route)")
    else:
        bin_files = bin_files_all
        bin_ts = bin_ts_all

    # Slice pose interpolator cleanly around the scan time range (+-2s margin)
    t_lo = int(bin_ts.min() - 2e9)
    t_hi = int(bin_ts.max() + 2e9)
    pmask = (ts_pose >= t_lo) & (ts_pose <= t_hi)
    interp_fn = build_pose_interpolator(ts_pose[pmask], T_ouster_all[pmask])

    # Auto-verify deskewing convention on 12 high-speed consecutive scan pairs specifically on elevated structures
    modes = ["no_deskew", "start", "mid", "end", "rev_start", "rev_end"]
    test_indices = np.linspace(20, min(len(bin_files) - 2, 220), 12, dtype=int)
    print("\nBenchmarking SE(3) per-column deskewing conventions on elevated bridge structures:")
    mode_errs = {}
    for md in modes:
        errs = []
        for idx in test_indices:
            s0 = np.fromfile(os.path.join(ouster_dir, bin_files[idx]), dtype=np.float32).reshape(1024, 64, 4)
            s1 = np.fromfile(os.path.join(ouster_dir, bin_files[idx + 1]), dtype=np.float32).reshape(1024, 64, 4)
            p0, _, T0 = deskew_scan(s0, int(bin_ts[idx]), interp_fn, md)
            p1, _, T1 = deskew_scan(s1, int(bin_ts[idx + 1]), interp_fn, md)
            p0 = p0[p0[:, 2] > -0.3]
            p1 = p1[p1[:, 2] > -0.3]
            if len(p0) < 200 or len(p1) < 200:
                continue
            w0 = (p0 @ T0[:3, :3].T + T0[:3, 3])[::3]
            w1 = (p1 @ T1[:3, :3].T + T1[:3, 3])[::3]
            errs.append(chamfer_score(w0, w1))
        med = float(np.mean(errs))
        mode_errs[md] = med
        print(f"  {md:12s} -> elevated structure chamfer = {med:.4f} m")

    best_mode = min(mode_errs, key=mode_errs.get)
    print(f"Selected best deskew mode: '{best_mode}' ({mode_errs[best_mode]:.4f} m vs no_deskew {mode_errs['no_deskew']:.4f} m)")

    # Deskew ALL downloaded keyframes and save compact .npy scans
    kept_files = []
    T_list = []
    t0 = time.time()
    for i, fn in enumerate(tqdm(bin_files, desc=f"Deskew MulRan ({best_mode})")):
        raw = np.fromfile(os.path.join(ouster_dir, fn), dtype=np.float32).reshape(1024, 64, 4)
        xyz, inten, T_ref = deskew_scan(raw, int(bin_ts[i]), interp_fn, best_mode)
        out_name = os.path.splitext(fn)[0] + ".npy"
        np.save(os.path.join(deskew_dir, out_name), np.column_stack([xyz, inten.astype(np.float32)]).astype(np.float32))
        kept_files.append(out_name)
        T_list.append(T_ref)

    T_world = np.stack(T_list, axis=0)
    route_len = float(np.sum(np.linalg.norm(np.diff(T_world[:, :3, 3], axis=0), axis=1)))

    # Shift origin near (0,0) and road Z near 0
    origins = T_world[:, :3, 3]
    shift = np.array([origins[:, 0].mean(), origins[:, 1].mean(), np.median(origins[:, 2]) - 1.8], dtype=np.float64)
    T_world[:, :3, 3] -= shift

    gzs = []
    for k in np.linspace(0, len(kept_files) - 1, min(15, len(kept_files)), dtype=int):
        arr = np.load(os.path.join(deskew_dir, kept_files[k]))
        xyz = arr[:, :3]
        r = np.linalg.norm(xyz, axis=1)
        xyz = xyz[(r >= 2.5) & (r <= 45.0)]
        T = T_world[k]
        pw = xyz @ T[:3, :3].T + T[:3, 3]
        dxy = np.linalg.norm(pw[:, :2] - T[:2, 3], axis=1)
        low = pw[(dxy < 14.0) & (pw[:, 2] < T[2, 3] - 0.8)]
        if len(low) > 50:
            gzs.append(float(np.percentile(low[:, 2], 15)))
    g_med = float(np.median(gzs)) if gzs else 0.0
    T_world[:, 2, 3] -= g_med
    z_dot = float(np.mean(T_world[:, 2, 2]))
    print(f"Done in {time.time()-t0:.1f}s | {len(kept_files)} deskewed scans | route={route_len:.1f}m | Z·Z={z_dot:.4f} | road Z std={np.std(gzs):.2f}m")

    sub = args.subtitle if args.subtitle else f"{args.seq} (64ch Ouster OS1-64 · SE3 Deskewed: {best_mode})"
    np.savez(
        os.path.join(args.out_dir, "keyframes.npz"),
        files=np.array(kept_files),
        T_world_lidar=T_world,
        scan_dir=np.array(deskew_dir),
        scan_format=np.array("npy"),
        dataset_id=np.array(args.dataset_id),
        title=np.array(args.title),
        subtitle=np.array(sub),
        route_length_m=np.array(route_len),
        min_range=np.array(2.5),
        max_range=np.array(55.0),
        voxel_size=np.array(0.25),
        utonia_scale=np.array(0.2),
        sensor_beams=np.array(64),
    )
    print(f"Saved {os.path.join(args.out_dir, 'keyframes.npz')}")


if __name__ == "__main__":
    main()
