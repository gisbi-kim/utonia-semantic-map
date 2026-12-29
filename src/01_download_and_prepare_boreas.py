"""
Step 1 (Boreas): Download Boreas 128-beam urban LiDAR sequence metadata, IMU, calib,
and ~300 keyframes spaced 2.5m apart (~750m urban street corridor) in parallel from AWS S3.
Builds bit-exact T_enu_lidar poses using pyboreas's yawPitchRollToRot convention and runs
an alignment/ground-flatness sanity check.
"""
import argparse
import csv
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from tqdm import tqdm


S3_BASE = "https://boreas.s3.us-west-2.amazonaws.com"


# Exact pyboreas rotation convention (utiasASRL/pyboreas/utils/utils.py)
def _roll(r: float) -> np.ndarray:
    c, s = np.cos(r), np.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], dtype=np.float64)


def _pitch(p: float) -> np.ndarray:
    c, s = np.cos(p), np.sin(p)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)


def _yaw(y: float) -> np.ndarray:
    c, s = np.cos(y), np.sin(y)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def yaw_pitch_roll_to_rot(y: float, p: float, r: float) -> np.ndarray:
    return _roll(r) @ _pitch(p) @ _yaw(y)


def download_file(url: str, dest: str, retries: int = 3) -> int:
    if os.path.isfile(dest) and os.path.getsize(dest) > 1000:
        return os.path.getsize(dest)
    tmp = dest + ".part"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/3"})
            with urllib.request.urlopen(req, timeout=30) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 18)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dest)
            return os.path.getsize(dest)
        except Exception as e:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            if attempt == retries - 1:
                raise RuntimeError(f"Failed downloading {url}: {e}")
            time.sleep(1.0 * (attempt + 1))
    return 0


def read_boreas_bin(bin_path: str):
    scan = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 6)
    return scan[:, :3].copy(), np.clip(scan[:, 3], 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default="boreas-2021-04-29-15-55")
    parser.add_argument("--dataset_root", default="./datasets/Boreas")
    parser.add_argument("--out_dir", default="./outputs")
    parser.add_argument("--kf_dist", type=float, default=2.5, help="Keyframe spacing in meters")
    parser.add_argument("--max_keyframes", type=int, default=300, help="Number of keyframes to download")
    parser.add_argument("--skip_start_m", type=float, default=40.0, help="Skip initial parking/exit ramp")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--min_range", type=float, default=2.5)
    parser.add_argument("--max_range", type=float, default=55.0)
    args = parser.parse_args()

    seq_dir = os.path.join(args.dataset_root, args.seq)
    lidar_dir = os.path.join(seq_dir, "lidar")
    app_dir = os.path.join(seq_dir, "applanix")
    cal_dir = os.path.join(seq_dir, "calib")
    for d in (lidar_dir, app_dir, cal_dir, args.out_dir):
        os.makedirs(d, exist_ok=True)

    # 1. Download metadata, IMU, and calibration files
    meta_files = [
        (f"{args.seq}/applanix/lidar_poses.csv", os.path.join(app_dir, "lidar_poses.csv")),
        (f"{args.seq}/applanix/imu_raw.csv", os.path.join(app_dir, "imu_raw.csv")),
        (f"{args.seq}/calib/T_applanix_lidar.txt", os.path.join(cal_dir, "T_applanix_lidar.txt")),
        (f"{args.seq}/calib/T_camera_lidar.txt", os.path.join(cal_dir, "T_camera_lidar.txt")),
        (f"{args.seq}/calib/T_radar_lidar.txt", os.path.join(cal_dir, "T_radar_lidar.txt")),
    ]
    print(f"Downloading Boreas metadata/IMU/calib for {args.seq}...")
    for s3_key, dest in meta_files:
        sz = download_file(f"{S3_BASE}/{s3_key}", dest)
        print(f"  {os.path.basename(dest)}: {sz/1e6:.2f} MB")

    # 2. Parse lidar_poses.csv
    poses = []
    with open(os.path.join(app_dir, "lidar_poses.csv"), "r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if len(row) < 10:
                continue
            ts = int(row[0])
            vals = [float(v) for v in row[1:10]]  # east, north, alt, ve, vn, vu, r, p, y
            poses.append((ts, vals))
    print(f"Loaded {len(poses):,} lidar poses from lidar_poses.csv")

    # Select continuous urban driving route after skipping initial stationary/lot area
    cum = 0.0
    prev_p = np.array(poses[0][1][:3], dtype=np.float64)
    start_i = 0
    for i in range(1, len(poses)):
        p = np.array(poses[i][1][:3], dtype=np.float64)
        cum += float(np.linalg.norm(p - prev_p))
        prev_p = p
        if cum >= args.skip_start_m:
            start_i = i
            break

    selected = [poses[start_i]]
    last_p = np.array(poses[start_i][1][:3], dtype=np.float64)
    route_len = 0.0
    for i in range(start_i + 1, len(poses)):
        p = np.array(poses[i][1][:3], dtype=np.float64)
        d = float(np.linalg.norm(p - last_p))
        if d >= args.kf_dist:
            selected.append(poses[i])
            route_len += d
            last_p = p
            if len(selected) >= args.max_keyframes:
                break

    print(f"Selected {len(selected)} keyframes starting at pose #{start_i} | route length={route_len:.1f} m")

    # 3. Download selected 128-beam LiDAR scans in parallel
    t0 = time.time()
    tasks = []
    for ts, _ in selected:
        fname = f"{ts}.bin"
        dest = os.path.join(lidar_dir, fname)
        url = f"{S3_BASE}/{args.seq}/lidar/{fname}"
        tasks.append((url, dest, fname))

    total_bytes = 0
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_file, u, d): fn for u, d, fn in tasks}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Download LiDAR .bin"):
            fn = futs[fut]
            try:
                total_bytes += fut.result()
            except Exception as e:
                failed.append((fn, str(e)))
    dt = time.time() - t0
    print(f"Downloaded {len(tasks)-len(failed)}/{len(tasks)} scans ({total_bytes/1e9:.2f} GB) in {dt:.1f}s ({total_bytes/1e6/max(dt,0.1):.2f} MB/s)")
    if failed:
        print(f"Warning: {len(failed)} scans failed (sample: {failed[:3]})")
    failed_set = {fn for fn, _ in failed}

    # 4. Build exact T_enu_lidar matrices for downloaded keyframes
    kept_files = []
    kept_ts = []
    T_list = []
    for ts, vals in selected:
        fname = f"{ts}.bin"
        if fname in failed_set or not os.path.isfile(os.path.join(lidar_dir, fname)):
            continue
        x, y, z, _, _, _, r, p, yaw = vals
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = yaw_pitch_roll_to_rot(yaw, p, r)
        T[:3, 3] = [x, y, z]
        kept_files.append(fname)
        kept_ts.append(ts)
        T_list.append(T)

    T_enu_lidar = np.stack(T_list, axis=0)
    # Shift origin so route center is near (0, 0) and ground near 0 for float32 precision
    origins = T_enu_lidar[:, :3, 3]
    shift = np.array([origins[:, 0].mean(), origins[:, 1].mean(), np.median(origins[:, 2]) - 1.8], dtype=np.float64)
    T_enu_lidar[:, :3, 3] -= shift

    # 5. Alignment & Z-up sanity check on 20 evenly spaced keyframes
    chk = np.linspace(0, len(kept_files) - 1, min(20, len(kept_files)), dtype=int)
    pws = []
    ground_zs = []
    for k in chk:
        xyz, _ = read_boreas_bin(os.path.join(lidar_dir, kept_files[k]))
        r = np.linalg.norm(xyz, axis=1)
        xyz = xyz[(r >= args.min_range) & (r <= args.max_range)]
        T = T_enu_lidar[k]
        pw = xyz @ T[:3, :3].T + T[:3, 3]
        pws.append(pw[::4])
        dxy = np.linalg.norm(pw[:, :2] - T[:2, 3], axis=1)
        near_low = pw[(dxy < 14.0) & (pw[:, 2] < T[2, 3] - 0.8)]
        if len(near_low) > 50:
            ground_zs.append(float(np.percentile(near_low[:, 2], 15)))

    all_pw = np.concatenate(pws, axis=0)
    z_p = np.percentile(all_pw[:, 2], [1, 5, 50, 95, 99])
    g_med = float(np.median(ground_zs)) if ground_zs else 0.0
    g_std = float(np.std(ground_zs)) if ground_zs else 0.0
    z_dot = float(np.mean(T_enu_lidar[:, 2, 2]))

    print(f"Lidar +Z dot World +Z: {z_dot:.4f} (should be ~ +1.0 for Boreas Z-up!)")
    print(f"World Z percentiles [1,5,50,95,99]: [{z_p[0]:.2f}, {z_p[1]:.2f}, {z_p[2]:.2f}, {z_p[3]:.2f}, {z_p[4]:.2f}] m")
    print(f"Estimated road Z under vehicle: median={g_med:.2f}m, std={g_std:.2f}m")

    T_enu_lidar[:, 2, 3] -= g_med
    shift[2] += g_med

    out_npz = os.path.join(args.out_dir, "keyframes.npz")
    np.savez(
        out_npz,
        files=np.array(kept_files),
        timestamps=np.array(kept_ts, dtype=np.int64),
        T_enu_lidar=T_enu_lidar,
        origin_shift=shift,
        lidar_dir=np.array(lidar_dir),
        seq_name=np.array(args.seq),
        route_length_m=np.array(route_len),
        min_range=np.array(args.min_range),
        max_range=np.array(args.max_range),
    )

    meta = {
        "dataset": "Boreas",
        "sequence": args.seq,
        "keyframe_count": int(len(kept_files)),
        "route_length_m": float(route_len),
        "lidar_z_dot_world_z": z_dot,
        "ground_z_std_m": g_std,
        "world_z_p5_p99": [float(z_p[1] - g_med), float(z_p[4] - g_med)],
        "bounds_xy": [
            float(T_enu_lidar[:, 0, 3].min()),
            float(T_enu_lidar[:, 0, 3].max()),
            float(T_enu_lidar[:, 1, 3].min()),
            float(T_enu_lidar[:, 1, 3].max()),
        ],
    }
    with open(os.path.join(args.out_dir, "trajectory_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {out_npz} and trajectory_meta.json")


if __name__ == "__main__":
    main()
