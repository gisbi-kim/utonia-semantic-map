r"""
Prepare NTU VIRAL eee_03 (UAV campus dataset with dual Ouster OS1-16 LiDARs) directly from
datasets/NTU_VIRAL/eee_03/eee_03.bag using pure-Python rosbags + KISS-ICP 6-DoF SLAM.
Merges synchronized horizontal + vertical LiDAR into the UAV body frame for gorgeous full-3D coverage!
"""
import argparse
import os
import time
import numpy as np
from rosbags.highlevel import AnyReader
from pathlib import Path
from tqdm import tqdm


# Exact NTU VIRAL eee_03 extrinsics (verified from lidar_horz.yaml & lidar_vert.yaml; row 4 fixed to 1.0)
T_BODY_HORZ = np.array([
    [1.0, 0.0, 0.0, -0.050],
    [0.0, 1.0, 0.0,  0.000],
    [0.0, 0.0, 1.0,  0.055],
    [0.0, 0.0, 0.0,  1.000],
], dtype=np.float64)

T_BODY_VERT = np.array([
    [-1.0, 0.0, 0.0, -0.550],
    [ 0.0, 0.0, 1.0,  0.030],
    [ 0.0, 1.0, 0.0,  0.050],
    [ 0.0, 0.0, 0.0,  1.000],
], dtype=np.float64)


def parse_pointcloud2(msg):
    """Fast pure-NumPy PointCloud2 unpacker returning (xyz float32 (N,3), intensity uint8 (N,))."""
    n_pts = int(msg.width) * int(msg.height)
    if n_pts == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.uint8)
    step = int(msg.point_step)
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    buf = buf[: n_pts * step].reshape(n_pts, step)

    f_map = {f.name.lower(): (f.offset, f.datatype) for f in msg.fields}

    def read_f32(name):
        off, dt = f_map[name]
        return buf[:, off:off + 4].copy().view("<f4").ravel()

    x = read_f32("x")
    y = read_f32("y")
    z = read_f32("z")
    xyz = np.column_stack([x, y, z]).astype(np.float32)

    int_name = next((k for k in ("intensity", "reflectivity", "i") if k in f_map), None)
    if int_name is not None:
        off, dt = f_map[int_name]
        if dt == 7:  # FLOAT32
            ri = buf[:, off:off + 4].copy().view("<f4").ravel()
        elif dt == 4:  # UINT16
            ri = buf[:, off:off + 2].copy().view("<u2").ravel().astype(np.float32)
        elif dt == 2:  # UINT8
            ri = buf[:, off].astype(np.float32)
        else:
            ri = buf[:, off:off + 4].copy().view("<f4").ravel()
        ri = np.nan_to_num(ri, nan=0.0, posinf=0.0, neginf=0.0)
        if ri.size and ri.max() > 255.0:
            p99 = max(float(np.percentile(ri, 99)), 1.0)
            inten = np.clip(ri / p99 * 255.0, 0, 255).astype(np.uint8)
        else:
            inten = np.clip(ri, 0, 255).astype(np.uint8)
    else:
        inten = np.full((n_pts,), 128, dtype=np.uint8)

    valid = np.all(np.isfinite(xyz), axis=1)
    return xyz[valid], inten[valid]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag_path", default="./datasets/NTU_VIRAL/eee_03/eee_03.bag")
    parser.add_argument("--dataset_dir", default="./datasets/NTU_VIRAL/eee_03")
    parser.add_argument("--out_dir", default="./outputs/ntu_viral")
    parser.add_argument("--kf_dist", type=float, default=1.0)
    parser.add_argument("--max_keyframes", type=int, default=220)
    parser.add_argument("--max_bag_frames", type=int, default=1400)
    args = parser.parse_args()

    scans_dir = os.path.join(args.dataset_dir, "scans")
    os.makedirs(scans_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    from kiss_icp.config import load_config
    from kiss_icp.kiss_icp import KissICP

    cfg = load_config(None)
    cfg.data.min_range = 1.8
    cfg.data.max_range = 55.0
    cfg.data.deskew = False
    cfg.mapping.voxel_size = 0.35
    odometry = KissICP(config=cfg)

    t0 = time.time()
    print(f"Opening {args.bag_path} with rosbags + KISS-ICP...")

    horz_topic = "/os1_cloud_node1/points"
    vert_topic = "/os1_cloud_node2/points"

    last_vert = None
    last_vert_ts = 0
    kept_files = []
    kept_poses = []
    last_kf_p = None
    route_len = 0.0
    n_horz = 0

    with AnyReader([Path(args.bag_path)]) as reader:
        conns = [c for c in reader.connections if c.topic in (horz_topic, vert_topic)]
        print("Matched bag topics:", [(c.topic, c.msgcount) for c in conns])
        pbar = tqdm(total=min(args.max_bag_frames, sum(c.msgcount for c in conns if c.topic == horz_topic)), desc="NTU VIRAL SLAM")

        for conn, ts, rawdata in reader.messages(connections=conns):
            if conn.topic == vert_topic:
                xyz_v, int_v = parse_pointcloud2(reader.deserialize(rawdata, conn.msgtype))
                r_v = np.linalg.norm(xyz_v, axis=1)
                m = (r_v >= 1.8) & (r_v <= 55.0)
                xyz_b = xyz_v[m] @ T_BODY_VERT[:3, :3].T + T_BODY_VERT[:3, 3]
                last_vert = (xyz_b.astype(np.float32), int_v[m])
                last_vert_ts = ts
                continue

            # Horizontal LiDAR frame -> drive KISS-ICP
            xyz_h, int_h = parse_pointcloud2(reader.deserialize(rawdata, conn.msgtype))
            r_h = np.linalg.norm(xyz_h, axis=1)
            m = (r_h >= 1.8) & (r_h <= 55.0)
            xyz_hb = (xyz_h[m] @ T_BODY_HORZ[:3, :3].T + T_BODY_HORZ[:3, 3]).astype(np.float32)
            int_hb = int_h[m]
            if len(xyz_hb) < 500:
                continue

            # Merge latest synchronized vertical LiDAR scan (if within 150ms) for rich 3D facades!
            if last_vert is not None and abs(ts - last_vert_ts) < 1.5e8:
                xyz_m = np.concatenate([xyz_hb, last_vert[0]], axis=0)
                int_m = np.concatenate([int_hb, last_vert[1]], axis=0)
            else:
                xyz_m, int_m = xyz_hb, int_hb

            ts_dummy = np.zeros(len(xyz_m), dtype=np.float64)
            odometry.register_frame(xyz_m.astype(np.float64), ts_dummy)
            pose = odometry.last_pose.copy()
            p = pose[:3, 3]
            n_horz += 1
            pbar.update(1)

            save_it = False
            if last_kf_p is None:
                save_it = True
                last_kf_p = p.copy()
            else:
                d = float(np.linalg.norm(p - last_kf_p))
                if d >= args.kf_dist:
                    save_it = True
                    route_len += d
                    last_kf_p = p.copy()

            if save_it and len(kept_files) < args.max_keyframes:
                fn = f"kf_{len(kept_files):04d}.npy"
                arr = np.column_stack([xyz_m, int_m.astype(np.float32)]).astype(np.float32)
                np.save(os.path.join(scans_dir, fn), arr)
                kept_files.append(fn)
                kept_poses.append(pose)

            if n_horz >= args.max_bag_frames or len(kept_files) >= args.max_keyframes:
                break
        pbar.close()

    T_world = np.stack(kept_poses, axis=0)
    # Shift origin near (0,0) and ground Z near 0
    origins = T_world[:, :3, 3]
    shift = np.array([origins[:, 0].mean(), origins[:, 1].mean(), np.min(origins[:, 2])], dtype=np.float64)
    T_world[:, :3, 3] -= shift

    # Estimate actual ground Z under drone from merged scans
    gzs = []
    for k in np.linspace(0, len(kept_files) - 1, min(15, len(kept_files)), dtype=int):
        arr = np.load(os.path.join(scans_dir, kept_files[k]))
        T = T_world[k]
        pw = arr[:, :3] @ T[:3, :3].T + T[:3, 3]
        dxy = np.linalg.norm(pw[:, :2] - T[:2, 3], axis=1)
        low = pw[dxy < 18.0]
        if len(low) > 100:
            gzs.append(float(np.percentile(low[:, 2], 5)))
    g_med = float(np.median(gzs)) if gzs else 0.0
    T_world[:, 2, 3] -= g_med
    z_dot = float(np.mean(T_world[:, 2, 2]))

    print(f"\nDone in {time.time()-t0:.1f}s | {n_horz} frames -> {len(kept_files)} keyframes | route={route_len:.1f}m | Z·Z={z_dot:.4f} | ground std={np.std(gzs) if gzs else 0:.2f}m")

    np.savez(
        os.path.join(args.out_dir, "keyframes.npz"),
        files=np.array(kept_files),
        T_world_lidar=T_world,
        scan_dir=np.array(scans_dir),
        scan_format=np.array("npy"),
        dataset_id=np.array("ntu_viral"),
        title=np.array("NTU VIRAL Campus UAV Map"),
        subtitle=np.array("eee_03 (Dual Ouster OS1-16 + KISS-ICP SLAM)"),
        route_length_m=np.array(route_len),
        min_range=np.array(2.0),
        max_range=np.array(50.0),
        voxel_size=np.array(0.22),
        utonia_scale=np.array(0.2),
        sensor_beams=np.array(64),
    )
    print(f"Saved {os.path.join(args.out_dir, 'keyframes.npz')}")


if __name__ == "__main__":
    main()
