"""
Step 1: Parse NCLT Velodyne scans + groundtruth poses, verify NED->Z-up transform
and Velodyne->body extrinsic, select evenly spaced keyframes, and check map alignment.
"""
import argparse
import json
import os
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


# Official NCLT Velodyne HDL-32E to robot body frame extrinsic calibration
# (x, y, z in meters; roll, pitch, yaw in degrees; body frame is NED Z-down)
NCLT_VEL_TO_BODY = dict(
    x=0.002,
    y=-0.004,
    z=-0.957,
    roll_deg=0.807,
    pitch_deg=0.166,
    yaw_deg=-90.703,
)

# Flip Y and Z to convert NED (X=North, Y=East, Z=Down) -> right-handed Z-up (X=North, Y=West, Z=Up)
F_NED_TO_ZUP = np.diag([1.0, -1.0, -1.0])


def read_nclt_vel_sync(bin_path: str):
    """Read NCLT velodyne_sync/*.bin (<HHHBB, 8 bytes/point). Returns (xyz_m, intensity)."""
    raw = np.fromfile(bin_path, dtype=[
        ("x", "<u2"),
        ("y", "<u2"),
        ("z", "<u2"),
        ("intensity", "u1"),
        ("laser_id", "u1"),
    ])
    if raw.size == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.uint8)
    xyz = np.empty((raw.size, 3), dtype=np.float32)
    xyz[:, 0] = raw["x"] * 0.005 - 100.0
    xyz[:, 1] = raw["y"] * 0.005 - 100.0
    xyz[:, 2] = raw["z"] * 0.005 - 100.0
    return xyz, raw["intensity"]


def make_T_vel_to_body() -> np.ndarray:
    c = NCLT_VEL_TO_BODY
    R = Rotation.from_euler("xyz", [c["roll_deg"], c["pitch_deg"], c["yaw_deg"]], degrees=True).as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = [c["x"], c["y"], c["z"]]
    return T


def load_groundtruth(gt_csv: str):
    """Load NCLT groundtruth.csv (utime, x, y, z, roll, pitch, yaw) dropping NaNs."""
    data = np.loadtxt(gt_csv, delimiter=",", dtype=np.float64)
    valid = np.all(np.isfinite(data), axis=1)
    data = data[valid]
    # Ensure strictly increasing timestamps
    order = np.argsort(data[:, 0])
    data = data[order]
    _, uniq_idx = np.unique(data[:, 0], return_index=True)
    data = data[uniq_idx]
    return data


def interpolate_poses(gt: np.ndarray, timestamps: np.ndarray):
    """Interpolate NCLT NED poses onto scan timestamps using linear + SLERP."""
    gt_t = gt[:, 0]
    gt_xyz = gt[:, 1:4]
    gt_rpy = gt[:, 4:7]

    in_range = (timestamps >= gt_t[0]) & (timestamps <= gt_t[-1])
    ts = timestamps[in_range]

    # Linear interpolation for position
    pos = np.column_stack([
        np.interp(ts, gt_t, gt_xyz[:, 0]),
        np.interp(ts, gt_t, gt_xyz[:, 1]),
        np.interp(ts, gt_t, gt_xyz[:, 2]),
    ])

    # SLERP for rotation (NCLT euler convention: roll-pitch-yaw intrinsic ZYX -> scipy 'xyz' extrinsic)
    gt_rot = Rotation.from_euler("xyz", gt_rpy, degrees=False)
    slerp = Slerp(gt_t, gt_rot)
    rots = slerp(ts)
    return in_range, pos, rots


def ned_pose_to_zup_matrix(pos_ned: np.ndarray, rot_ned: Rotation) -> np.ndarray:
    """Convert body->world_NED SE3 pose to sensor-oriented Z-up world frame."""
    T_body_ned = np.eye(4, dtype=np.float64)
    T_body_ned[:3, :3] = rot_ned.as_matrix()
    T_body_ned[:3, 3] = pos_ned
    return T_body_ned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session_dir", default="./datasets/NCLT/2013-01-10")
    parser.add_argument("--out_dir", default="./outputs")
    parser.add_argument("--kf_dist", type=float, default=1.5, help="Keyframe spacing in meters")
    parser.add_argument("--max_keyframes", type=int, default=650, help="Max keyframes to select")
    parser.add_argument("--min_range", type=float, default=2.2)
    parser.add_argument("--max_range", type=float, default=55.0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    vel_dir = os.path.join(args.session_dir, "velodyne_sync")
    gt_csv = os.path.join(args.session_dir, "groundtruth.csv")

    bin_files = sorted([f for f in os.listdir(vel_dir) if f.endswith(".bin")])
    if not bin_files:
        raise RuntimeError(f"No .bin files found in {vel_dir}")
    timestamps = np.array([float(os.path.splitext(f)[0]) for f in bin_files], dtype=np.float64)
    print(f"Found {len(bin_files)} Velodyne scans in {vel_dir}")

    gt = load_groundtruth(gt_csv)
    print(f"Loaded {len(gt)} valid GT poses (duration {(gt[-1,0]-gt[0,0])/1e6:.1f}s)")

    in_range, pos_ned, rots_ned = interpolate_poses(gt, timestamps)
    valid_files = [f for f, ok in zip(bin_files, in_range) if ok]
    valid_ts = timestamps[in_range]
    print(f"Matched {len(valid_files)} scans to GT timestamp range")

    # Select keyframes spaced by args.kf_dist
    selected_idx = [0]
    last_p = pos_ned[0]
    cum_dist = 0.0
    for i in range(1, len(valid_files)):
        d = float(np.linalg.norm(pos_ned[i] - last_p))
        if d >= args.kf_dist:
            selected_idx.append(i)
            cum_dist += d
            last_p = pos_ned[i]
            if len(selected_idx) >= args.max_keyframes:
                break

    sel = np.array(selected_idx, dtype=np.int64)
    T_v2b = make_T_vel_to_body()

    # Build world Z-up transforms for each selected keyframe:
    # p_world_zup = F @ (T_b2w_ned @ T_v2b @ [p_vel, 1])
    T_vel_to_world_zup = np.zeros((len(sel), 4, 4), dtype=np.float64)
    F4 = np.eye(4, dtype=np.float64)
    F4[:3, :3] = F_NED_TO_ZUP

    for k, idx in enumerate(sel):
        T_b2w = ned_pose_to_zup_matrix(pos_ned[idx], rots_ned[idx])
        T_vel_to_world_zup[k] = F4 @ T_b2w @ T_v2b

    # Shift origin so route starts near (0, 0, ground~0) for numerical precision in WebGL/float32
    origins = T_vel_to_world_zup[:, :3, 3].copy()
    center_xy = origins[:, :2].mean(axis=0)
    z_origin_med = np.median(origins[:, 2])
    # Sensor is ~1.0m above ground in NCLT; shift so ground is near 0m
    shift = np.array([center_xy[0], center_xy[1], z_origin_med - 1.1], dtype=np.float64)
    T_vel_to_world_zup[:, :3, 3] -= shift

    # Sanity check: accumulate 25 evenly spaced keyframes into a 0.25m voxel grid
    check_idx = np.linspace(0, len(sel) - 1, min(25, len(sel)), dtype=int)
    vox_set = []
    ground_zs = []
    for k in check_idx:
        fp = os.path.join(vel_dir, valid_files[sel[k]])
        xyz, _ = read_nclt_vel_sync(fp)
        r = np.linalg.norm(xyz, axis=1)
        mask = (r >= args.min_range) & (r <= args.max_range)
        xyz = xyz[mask]
        T = T_vel_to_world_zup[k]
        pw = xyz @ T[:3, :3].T + T[:3, 3]
        vox_set.append(pw)
        # Points within 10m XY of sensor that are below sensor height -> check ground Z
        dxy = np.linalg.norm(pw[:, :2] - T[:2, 3], axis=1)
        near_low = pw[(dxy < 10.0) & (pw[:, 2] < T[2, 3] - 0.3)]
        if near_low.size > 0:
            ground_zs.append(np.percentile(near_low[:, 2], 15))

    all_pw = np.concatenate(vox_set, axis=0)
    z_p1, z_p5, z_p50, z_p95, z_p99 = np.percentile(all_pw[:, 2], [1, 5, 50, 95, 99])
    g_med = float(np.median(ground_zs)) if ground_zs else 0.0
    g_std = float(np.std(ground_zs)) if ground_zs else 0.0

    # Also compute sensor Z-axis up alignment (should be ~ -1 or +1 depending on Velodyne mounting!)
    z_up_dot = float(np.mean([T_vel_to_world_zup[k, 2, 2] for k in range(len(sel))]))
    print(f"Selected {len(sel)} keyframes | route length: {cum_dist:.1f} m")
    print(f"Velodyne +Z axis dot World +Z: {z_up_dot:.3f} (if ~-1, velodyne points need Z-flip for Utonia local input)")
    print(f"World Z percentiles [1,5,50,95,99]: [{z_p1:.2f}, {z_p5:.2f}, {z_p50:.2f}, {z_p95:.2f}, {z_p99:.2f}] m")
    print(f"Estimated ground Z under sensor: median={g_med:.2f}m, std={g_std:.2f}m")

    # Fine-tune Z shift so ground median is cleanly 0.0m
    T_vel_to_world_zup[:, 2, 3] -= g_med
    shift[2] += g_med

    sel_files = np.array([valid_files[i] for i in sel])
    sel_ts = valid_ts[sel]
    out_npz = os.path.join(args.out_dir, "keyframes.npz")
    np.savez(
        out_npz,
        files=sel_files,
        timestamps=sel_ts,
        T_vel_to_world=T_vel_to_world_zup,
        origin_shift=shift,
        vel_dir=np.array(vel_dir),
        route_length_m=np.array(cum_dist),
        min_range=np.array(args.min_range),
        max_range=np.array(args.max_range),
    )

    meta = {
        "session_dir": args.session_dir,
        "keyframe_count": int(len(sel)),
        "route_length_m": float(cum_dist),
        "vel_z_dot_world_z": z_up_dot,
        "ground_z_std_m": g_std,
        "world_z_p5_p99": [float(z_p5 - g_med), float(z_p99 - g_med)],
        "bounds_xy": [
            float(T_vel_to_world_zup[:, 0, 3].min()),
            float(T_vel_to_world_zup[:, 0, 3].max()),
            float(T_vel_to_world_zup[:, 1, 3].min()),
            float(T_vel_to_world_zup[:, 1, 3].max()),
        ],
    }
    with open(os.path.join(args.out_dir, "trajectory_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {out_npz}")


if __name__ == "__main__":
    main()
