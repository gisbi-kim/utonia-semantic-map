#!/usr/bin/env python3
"""
Prepare APRL Livox Mid-360 datasets (aprl_e5_f2, aprl_mag4d_11) for the Utonia
Multi-View Semantic Map pipeline using RKO-LIO Turbo v1.2 PGO trajectories
(gravity-aligned, loop-closed) + original ROS2 .db3 reflectivity/timestamps
for exact per-point SE(3) motion deskewing and local multi-scan accumulation.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import struct
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp


CUSTOM_PT_DTYPE = np.dtype([
    ("ot", "<u4"),
    ("x", "<f4"),
    ("y", "<f4"),
    ("z", "<f4"),
    ("refl", "u1"),
    ("tag", "u1"),
    ("line", "u1"),
    ("_pad", "u1"),
])


def parse_custom_msg_cdr(raw: bytes):
    """Parse livox_ros_driver2/msg/CustomMsg CDR -> (hdr_ns, xyz f32, inten f32, ts i64)."""
    off = 4
    sec, nsec = struct.unpack_from("<iI", raw, off)
    off += 8
    flen = struct.unpack_from("<I", raw, off)[0]
    off += 4 + flen
    off += (8 - ((off - 4) % 8)) % 8
    timebase, _pnum = struct.unpack_from("<QI", raw, off)
    seq_len = struct.unpack_from("<I", raw, off + 16)[0]
    pts_off = off + 20
    hdr_ns = int(sec) * 1_000_000_000 + int(nsec)
    if seq_len == 0:
        return hdr_ns, np.empty((0, 3), np.float32), np.empty((0,), np.float32), np.empty((0,), np.int64)
    rem = len(raw) - pts_off
    if rem == seq_len * 20 - 1:
        buf = bytes(raw[pts_off:]) + b"\x00"
    elif rem >= seq_len * 20:
        buf = memoryview(raw)[pts_off : pts_off + seq_len * 20]
    else:
        raise RuntimeError(f"Unexpected CustomMsg tail len={rem} for seq_len={seq_len}")
    pts = np.frombuffer(buf, dtype=CUSTOM_PT_DTYPE, count=seq_len)
    xyz = np.column_stack([pts["x"], pts["y"], pts["z"]]).astype(np.float32)
    inten = pts["refl"].astype(np.float32)
    ts = np.int64(timebase) + pts["ot"].astype(np.int64)
    return hdr_ns, xyz, inten, ts


def parse_pc2_cdr(raw: bytes):
    """Pure-Python fast CDR parser for sensor_msgs/msg/PointCloud2 (Livox Mid-360)."""
    off = 4
    sec, nsec = struct.unpack_from("<iI", raw, off)
    off += 8
    flen = struct.unpack_from("<I", raw, off)[0]
    off += 4 + flen
    off += (4 - ((off - 4) % 4)) % 4
    height, width = struct.unpack_from("<II", raw, off)
    off += 8
    n_fields = struct.unpack_from("<I", raw, off)[0]
    off += 4
    fmap = {}
    for _ in range(n_fields):
        off += (4 - ((off - 4) % 4)) % 4
        nlen = struct.unpack_from("<I", raw, off)[0]
        off += 4
        name = raw[off : off + nlen - 1].decode("ascii", errors="ignore")
        off += nlen
        off += (4 - ((off - 4) % 4)) % 4
        f_off = struct.unpack_from("<I", raw, off)[0]
        off += 4
        f_dt = raw[off]
        off += 1
        off += (4 - ((off - 4) % 4)) % 4
        f_cnt = struct.unpack_from("<I", raw, off)[0]
        off += 4
        fmap[name] = (f_off, f_dt, f_cnt)
    # is_bigendian (bool, 1B) + pad to 4 + point_step (u4) + row_step (u4) + data_len (u4)
    off += 1
    off += (4 - ((off - 4) % 4)) % 4
    point_step, row_step, data_len = struct.unpack_from("<III", raw, off)
    off += 12
    data_mv = memoryview(raw)[off : off + data_len]
    hdr_ns = int(sec) * 1_000_000_000 + int(nsec)
    n_raw = int(width * height)
    if n_raw == 0:
        return hdr_ns, np.empty((0, 3), np.float32), np.empty((0,), np.float32), np.empty((0,), np.int64)

    dt_map = {2: "u1", 6: "<u4", 7: "<f4", 8: "<f8"}
    tname = next(k for k in ("timestamp", "t", "time", "offset_time") if k in fmap)
    iname = next((k for k in ("intensity", "reflectivity", "i") if k in fmap), None)
    names = ["x", "y", "z", "t"]
    formats = ["<f4", "<f4", "<f4", dt_map[fmap[tname][1]]]
    offsets = [fmap["x"][0], fmap["y"][0], fmap["z"][0], fmap[tname][0]]
    if iname is not None:
        names.append("i")
        formats.append(dt_map[fmap[iname][1]])
        offsets.append(fmap[iname][0])
    rec_dt = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": point_step})
    pts = np.frombuffer(data_mv, dtype=rec_dt, count=n_raw)
    xyz = np.column_stack([pts["x"], pts["y"], pts["z"]]).astype(np.float32)
    inten = pts["i"].astype(np.float32) if iname is not None else np.full(n_raw, 64.0, np.float32)
    tf = pts["t"].astype(np.float64)
    if tf.size > 0 and np.nanmax(tf) > 1e15:
        ts = tf.astype(np.int64)
    elif tf.size > 0 and np.nanmax(tf) > 1e6:
        ts = np.int64(hdr_ns) + tf.astype(np.int64)
    else:
        ts = np.int64(hdr_ns) + (tf * 1e9).astype(np.int64)
    bad_t = ts <= 0
    if np.any(bad_t):
        ts = np.where(bad_t, hdr_ns, ts)
    return hdr_ns, xyz, inten, ts


def build_pose_interpolator(t_s: np.ndarray, T_world: np.ndarray):
    pos = T_world[:, :3, 3]
    rots = Rotation.from_matrix(T_world[:, :3, :3])
    slerp = Slerp(t_s, rots)
    t_lo, t_hi = float(t_s[0]), float(t_s[-1])

    def interp(q_s: np.ndarray) -> np.ndarray:
        qc = np.clip(q_s, t_lo, t_hi)
        out = np.zeros((len(qc), 4, 4), dtype=np.float64)
        out[:, 3, 3] = 1.0
        out[:, :3, :3] = slerp(qc).as_matrix()
        out[:, 0, 3] = np.interp(qc, t_s, pos[:, 0])
        out[:, 1, 3] = np.interp(qc, t_s, pos[:, 1])
        out[:, 2, 3] = np.interp(qc, t_s, pos[:, 2])
        return out

    return interp


def deskew_to_frame(xyz: np.ndarray, ts_ns: np.ndarray, t0_ns: int, interp_fn, T_ref_inv: np.ndarray, n_bins: int = 20):
    """Per-point SE(3) deskewing (quantized to 20 time bins per 100ms scan -> <5ms bin accuracy) into T_ref."""
    if len(xyz) == 0:
        return xyz
    t_s = (ts_ns - t0_ns).astype(np.float64) * 1e-9
    tmin, tmax = float(t_s.min()), float(t_s.max())
    if tmax - tmin < 1e-4:
        T_s = interp_fn(np.array([0.5 * (tmin + tmax)]))[0]
        dT = T_ref_inv @ T_s
        return (xyz.astype(np.float64) @ dT[:3, :3].T + dT[:3, 3]).astype(np.float32)

    edges = np.linspace(tmin, tmax, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    T_bins = interp_fn(centers)
    dT = np.einsum("ij,njk->nik", T_ref_inv, T_bins)  # (B, 4, 4)
    bid = np.clip(np.searchsorted(edges[1:], t_s, side="left"), 0, n_bins - 1)
    R_p = dT[bid, :3, :3]
    t_p = dT[bid, :3, 3]
    out = np.einsum("nij,nj->ni", R_p, xyz.astype(np.float64)) + t_p
    return out.astype(np.float32)


def prepare_sequence(
    dataset_id: str,
    db3_path: str,
    traj_json_path: str,
    work_root: str,
    title: str,
    subtitle: str,
    kf_dist: float,
    max_keyframes: int,
    merge_half: int,
    min_range: float,
    max_range: float,
    voxel_size: float,
    utonia_scale: float,
    sensor_beams: int = 64,
):
    t_start = time.time()
    out_dir = os.path.join(work_root, "outputs", dataset_id)
    scan_dir = os.path.join(work_root, "scans", dataset_id)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(scan_dir, exist_ok=True)

    # 1. Load RKO-LIO Turbo v1.2 PGO trajectory: [t_sec, x, y, z, qx, qy, qz, qw]
    traj = np.array(json.loads(Path(traj_json_path).read_text()), dtype=np.float64)
    # Deduplicate / ensure strictly increasing timestamps for Slerp
    order = np.argsort(traj[:, 0])
    traj = traj[order]
    _, uniq = np.unique(traj[:, 0], return_index=True)
    traj = traj[uniq]
    t_traj = traj[:, 0]
    T_all = np.zeros((len(traj), 4, 4), dtype=np.float64)
    T_all[:, 3, 3] = 1.0
    T_all[:, :3, 3] = traj[:, 1:4]
    T_all[:, :3, :3] = Rotation.from_quat(traj[:, 4:8]).as_matrix()

    route_total = float(np.sum(np.linalg.norm(np.diff(T_all[:, :3, 3], axis=0), axis=1)))
    print(f"\n[{dataset_id}] Loaded {len(T_all)} PGO poses | route={route_total:.1f}m | t=[{t_traj[0]:.3f}, {t_traj[-1]:.3f}]s")

    # 2. Select keyframes spaced by kf_dist
    sel_idx = [merge_half]
    last_p = T_all[merge_half, :3, 3]
    for i in range(merge_half + 1, len(T_all) - merge_half):
        d = float(np.linalg.norm(T_all[i, :3, 3] - last_p))
        if d >= kf_dist:
            sel_idx.append(i)
            last_p = T_all[i, :3, 3]
    if len(sel_idx) > max_keyframes:
        pick = np.linspace(0, len(sel_idx) - 1, max_keyframes, dtype=int)
        sel_idx = [sel_idx[j] for j in pick]
    sel_idx = np.array(sel_idx, dtype=np.int32)
    route_len = float(np.sum(np.linalg.norm(np.diff(T_all[sel_idx, :3, 3], axis=0), axis=1)))
    print(f"  Selected {len(sel_idx)} keyframes (spacing>={kf_dist}m, merge_half={merge_half}) | kf route={route_len:.1f}m")

    # Determine which scan indices we need to read from .db3
    needed_scans = set()
    for si in sel_idx:
        for dj in range(-merge_half, merge_half + 1):
            j = int(si) + dj
            if 0 <= j < len(T_all):
                needed_scans.add(j)
    print(f"  Will extract {len(needed_scans)} scans out of {len(T_all)} from {db3_path}...")

    # 3. Read needed scans directly from SQLite3 .db3 (read-only)
    con = sqlite3.connect(f"file:{db3_path}?mode=ro", uri=True)
    row = con.execute("SELECT id, type FROM topics WHERE name='/livox/lidar'").fetchone()
    if row is None:
        raise RuntimeError(f"/livox/lidar not found in {db3_path}")
    lidar_tid, lidar_type = row
    print(f"  Topic /livox/lidar: id={lidar_tid}, type={lidar_type}")

    # Grab rowids in timestamp order so we only fetch BLOBs for needed scan indices!
    msg_rows = con.execute(
        "SELECT id FROM messages WHERE topic_id=? ORDER BY timestamp ASC", (lidar_tid,)
    ).fetchall()
    msg_ids = [r[0] for r in msg_rows]
    print(f"  DB3 lidar messages: {len(msg_ids)} (traj len={len(T_all)})")

    # Grab first scan header to anchor t0_ns to t_traj[0]
    def load_msg_by_scan_idx(scan_i: int):
        raw = con.execute("SELECT data FROM messages WHERE id=?", (msg_ids[scan_i],)).fetchone()[0]
        if lidar_type == "livox_ros_driver2/msg/CustomMsg":
            return parse_custom_msg_cdr(raw)
        return parse_pc2_cdr(raw)

    hdr0_ns, _, _, ts0 = load_msg_by_scan_idx(0)
    # Check whether t_traj is absolute epoch seconds or relative-to-start seconds
    if t_traj[0] > 1e9:
        t0_ns = 0
        t_traj_rel = t_traj
    else:
        # Compare t_traj[0] with scan 0 duration
        t0_ns = int(hdr0_ns) - int(round(t_traj[0] * 1e9))
        t_traj_rel = t_traj

    # Verify timestamp match on scan 100
    hdr100, _, _, ts100 = load_msg_by_scan_idx(min(100, len(msg_ids) - 1))
    dt_check = (hdr100 - t0_ns) * 1e-9 - t_traj_rel[min(100, len(t_traj_rel) - 1)]
    print(f"  Timestamp sync check @ scan 100: dt={dt_check*1000:.2f} ms (t_traj[0]={t_traj[0]:.3f}s)")

    # Center world poses: XY centered at trajectory mean, Z shifted so ground near z=0
    T_all_c = T_all.copy()
    origins = T_all_c[sel_idx, :3, 3]
    shift_xy = np.array([origins[:, 0].mean(), origins[:, 1].mean(), 0.0], dtype=np.float64)
    T_all_c[:, :3, 3] -= shift_xy

    interp_fn = build_pose_interpolator(t_traj_rel, T_all_c)

    # Cache parsed scans while sweeping keyframes chronologically
    scan_cache = {}
    min_r2 = min_range * min_range
    max_r2 = (max_range + 20.0) ** 2  # keep slightly beyond max_range for 02b free-space raycasting

    def get_scan_filtered(j: int):
        if j not in scan_cache:
            hdr_ns, xyz, inten, ts = load_msg_by_scan_idx(j)
            r2 = np.sum(xyz * xyz, axis=1)
            m = np.isfinite(r2) & (r2 >= min_r2) & (r2 <= max_r2)
            xyz, inten, ts = xyz[m], inten[m], ts[m]
            t_lo = hdr_ns - 50_000_000
            t_hi = hdr_ns + 200_000_000
            ts = np.clip(ts, t_lo, t_hi)
            scan_cache[j] = (hdr_ns, xyz, inten, ts)
        return scan_cache[j]

    # Measure ground Z from 12 sample keyframes so world ground sits near z=0
    gzs = []
    for si in sel_idx[np.linspace(0, len(sel_idx) - 1, min(12, len(sel_idx)), dtype=int)]:
        _, xyz, _, _ = get_scan_filtered(int(si))
        T = T_all_c[int(si)]
        pw = xyz @ T[:3, :3].T + T[:3, 3]
        dxy = np.linalg.norm(pw[:, :2] - T[:2, 3], axis=1)
        near = pw[dxy < 10.0]
        if len(near) > 50:
            gzs.append(float(np.percentile(near[:, 2], 5)))
    g_med = float(np.median(gzs)) if gzs else 0.0
    T_all_c[:, 2, 3] -= g_med
    interp_fn = build_pose_interpolator(t_traj_rel, T_all_c)

    # Export deskewed merged keyframes as (N, 4) float32 .npy
    files = []
    pt_counts = []
    inten_samples = []
    T_kf = T_all_c[sel_idx].copy()

    for k_i, si in enumerate(sel_idx):
        si = int(si)
        T_ref = T_all_c[si]
        T_ref_inv = np.eye(4, dtype=np.float64)
        T_ref_inv[:3, :3] = T_ref[:3, :3].T
        T_ref_inv[:3, 3] = -T_ref[:3, :3].T @ T_ref[:3, 3]

        xyz_parts = []
        int_parts = []
        for j in range(si - merge_half, si + merge_half + 1):
            _, xyz_j, int_j, ts_j = get_scan_filtered(j)
            if len(xyz_j) == 0:
                continue
            xyz_d = deskew_to_frame(xyz_j, ts_j, t0_ns, interp_fn, T_ref_inv, n_bins=20)
            xyz_parts.append(xyz_d)
            int_parts.append(int_j)

        # Evict old scans from cache
        for old_j in list(scan_cache.keys()):
            if old_j < si - merge_half:
                del scan_cache[old_j]

        xyz_m = np.concatenate(xyz_parts, axis=0) if xyz_parts else np.zeros((0, 3), np.float32)
        int_m = np.concatenate(int_parts, axis=0) if int_parts else np.zeros((0,), np.float32)
        # Scale reflectivity cleanly to [0, 255] (Livox Mid-360 reflectivity is 0..255, typical 1..150)
        int_m = np.clip(int_m, 0.0, 255.0).astype(np.float32)
        arr = np.column_stack([xyz_m, int_m]).astype(np.float32)
        fname = f"kf_{k_i:04d}.npy"
        np.save(os.path.join(scan_dir, fname), arr)
        files.append(fname)
        pt_counts.append(len(arr))
        if k_i % 20 == 0 and len(int_m) > 0:
            inten_samples.append(int_m)

    con.close()

    # Check consecutive Chamfer alignment across 5 pairs
    chams = []
    for k in np.linspace(5, len(files) - 3, min(5, len(files) - 3), dtype=int):
        a0 = np.load(os.path.join(scan_dir, files[k]))[:, :3]
        a1 = np.load(os.path.join(scan_dir, files[k + 1]))[:, :3]
        a0 = a0[::4]
        a1 = a1[::4]
        w0 = a0 @ T_kf[k, :3, :3].T + T_kf[k, :3, 3]
        w1 = a1 @ T_kf[k + 1, :3, :3].T + T_kf[k + 1, :3, 3]
        chams.append(float(np.median(cKDTree(w1).query(w0, k=1)[0])))

    z_dot = float(np.mean(T_kf[:, 2, 2]))
    all_i = np.concatenate(inten_samples) if inten_samples else np.array([0.0])
    print(
        f"  Exported {len(files)} keyframes | pts/kf med={int(np.median(pt_counts)):,} | "
        f"inten p50/p99={np.median(all_i):.1f}/{np.percentile(all_i,99):.1f} | "
        f"Z·Z={z_dot:.4f} | mean chamfer={np.mean(chams):.4f}m | {time.time()-t_start:.1f}s"
    )

    np.savez(
        os.path.join(out_dir, "keyframes.npz"),
        files=np.array(files),
        T_world_lidar=T_kf,
        scan_dir=np.array(scan_dir),
        scan_format=np.array("npy"),
        dataset_id=np.array(dataset_id),
        title=np.array(title),
        subtitle=np.array(subtitle),
        route_length_m=np.array(route_len),
        min_range=np.array(min_range),
        max_range=np.array(max_range),
        voxel_size=np.array(voxel_size),
        utonia_scale=np.array(utonia_scale),
        sensor_beams=np.array(sensor_beams),
    )
    print(f"  Saved {os.path.join(out_dir, 'keyframes.npz')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_root", default="/root/utonia_aprl_work")
    ap.add_argument("--seqs", nargs="+", default=["aprl_e5_f2", "aprl_mag4d_11"])
    args = ap.parse_args()

    if "aprl_e5_f2" in args.seqs:
        prepare_sequence(
            dataset_id="aprl_e5_f2",
            db3_path="/mnt/g/APRL_Livox/bksuh_bag/E5_F2/E5_F2_0.db3",
            traj_json_path="/root/v12_eval/aprl_e5_f2__v12.traj.json",
            work_root=args.work_root,
            title="APRL E5_F2 Quadruped Semantic Map",
            subtitle="DGIST E5 Floor 2 (Unitree Go2 · Livox Mid-360 + RKO-LIO Turbo PGO)",
            kf_dist=1.0,
            max_keyframes=220,
            merge_half=1,      # 3 scans (0.3s) -> ~45k pts/kf
            min_range=0.6,
            max_range=35.0,
            voxel_size=0.14,
            utonia_scale=0.25,
            sensor_beams=64,
        )

    if "aprl_mag4d_11" in args.seqs:
        prepare_sequence(
            dataset_id="aprl_mag4d_11",
            db3_path="/mnt/g/APRL_Livox/mag4d-slam-dataset-release/bags/11/test11_0213_0.db3",
            traj_json_path="/root/v12_eval/aprl_mag4d_11__v12.traj.json",
            work_root=args.work_root,
            title="APRL Mag4D Seq 11 Semantic Map",
            subtitle="DGIST Campus Mag4D-11 (23m26s · Livox Mid-360 + RKO-LIO Turbo PGO)",
            kf_dist=5.0,
            max_keyframes=300,
            merge_half=2,      # 5 scans (0.5s) -> ~45k pts/kf
            min_range=1.0,
            max_range=55.0,
            voxel_size=0.25,
            utonia_scale=0.20,
            sensor_beams=64,
        )


if __name__ == "__main__":
    main()
