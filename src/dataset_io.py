"""
Unified scan loader supporting Boreas, MulRan, PCD (binary/ASCII), and compact NPY (Nx4).
Every loader returns (xyz float32 (N,3), intensity uint8 (N,)).
"""
import os
import numpy as np


def _read_pcd(path: str):
    """Pure-NumPy fast reader for ASCII, binary, and binary_compressed-free .pcd files."""
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError(f"Unexpected EOF in PCD header: {path}")
            s = line.decode("ascii", errors="ignore").strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            key = parts[0].upper()
            header[key] = parts[1:]
            if key == "DATA":
                break
        data_mode = header["DATA"][0].lower()
        fields = [x.lower() for x in header["FIELDS"]]
        sizes = [int(x) for x in header["SIZE"]]
        types = [x.upper() for x in header["TYPE"]]
        counts = [int(x) for x in header.get("COUNT", ["1"] * len(fields))]
        n_pts = int(header["POINTS"][0])

        if n_pts == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.uint8)

        if data_mode == "binary":
            dtype_list = []
            type_map = {
                ("F", 4): "<f4",
                ("F", 8): "<f8",
                ("I", 1): "i1",
                ("I", 2): "<i2",
                ("I", 4): "<i4",
                ("U", 1): "u1",
                ("U", 2): "<u2",
                ("U", 4): "<u4",
            }
            for nm, sz, tp, ct in zip(fields, sizes, types, counts):
                dt = type_map[(tp, sz)]
                if ct == 1:
                    dtype_list.append((nm, dt))
                else:
                    dtype_list.append((nm, dt, (ct,)))
            rec = np.fromfile(f, dtype=np.dtype(dtype_list), count=n_pts)
            xyz = np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(np.float32)
            int_key = next((k for k in ("intensity", "reflectivity", "i") if k in fields), None)
            if int_key is not None:
                raw_i = np.asarray(rec[int_key], dtype=np.float32)
                if raw_i.size > 0 and np.nanmax(raw_i) > 255.0:
                    p99 = max(float(np.nanpercentile(raw_i, 99)), 1.0)
                    inten = np.clip(raw_i / p99 * 255.0, 0, 255).astype(np.uint8)
                else:
                    inten = np.clip(np.nan_to_num(raw_i), 0, 255).astype(np.uint8)
            else:
                inten = np.full((len(xyz),), 128, dtype=np.uint8)
            return xyz, inten

        if data_mode == "ascii":
            arr = np.loadtxt(f, dtype=np.float32, max_rows=n_pts)
            if arr.ndim == 1:
                arr = arr[None, :]
            ix, iy, iz = fields.index("x"), fields.index("y"), fields.index("z")
            xyz = arr[:, [ix, iy, iz]].copy()
            int_key = next((k for k in ("intensity", "reflectivity", "i") if k in fields), None)
            if int_key is not None:
                raw_i = arr[:, fields.index(int_key)]
                p99 = max(float(np.nanpercentile(raw_i, 99)), 1.0) if raw_i.max() > 255.0 else 255.0
                inten = np.clip(raw_i / p99 * 255.0, 0, 255).astype(np.uint8)
            else:
                inten = np.full((len(xyz),), 128, dtype=np.uint8)
            return xyz, inten

        raise NotImplementedError(f"Unsupported PCD DATA mode '{data_mode}' in {path}")


def read_scan(path: str, fmt: str):
    fmt = fmt.lower()
    if fmt == "boreas":
        scan = np.fromfile(path, dtype=np.float32).reshape(-1, 6)
        if scan.size == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.uint8)
        return scan[:, :3].copy(), np.clip(scan[:, 3], 0.0, 255.0).astype(np.uint8)

    if fmt == "kitti":
        scan = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
        if scan.size == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.uint8)
        xyz = scan[:, :3].copy()
        inten = np.clip(np.nan_to_num(scan[:, 3]) * 255.0, 0.0, 255.0).astype(np.uint8)
        return xyz, inten

    if fmt == "mulran":
        scan = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
        if scan.size == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.uint8)
        xyz = scan[:, :3].copy()
        raw_i = np.nan_to_num(scan[:, 3], nan=0.0, posinf=0.0, neginf=0.0)
        # MulRan Ouster reflectivity can exceed 255 or sit in [0, 1] depending on sequence
        mx = float(raw_i.max()) if raw_i.size else 0.0
        if mx <= 1.5 and mx > 0.0:
            inten = np.clip(raw_i * 255.0, 0, 255).astype(np.uint8)
        elif mx > 255.0:
            p99 = max(float(np.percentile(raw_i, 99)), 1.0)
            inten = np.clip(raw_i / p99 * 255.0, 0, 255).astype(np.uint8)
        else:
            inten = np.clip(raw_i, 0, 255).astype(np.uint8)
        return xyz, inten

    if fmt == "pcd":
        return _read_pcd(path)

    if fmt == "npy":
        arr = np.load(path, allow_pickle=False)
        if arr.size == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.uint8)
        xyz = arr[:, :3].astype(np.float32)
        if arr.shape[1] >= 4:
            raw_i = np.nan_to_num(arr[:, 3].astype(np.float32))
            if raw_i.max() > 255.0:
                p99 = max(float(np.percentile(raw_i, 99)), 1.0)
                inten = np.clip(raw_i / p99 * 255.0, 0, 255).astype(np.uint8)
            else:
                inten = np.clip(raw_i, 0, 255).astype(np.uint8)
        else:
            inten = np.full((len(xyz),), 128, dtype=np.uint8)
        return xyz, inten

    raise ValueError(f"Unknown scan format: {fmt}")


def load_keyframes_meta(out_dir: str):
    kf = np.load(os.path.join(out_dir, "keyframes.npz"), allow_pickle=False)
    keys = set(kf.files)
    T_all = kf["T_world_lidar"] if "T_world_lidar" in keys else kf["T_enu_lidar"]
    scan_dir = str(kf["scan_dir"] if "scan_dir" in keys else kf["lidar_dir"])
    scan_fmt = str(kf["scan_format"]) if "scan_format" in keys else "boreas"
    return dict(
        files=kf["files"],
        T_all=T_all,
        scan_dir=scan_dir,
        scan_format=scan_fmt,
        route_length_m=float(kf["route_length_m"]),
        min_range=float(kf["min_range"]),
        max_range=float(kf["max_range"]),
        voxel_size=float(kf["voxel_size"]) if "voxel_size" in keys else 0.25,
        utonia_scale=float(kf["utonia_scale"]) if "utonia_scale" in keys else 0.2,
        title=str(kf["title"]) if "title" in keys else "Boreas Urban Street Semantic Map",
        subtitle=str(kf["subtitle"]) if "subtitle" in keys else "boreas-2021-04-29-15-55 (128-beam Velodyne + Applanix ENU)",
        sensor_beams=int(kf["sensor_beams"]) if "sensor_beams" in keys else 128,
        dataset_id=str(kf["dataset_id"]) if "dataset_id" in keys else "boreas",
    )
