"""
Extract KITTI Odometry sequences 00, 02, 05, 08 directly from the official 84.8 GB
AWS S3 ZIP64 archive (s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip)
using pure-Python HTTP Range requests — downloading ONLY ~160 keyframes per sequence (~0.9 GB total)!
"""
import argparse
import io
import os
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm


S3_BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti"
VELO_URL = f"{S3_BASE}/data_odometry_velodyne.zip"
POSES_URL = f"{S3_BASE}/data_odometry_poses.zip"
CALIB_URL = f"{S3_BASE}/data_odometry_calib.zip"


def download_simple(url: str, dest: str):
    if os.path.isfile(dest) and os.path.getsize(dest) > 1000:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/3"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 18)
            if not chunk:
                break
            f.write(chunk)


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests with a small chunk cache for ZIP64 CD parsing."""
    def __init__(self, url: str, block_size: int = 1024 * 1024):
        self.url = url
        self.pos = 0
        self.block_size = block_size
        self._cache = {}
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=20) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def _fetch_range(self, start: int, end: int) -> bytes:
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.read()
            except Exception as e:
                if attempt == 3:
                    raise RuntimeError(f"Range fetch failed {start}-{end}: {e}")
                time.sleep(0.8 * (attempt + 1))
        return b""

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n)
        out = bytearray()
        cur = self.pos
        while cur < end:
            bi = cur // self.block_size
            if bi not in self._cache:
                b_start = bi * self.block_size
                b_end = min(self.size - 1, b_start + self.block_size - 1)
                self._cache[bi] = self._fetch_range(b_start, b_end)
                if len(self._cache) > 64:
                    self._cache.pop(next(iter(self._cache)))
            blk = self._cache[bi]
            b_off = cur - bi * self.block_size
            take = min(len(blk) - b_off, end - cur)
            if take <= 0:
                break
            out.extend(blk[b_off:b_off + take])
            cur += take
        self.pos = cur
        return bytes(out)


def extract_zip_member_range(url: str, header_offset: int, compress_size: int, compress_type: int, dest: str, retries: int = 4) -> int:
    if os.path.isfile(dest) and os.path.getsize(dest) > 50000:
        return os.path.getsize(dest)
    # Fetch local header (30 bytes + generous 256B for fname/extra) + compressed payload in ONE Range request!
    span_end = header_offset + 30 + 256 + compress_size - 1
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={header_offset}-{span_end}"})
            with urllib.request.urlopen(req, timeout=30) as r:
                buf = r.read()
            if len(buf) < 30 or buf[:4] != b"PK\x03\x04":
                raise RuntimeError("Bad local ZIP header")
            fn_len, ex_len = struct.unpack_from("<HH", buf, 26)
            data_start = 30 + fn_len + ex_len
            comp_bytes = buf[data_start:data_start + compress_size]
            if len(comp_bytes) < compress_size:
                # Rare case where extra field exceeded 256B
                need_start = header_offset + data_start + len(comp_bytes)
                need_end = header_offset + data_start + compress_size - 1
                req2 = urllib.request.Request(url, headers={"Range": f"bytes={need_start}-{need_end}"})
                with urllib.request.urlopen(req2, timeout=30) as r2:
                    comp_bytes += r2.read()
            if compress_type == zipfile.ZIP_STORED:
                raw = comp_bytes
            elif compress_type == zipfile.ZIP_DEFLATED:
                raw = zlib.decompress(comp_bytes, -15)
            else:
                raise RuntimeError(f"Unsupported compression type {compress_type}")
            tmp = dest + ".part"
            with open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, dest)
            return len(raw)
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"Failed {dest}: {e}")
            time.sleep(0.7 * (attempt + 1))
    return 0


def load_kitti_calib_tr(calib_path: str) -> np.ndarray:
    with open(calib_path, "r") as f:
        for line in f:
            if line.startswith("Tr:"):
                vals = np.array([float(x) for x in line.split()[1:]], dtype=np.float64)
                T = np.eye(4, dtype=np.float64)
                T[:3, :4] = vals.reshape(3, 4)
                return T
    raise RuntimeError(f"Tr not found in {calib_path}")


def load_kitti_poses(pose_path: str) -> np.ndarray:
    raw = np.loadtxt(pose_path, dtype=np.float64)
    T = np.zeros((len(raw), 4, 4), dtype=np.float64)
    T[:, 3, 3] = 1.0
    T[:, :3, :4] = raw.reshape(-1, 3, 4)
    return T


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.median(cKDTree(b).query(a, k=1)[0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=["00", "02", "05", "08"])
    parser.add_argument("--kitti_root", default="./datasets/KITTI")
    parser.add_argument("--outputs_root", default="./outputs")
    parser.add_argument("--kf_dist", type=float, default=4.0)
    parser.add_argument("--max_keyframes", type=int, default=160)
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()

    raw_dir = os.path.join(args.kitti_root, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    poses_zip = os.path.join(raw_dir, "data_odometry_poses.zip")
    calib_zip = os.path.join(raw_dir, "data_odometry_calib.zip")

    print("Downloading KITTI poses & calib metadata...")
    download_simple(POSES_URL, poses_zip)
    download_simple(CALIB_URL, calib_zip)
    with zipfile.ZipFile(poses_zip, "r") as zf:
        zf.extractall(args.kitti_root)
    with zipfile.ZipFile(calib_zip, "r") as zf:
        zf.extractall(args.kitti_root)

    print("Reading ZIP64 Central Directory of 84.8 GB data_odometry_velodyne.zip via HTTP Range...")
    t0 = time.time()
    hrf = HttpRangeFile(VELO_URL, block_size=2 * 1024 * 1024)
    zf_remote = zipfile.ZipFile(hrf, "r")
    print(f"Remote ZIP64 index ready ({len(zf_remote.infolist()):,} entries) in {time.time()-t0:.1f}s")

    for seq in args.seqs:
        print(f"\n=== Preparing KITTI Odometry Seq {seq} ===")
        pose_path = os.path.join(args.kitti_root, "dataset", "poses", f"{seq}.txt")
        calib_path = os.path.join(args.kitti_root, "dataset", "sequences", seq, "calib.txt")
        velo_dir = os.path.join(args.kitti_root, "dataset", "sequences", seq, "velodyne")
        out_dir = os.path.join(args.outputs_root, f"kitti_{seq}")
        os.makedirs(velo_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)

        Tr = load_kitti_calib_tr(calib_path)
        Tr_inv = np.linalg.inv(Tr)
        T_cam = load_kitti_poses(pose_path)
        # Convert cam0 trajectory into velo0 Z-up right-handed frame!
        T_all = np.einsum("ij,njk,kl->nil", Tr_inv, T_cam, Tr)

        # Select keyframes spaced by args.kf_dist
        sel_i = [0]
        last_p = T_all[0, :3, 3]
        route_len = 0.0
        for i in range(1, len(T_all)):
            d = float(np.linalg.norm(T_all[i, :3, 3] - last_p))
            if d >= args.kf_dist:
                sel_i.append(i)
                route_len += d
                last_p = T_all[i, :3, 3]
                if len(sel_i) >= args.max_keyframes:
                    break

        print(f"Selected {len(sel_i)} keyframes (frames {sel_i[0]}..{sel_i[-1]}) | route={route_len:.1f} m")

        # Gather remote zip entry offsets
        jobs = []
        for idx in sel_i:
            member = f"dataset/sequences/{seq}/velodyne/{idx:06d}.bin"
            info = zf_remote.getinfo(member)
            dest = os.path.join(velo_dir, f"{idx:06d}.bin")
            jobs.append((idx, info.header_offset, info.compress_size, info.compress_type, dest))

        t1 = time.time()
        total_b = 0
        ok_idx = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(extract_zip_member_range, VELO_URL, off, csz, ctp, dst): idx
                for idx, off, csz, ctp, dst in jobs
            }
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"KITTI-{seq} Range"):
                idx = futs[fut]
                try:
                    total_b += fut.result()
                    ok_idx.append(idx)
                except Exception as e:
                    print(f"  skip frame {idx}: {e}")

        ok_idx.sort()
        dt = time.time() - t1
        print(f"Extracted {len(ok_idx)}/{len(sel_i)} scans ({total_b/1e6:.1f} MB) in {dt:.1f}s ({total_b/1e6/max(dt,0.1):.2f} MB/s)")

        kept_files = [f"{i:06d}.bin" for i in ok_idx]
        T_world = T_all[ok_idx].copy()

        # Center origin near (0,0) and road Z near 0
        origins = T_world[:, :3, 3]
        shift = np.array([origins[:, 0].mean(), origins[:, 1].mean(), np.median(origins[:, 2]) - 1.73], dtype=np.float64)
        T_world[:, :3, 3] -= shift

        gzs = []
        for k in np.linspace(0, len(kept_files) - 1, min(15, len(kept_files)), dtype=int):
            p = np.fromfile(os.path.join(velo_dir, kept_files[k]), dtype=np.float32).reshape(-1, 4)[:, :3]
            r = np.linalg.norm(p, axis=1)
            p = p[(r >= 2.5) & (r <= 45.0)]
            T = T_world[k]
            pw = p @ T[:3, :3].T + T[:3, 3]
            dxy = np.linalg.norm(pw[:, :2] - T[:2, 3], axis=1)
            low = pw[(dxy < 14.0) & (pw[:, 2] < T[2, 3] - 0.8)]
            if len(low) > 50:
                gzs.append(float(np.percentile(low[:, 2], 15)))
        g_med = float(np.median(gzs)) if gzs else 0.0
        T_world[:, 2, 3] -= g_med
        z_dot = float(np.mean(T_world[:, 2, 2]))

        # Chamfer check on 4 pairs
        chams = []
        for k in np.linspace(4, len(kept_files) - 3, 4, dtype=int):
            p0 = np.fromfile(os.path.join(velo_dir, kept_files[k]), dtype=np.float32).reshape(-1, 4)[:, :3]
            p1 = np.fromfile(os.path.join(velo_dir, kept_files[k + 1]), dtype=np.float32).reshape(-1, 4)[:, :3]
            p0 = p0[(np.linalg.norm(p0, axis=1) > 3) & (np.linalg.norm(p0, axis=1) < 40)][::6]
            p1 = p1[(np.linalg.norm(p1, axis=1) > 3) & (np.linalg.norm(p1, axis=1) < 40)][::6]
            chams.append(chamfer(p0 @ T_world[k, :3, :3].T + T_world[k, :3, 3], p1 @ T_world[k + 1, :3, :3].T + T_world[k + 1, :3, 3]))

        print(f"KITTI-{seq} check: Z·Z={z_dot:.4f} | road Z std={np.std(gzs):.2f}m | mean chamfer={np.mean(chams):.4f}m")
        np.savez(
            os.path.join(out_dir, "keyframes.npz"),
            files=np.array(kept_files),
            T_world_lidar=T_world,
            scan_dir=np.array(velo_dir),
            scan_format=np.array("kitti"),
            dataset_id=np.array(f"kitti_{seq}"),
            title=np.array(f"KITTI Odometry Seq {seq} Map"),
            subtitle=np.array(f"KITTI-{seq} (64ch Velodyne HDL-64E + GT Pose)"),
            route_length_m=np.array(route_len),
            min_range=np.array(2.5),
            max_range=np.array(55.0),
            voxel_size=np.array(0.25),
            utonia_scale=np.array(0.2),
            sensor_beams=np.array(64),
        )
        print(f"Saved {os.path.join(out_dir, 'keyframes.npz')}")

    zf_remote.close()


if __name__ == "__main__":
    main()
