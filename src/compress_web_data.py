"""
Compress WebGL point-cloud binaries (map_points.bin) into two progressive gzip streams:
  - map_core.bin.gz  (UPC1): 3D Morton-sorted 5 cm delta xyz + sem/cluster + 6-bit height + 5-bit log intensity (~12% of raw)
  - map_extra.bin.gz (UPE1): 5-bit delta PCA RGB, confidence, shift, exact view count, 5-bit dynamic score (~11% of raw)

Decoded natively in the browser via DecompressionStream('gzip') with zero WASM overhead.
"""
import argparse
import gzip
import json
import math
import os
import struct
import time
import numpy as np

LOG256 = math.log1p(255.0)


def split3(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint64) & 0x1FFFFF
    v = (v | (v << 32)) & 0x1F00000000FFFF
    v = (v | (v << 16)) & 0x1F0000FF0000FF
    v = (v | (v << 8)) & 0x100F00F00F00F00F
    v = (v | (v << 4)) & 0x10C30C30C30C30C3
    v = (v | (v << 2)) & 0x1249249249249249
    return v


def zigzag16(d: np.ndarray) -> np.ndarray:
    d = d.astype(np.int32)
    return (((d << 1) ^ (d >> 31)) & 0xFFFF).astype(np.uint16)


def delta_mod(arr: np.ndarray, mask: int) -> np.ndarray:
    d = np.empty_like(arr)
    d[0] = arr[0]
    d[1:] = (arr[1:].astype(np.int16) - arr[:-1].astype(np.int16)) & mask
    return d


def compress_dataset(ds_dir: str, step_m: float = 0.05, remove_raw: bool = False):
    t0 = time.time()
    manifest_path = os.path.join(ds_dir, "manifest.json")
    raw_path = os.path.join(ds_dir, "map_points.bin")
    with open(manifest_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    with open(raw_path, "rb") as f:
        raw = f.read()

    N = int(m["voxel_count"])
    off = 0
    xyz = np.frombuffer(raw, np.float32, N * 3, off).reshape(N, 3); off += N * 12
    sem = np.frombuffer(raw, np.uint8, N, off); off += N
    clu = np.frombuffer(raw, np.uint8, N, off); off += N
    pca = np.frombuffer(raw, np.uint8, N * 3, off).reshape(N, 3); off += N * 3
    conf = np.frombuffer(raw, np.uint8, N, off); off += N
    shift = np.frombuffer(raw, np.uint8, N, off); off += N
    height = np.frombuffer(raw, np.uint8, N, off); off += N
    inten = np.frombuffer(raw, np.uint8, N, off); off += N
    views = np.frombuffer(raw, np.uint8, N, off); off += N
    dyn = np.frombuffer(raw, np.uint8, N, off) if off + N <= len(raw) else np.zeros(N, dtype=np.uint8)

    bmin = xyz.min(axis=0).astype(np.float32)
    q = np.round((xyz - bmin) / step_m).astype(np.int32)
    morton = split3(q[:, 0]) | (split3(q[:, 1]) << 1) | (split3(q[:, 2]) << 2)
    order = np.argsort(morton, kind="mergesort")

    qs = q[order]
    dq = np.empty_like(qs)
    dq[0] = qs[0]
    dq[1:] = qs[1:] - qs[:-1]

    zx = zigzag16(dq[:, 0])
    zy = zigzag16(dq[:, 1])
    zz = zigzag16(dq[:, 2])

    sem_clu = ((sem[order] & 7) | ((clu[order] & 31) << 3)).astype(np.uint8)
    dh6 = delta_mod((height[order] >> 2).astype(np.uint8), 63)
    i_log5 = np.clip(np.round(np.log1p(inten[order].astype(np.float32)) / LOG256 * 31.0), 0, 31).astype(np.uint8)
    di5 = delta_mod(i_log5, 31)

    core_hdr = struct.pack("<4sIIffffI", b"UPC1", 1, N, step_m, float(bmin[0]), float(bmin[1]), float(bmin[2]), 0)
    core_payload = b"".join([
        core_hdr,
        (zx & 0xFF).astype(np.uint8).tobytes(),
        (zx >> 8).astype(np.uint8).tobytes(),
        (zy & 0xFF).astype(np.uint8).tobytes(),
        (zy >> 8).astype(np.uint8).tobytes(),
        (zz & 0xFF).astype(np.uint8).tobytes(),
        (zz >> 8).astype(np.uint8).tobytes(),
        sem_clu.tobytes(),
        dh6.tobytes(),
        di5.tobytes(),
    ])
    core_gz = gzip.compress(core_payload, compresslevel=9, mtime=0)

    max_views_cap = int(m.get("max_views_cap", 12))
    extra_hdr = struct.pack("<4sIII", b"UPE1", 1, N, max_views_cap)
    pca_o = pca[order]
    extra_payload = b"".join([
        extra_hdr,
        delta_mod((pca_o[:, 0] >> 3).astype(np.uint8), 31).tobytes(),
        delta_mod((pca_o[:, 1] >> 3).astype(np.uint8), 31).tobytes(),
        delta_mod((pca_o[:, 2] >> 3).astype(np.uint8), 31).tobytes(),
        delta_mod((conf[order] >> 3).astype(np.uint8), 31).tobytes(),
        delta_mod((shift[order] >> 3).astype(np.uint8), 31).tobytes(),
        np.clip(np.round(views[order].astype(np.float32) / 255.0 * max_views_cap), 0, max_views_cap).astype(np.uint8).tobytes(),
        (dyn[order] >> 3).astype(np.uint8).tobytes(),
    ])
    extra_gz = gzip.compress(extra_payload, compresslevel=9, mtime=0)

    with open(os.path.join(ds_dir, "map_core.bin.gz"), "wb") as f:
        f.write(core_gz)
    with open(os.path.join(ds_dir, "map_extra.bin.gz"), "wb") as f:
        f.write(extra_gz)
    if remove_raw:
        os.remove(raw_path)

    m["core_bytes"] = len(core_gz)
    m["extra_bytes"] = len(extra_gz)
    m["compressed_format"] = "upc1_gzip_split"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)

    dt = time.time() - t0
    print(
        f"{os.path.basename(ds_dir):20s}: {len(raw)/1e6:5.2f} MB -> core {len(core_gz)/1e6:4.2f} MB "
        f"({len(core_gz)/len(raw)*100:4.1f}%) + extra {len(extra_gz)/1e6:4.2f} MB ({dt:.1f}s)"
    )


def main():
    parser = argparse.ArgumentParser(description="Compress map_points.bin files into progressive .bin.gz streams.")
    parser.add_argument("--data_dir", default="./data", help="Root web data directory")
    parser.add_argument("--step_m", type=float, default=0.05, help="Coordinate quantization step in meters")
    parser.add_argument("--remove_raw", action="store_true", help="Remove raw map_points.bin after compressing")
    args = parser.parse_args()

    for name in sorted(os.listdir(args.data_dir)):
        sub = os.path.join(args.data_dir, name)
        if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "map_points.bin")):
            compress_dataset(sub, step_m=args.step_m, remove_raw=args.remove_raw)


if __name__ == "__main__":
    main()
