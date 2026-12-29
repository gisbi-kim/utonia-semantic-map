"""
Quick smoke test: verify point-transformer-v3 loads Utonia on CUDA,
check VRAM usage, latency, feature finiteness, and non-collapse on 1 real Boreas scan.
"""
import os
import sys
import time
import numpy as np
import torch

os.environ.setdefault("HF_HOME", "./cache/hf")

import point_transformer_v3 as ptv3


def read_boreas_bin(bin_path: str):
    scan = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 6)
    return scan[:, :3].copy(), np.clip(scan[:, 3], 0, 255).astype(np.uint8)


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "utonia"
    max_pts = int(sys.argv[2]) if len(sys.argv) > 2 else 45000
    print(f"torch={torch.__version__}, cuda={torch.version.cuda}, avail={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"GPU VRAM free={free_b/1e9:.2f}GB / total={total_b/1e9:.2f}GB")

    lidar_dir = "./datasets/Boreas/boreas-2021-04-29-15-55/lidar"
    kf_path = "./outputs/keyframes.npz"
    if os.path.isdir(lidar_dir) and any(f.endswith(".bin") for f in os.listdir(lidar_dir)):
        bins = sorted(f for f in os.listdir(lidar_dir) if f.endswith(".bin"))
        sample_file = os.path.join(lidar_dir, bins[min(20, len(bins) - 1)])
        xyz, _ = read_boreas_bin(sample_file)
        if os.path.isfile(kf_path):
            kf = np.load(kf_path, allow_pickle=False)
            files = [str(f) for f in kf["files"]]
            if os.path.basename(sample_file) in files:
                idx_kf = files.index(os.path.basename(sample_file))
                T = kf["T_enu_lidar"][idx_kf]
                xyz = (xyz @ T[:3, :3].T).astype(np.float32)  # gravity-aligned local frame
        r = np.linalg.norm(xyz, axis=1)
        xyz = xyz[(r >= 2.5) & (r <= 55.0)]
        if len(xyz) > max_pts:
            rng = np.random.default_rng(0)
            xyz = xyz[rng.choice(len(xyz), max_pts, replace=False)]
        print(f"Loaded real Boreas scan {os.path.basename(sample_file)}: {len(xyz):,} pts")
    else:
        rng = np.random.default_rng(0)
        xyz = rng.uniform([-35, -35, -2], [35, 35, 16], size=(30000, 3)).astype(np.float32)
        print(f"Using synthetic outdoor cloud: {len(xyz):,} pts")

    t0 = time.time()
    model = ptv3.load(model_name)
    model.eval()
    print(f"Loaded {model_name} in {time.time()-t0:.1f}s")

    zeros = np.zeros_like(xyz, dtype=np.float32)
    with torch.inference_mode():
        t1 = time.time()
        feat = model.embed(xyz, zeros, zeros, scale=0.2, center=False)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_first = time.time() - t1

        t2 = time.time()
        feat = model.embed(xyz, zeros, zeros, scale=0.2, center=False)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_second = time.time() - t2

    f = feat.detach().float().cpu().numpy() if isinstance(feat, torch.Tensor) else np.asarray(feat, dtype=np.float32)
    fn = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8)
    rng = np.random.default_rng(1)
    idx = rng.choice(len(fn), min(1000, len(fn)), replace=False)
    sim = fn[idx] @ fn[idx].T
    off_diag = sim[~np.eye(len(idx), dtype=bool)]

    print(f"feat shape={f.shape}, finite={np.all(np.isfinite(f))}")
    print(f"time first={t_first*1000:.1f}ms, second={t_second*1000:.1f}ms")
    print(f"pairwise cosine sim: mean={off_diag.mean():.3f}, std={off_diag.std():.3f}, p10={np.percentile(off_diag,10):.3f}, p90={np.percentile(off_diag,90):.3f}")
    if torch.cuda.is_available():
        print(f"peak VRAM alloc={torch.cuda.max_memory_allocated()/1e9:.2f}GB | reserved={torch.cuda.max_memory_reserved()/1e9:.2f}GB")


if __name__ == "__main__":
    main()
