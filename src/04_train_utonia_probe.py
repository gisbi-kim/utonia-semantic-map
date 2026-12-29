"""
Step 4: Train ONE lightweight Universal Utonia Linear Probe (W in R^{7x1386}, b in R^7)
on SemanticKITTI train sequences (00, 02, 05) using frozen Utonia features, strictly
holding out KITTI-08 as official unseen validation, and benchmark:
  - Baseline v1: Current Auto-Calibrated Geom + K=20 K-Means
  - Ours-Naive : Naive Mean + Universal Linear Probe (closed-form 64D -> 1386D)
  - Ours-IRLS  : Spherical IRLS + Bilateral + Universal Linear Probe
  - Ours-SFDA  : Ours-IRLS + 1-step Confidence-Weighted Prototype Adaptation
"""
import importlib
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_io import load_keyframes_meta, read_scan
from prep_kitti import HttpRangeFile, extract_zip_member_range
from utonia_probe import (
    CLASS_NAMES,
    PROBE_CLASS_IDS,
    adapt_probe_sfda,
    decode_semkitti_labels,
    l2_normalize,
    predict_probe_from_64d,
)

s3 = importlib.import_module("03_auto_segment")

LABELS_URL = "http://semantic-kitti.org/assets/data_odometry_labels.zip"
KITTI_ROOT = "./datasets/KITTI"
OUTPUTS_ROOT = "./outputs"
WEB_DATA_ROOT = "./data"
TRAIN_SEQS = ["00", "02", "05"]
VAL_SEQ = "08"


def download_kitti_labels(seqs: list[str], workers: int = 16):
    print("Opening remote SemanticKITTI labels ZIP via HTTP Range...")
    t0 = time.time()
    hrf = HttpRangeFile(LABELS_URL, block_size=2 * 1024 * 1024)
    zf = zipfile.ZipFile(hrf, "r")
    print(f"Remote labels index ready ({len(zf.infolist()):,} entries) in {time.time()-t0:.1f}s")

    jobs = []
    for seq in seqs:
        kf_meta = load_keyframes_meta(os.path.join(OUTPUTS_ROOT, f"kitti_{seq}"))
        label_dir = os.path.join(KITTI_ROOT, "dataset", "sequences", seq, "labels")
        os.makedirs(label_dir, exist_ok=True)
        for fn in kf_meta["files"]:
            stem = os.path.splitext(str(fn))[0]
            dest = os.path.join(label_dir, f"{stem}.label")
            if os.path.isfile(dest) and os.path.getsize(dest) > 10000:
                continue
            member = f"dataset/sequences/{seq}/labels/{stem}.label"
            info = zf.getinfo(member)
            jobs.append((member, info.header_offset, info.compress_size, info.compress_type, dest))

    if not jobs:
        print("All required SemanticKITTI .label files are already downloaded.")
        zf.close()
        return

    print(f"Downloading {len(jobs)} .label files via HTTP Range ({workers} workers)...")
    t1 = time.time()
    total_b = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(extract_zip_member_range, LABELS_URL, off, csz, ctp, dst): mem
            for mem, off, csz, ctp, dst in jobs
        }
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Labels Range"):
            total_b += fut.result()
    zf.close()
    dt = time.time() - t1
    print(f"Downloaded {len(jobs)} labels ({total_b/1e6:.1f} MB) in {dt:.1f}s")


def extract_train_features(scans_per_seq: int = 50, max_pts_per_scan: int = 45000, keep_per_scan: int = 4500):
    os.environ.setdefault("HF_HOME", "./cache/hf")
    import point_transformer_v3 as ptv3

    print("Loading frozen Utonia backbone on GPU...")
    model = ptv3.load("utonia")
    model.eval()
    rng = np.random.default_rng(42)

    X_list = []
    y_list = []
    for seq in TRAIN_SEQS:
        out_dir = os.path.join(OUTPUTS_ROOT, f"kitti_{seq}")
        kf_meta = load_keyframes_meta(out_dir)
        files = kf_meta["files"]
        T_all = kf_meta["T_all"]
        scan_dir = kf_meta["scan_dir"]
        label_dir = os.path.join(KITTI_ROOT, "dataset", "sequences", seq, "labels")
        sel = np.linspace(0, len(files) - 1, min(scans_per_seq, len(files)), dtype=int)

        for k in tqdm(sel, desc=f"Extract train kitti_{seq}"):
            fn = str(files[int(k)])
            stem = os.path.splitext(fn)[0]
            xyz, _ = read_scan(os.path.join(scan_dir, fn), "kitti")
            _, y_dense, _ = decode_semkitti_labels(os.path.join(label_dir, f"{stem}.label"))
            if len(xyz) != len(y_dense):
                raise RuntimeError(f"Point/label length mismatch in {seq}/{stem}: {len(xyz)} vs {len(y_dense)}")

            r = np.linalg.norm(xyz, axis=1)
            mask = np.isfinite(r) & (r >= 2.5) & (r <= 55.0)
            xyz, y_dense = xyz[mask], y_dense[mask]

            if len(xyz) > max_pts_per_scan:
                idx = rng.choice(len(xyz), max_pts_per_scan, replace=False)
                xyz, y_dense = xyz[idx], y_dense[idx]

            T = T_all[int(k)]
            p_world = xyz @ T[:3, :3].T + T[:3, 3]
            p_local = (p_world - T[:3, 3]).astype(np.float32)
            h_mask = (p_local[:, 2] >= -15.0) & (p_local[:, 2] <= 45.0)
            p_local, y_dense = p_local[h_mask], y_dense[h_mask]

            zeros = np.zeros_like(p_local, dtype=np.float32)
            with torch.inference_mode():
                feat = model.embed(p_local, zeros, zeros, scale=0.2, center=False)
            feat_np = feat.detach().float().cpu().numpy() if isinstance(feat, torch.Tensor) else np.asarray(feat, np.float32)

            valid = y_dense >= 0
            feat_v = l2_normalize(feat_np[valid])
            y_v = y_dense[valid]

            if len(y_v) > keep_per_scan:
                # Mildly preserve rare classes (poles=4, fence/struct=6, vehicles=5) while sampling fast
                rare = np.flatnonzero(np.isin(y_v, [4, 5, 6]))
                common = np.flatnonzero(~np.isin(y_v, [4, 5, 6]))
                take_rare = rng.choice(rare, min(len(rare), int(keep_per_scan * 0.45)), replace=False) if len(rare) else np.empty(0, int)
                need_common = keep_per_scan - len(take_rare)
                take_common = rng.choice(common, min(len(common), need_common), replace=False) if len(common) and need_common > 0 else np.empty(0, int)
                pick = np.concatenate([take_rare, take_common])
                feat_v, y_v = feat_v[pick], y_v[pick]

            X_list.append(feat_v.astype(np.float16))
            y_list.append(y_v.astype(np.int64))

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    print(f"Collected training set: X={X.shape} ({X.nbytes/1e9:.2f} GB float16)")
    counts = np.bincount(y, minlength=len(PROBE_CLASS_IDS))
    for idx_c, cid in enumerate(PROBE_CLASS_IDS.tolist()):
        print(f"  probe[{idx_c}] -> class {cid} ({CLASS_NAMES[cid]:20s}): {counts[idx_c]:8,d} ({counts[idx_c]/len(y)*100:5.1f}%)")
    return X, y, counts


def train_linear_probe(X_np: np.ndarray, y_np: np.ndarray, counts: np.ndarray, epochs: int = 60, batch_size: int = 32768):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTraining Universal Linear Probe (1386D -> {len(PROBE_CLASS_IDS)}) on {device}...")

    total = float(counts.sum())
    w_c = (total / (len(PROBE_CLASS_IDS) * np.maximum(counts.astype(np.float64), 1.0))) ** 0.30
    w_c = (w_c / w_c.mean()).astype(np.float32)
    print("Class weights:", {int(PROBE_CLASS_IDS[i]): round(float(w_c[i]), 3) for i in range(len(PROBE_CLASS_IDS))})

    head = nn.Linear(X_np.shape[1], len(PROBE_CLASS_IDS)).to(device)
    nn.init.normal_(head.weight, std=0.02)
    nn.init.zeros_(head.bias)

    opt = torch.optim.AdamW(head.parameters(), lr=3e-2, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w_c, device=device))

    N = len(y_np)
    rng = np.random.default_rng(42)
    t0 = time.time()
    for ep in range(epochs):
        perm = rng.permutation(N)
        loss_sum = 0.0
        n_batches = 0
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            xb = torch.from_numpy(X_np[idx].astype(np.float32)).to(device)
            yb = torch.from_numpy(y_np[idx]).to(device)

            # PCA-reconstruction residual robustness augmentation on 50% of batch
            half = xb.shape[0] // 2
            if half > 0:
                noisy = xb[:half] + 0.04 * torch.randn_like(xb[:half])
                xb[:half] = noisy / noisy.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            opt.zero_grad(set_to_none=True)
            loss = crit(head(xb), yb)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
            n_batches += 1
        sched.step()
        if (ep + 1) in (1, 10, 20, 40, epochs):
            print(f"  epoch {ep+1:2d}/{epochs} | loss={loss_sum/max(n_batches,1):.4f} | elapsed={time.time()-t0:.1f}s")

    W = head.weight.detach().float().cpu().numpy()
    b = head.bias.detach().float().cpu().numpy()
    out_path = os.path.join(OUTPUTS_ROOT, "universal_linear_probe.npz")
    np.savez(
        out_path,
        W=W,
        b=b,
        class_ids=PROBE_CLASS_IDS,
        train_seqs=np.array(TRAIN_SEQS),
        class_weights=w_c,
    )
    print(f"Saved Universal Linear Probe to {out_path} ({os.path.getsize(out_path)/1e3:.1f} KB)")
    return W, b


def build_val_voxel_gt(val_xyz: np.ndarray):
    out_dir = os.path.join(OUTPUTS_ROOT, f"kitti_{VAL_SEQ}")
    kf_meta = load_keyframes_meta(out_dir)
    files = kf_meta["files"]
    T_all = kf_meta["T_all"]
    scan_dir = kf_meta["scan_dir"]
    label_dir = os.path.join(KITTI_ROOT, "dataset", "sequences", VAL_SEQ, "labels")

    print(f"\nBuilding voxel-level Ground Truth for unseen kitti_{VAL_SEQ} ({len(files)} keyframes)...")
    tree = cKDTree(val_xyz)
    votes = np.zeros((len(val_xyz), len(PROBE_CLASS_IDS)), dtype=np.uint16)
    mov_votes = np.zeros(len(val_xyz), dtype=np.uint16)
    tot_votes = np.zeros(len(val_xyz), dtype=np.uint16)

    for k in tqdm(range(len(files)), desc=f"GT votes kitti_{VAL_SEQ}"):
        fn = str(files[k])
        stem = os.path.splitext(fn)[0]
        xyz, _ = read_scan(os.path.join(scan_dir, fn), "kitti")
        _, y_dense, is_mov = decode_semkitti_labels(os.path.join(label_dir, f"{stem}.label"))
        r = np.linalg.norm(xyz, axis=1)
        mask = np.isfinite(r) & (r >= 2.5) & (r <= 55.0)
        xyz, y_dense, is_mov = xyz[mask], y_dense[mask], is_mov[mask]
        T = T_all[k]
        p_world = xyz @ T[:3, :3].T + T[:3, 3]
        dist, nn = tree.query(p_world, k=1, workers=-1)
        ok = dist <= 0.25
        nn = nn[ok]
        y_ok = y_dense[ok]
        mov_ok = is_mov[ok]
        np.add.at(tot_votes, nn, 1)
        if np.any(mov_ok):
            np.add.at(mov_votes, nn[mov_ok], 1)
        stat_ok = y_ok >= 0
        if np.any(stat_ok):
            np.add.at(votes, (nn[stat_ok], y_ok[stat_ok]), 1)

    has_static = votes.sum(axis=1) > 0
    gt_class = np.full(len(val_xyz), -1, dtype=np.int16)
    gt_class[has_static] = PROBE_CLASS_IDS[np.argmax(votes[has_static], axis=1)]
    gt_moving = (mov_votes > 0) & (mov_votes >= votes.sum(axis=1))
    print(f"GT coverage: {int(has_static.sum()):,}/{len(val_xyz):,} static voxels ({has_static.mean()*100:.1f}%) | gt_moving={int(gt_moving.sum()):,}")
    return gt_class, gt_moving


def eval_miou(pred_sem: np.ndarray, gt_class: np.ndarray, gt_moving: np.ndarray, name: str) -> dict:
    # Evaluate on static GT voxels (exclude GT moving so static head comparison is pure)
    valid = (gt_class >= 0) & (~gt_moving)
    p = pred_sem[valid]
    g = gt_class[valid]
    # Note: ignore predicted class 6 (moving) if evaluating Baseline v1 map_points, or map it as wrong?
    # Actually keeping class 6 as false-negative for static GT penalizes moving false positives honestly!
    ious = {}
    accs = []
    for cid in PROBE_CLASS_IDS.tolist():
        gm = g == cid
        pm = p == cid
        inter = int((gm & pm).sum())
        union = int((gm | pm).sum())
        iou = (inter / union) if union > 0 else 0.0
        ious[str(cid)] = round(iou * 100.0, 2)
    oa = float((p == g).mean() * 100.0)
    miou = float(np.mean([ious[str(c)] for c in PROBE_CLASS_IDS.tolist()]))
    print(f"\n[{name}] mIoU={miou:.2f}% | OA={oa:.2f}%")
    for cid in PROBE_CLASS_IDS.tolist():
        print(f"  [{cid}] {CLASS_NAMES[cid]:20s}: IoU={ious[str(cid)]:5.2f}%")
    return {"name": name, "miou": round(miou, 2), "oa": round(oa, 2), "ious": ious}


def main():
    download_kitti_labels(TRAIN_SEQS + [VAL_SEQ])

    # Load Baseline v1 predictions BEFORE anything overwrites web/data/kitti_08!
    val_dir = os.path.join(OUTPUTS_ROOT, f"kitti_{VAL_SEQ}")
    fused = np.load(os.path.join(val_dir, "fused_map.npz"), allow_pickle=False)
    pca_m = np.load(os.path.join(val_dir, "pca_model.npz"), allow_pickle=False)
    val_xyz = fused["xyz"].astype(np.float32)
    feat_fused = fused["feat_fused"].astype(np.float32)
    feat_naive = l2_normalize(fused["feat_naive"].astype(np.float32))
    conf = fused["confidence"].astype(np.float32)
    pca_mean = pca_m["mean"].astype(np.float32)
    pca_comp = pca_m["components"].astype(np.float32)
    pca_var = float(fused["pca_explained_var"]) if "pca_explained_var" in fused.files else float(pca_m["explained_variance_ratio"].sum())

    # Map Baseline v1 web/data/kitti_08/map_points.bin onto val_xyz
    base_manifest = json.load(open(os.path.join(WEB_DATA_ROOT, f"kitti_{VAL_SEQ}", "manifest.json")))
    nw = base_manifest["voxel_count"]
    raw_bin = open(os.path.join(WEB_DATA_ROOT, f"kitti_{VAL_SEQ}", "map_points.bin"), "rb").read()
    b_xyz = np.frombuffer(raw_bin, dtype=np.float32, count=nw * 3).reshape(nw, 3)
    b_sem = np.frombuffer(raw_bin, dtype=np.uint8, count=nw, offset=nw * 12)
    gt_class, gt_moving = build_val_voxel_gt(val_xyz)

    b_tree = cKDTree(b_xyz)
    b_dist, b_nn = b_tree.query(val_xyz, k=1, workers=-1)
    base_pred = np.full(len(val_xyz), 7, dtype=np.uint8)
    ok_b = b_dist <= 0.15
    base_pred[ok_b] = b_sem[b_nn[ok_b]]

    # Train Universal Linear Probe on KITTI 00, 02, 05 ONLY
    X_tr, y_tr, counts = extract_train_features(scans_per_seq=50, max_pts_per_scan=45000, keep_per_scan=4500)
    W, b = train_linear_probe(X_tr, y_tr, counts, epochs=60, batch_size=32768)

    # Bilateral smooth on fused features (matching 03_auto_segment.py)
    print("\nComputing bilateral-smoothed features on kitti_08...")
    tree = cKDTree(val_xyz)
    dists, knn_idx = tree.query(val_xyz, k=16, workers=-1)
    d5_med = float(np.median(dists[:, 5]))
    sigma_bi = float(np.clip(1.45 * d5_med, 1.8 * 0.25, 3.5 * 0.25))
    feat_smooth = s3.bilateral_smooth(feat_fused, val_xyz, knn_idx, conf, sigma_s=sigma_bi)

    # Evaluate all 4 methods on unseen KITTI-08 Validation!
    logits_naive = predict_probe_from_64d(feat_naive, pca_mean, pca_comp, pca_var, W, b)
    pred_naive = PROBE_CLASS_IDS[np.argmax(logits_naive, axis=1)]

    logits_irls = predict_probe_from_64d(feat_smooth, pca_mean, pca_comp, pca_var, W, b)
    pred_irls = PROBE_CLASS_IDS[np.argmax(logits_irls, axis=1)]

    logits_sfda, sfda_classes = adapt_probe_sfda(feat_smooth, logits_irls, conf, alpha=1.5)
    pred_sfda = PROBE_CLASS_IDS[np.argmax(logits_sfda, axis=1)]

    print("\n================ SemanticKITTI-08 Official Val Benchmark ================")
    res_base = eval_miou(base_pred, gt_class, gt_moving, "Baseline v1 (Auto-Cal Geom + K=20)")
    res_naive = eval_miou(pred_naive, gt_class, gt_moving, "Ours-Naive (Naive Mean + Utonia Probe)")
    res_irls = eval_miou(pred_irls, gt_class, gt_moving, "Ours-IRLS (IRLS + Bilateral + Utonia Probe)")
    res_sfda = eval_miou(pred_sfda, gt_class, gt_moving, "Ours-IRLS + SFDA (alpha=1.5)")
    use_sfda = res_sfda["miou"] > res_irls["miou"] + 0.05
    print(f"\nSFDA decision: adapted={sfda_classes} | use_sfda_in_prod={use_sfda} (IRLS={res_irls['miou']:.2f}% vs SFDA={res_sfda['miou']:.2f}%)")

    bench = {
        "val_seq": f"kitti_{VAL_SEQ}",
        "train_seqs": [f"kitti_{s}" for s in TRAIN_SEQS],
        "class_ids": PROBE_CLASS_IDS.tolist(),
        "class_names": {str(c): CLASS_NAMES[c] for c in PROBE_CLASS_IDS.tolist()},
        "num_eval_voxels": int(((gt_class >= 0) & (~gt_moving)).sum()),
        "use_sfda": bool(use_sfda),
        "sfda_alpha": 1.5 if use_sfda else 0.0,
        "methods": [res_base, res_naive, res_irls, res_sfda],
    }
    bench_path = os.path.join(WEB_DATA_ROOT, "kitti08_benchmark.json")
    with open(bench_path, "w", encoding="utf-8") as f:
        json.dump(bench, f, indent=2, ensure_ascii=False)
    print(f"Saved benchmark JSON to {bench_path}")


if __name__ == "__main__":
    main()
