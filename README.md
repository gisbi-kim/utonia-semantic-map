# Utonia City-Scale Multi-View Semantic Map

City-scale 3D multi-view semantic mapping pipeline powered by **Utonia** self-supervised point features, robust spherical M-estimation (IRLS), existence-conditioned Bayes + convex 4D MRF dynamic object filtering, and a frozen 40 KB **Universal 1386D Linear Probe** (with Zero-PCA direct logit fusion + self-calibrated Cluster-Geometry Facade Consensus for zero-shot cross-sensor generalization) — paired with an interactive WebGL 3D viewer across 13 cross-domain LiDAR datasets (car 128ch/64ch, handheld 64ch, UAV dual-16ch, quadruped & campus Livox Mid-360).

- **Live 3D Viewer:** https://gisbi-kim.github.io/utonia-semantic-map/?ds=boreas

---

## Repository Structure

```text
.
├── index.html, style.css, app.js              # Static Three.js WebGL viewer
├── data/                                      # Compressed progressive point clouds (13 datasets)
│   ├── datasets.json                          # Cross-domain benchmark registry
│   └── <dataset>/
│       ├── manifest.json                      # Metadata, metrics, class counts, trajectory
│       ├── map_core.bin.gz                    # Initial render (~10–13% of raw): Morton delta xyz + sem/cluster/height/intensity
│       └── map_extra.bin.gz                   # Background stream: PCA RGB, confidence, shift, views, dynamic score
├── weights/
│   └── universal_linear_probe.npz             # Frozen Universal Utonia 1386D Linear Probe (39 KB)
└── src/                                       # Full Python mapping & evaluation pipeline
    ├── 00_smoke_test_utonia.py                # Utonia feature extraction smoke test
    ├── 01_download_and_prepare_boreas.py      # Boreas keyframe & ENU pose preparation
    ├── 01_build_trajectory.py                 # General keyframe trajectory builder
    ├── prep_mulran.py                         # MulRan SE(3) motion deskewing & keyframe prep
    ├── prep_oxford_spires.py                  # Oxford Spires keyframe prep
    ├── prep_ntu_viral.py                      # NTU VIRAL ROS bag + KISS-ICP keyframe prep
    ├── fix_ntu_viral_zup.py                   # NTU VIRAL Z-up alignment helper
    ├── prep_kitti.py                          # KITTI Odometry / SemanticKITTI keyframe prep
    ├── prep_aprl_livox.py                     # APRL Livox Mid-360 (E5_F2, Mag4D 11) ROS2 .db3 + PGO keyframe prep
    ├── dataset_io.py                          # Unified multi-dataset scan loader
    ├── 02_extract_and_fuse.py                 # Utonia 1386D -> 64D PCA + Multi-View Spherical IRLS fusion
    ├── 02b_detect_moving.py                   # Free-space visibility & ego swept-volume dynamic detection
    ├── detect_moving_livox.py                 # Livox non-repetitive scan-safe free-space visibility detection
    ├── 03_auto_segment.py                     # Bilateral smoothing, Universal Linear Probe readout, WebGL export
    ├── 04_train_utonia_probe.py               # Universal 1386D Linear Probe training & SemanticKITTI-08 eval
    ├── utonia_probe.py                        # Shared closed-form 64D->1386D readout & 4D MRF solver
    ├── auto_calibrate.py                      # Unsupervised geometric auto-calibration fallback
    ├── build_registry.py                      # Regenerates data/datasets.json across all datasets
    └── compress_web_data.py                   # Compresses map_points.bin -> map_core.bin.gz + map_extra.bin.gz
```

## Pipeline Quick Start

```bash
# 1. Prepare keyframes for a dataset (e.g., Boreas or KITTI)
python src/01_download_and_prepare_boreas.py --dataset_root ./datasets/Boreas --out_dir ./outputs/boreas

# 2. Extract Utonia features (1386D -> 64D PCA) & fuse via Multi-View Spherical IRLS
#    Pass --probe_path for Zero-PCA direct 1386D linear-probe logit fusion (recommended for cross-sensor Livox)
python src/02_extract_and_fuse.py --dataset_id boreas --outputs_root ./outputs --probe_path ./weights/universal_linear_probe.npz

# 3. Free-space ray consistency & dynamic evidence accumulation (use detect_moving_livox.py for Livox Mid-360)
python src/02b_detect_moving.py --dataset_id boreas --outputs_root ./outputs

# 4. Semantic decoding (Zero-PCA 1386D Probe + 4D MRF + optional --cluster_geom_refine) & WebGL export
python src/03_auto_segment.py --dataset_id boreas --outputs_root ./outputs --web_data_root ./data --probe_path ./weights/universal_linear_probe.npz --cluster_geom_refine

# 5. Compress exported WebGL point clouds for fast hosting & rebuild registry
python src/compress_web_data.py --data_dir ./data --remove_raw
python src/build_registry.py --web_data ./data
```

## Run Viewer Locally

```bash
python -m http.server 8791
# Open http://127.0.0.1:8791/?ds=boreas
```
