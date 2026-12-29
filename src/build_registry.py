"""Build cross-dataset benchmark registry (data/datasets.json) from per-dataset manifests."""
import argparse
import json
import os


ORDER = [
    ("boreas", "Boreas", "Toronto · 128ch Velodyne"),
    ("mulran", "MulRan Sejong01", "Sejong · 64ch Ouster"),
    ("mulran_kaist02", "MulRan KAIST02", "KAIST Campus · 64ch Ouster"),
    ("mulran_riverside03", "MulRan Riverside03", "Gapcheon River · 64ch Ouster"),
    ("oxford_spires", "Oxford Spires", "Bodleian · 64ch Hesai (GT)"),
    ("ntu_viral", "NTU VIRAL (eee_03)", "Singapore UAV · Dual 16ch"),
    ("kitti_00", "KITTI 00", "Karlsruhe Urban · 64ch"),
    ("kitti_01", "KITTI 01", "Autobahn Highway · 64ch"),
    ("kitti_02", "KITTI 02", "Karlsruhe Suburb · 64ch"),
    ("kitti_05", "KITTI 05", "Karlsruhe Loop · 64ch"),
    ("kitti_08", "KITTI 08", "Karlsruhe Town · 64ch"),
    ("aprl_e5_f2", "APRL E5_F2", "DGIST E5 F2 · Go2 Livox Mid-360"),
    ("aprl_mag4d_11", "APRL Mag4D 11", "DGIST Campus · Livox Mid-360"),
]


def main():
    parser = argparse.ArgumentParser(description="Build data/datasets.json registry from manifests.")
    parser.add_argument("--web_data", default="./data", help="Path to web data directory")
    args = parser.parse_args()

    reg = []
    for ds_id, name, platform in ORDER:
        mp = os.path.join(args.web_data, ds_id, "manifest.json")
        if not os.path.isfile(mp):
            continue
        with open(mp, "r", encoding="utf-8") as f:
            m = json.load(f)
        met = m["metrics"]
        reg.append({
            "id": ds_id,
            "name": name,
            "platform": platform,
            "total_voxels": int(m.get("total_fused_voxels", m["voxel_count"])),
            "web_voxels": int(m["voxel_count"]),
            "keyframes": int(m["keyframe_count"]),
            "route_m": float(m["route_length_m"]),
            "naive_sem": float(met["naive_consistency"]),
            "ours_sem": float(met["ours_consistency"]),
            "naive_clu": float(met["naive_cluster_consistency"]),
            "ours_clu": float(met["ours_cluster_consistency"]),
            "mean_conf": float(met["mean_confidence"]),
            "moving_voxels": int(m.get("moving_voxel_count", 0)),
            "moving_tracks": int(m.get("moving_cluster_count", 0)),
        })

    out = os.path.join(args.web_data, "datasets.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2, ensure_ascii=False)
    print(f"Wrote {out} ({len(reg)} datasets)")
    for r in reg:
        print(
            f"  {r['id']:18s} | vox={r['total_voxels']:9,d} | route={r['route_m']:6.1f}m | "
            f"sem {r['naive_sem']*100:.1f}->{r['ours_sem']*100:.1f}% | "
            f"clu +{(r['ours_clu']-r['naive_clu'])*100:.1f}%p | mov={r['moving_voxels']:,} ({r['moving_tracks']})"
        )


if __name__ == "__main__":
    main()
