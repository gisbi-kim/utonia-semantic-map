"""
Fix NTU VIRAL eee_03 upside-down orientation (Z-down Ouster OS1-16 -> right-handed Z-up)
by applying a 180-deg X-axis rotation F = diag(1, -1, -1) to both scans and poses.
Ground courtyard shifts cleanly to z = 0.0 m; drone flies at +3.5..+5.0 m; buildings rise in +Z!
"""
import os
import numpy as np


def main():
    out_dir = "./outputs/ntu_viral"
    old_kf = np.load(os.path.join(out_dir, "keyframes.npz"), allow_pickle=False)
    files = old_kf["files"]
    T_old = old_kf["T_world_lidar"]
    old_scan_dir = str(old_kf["scan_dir"])
    new_scan_dir = "./datasets/NTU_VIRAL/eee_03/scans_zup"
    os.makedirs(new_scan_dir, exist_ok=True)

    F4 = np.diag([1.0, -1.0, -1.0, 1.0])
    T_new = np.einsum("ij,njk,kl->nil", F4, T_old, F4)

    for fn in files:
        arr = np.load(os.path.join(old_scan_dir, str(fn))).copy()
        arr[:, 1] *= -1.0
        arr[:, 2] *= -1.0
        np.save(os.path.join(new_scan_dir, str(fn)), arr)

    # Check ground elevation under drone across 15 keyframes and shift ground median to z = 0.0
    gzs = []
    pws = []
    for k in np.linspace(0, len(files) - 1, min(15, len(files)), dtype=int):
        arr = np.load(os.path.join(new_scan_dir, str(files[k])))
        T = T_new[k]
        pw = arr[:, :3] @ T[:3, :3].T + T[:3, 3]
        pws.append(pw[::4])
        dxy = np.linalg.norm(pw[:, :2] - T[:2, 3], axis=1)
        near_below = pw[(dxy < 20.0) & (pw[:, 2] < T[2, 3] - 0.5)]
        if len(near_below) > 50:
            gzs.append(float(np.percentile(near_below[:, 2], 15)))

    g_med = float(np.median(gzs)) if gzs else 0.0
    T_new[:, 2, 3] -= g_med
    all_pw = np.concatenate(pws, axis=0)
    all_pw[:, 2] -= g_med
    zp = np.percentile(all_pw[:, 2], [1, 5, 50, 95, 99])
    z_dot = float(np.mean(T_new[:, 2, 2]))
    drone_z = T_new[:, 2, 3]

    print(f"Flipped {len(files)} scans & poses (Z-down -> right-handed Z-up)")
    print(f"Lidar +Z dot World +Z: {z_dot:.4f}")
    print(f"Drone altitude above courtyard: [{drone_z.min():.2f}, {drone_z.max():.2f}] m (median {np.median(drone_z):.2f} m)")
    print(f"World Z percentiles [1,5,50,95,99]: [{zp[0]:.2f}, {zp[1]:.2f}, {zp[2]:.2f}, {zp[3]:.2f}, {zp[4]:.2f}] m | ground std={np.std(gzs):.2f} m")

    np.savez(
        os.path.join(out_dir, "keyframes.npz"),
        files=files,
        T_world_lidar=T_new,
        scan_dir=np.array(new_scan_dir),
        scan_format=np.array("npy"),
        dataset_id=np.array("ntu_viral"),
        title=np.array("NTU VIRAL Campus UAV Map"),
        subtitle=np.array("eee_03 (Dual Ouster OS1-16 · Z-Up + KISS-ICP)"),
        route_length_m=old_kf["route_length_m"],
        min_range=np.array(2.0),
        max_range=np.array(50.0),
        voxel_size=np.array(0.22),
        utonia_scale=np.array(0.2),
        sensor_beams=np.array(64),
    )
    print(f"Saved updated {os.path.join(out_dir, 'keyframes.npz')}")


if __name__ == "__main__":
    main()
