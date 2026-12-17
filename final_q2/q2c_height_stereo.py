"""Q2c: Estimate the AO's Height Above Ground Using Calibrated Stereo Cameras.

Setup:
- Stereo camera rig placed on the ground floor looking straight up at the AO
  (stereo_frames/video_left_000.mp4 and video_right_000.mp4).
- Calibrated 640x480 stereo parameters (K1, D1, K2, D2, R, T).

Method (simple & accurate):
1. Rectify both left and right frames with cv2.stereoRectify so matching points
   lie on the same horizontal row (epipolar alignment).
2. Find the AO's circular rim (cx, cy, r) in both rectified views using our
   sub-pixel (Red - Blue) radial edge circle fit.
3. Compute stereo disparity d = cx_left - cx_right and triangulate the 3D
   centre of the sphere:
       Z_center = f * B / d
4. Compute the sphere's physical radius R from its apparent angular radius:
       R_sphere = distance_to_center * sin(arctan(r_px / f))
5. The vertical height of the AO's lowest point above the ground plane is:
       H_lowest = Z_center - R_sphere + camera_height_m
6. Cross-check directly against the dark south-pole marker on the bottom face
   of the AO using SIFT / local minimum stereo matching.

Run:
    python q2c_height_stereo.py
    python q2c_height_stereo.py --camera-height 0.15
    python q2c_height_stereo.py --baseline-mm 850   # optional ruler-measured baseline override
"""

import argparse
import csv
import os
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np


STEREO_DIR = "/home/paradox/COMP_0241_labs/comp0241_26/stereo_frames"
DEFAULT_LEFT_VIDEO = os.path.join(STEREO_DIR, "video_left_000.mp4")
DEFAULT_RIGHT_VIDEO = os.path.join(STEREO_DIR, "video_right_000.mp4")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_q2c")

# --- Calibrated Stereo Parameters (640 x 480, T in mm) ---
IMG_SIZE = (640, 480)

K1 = np.array([
    [539.73089264,   0.0,         342.10261451],
    [  0.0,        540.76362207,  215.89952341],
    [  0.0,          0.0,           1.0       ],
], dtype=np.float64)
D1 = np.array([0.02682036, -0.04257946, 0.00098828, 0.00100457, 0.0], dtype=np.float64)

K2 = np.array([
    [548.86730437,   0.0,         357.37639707],
    [  0.0,        548.80714119,  224.32007942],
    [  0.0,          0.0,           1.0       ],
], dtype=np.float64)
D2 = np.array([0.03377806, -0.05361794, 0.00100256, 0.00084911, 0.0], dtype=np.float64)

R_STEREO = np.array([
    [ 9.99546763e-01,  2.07270409e-02, -2.18325179e-02],
    [-2.07028836e-02,  9.99784785e-01,  1.33195171e-03],
    [ 2.18554266e-02, -8.79351944e-04,  9.99760755e-01],
], dtype=np.float64)

T_STEREO_MM = np.array(
    [-1154.47268362, 11.76332194, 35.24658503], dtype=np.float64
).reshape(3, 1)

# Precomputed constants for fast circle detection
_K_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_K_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
_ANGLES = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
_COS_A = np.cos(_ANGLES)[:, None]
_SIN_A = np.sin(_ANGLES)[:, None]


def build_rectification_maps(baseline_override_mm=None):
    """Precompute stereo rectification lookup maps and return rectified intrinsics."""
    T_mm = T_STEREO_MM.copy()
    if baseline_override_mm is not None:
        # Keep the calibrated direction of T, rescale only its length to the ruler measurement
        T_mm = T_mm * (baseline_override_mm / float(np.linalg.norm(T_mm)))

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, IMG_SIZE, R_STEREO, T_mm, alpha=0
    )
    map1 = cv2.initUndistortRectifyMap(K1, D1, R1, P1, IMG_SIZE, cv2.CV_32FC1)
    map2 = cv2.initUndistortRectifyMap(K2, D2, R2, P2, IMG_SIZE, cv2.CV_32FC1)

    f_rect = float(P1[0, 0])
    cx_rect = float(P1[0, 2])
    cy_rect = float(P1[1, 2])
    baseline_m = float(-P2[0, 3] / P2[0, 0]) / 1000.0
    return {
        "map1": map1,
        "map2": map2,
        "f": f_rect,
        "cx": cx_rect,
        "cy": cy_rect,
        "baseline_m": baseline_m,
    }


def fit_circle(points):
    """Fit a circle (cx, cy, r) to an (N, 2) array of edge points via least squares."""
    x = points[:, 0]
    y = points[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    sol, _, _, _ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    cx, cy = float(sol[0]), float(sol[1])
    r = float(np.sqrt(max(sol[2] + cx * cx + cy * cy, 0.0)))
    return cx, cy, r


def detect_ao_circle(rect_bgr):
    """Detect the glowing AO circle (cx, cy, r) in a 640x480 rectified stereo frame."""
    B, _, R_ch = cv2.split(rect_bgr)
    warm = (R_ch.astype(np.int16) - B.astype(np.int16) > 35) & (R_ch > 130)
    mask = warm.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _K_OPEN)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _K_CLOSE)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 3000:
        return None

    # Initial circle from outer convex hull
    hull = cv2.convexHull(largest).reshape(-1, 2).astype(np.float64)
    cx0, cy0, r0 = fit_circle(hull)
    if r0 < 30 or r0 > 260:
        return None

    # Refine along 180 radial rays using the (Red - Blue) warmth drop
    rb = cv2.GaussianBlur(R_ch.astype(np.float32) - B.astype(np.float32), (5, 5), 1.0)
    radii = np.arange(max(1.0, r0 - 15.0), r0 + 15.5, 0.5)
    xs = (cx0 + radii[None, :] * _COS_A).astype(np.float32)
    ys = (cy0 + radii[None, :] * _SIN_A).astype(np.float32)
    profiles = cv2.remap(rb, xs, ys, interpolation=cv2.INTER_LINEAR)

    drop = profiles[:, :-2] - profiles[:, 2:]
    best_idx = np.argmax(drop, axis=1) + 1
    strong = np.max(drop, axis=1) > 10.0
    if int(np.sum(strong)) < 50:
        return None

    pts = np.column_stack([
        cx0 + radii[best_idx[strong]] * np.cos(_ANGLES[strong]),
        cy0 + radii[best_idx[strong]] * np.sin(_ANGLES[strong]),
    ])

    cx, cy, r = fit_circle(pts)
    tol = max(2.5, 0.03 * r0)
    for _ in range(3):
        err = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        inliers = pts[err < tol]
        if len(inliers) < 40:
            return None
        cx, cy, r = fit_circle(inliers)

    return cx, cy, r, len(inliers)


def triangulate_sphere(detL, detR, rect_info, camera_height_m=0.0):
    """Compute 3D centre, sphere radius, and height of the lowest point above ground."""
    cxL, cyL, rL, _ = detL
    cxR, cyR, rR, _ = detR
    disp = cxL - cxR
    epipolar_dy = cyL - cyR
    if disp <= 2.0:
        return None

    f = rect_info["f"]
    B = rect_info["baseline_m"]

    # 3D sphere centre in rectified left-camera coordinates (meters)
    Z_c = f * B / disp
    X_c = (cxL - rect_info["cx"]) * Z_c / f
    Y_c = (cyL - rect_info["cy"]) * Z_c / f
    dist_c = float(np.sqrt(X_c * X_c + Y_c * Y_c + Z_c * Z_c))

    # Physical radius of the sphere from its apparent angular radius
    r_avg = 0.5 * (rL + rR)
    theta = np.arctan(r_avg / f)
    R_sphere = float(dist_c * np.sin(theta))

    # Ground-floor upward-facing stereo rig: Z points vertically upward from the rig
    height_lowest_m = Z_c - R_sphere + camera_height_m

    return {
        "disp": disp,
        "epipolar_dy": epipolar_dy,
        "X_c": X_c,
        "Y_c": Y_c,
        "Z_c": Z_c,
        "R_sphere": R_sphere,
        "height_lowest_m": height_lowest_m,
    }


def measure_south_pole_directly(rectL, rectR, detL, detR, rect_info, camera_height_m=0.0):
    """Cross-check: directly triangulate the dark south-pole marker on the bottom of the AO."""
    gL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    gR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)
    cxL, cyL = int(round(detL[0])), int(round(detL[1]))
    cxR, cyR = int(round(detR[0])), int(round(detR[1]))

    # Search a small +/-20 px window around the centre of the sphere for the dark south-pole button
    win = 20
    pL = gL[cyL - win:cyL + win, cxL - win:cxL + win]
    pR = gR[cyR - win:cyR + win, cxR - win:cxR + win]
    if pL.size == 0 or pR.size == 0:
        return None

    yL, xL = np.unravel_index(np.argmin(pL), pL.shape)
    yR, xR = np.unravel_index(np.argmin(pR), pR.shape)
    ptL = (cxL - win + int(xL), cyL - win + int(yL))
    ptR = (cxR - win + int(xR), cyR - win + int(yR))

    disp_pole = float(ptL[0] - ptR[0])
    dy_pole = float(ptL[1] - ptR[1])
    if disp_pole <= 2.0 or abs(dy_pole) > 3.0:
        return None

    z_pole = rect_info["f"] * rect_info["baseline_m"] / disp_pole + camera_height_m
    return {"ptL": ptL, "ptR": ptR, "disp": disp_pole, "dy": dy_pole, "height_m": z_pole}


def save_rectified_pair_plot(rectL, rectR, detL, detR, meas, save_path):
    """Save side-by-side rectified stereo views with horizontal epipolar lines."""
    rgbL = cv2.cvtColor(rectL, cv2.COLOR_BGR2RGB)
    rgbR = cv2.cvtColor(rectR, cv2.COLOR_BGR2RGB)
    combined = np.hstack([rgbL, rgbR])

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.imshow(combined)
    # Horizontal epipolar lines prove left/right features share the same y-row
    for y in range(40, 480, 40):
        ax.axhline(y, color="lime", linewidth=0.7, alpha=0.65)
    ax.axvline(640, color="white", linewidth=1.5)

    # Draw detected circles & centres
    cL = plt.Circle((detL[0], detL[1]), detL[2], color="cyan", fill=False, linewidth=2)
    cR = plt.Circle((640 + detR[0], detR[1]), detR[2], color="cyan", fill=False, linewidth=2)
    ax.add_patch(cL)
    ax.add_patch(cR)
    ax.plot(detL[0], detL[1], "r+", markersize=12, markeredgewidth=2)
    ax.plot(640 + detR[0], detR[1], "r+", markersize=12, markeredgewidth=2)

    ax.set_title(
        f"Rectified Ground-Up Stereo Pair  |  Disparity = {meas['disp']:.2f} px  |  "
        f"Epipolar Δy = {meas['epipolar_dy']:+.2f} px  |  Lowest-Point Height = {meas['height_lowest_m']:.2f} m"
    )
    ax.text(20, 30, "Rectified Left", color="white", fontsize=11, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.6, boxstyle="round,pad=0.25"))
    ax.text(660, 30, "Rectified Right", color="white", fontsize=11, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.6, boxstyle="round,pad=0.25"))
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_height_over_time_plot(rows, save_path):
    """Plot disparity, lowest-point height, and sphere diameter across the stereo video."""
    t_s = rows[:, 1]
    disp = rows[:, 2]
    h_low = rows[:, 6]
    diam = 2.0 * rows[:, 5]

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.2), sharex=True)

    series = [
        (disp, "Stereo disparity (px)", "tab:purple", "px"),
        (h_low, "Lowest-point height (m)", "tab:blue", "m"),
        (diam, "Estimated AO diameter (m)", "tab:orange", "m"),
    ]
    for ax, (vals, ylabel, color, unit) in zip(axes, series):
        m, s = float(np.mean(vals)), float(np.std(vals))
        ax.plot(t_s, vals, color=color, linewidth=1.2)
        ax.axhline(m, color="black", linestyle="--", linewidth=1, alpha=0.7)
        ax.fill_between(t_s, m - s, m + s, color=color, alpha=0.15)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.text(
            0.01, 0.84, f"mean = {m:.2f} {unit} ± {s:.2f} {unit}",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85),
        )

    axes[0].set_title("Q2c: Stereo Height Above Ground Over Time (Ground-Floor Upward Rig)")
    axes[-1].set_xlabel("Time (seconds)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_geometry_diagram(mean_Xc, mean_Zc, mean_R, mean_H, baseline_m, camera_height_m, save_path):
    """Draw a clean side-view 2D geometry diagram for the report."""
    fig, ax = plt.subplots(figsize=(6.8, 7.2))

    # Ground plane
    ax.axhline(0, color="saddlebrown", linewidth=3, label="Ground plane (y = 0 m)")
    ax.axhspan(-1.2, 0, color="tan", alpha=0.35)

    # Stereo cameras at y = camera_height_m
    ax.plot([-baseline_m / 2, baseline_m / 2], [camera_height_m, camera_height_m],
            "k-s", markersize=8, linewidth=2.5, label=f"Stereo rig (B = {baseline_m:.3f} m)")

    # Sphere in side view
    z_centre_ground = mean_Zc + camera_height_m
    sphere = plt.Circle((mean_Xc, z_centre_ground), mean_R, facecolor="orange",
                        edgecolor="darkorange", alpha=0.65, linewidth=2, label=f"AO sphere (R = {mean_R:.2f} m)")
    ax.add_patch(sphere)
    ax.plot(mean_Xc, z_centre_ground, "ko", markersize=6)
    ax.plot(mean_Xc, mean_H, "ro", markersize=7, label=f"AO lowest point ({mean_H:.2f} m)")

    # Rays from cameras to sphere centre
    ax.plot([-baseline_m / 2, mean_Xc], [camera_height_m, z_centre_ground], "b--", linewidth=1, alpha=0.7)
    ax.plot([baseline_m / 2, mean_Xc], [camera_height_m, z_centre_ground], "b--", linewidth=1, alpha=0.7)

    # Vertical height arrow from ground to AO lowest point
    ax.annotate(
        "", xy=(mean_Xc + mean_R + 1.5, mean_H), xytext=(mean_Xc + mean_R + 1.5, 0),
        arrowprops=dict(arrowstyle="<->", color="red", lw=2.2),
    )
    ax.text(
        mean_Xc + mean_R + 1.9, mean_H / 2,
        f"Height above ground\nH = {mean_H:.2f} m",
        color="red", fontsize=11, fontweight="bold", va="center",
    )

    # Radius arrow inside sphere
    ax.annotate(
        "", xy=(mean_Xc, mean_H), xytext=(mean_Xc, z_centre_ground),
        arrowprops=dict(arrowstyle="<->", color="black", lw=1.6),
    )
    ax.text(mean_Xc + 0.35, z_centre_ground - mean_R * 0.5, f"R = {mean_R:.2f} m", fontsize=9.5, fontweight="bold")

    ax.set_xlim(-mean_R - 4.0, mean_R + 7.8)
    ax.set_ylim(-1.2, z_centre_ground + mean_R + 2.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Horizontal position X (m)")
    ax.set_ylabel("Vertical height above ground (m)")
    ax.set_title("Q2c: Stereo Triangulation Geometry (Side View)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left", fontsize=8.5, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Q2c: Estimate AO height above ground from stereo video.")
    parser.add_argument("--left", default=DEFAULT_LEFT_VIDEO, help="Path to left stereo video")
    parser.add_argument("--right", default=DEFAULT_RIGHT_VIDEO, help="Path to right stereo video")
    parser.add_argument("--step", type=int, default=15, help="Sample every N frames (15 = 2 Hz at 30 fps)")
    parser.add_argument("--camera-height", type=float, default=0.0,
                        help="Height of stereo camera lenses above the ground floor in meters (default 0.0)")
    parser.add_argument("--baseline-mm", type=float, default=None,
                        help="Optional ruler-measured baseline in mm (overrides calibrated |T| = 1155.1 mm)")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    rect_info = build_rectification_maps(baseline_override_mm=args.baseline_mm)
    map1x, map1y = rect_info["map1"]
    map2x, map2y = rect_info["map2"]

    capL = cv2.VideoCapture(args.left)
    capR = cv2.VideoCapture(args.right)
    if not capL.isOpened() or not capR.isOpened():
        raise FileNotFoundError(f"Could not open stereo videos:\n  {args.left}\n  {args.right}")

    fps = capL.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(min(capL.get(cv2.CAP_PROP_FRAME_COUNT), capR.get(cv2.CAP_PROP_FRAME_COUNT)))

    print(f"Processing stereo video ({n_frames} frames @ {fps:.1f} fps, step={args.step})...")
    t0 = time.time()
    rows = []
    sample_vis = None
    pole_heights = []

    for idx in range(n_frames):
        okL = capL.grab()
        okR = capR.grab()
        if not (okL and okR):
            break
        if idx % args.step != 0:
            continue

        retL, fL = capL.retrieve()
        retR, fR = capR.retrieve()
        if not (retL and retR):
            break

        rectL = cv2.remap(fL, map1x, map1y, cv2.INTER_LINEAR)
        rectR = cv2.remap(fR, map2x, map2y, cv2.INTER_LINEAR)

        detL = detect_ao_circle(rectL)
        detR = detect_ao_circle(rectR)
        if detL is None or detR is None:
            continue

        meas = triangulate_sphere(detL, detR, rect_info, camera_height_m=args.camera_height)
        if meas is None or abs(meas["epipolar_dy"]) > 5.0:
            continue

        rows.append((
            idx, idx / fps,
            meas["disp"], meas["epipolar_dy"],
            meas["Z_c"], meas["R_sphere"], meas["height_lowest_m"],
            meas["X_c"], meas["Y_c"],
        ))

        # Direct south-pole cross-check on a subset of frames
        if len(rows) % 10 == 1:
            pole = measure_south_pole_directly(rectL, rectR, detL, detR, rect_info, args.camera_height)
            if pole is not None:
                pole_heights.append(pole["height_m"])

        # Save a clean middle frame for the rectified pair visualization
        if sample_vis is None and idx >= n_frames // 4:
            sample_vis = (rectL.copy(), rectR.copy(), detL, detR, meas)

    capL.release()
    capR.release()
    arr = np.array(rows, dtype=np.float64)

    # Save CSV
    csv_path = os.path.join(OUT_DIR, "q2c_stereo_height.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time_s", "disparity_px", "epipolar_dy_px",
                         "Z_center_m", "radius_m", "height_lowest_m", "X_center_m", "Y_center_m"])
        for r in arr:
            writer.writerow([int(r[0])] + [f"{v:.4f}" for v in r[1:]])

    # Summary statistics & sensitivity analysis
    mean_d, std_d = float(np.mean(arr[:, 2])), float(np.std(arr[:, 2]))
    mean_dy = float(np.mean(arr[:, 3]))
    mean_Zc, std_Zc = float(np.mean(arr[:, 4])), float(np.std(arr[:, 4]))
    mean_R, std_R = float(np.mean(arr[:, 5])), float(np.std(arr[:, 5]))
    mean_H, std_H = float(np.mean(arr[:, 6])), float(np.std(arr[:, 6]))
    mean_Xc = float(np.mean(arr[:, 7]))
    dz_per_px = (mean_Zc ** 2) / (rect_info["f"] * rect_info["baseline_m"])

    print(f"Done in {time.time() - t0:.1f}s ({len(arr)} valid stereo pairs).\n")
    print("================ Q2c Stereo Height Summary ================")
    print(f"  Rectified focal length : {rect_info['f']:.2f} px")
    print(f"  Stereo baseline B      : {rect_info['baseline_m']*1000:.1f} mm ({rect_info['baseline_m']:.4f} m)")
    print(f"  Camera lens height     : {args.camera_height:.2f} m above ground")
    print(f"  Mean disparity         : {mean_d:.2f} ± {std_d:.2f} px (epipolar Δy = {mean_dy:+.2f} px)")
    print(f"  AO centre vertical Z   : {mean_Zc:.2f} ± {std_Zc:.2f} m above camera")
    print(f"  Estimated AO radius    : {mean_R:.2f} ± {std_R:.2f} m (diameter = {2*mean_R:.2f} m)")
    print(f"  AO LOWEST-POINT HEIGHT : {mean_H:.2f} ± {std_H:.2f} m above ground")
    if pole_heights:
        print(f"  South-pole cross-check : {np.median(pole_heights):.2f} m (direct surface dot matching)")
    print(f"  Depth sensitivity      : ±1 px disparity error ≈ ±{dz_per_px:.2f} m at Z = {mean_Zc:.1f} m")
    print("===========================================================")

    # Generate plots
    if sample_vis is not None:
        save_rectified_pair_plot(*sample_vis, os.path.join(OUT_DIR, "q2c_rectified_pair.png"))
    save_height_over_time_plot(arr, os.path.join(OUT_DIR, "q2c_height_over_time.png"))
    save_geometry_diagram(
        mean_Xc, mean_Zc, mean_R, mean_H,
        rect_info["baseline_m"], args.camera_height,
        os.path.join(OUT_DIR, "q2c_geometry_diagram.png"),
    )
    print(f"Saved CSV and plots to: {OUT_DIR}")


if __name__ == "__main__":
    main()
