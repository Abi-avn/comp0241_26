"""Q2a on Dataset_25 (Gaia / Earth images without camera calibration).

Uses techniques from the previous labs (Lab 2 & Lab 3):
1. K-means Colour Segmentation (Lab 2 Task 1):
   Clusters scene colours in CIE Lab (a, b) + Saturation to isolate the blue
   ocean regions of Gaia across different lighting and exposures.
2. Cloud Expansion & Connected Components (Lab 2 Tasks 2 & 3):
   Adds bright cool clouds (ignoring blown-out white skylights), bridges gaps,
   and picks the main compact globe blob while rejecting thin glass reflections.
3. Sobel Edge Detection (Lab 2 Task 5):
   Computes horizontal and vertical image gradients (gx, gy), masking out
   pure-black warped borders and Hard-split occlusion boxes.
4. RANSAC Circle / Ellipse Fitting (Lab 3 Task 4):
   Samples candidate circles (3 pts) and ellipses (5 pts) from the outer hull
   of the segmented blob and keeps the one whose rim aligns best with the Sobel
   normal edges while enclosing the blue globe pixels. This handles perspective
   stretching (Medium/Hard), tan continents, and black occlusion squares.

Run on the whole Dataset_25 (Easy, Medium, Hard):
    python q2_dataset25_centroid.py

Run on a single image:
    python q2_dataset25_centroid.py --image ../Dataset_25/Easy/images/000016.png
"""

import argparse
import csv
import glob
import os
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_DATASET = "/home/paradox/COMP_0241_labs/comp0241_26/Dataset_25"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_dataset25")

# Precomputed angles (every 5 degrees) for fast ellipse rim sampling
_THETA = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
_COS_T = np.cos(_THETA)
_SIN_T = np.sin(_THETA)


def circle_from_3pts(p1, p2, p3):
    """Compute the circle passing through 3 points, returned in cv2.fitEllipse format."""
    ax, ay = float(p1[0]), float(p1[1])
    bx, by = float(p2[0]), float(p2[1])
    cx, cy = float(p3[0]), float(p3[1])
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-5:
        return None
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    r = float(np.hypot(ax - ux, ay - uy))
    return ((ux, uy), (2.0 * r, 2.0 * r), 0.0)


def score_ellipse_with_sobel(ellipse, gx_n, gy_n, valid_inner, bx, by, max_area):
    """Score how well a candidate ellipse matches the Sobel edges around its rim
    while enclosing the K-means blue ocean pixels."""
    (cx, cy), (ma, mb), ang_deg = ellipse
    rx, ry = ma * 0.5, mb * 0.5
    sh, sw = gx_n.shape

    # Basic geometric sanity checks
    if rx < 18 or ry < 18 or rx > sw * 0.65 or ry > sh * 0.65:
        return -1.0
    if max(rx, ry) / min(rx, ry) > 1.75:
        return -1.0
    if not (0 <= cx < sw and 0 <= cy < sh):
        return -1.0
    if (np.pi * rx * ry) > max_area:
        return -1.0

    ang = np.deg2rad(ang_deg)
    ca, sa = np.cos(ang), np.sin(ang)

    # Check that at least 88% of the blue globe pixels lie inside this ellipse
    dx = bx - cx
    dy = by - cy
    u = (dx * ca + dy * sa) / rx
    v = (-dx * sa + dy * ca) / ry
    cov = float(np.mean((u * u + v * v) <= 1.12))
    if cov < 0.88:
        return -1.0

    # Sample 72 points along the ellipse rim
    px = cx + rx * _COS_T * ca - ry * _SIN_T * sa
    py = cy + rx * _COS_T * sa + ry * _SIN_T * ca
    in_bounds = (px >= 1) & (px < sw - 1) & (py >= 1) & (py < sh - 1)
    if np.mean(in_bounds) < 0.72:
        return -1.0

    # Outward unit normal vector (nx, ny) at each rim point
    nx_l = _COS_T / rx
    ny_l = _SIN_T / ry
    nlen = np.hypot(nx_l, ny_l)
    nx_l /= nlen
    ny_l /= nlen
    nx = nx_l * ca - ny_l * sa
    ny = nx_l * sa + ny_l * ca

    ix = np.round(px[in_bounds]).astype(np.int32)
    iy = np.round(py[in_bounds]).astype(np.int32)
    ok = valid_inner[iy, ix]
    if np.sum(ok) < 36:
        return -1.0

    # Strong rim edges point perpendicular to the ellipse boundary (along the normal)
    align = np.abs(gx_n[iy[ok], ix[ok]] * nx[in_bounds][ok] + gy_n[iy[ok], ix[ok]] * ny[in_bounds][ok])
    mean_align = float(np.mean(align))
    hit_frac = float(np.mean(align > 0.25))
    return mean_align * (0.3 + hit_frac) * (0.85 + 0.15 * cov)


def find_gaia_centroid(img, work_w=320, return_debug=False):
    """Find the geometric centre of Gaia in an uncalibrated BGR image.

    Returns a dict with:
        cx, cy   : Predicted geometric centre (full-image pixels)
        ellipse  : ((cx, cy), (w, h), angle_deg) in full-image pixels (or None)
        hull_cx, hull_cy : Centroid from the convex hull of the segmented blob
    Returns None if the globe cannot be segmented reliably.
    """
    h, w = img.shape[:2]
    scale = work_w / float(w)
    small = cv2.resize(img, (work_w, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    # Ignore pure-black warped borders and Hard-split occlusion squares
    valid = small.max(axis=2) > 15
    if int(np.sum(valid)) < 500:
        return None

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    a_ch, b_ch = lab[:, :, 1], lab[:, :, 2]
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # --- Step 1: K-means Colour Segmentation (Lab 2 Task 1) ---
    # Cluster pixels by colour (a, b) and saturation (ignoring raw brightness so
    # dark/underexposed images still separate the blue oceans cleanly).
    feats = np.column_stack([
        a_ch[valid] - 128.0,
        (b_ch[valid] - 128.0) * 1.6,
        s_ch[valid] * 0.35,
    ]).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    cv2.setRNGSeed(42)
    _, labels_v, centers = cv2.kmeans(feats, 4, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    # Pick cluster(s) that are clearly blue (negative Lab b-shift & real saturation)
    b_shift = centers[:, 1] / 1.6
    s_center = centers[:, 2] / 0.35
    blue_ids = np.where((b_shift < -8.0) & (s_center > 30.0))[0]
    if len(blue_ids) == 0:
        blue_ids = [int(np.argmin(b_shift))]

    label_img = np.full((sh, sw), -1, dtype=np.int32)
    label_img[valid] = labels_v.ravel()
    blue_mask = np.isin(label_img, blue_ids).astype(np.uint8) * 255

    # Keep only genuinely blue pixels (drops neutral grey concrete walls)
    B, _, R = cv2.split(small)
    blue_mask[(B.astype(np.int16) - R.astype(np.int16)) < 10] = 0
    blue_mask[(h_ch < 88) | (h_ch > 142) | (s_ch < 30)] = 0
    blue_clean = cv2.morphologyEx(
        blue_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    # --- Step 2: Add Bright Cool Clouds & Connected Components (Lab 2 Tasks 2 & 3) ---
    # Include Gaia's bright cool clouds/polar caps while excluding pure-white skylights
    cloud_mask = (
        valid & (v_ch >= 160) & (b_ch < 126.0) & ~((v_ch >= 244) & (s_ch <= 12))
    ).astype(np.uint8) * 255
    cloud_mask = cv2.morphologyEx(
        cloud_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    combined = cv2.morphologyEx(
        cv2.bitwise_or(blue_clean, cloud_mask),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
    )

    def pick_globe_component(bin_mask):
        n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
        best_id, best_score = None, -1.0
        for cid in range(1, n_cc):
            area = stats[cid, cv2.CC_STAT_AREA]
            bw, bh = stats[cid, cv2.CC_STAT_WIDTH], stats[cid, cv2.CC_STAT_HEIGHT]
            if area < 150 or max(bw, bh) / max(1.0, min(bw, bh)) > 2.6:
                continue  # ignore tiny specks and thin window reflections
            blue_px = int(np.sum((cc_map == cid) & (blue_clean > 0)))
            if blue_px < 25 or (blue_px / float(area)) < 0.03:
                continue  # must contain genuine blue ocean pixels
            extent = area / float(bw * bh)
            score = blue_px * (0.4 + extent)
            if score > best_score:
                best_score, best_id = score, cid
        return None if best_id is None else (cc_map == best_id).astype(np.uint8) * 255

    blob = pick_globe_component(combined)
    if blob is None:
        blue_closed = cv2.morphologyEx(
            blue_clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        )
        blob = pick_globe_component(blue_closed)
    if blob is None:
        return None

    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    main_contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(main_contour)
    hull_area = cv2.contourArea(hull)
    M = cv2.moments(hull)
    if M["m00"] == 0:
        return None
    hull_cx = M["m10"] / M["m00"]
    hull_cy = M["m01"] / M["m00"]

    # --- Step 3: Sobel Edge Detection (Lab 2 Task 5) ---
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

    # Zero out artificial edges created by black warped borders & occlusion squares
    valid_inner = cv2.erode(valid.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))) > 0
    gx[~valid_inner] = 0.0
    gy[~valid_inner] = 0.0

    gmag = np.hypot(gx, gy)
    g95 = float(np.percentile(gmag[valid_inner], 95)) if np.any(valid_inner) else 1.0
    scale_g = max(g95, 1.0)
    gx_n = cv2.GaussianBlur(np.clip(gx / scale_g, -1.5, 1.5), (5, 5), 1.0)
    gy_n = cv2.GaussianBlur(np.clip(gy / scale_g, -1.5, 1.5), (5, 5), 1.0)

    # --- Step 4: RANSAC Circle / Ellipse Fitting (Lab 3 Task 4) ---
    hull_mask = np.zeros((sh, sw), dtype=np.uint8)
    cv2.drawContours(hull_mask, [hull], -1, 255, 2)
    pts = main_contour.reshape(-1, 2)
    rim_pts = pts[hull_mask[pts[:, 1], pts[:, 0]] > 0]

    by, bx = np.where((blob > 0) & (blue_clean > 0))
    if len(bx) > 200:
        sub = np.linspace(0, len(bx) - 1, 200).astype(np.int32)
        bx, by = bx[sub], by[sub]

    max_area = max(hull_area * 2.4, 1500.0)
    best_ell = None
    best_sc = -1.0

    if len(rim_pts) >= 12:
        rng = np.random.default_rng(42)

        # Candidate 0: direct ellipse fit to all outer rim points
        e0 = cv2.fitEllipse(rim_pts.astype(np.float32))
        s0 = score_ellipse_with_sobel(e0, gx_n, gy_n, valid_inner, bx, by, max_area)
        if s0 > best_sc:
            best_sc, best_ell = s0, e0

        # Mix of 3-point circles (stable on partial arcs) and 5-point ellipses (stretched views)
        n_pts = len(rim_pts)
        for i in range(120):
            if i < 60:
                sidx = rng.choice(n_pts, size=3, replace=False)
                cand = circle_from_3pts(rim_pts[sidx[0]], rim_pts[sidx[1]], rim_pts[sidx[2]])
                if cand is None:
                    continue
            else:
                sidx = rng.choice(n_pts, size=5, replace=False)
                try:
                    cand = cv2.fitEllipse(rim_pts[sidx].astype(np.float32))
                except cv2.error:
                    continue
            sc = score_ellipse_with_sobel(cand, gx_n, gy_n, valid_inner, bx, by, max_area)
            if sc > best_sc:
                best_sc, best_ell = sc, cand

    # Scale final coordinates back to full image resolution
    if best_ell is not None:
        (ex, ey), (ma, mb), ang = best_ell
        full_ell = ((ex / scale, ey / scale), (ma / scale, mb / scale), ang)
        cx, cy = ex / scale, ey / scale
    else:
        full_ell = None
        cx, cy = hull_cx / scale, hull_cy / scale

    out = {
        "cx": cx,
        "cy": cy,
        "ellipse": full_ell,
        "hull_cx": hull_cx / scale,
        "hull_cy": hull_cy / scale,
    }
    if return_debug:
        out["blue_mask"] = blue_clean
        out["blob"] = blob
        out["sobel_mag"] = np.clip(gmag / scale_g, 0.0, 1.0)
        out["small_rgb"] = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return out


def gt_centroid_from_mask(mask_path):
    """Compute ground-truth centroid from a binary mask image."""
    if not os.path.exists(mask_path):
        return None
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    _, bw = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
    M = cv2.moments(bw)
    if M["m00"] == 0:
        return None
    return M["m10"] / M["m00"], M["m01"] / M["m00"]


def draw_result_on_ax(ax, img_bgr, res, gt=None, title=""):
    """Helper to plot an image with its fitted ellipse, predicted centroid, and GT centroid."""
    vis = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    ax.imshow(vis)
    if res is not None:
        if res["ellipse"] is not None:
            (cx, cy), (ma, mb), ang = res["ellipse"]
            t = np.linspace(0, 2 * np.pi, 180)
            a = np.deg2rad(ang)
            ex = cx + 0.5 * ma * np.cos(t) * np.cos(a) - 0.5 * mb * np.sin(t) * np.sin(a)
            ey = cy + 0.5 * ma * np.cos(t) * np.sin(a) + 0.5 * mb * np.sin(t) * np.cos(a)
            ax.plot(ex, ey, color="cyan", linewidth=2, label="Fitted rim")
        ax.plot(res["cx"], res["cy"], "r+", markersize=12, markeredgewidth=2.5, label="Predicted")
    if gt is not None:
        ax.plot(gt[0], gt[1], "o", color="lime", markersize=7, markeredgecolor="black", label="Ground truth")
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def save_pipeline_steps(img_path, mask_path, save_path):
    """Save a 4-panel walkthrough of the Lab 2 + Lab 3 pipeline on one example image."""
    img = cv2.imread(img_path)
    gt = gt_centroid_from_mask(mask_path)
    res = find_gaia_centroid(img, return_debug=True)
    if res is None:
        return

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    axes[0].imshow(res["small_rgb"])
    axes[0].set_title("1. Input Image\n(Easy/000016.png)")
    axes[0].axis("off")

    axes[1].imshow(res["blue_mask"], cmap="gray")
    axes[1].set_title("2. K-means Blue Mask\n(Lab 2 Task 1)")
    axes[1].axis("off")

    axes[2].imshow(res["blob"], cmap="gray")
    axes[2].set_title("3. Cloud + Connected Comp.\n(Lab 2 Tasks 2 & 3)")
    axes[2].axis("off")

    err_txt = ""
    if gt is not None:
        err = np.hypot(res["cx"] - gt[0], res["cy"] - gt[1])
        err_txt = f"\nError: {err:.1f} px"
    draw_result_on_ax(axes[3], img, res, gt=gt, title=f"4. Sobel + RANSAC Fit{err_txt}")
    axes[3].legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_examples_grid(dataset_dir, save_path):
    """Save a 2x3 grid of representative results across Easy, Medium, and Hard."""
    picks = [
        ("Easy", "000016.png", "Easy — Standard view"),
        ("Easy", "000067.png", "Easy — Tan Asia landmass"),
        ("Medium", "000000.png", "Medium — Perspective stretch"),
        ("Medium", "000099.png", "Medium — Dark underexposed"),
        ("Hard", "000080.png", "Hard — Black cutout occlusion"),
        ("Hard", "000002.png", "Hard — Warped ellipse + cutouts"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    for ax, (split, fname, label) in zip(axes.ravel(), picks):
        ipath = os.path.join(dataset_dir, split, "images", fname)
        mpath = os.path.join(dataset_dir, split, "masks", fname)
        img = cv2.imread(ipath)
        gt = gt_centroid_from_mask(mpath)
        res = find_gaia_centroid(img)
        if res is not None and gt is not None:
            err = np.hypot(res["cx"] - gt[0], res["cy"] - gt[1])
            title = f"{label} ({fname})\nErr = {err:.1f} px"
        else:
            title = f"{label} ({fname})\nNot detected"
        draw_result_on_ax(ax, img, res, gt=gt, title=title)
        ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_failure_cases(dataset_dir, worst_detected, save_path):
    """Save two instructive failure cases for the report discussion:
    1. A rejected extreme-haze glass-reflection frame (Hard/000138.png).
    2. The highest-error detected frame from Easy/Medium (e.g. strong skylight/beam edges).
    """
    w_split, w_fname, w_err = worst_detected
    cases = [
        ("Hard", "000138.png", "Failure 1 (Hard/000138): Heavy glass reflection & haze\n(Blue chroma & rim edges washed out)"),
        (w_split, w_fname, f"Failure 2 ({w_split}/{w_fname}): Strong skylight/beam edges\n(Background edges pull RANSAC fit)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (split, fname, desc) in zip(axes, cases):
        ipath = os.path.join(dataset_dir, split, "images", fname)
        mpath = os.path.join(dataset_dir, split, "masks", fname)
        img = cv2.imread(ipath)
        gt = gt_centroid_from_mask(mpath)
        res = find_gaia_centroid(img)
        if res is not None and gt is not None:
            err = np.hypot(res["cx"] - gt[0], res["cy"] - gt[1])
            title = f"{desc} — err = {err:.1f} px"
        else:
            title = f"{desc} — safely rejected"
        draw_result_on_ax(ax, img, res, gt=gt, title=title)
        ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_error_summary(split_errors, save_path):
    """Plot centroid pixel error distribution across Easy, Medium, and Hard."""
    splits = ["Easy", "Medium", "Hard"]
    data = [split_errors[s] for s in splits]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.boxplot(data, tick_labels=splits, showfliers=True, patch_artist=True,
               boxprops=dict(facecolor="lightblue", alpha=0.8),
               medianprops=dict(color="red", linewidth=2))
    ax.set_ylabel("Centroid Error vs Ground Truth (pixels)")
    ax.set_title("Dataset_25 Centroid Accuracy Across Difficulty Splits")
    ax.grid(True, axis="y", alpha=0.3)

    # Annotate median error cleanly above each box (at 75th percentile + offset)
    for i, s in enumerate(splits, start=1):
        med = float(np.median(split_errors[s]))
        q75 = float(np.percentile(split_errors[s], 75))
        ax.text(
            i + 0.18, q75 + 6, f"median = {med:.1f} px",
            ha="left", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85),
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def evaluate_dataset(dataset_dir):
    """Run centroid detection across Easy, Medium, Hard and export CSV + summary plots."""
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, "dataset25_centroids.csv")
    split_errors = {}
    csv_rows = []
    t0 = time.time()

    print(f"Evaluating Dataset_25 ({dataset_dir})...")
    for split in ["Easy", "Medium", "Hard"]:
        img_paths = sorted(glob.glob(os.path.join(dataset_dir, split, "images", "*.png")))
        errs = []
        failed = 0

        for ipath in img_paths:
            fname = os.path.basename(ipath)
            mpath = os.path.join(dataset_dir, split, "masks", fname)
            img = cv2.imread(ipath)
            gt = gt_centroid_from_mask(mpath)
            res = find_gaia_centroid(img)

            if res is None:
                failed += 1
                gx_s = f"{gt[0]:.2f}" if gt else ""
                gy_s = f"{gt[1]:.2f}" if gt else ""
                csv_rows.append([split, fname, "", "", gx_s, gy_s, "", "rejected"])
                continue

            if gt is not None:
                err = float(np.hypot(res["cx"] - gt[0], res["cy"] - gt[1]))
                errs.append(err)
                csv_rows.append([
                    split, fname,
                    f"{res['cx']:.2f}", f"{res['cy']:.2f}",
                    f"{gt[0]:.2f}", f"{gt[1]:.2f}",
                    f"{err:.2f}", "ok",
                ])
            else:
                csv_rows.append([split, fname, f"{res['cx']:.2f}", f"{res['cy']:.2f}", "", "", "", "ok"])

        errs_arr = np.array(errs, dtype=np.float64)
        split_errors[split] = errs_arr
        print(
            f"  {split:6s} ({len(img_paths):3d} imgs, rejected={failed:2d}): "
            f"median={np.median(errs_arr):5.2f} px | mean={np.mean(errs_arr):5.2f} px | "
            f"<10px: {np.mean(errs_arr < 10) * 100:4.1f}% | <20px: {np.mean(errs_arr < 20) * 100:4.1f}% | "
            f"<30px: {np.mean(errs_arr < 30) * 100:4.1f}%"
        )

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "image", "pred_cx", "pred_cy", "gt_cx", "gt_cy", "error_px", "status"])
        writer.writerows(csv_rows)

    # Find the worst detected frame in Easy/Medium to illustrate a real edge-distraction failure
    em_detected = [
        (r[0], r[1], float(r[6]))
        for r in csv_rows
        if r[0] in ("Easy", "Medium") and r[7] == "ok" and r[6] != ""
    ]
    worst_em = max(em_detected, key=lambda x: x[2])

    save_pipeline_steps(
        os.path.join(dataset_dir, "Easy", "images", "000016.png"),
        os.path.join(dataset_dir, "Easy", "masks", "000016.png"),
        os.path.join(OUT_DIR, "dataset25_pipeline_steps.png"),
    )
    save_examples_grid(dataset_dir, os.path.join(OUT_DIR, "dataset25_examples_grid.png"))
    save_failure_cases(dataset_dir, worst_em, os.path.join(OUT_DIR, "dataset25_failure_cases.png"))
    save_error_summary(split_errors, os.path.join(OUT_DIR, "dataset25_error_summary.png"))

    print(f"\nDone in {time.time() - t0:.1f}s. Saved CSV and plots to: {OUT_DIR}")


def run_single_image(image_path):
    """Run centroid detection on one image and save its annotated result."""
    os.makedirs(OUT_DIR, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Look for a matching mask automatically if it follows the images/ -> masks/ layout
    mask_path = image_path.replace(f"{os.sep}images{os.sep}", f"{os.sep}masks{os.sep}")
    gt = gt_centroid_from_mask(mask_path) if mask_path != image_path else None

    t0 = time.perf_counter()
    res = find_gaia_centroid(img)
    ms = (time.perf_counter() - t0) * 1000.0

    if res is None:
        print(f"{image_path}: AO could not be detected ({ms:.1f} ms).")
        return

    print(f"Image: {image_path}")
    print(f"  Predicted centroid : ({res['cx']:.2f}, {res['cy']:.2f}) px ({ms:.1f} ms)")
    if gt is not None:
        err = float(np.hypot(res["cx"] - gt[0], res["cy"] - gt[1]))
        print(f"  Ground-truth centre: ({gt[0]:.2f}, {gt[1]:.2f}) px | Error = {err:.2f} px")

    save_path = os.path.join(OUT_DIR, f"single_{os.path.basename(image_path)}")
    fig, ax = plt.subplots(figsize=(9, 5.6))
    draw_result_on_ax(ax, img, res, gt=gt, title=f"Centroid: ({res['cx']:.1f}, {res['cy']:.1f}) px")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved result to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Find AO centroid in Dataset_25 images (Lab 2 + Lab 3 methods).")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Path to Dataset_25 root folder")
    parser.add_argument("--image", default=None, help="Optional single image path instead of full dataset")
    args = parser.parse_args()

    if args.image:
        run_single_image(args.image)
    else:
        evaluate_dataset(args.dataset)


if __name__ == "__main__":
    main()
