"""One-shot automated evaluation of the exact logic from dataset_25_test.ipynb
across all splits (Easy, Medium, Hard) of Dataset_25.

Reports per-split and overall:
- Average calculation time per image (ms)
- Mean, median, std, min, max centroid error vs ground truth (px)
- Percentage within 10 px / 20 px / 30 px and rejected count
- Saves per-image results to outputs_dataset25/dataset25_test_eval.csv
"""

import csv
import glob
import os
import time
import cv2
import numpy as np

#Change this dataset directory to your own Dataset_25 path
DATASET_DIR = "/home/paradox/COMP_0241_labs/comp0241_26/Dataset_25"
OUT_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "outputs_dataset25", "dataset25_test_eval.csv"
)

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

    dx = bx - cx
    dy = by - cy
    u = (dx * ca + dy * sa) / rx
    v = (-dx * sa + dy * ca) / ry
    cov = float(np.mean((u * u + v * v) <= 1.12))
    if cov < 0.88:
        return -1.0

    px = cx + rx * _COS_T * ca - ry * _SIN_T * sa
    py = cy + rx * _COS_T * sa + ry * _SIN_T * ca
    in_bounds = (px >= 1) & (px < sw - 1) & (py >= 1) & (py < sh - 1)
    if np.mean(in_bounds) < 0.72:
        return -1.0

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

    align = np.abs(gx_n[iy[ok], ix[ok]] * nx[in_bounds][ok] + gy_n[iy[ok], ix[ok]] * ny[in_bounds][ok])
    mean_align = float(np.mean(align))
    hit_frac = float(np.mean(align > 0.25))
    return mean_align * (0.3 + hit_frac) * (0.85 + 0.15 * cov)


def predict_centroid(img):
    WORK_W = 320
    h, w = img.shape[:2]
    scale = WORK_W / float(w)
    small = cv2.resize(img, (WORK_W, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    valid = small.max(axis=2) > 15
    if int(np.sum(valid)) < 500:
        return None

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    a_ch, b_ch = lab[:, :, 1], lab[:, :, 2]
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # K-means clustering (exact weights from dataset_25_test.ipynb)
    K = 4
    feats = np.column_stack([
        a_ch[valid],
        b_ch[valid] * 1.5,
        s_ch[valid] * 0.35,
    ]).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    cv2.setRNGSeed(42)
    _, labels_v, centers = cv2.kmeans(feats, K, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    b_center = centers[:, 1] / 1.5
    s_center = centers[:, 2] / 0.35

    blue_ids = np.where((b_center < 120.0) & (s_center > 30.0))[0]
    if len(blue_ids) == 0:
        blue_ids = [int(np.argmin(b_center))]

    label_img = np.full((sh, sw), -1, dtype=np.int32)
    label_img[valid] = labels_v.ravel()
    raw_blue = np.isin(label_img, blue_ids).astype(np.uint8) * 255

    # Filter out neutral grey walls & tiny specks
    blue_mask = raw_blue.copy()
    B_ch, _, R_ch = cv2.split(small)
    blue_mask[(B_ch.astype(np.int16) - R_ch.astype(np.int16)) < 10] = 0
    blue_mask[(h_ch < 88) | (h_ch > 142) | (s_ch < 30)] = 0
    blue_clean = cv2.morphologyEx(
        blue_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    # Circularity filter (drops straight/rectangular window reflections)
    cnts, _ = cv2.findContours(blue_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blue_round = np.zeros_like(blue_clean)
    for c in cnts:
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        if area < 150 or perim == 0:
            continue
        circularity = 4.0 * np.pi * area / (perim * perim)
        if circularity >= 0.45:
            cv2.drawContours(blue_round, [c], -1, 255, thickness=cv2.FILLED)

    if np.sum(blue_round > 0) > 0:
        blue_clean = blue_round

    # Minimal guard: reject frame if no blue pixels remain (e.g. Hard/000138.png)
    if np.count_nonzero(blue_clean) == 0:
        return None

    # Add bright cool clouds (excluding blown-out pure-white skylight)
    cloud_mask = (valid & (v_ch >= 160) & (b_ch < 126.0) & ~((v_ch >= 244) & (s_ch <= 12))).astype(np.uint8) * 255
    cloud_mask = cv2.morphologyEx(cloud_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # 1. Get contour & convex hull from blue_clean + cloud_mask
    blob_direct = cv2.morphologyEx(
        cv2.bitwise_or(blue_clean, cloud_mask),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
    )
    contours, _ = cv2.findContours(blob_direct, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    main_contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(main_contour)
    hull_area = cv2.contourArea(hull)

    hull_mask = np.zeros((sh, sw), dtype=np.uint8)
    cv2.drawContours(hull_mask, [hull], -1, 255, 2)
    pts = main_contour.reshape(-1, 2)
    rim_pts = pts[hull_mask[pts[:, 1], pts[:, 0]] > 0]
    if len(rim_pts) < 5:
        return None

    by, bx = np.where(blue_clean > 0)
    if len(bx) > 200:
        sub = np.linspace(0, len(bx) - 1, 200).astype(np.int32)
        bx, by = bx[sub], by[sub]

    # 2. Directional Sobel edges (ignoring black borders/cutouts)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

    valid_inner = cv2.erode(valid.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))) > 0
    gx[~valid_inner] = 0.0
    gy[~valid_inner] = 0.0
    gmag = np.hypot(gx, gy)
    g95 = max(float(np.percentile(gmag[valid_inner], 95)), 1.0) if np.any(valid_inner) else 1.0
    gx_n = cv2.GaussianBlur(np.clip(gx / g95, -1.5, 1.5), (5, 5), 1.0)
    gy_n = cv2.GaussianBlur(np.clip(gy / g95, -1.5, 1.5), (5, 5), 1.0)

    # 3. RANSAC Circle + Ellipse fit scored by Sobel normal alignment
    max_area = max(hull_area * 2.4, 1500.0)
    rng = np.random.default_rng(42)
    candidates = []

    if len(rim_pts) >= 5:
        try:
            e0 = cv2.fitEllipse(rim_pts.astype(np.float32))
            s0 = score_ellipse_with_sobel(e0, gx_n, gy_n, valid_inner, bx, by, max_area)
            if s0 > 0:
                candidates.append((s0, e0))
        except cv2.error:
            pass

    for i in range(120):
        if i < 60:
            sidx = rng.choice(len(rim_pts), size=3, replace=False)
            cand = circle_from_3pts(rim_pts[sidx[0]], rim_pts[sidx[1]], rim_pts[sidx[2]])
        else:
            sidx = rng.choice(len(rim_pts), size=5, replace=False)
            try:
                cand = cv2.fitEllipse(rim_pts[sidx].astype(np.float32))
            except cv2.error:
                cand = None
        if cand is None:
            continue
        sc = score_ellipse_with_sobel(cand, gx_n, gy_n, valid_inner, bx, by, max_area)
        if sc > 0:
            candidates.append((sc, cand))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_ell = candidates[0]
    return best_ell[0][0] / scale, best_ell[0][1] / scale


def print_stats(label, errors, times_ms, total_count, rejected):
    avg_ms = float(np.mean(times_ms)) if times_ms else 0.0
    if len(errors) == 0:
        print(f"  {label:7s} | {total_count:3d} imgs | rejected={rejected:2d} | avg time={avg_ms:5.1f} ms | no valid detections")
        return
    e = np.array(errors, dtype=np.float64)
    print(
        f"  {label:7s} | {total_count:3d} imgs (rej={rejected:2d}) | "
        f"avg={avg_ms:5.1f} ms | "
        f"mean={np.mean(e):5.2f} px | median={np.median(e):5.2f} px | std={np.std(e):5.2f} px | "
        f"min={np.min(e):4.2f} | max={np.max(e):6.2f} | "
        f"<10px: {np.mean(e < 10)*100:4.1f}% | <20px: {np.mean(e < 20)*100:4.1f}% | <30px: {np.mean(e < 30)*100:4.1f}%"
    )


def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    all_errors = []
    all_times_ms = []
    all_total = 0
    all_rejected = 0
    csv_rows = []

    print(f"Running dataset_25_test logic across {DATASET_DIR}...\n")
    t_start = time.perf_counter()

    for split in ["Easy", "Medium", "Hard"]:
        img_paths = sorted(glob.glob(os.path.join(DATASET_DIR, split, "images", "*.png")))
        split_errors = []
        split_times_ms = []
        rejected = 0

        for ipath in img_paths:
            fname = os.path.basename(ipath)
            mpath = os.path.join(DATASET_DIR, split, "masks", fname)

            img = cv2.imread(ipath)
            gt_mask = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
            if img is None or gt_mask is None:
                continue

            M_gt = cv2.moments(gt_mask)
            if M_gt["m00"] == 0:
                continue
            gt_cx = M_gt["m10"] / M_gt["m00"]
            gt_cy = M_gt["m01"] / M_gt["m00"]

            # Time ONLY the centroid calculation (excluding disk image loading)
            t0 = time.perf_counter()
            res = predict_centroid(img)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            split_times_ms.append(dt_ms)

            if res is None:
                rejected += 1
                csv_rows.append([split, fname, "", "", f"{gt_cx:.2f}", f"{gt_cy:.2f}", "", f"{dt_ms:.2f}", "rejected"])
            else:
                pred_cx, pred_cy = res
                err = float(np.hypot(pred_cx - gt_cx, pred_cy - gt_cy))
                split_errors.append(err)
                csv_rows.append([
                    split, fname,
                    f"{pred_cx:.2f}", f"{pred_cy:.2f}",
                    f"{gt_cx:.2f}", f"{gt_cy:.2f}",
                    f"{err:.2f}", f"{dt_ms:.2f}", "ok",
                ])

        print_stats(split, split_errors, split_times_ms, len(img_paths), rejected)
        all_errors.extend(split_errors)
        all_times_ms.extend(split_times_ms)
        all_total += len(img_paths)
        all_rejected += rejected

    print("-" * 128)
    print_stats("OVERALL", all_errors, all_times_ms, all_total, all_rejected)
    print(f"\nTotal wall time (including image I/O): {time.perf_counter() - t_start:.2f} s")

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "image", "pred_cx", "pred_cy", "gt_cx", "gt_cy", "error_px", "time_ms", "status"])
        writer.writerows(csv_rows)
    print(f"Saved per-image results to: {OUT_CSV}")


if __name__ == "__main__":
    main()
