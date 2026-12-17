"""Core helper functions to find the AO (Sun) geometric centre in a frame.

Approach:
1. Undistort the frame using the calibrated Arducam camera matrix and
   distortion coefficients (using fast precomputed remap tables).
2. Build an HSV colour mask for the warm yellow/orange AO and take the largest blob.
3. Fit an initial circle to the outer convex hull of that blob (skipping any
   bright glare bites along the rim).
4. Refine the circle using the sharp outer drop in the (Red - Blue) warmth
   channel around all 360 degrees (which ignores cool background walls and
   bright white ceiling lights), keeping rim points close to the circle.
5. Reject frames where the AO is blocked/occluded.
"""

import cv2
import numpy as np


# Calibrated Arducam intrinsic parameters (1280 x 800)
CAMERA_MATRIX = np.array([
    [910.21127641,   0.0,         668.33939748],
    [  0.0,        913.80149865,  355.49119657],
    [  0.0,          0.0,           1.0       ],
], dtype=np.float64)

DIST_COEFFS = np.array(
    [[0.03380891, -0.0593677, -0.00026845, -0.00251245, 0.0]],
    dtype=np.float64,
)

# Pre-built constants so we do not recreate them on every frame
_MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_ANGLES = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
_COS_A = np.cos(_ANGLES)[:, None]
_SIN_A = np.sin(_ANGLES)[:, None]


def make_undistort_maps(frame_shape, camera_matrix=CAMERA_MATRIX, dist_coeffs=DIST_COEFFS):
    """Precompute fast lens-undistortion maps once for a given frame size."""
    h, w = frame_shape[:2]
    return cv2.initUndistortRectifyMap(
        camera_matrix, dist_coeffs, None, camera_matrix, (w, h), cv2.CV_16SC2
    )


def undistort_frame(frame, maps=None, camera_matrix=CAMERA_MATRIX, dist_coeffs=DIST_COEFFS):
    """Remove lens distortion from a frame using precomputed maps (or on the fly)."""
    if maps is None:
        maps = make_undistort_maps(frame.shape, camera_matrix, dist_coeffs)
    return cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR)


def pixels_to_angle_deg(dx, dy, camera_matrix=CAMERA_MATRIX):
    """Convert a pixel shift (dx, dy) to angular shift in degrees using fx, fy."""
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    deg_x = float(np.degrees(np.arctan(dx / fx)))
    deg_y = float(np.degrees(np.arctan(dy / fy)))
    return deg_x, deg_y


def fit_circle(points):
    """Fit a circle (cx, cy, r) to an (N, 2) array of (x, y) edge points."""
    x = points[:, 0]
    y = points[:, 1]
    # Circle equation: x^2 + y^2 = 2*cx*x + 2*cy*y + c
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = float(sol[0]), float(sol[1])
    r = float(np.sqrt(max(sol[2] + cx * cx + cy * cy, 0.0)))
    return cx, cy, r


def get_ao_mask(bgr_img):
    """Create a clean binary mask for the warm yellow/orange AO using HSV colour."""
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    # Warm hues sit near 0..40 and wrap around 165..180 in OpenCV HSV.
    # Moderate saturation (S >= 45) handles the Arducam's cooler white balance
    # while cleanly excluding the cool blue-grey atrium background.
    lower_warm = cv2.inRange(hsv, (0, 45, 95), (40, 255, 255))
    upper_warm = cv2.inRange(hsv, (165, 45, 95), (180, 255, 255))
    mask = cv2.bitwise_or(lower_warm, upper_warm)

    # Remove tiny specks (open) and fill small dark spots inside the AO (close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _MORPH_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _MORPH_KERNEL)
    return mask


def find_ao_centroid(frame, roi=None, min_area=20000):
    """Find the AO geometric centre in a BGR image (undistorted recommended).

    Args:
        frame: BGR image (numpy array).
        roi: Optional (x0, y0, x1, y1) crop box around the AO for faster tracking.
        min_area: Minimum colour-blob area (pixels^2) to accept as the AO.

    Returns:
        A dict with keys:
            cx, cy, r              : Refined geometric centre and radius (px)
            moments_cx, moments_cy : Basic colour-mask area centroid (px)
            contour                : Largest colour-mask contour (in full-frame coords)
            edge_points            : Rim points used for the final circle fit
            mask                   : Binary colour mask (cropped to roi if given)
            roi                    : (x0, y0, x1, y1) used
        Returns None if the AO cannot be detected reliably (e.g., occluded).
    """
    h, w = frame.shape[:2]
    if roi is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, y0, x1, y1 = roi
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)

    crop = frame[y0:y1, x0:x1]
    mask = get_ao_mask(crop)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return None

    # Method 1 (baseline): area centroid from image moments of the colour mask
    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None
    moments_cx = M["m10"] / M["m00"] + x0
    moments_cy = M["m01"] / M["m00"] + y0

    # Method 2 (refined): start with a circle fit to the convex hull
    # (convex hull skips over inward glare bites along the rim)
    hull_pts = cv2.convexHull(largest).reshape(-1, 2).astype(np.float64)
    cx0, cy0, r0 = fit_circle(hull_pts)
    if r0 < 50 or r0 > min(w, h) * 0.6:
        return None

    # Sample the (Red - Blue) warmth channel along radial rays around the rim.
    # Both cool walls (R - B < 0) and bright white ceiling lights (R - B ~ 0)
    # stay low, giving a sharp outward drop around all 360 degrees of the AO.
    warmth = crop[:, :, 2].astype(np.float32) - crop[:, :, 0].astype(np.float32)
    warmth = cv2.GaussianBlur(warmth, (5, 5), 1.0)

    search_margin = max(15.0, 0.08 * r0)
    radii = np.arange(max(1.0, r0 - search_margin), r0 + search_margin + 0.5, 0.5)
    xs = (cx0 + radii[None, :] * _COS_A).astype(np.float32)
    ys = (cy0 + radii[None, :] * _SIN_A).astype(np.float32)
    profiles = cv2.remap(warmth, xs, ys, interpolation=cv2.INTER_LINEAR)

    # Strongest outward warmth drop along each ray
    drop = profiles[:, :-2] - profiles[:, 2:]
    best_idx = np.argmax(drop, axis=1) + 1
    strong = np.max(drop, axis=1) > 10.0
    if int(np.sum(strong)) < 60:
        return None

    edge_r = radii[best_idx[strong]]
    edge_a = _ANGLES[strong]
    pts = np.column_stack([
        cx0 + edge_r * np.cos(edge_a),
        cy0 + edge_r * np.sin(edge_a),
    ])

    # Fit circle and drop outlier rays (tolerance = 3% of radius handles slight
    # balloon oblateness while rejecting background clutter)
    tol = max(3.0, 0.03 * r0)
    cx, cy, r = fit_circle(pts)
    inliers = pts
    for _ in range(3):
        err = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        inliers = pts[err < tol]
        if len(inliers) < 60:
            return None
        cx, cy, r = fit_circle(inliers)

    # Shift coordinates back to the full image frame
    contour_full = largest.copy()
    contour_full[:, 0, 0] += x0
    contour_full[:, 0, 1] += y0
    inliers_full = inliers + np.array([x0, y0])

    return {
        "cx": cx + x0,
        "cy": cy + y0,
        "r": r,
        "moments_cx": moments_cx,
        "moments_cy": moments_cy,
        "contour": contour_full,
        "edge_points": inliers_full,
        "mask": mask,
        "roi": (x0, y0, x1, y1),
    }


def make_roi_from_result(result, frame_shape, pad=90):
    """Build a padded (x0, y0, x1, y1) box around the detected AO."""
    h, w = frame_shape[:2]
    cx, cy, r = result["cx"], result["cy"], result["r"]
    x0 = max(0, int(cx - r - pad))
    y0 = max(0, int(cy - r - pad))
    x1 = min(w, int(cx + r + pad))
    y1 = min(h, int(cy + r + pad))
    return (x0, y0, x1, y1)
