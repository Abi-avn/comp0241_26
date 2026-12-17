"""Q2a: Determine the Geometric Centre of the AO in Images (Arducam).

Demonstrates:
1. Undistorting the Arducam frame with its calibrated camera matrix and
   distortion coefficients, then finding the AO's geometric centre and radius.
2. Comparing raw vs undistorted centroid coordinates.
3. Comparing a basic colour-mask centroid (cv2.moments) against our 360-degree
   edge-refined circle fit.
4. Showing a failure case (e.g. overly strict colour saturation threshold on
   cooler Arducam white balance, or an optional occluded frame via CLI).

Run:
    python q2a_centroid.py
"""

import argparse
import os
import time
import cv2
import matplotlib.pyplot as plt

from ao_centroid import (
    CAMERA_MATRIX,
    DIST_COEFFS,
    find_ao_centroid,
    make_undistort_maps,
    undistort_frame,
)


# DEFAULT_VIDEO = "/home/paradox/Videos/rec_00_colour.avi"
DEFAULT_VIDEO = "/home/paradox/Videos/suntest1234.mp4"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def read_frame(video_path, frame_idx):
    """Grab a single frame by index from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_idx} from {video_path}")
    return frame


def save_main_result(frame, res, save_path):
    """Save the undistorted image with the fitted circle and geometric centre."""
    vis = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cx, cy, r = res["cx"], res["cy"], res["r"]

    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.imshow(vis)
    circle = plt.Circle((cx, cy), r, color="cyan", fill=False, linewidth=2, label="Fitted AO rim")
    ax.add_patch(circle)
    ax.plot(cx, cy, "r+", markersize=14, markeredgewidth=2.5, label=f"Centroid ({cx:.2f}, {cy:.2f})")
    ax.annotate(
        f"Centre: ({cx:.1f}, {cy:.1f}) px\nRadius: {r:.1f} px",
        xy=(cx, cy),
        xytext=(cx + 80, cy - 110),
        color="white",
        fontsize=10,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.7),
        arrowprops=dict(arrowstyle="->", color="red", lw=2),
    )
    ax.set_title("Q2a: Geometric Centre of the AO (Undistorted Arducam Frame)")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_method_comparison(frame, res, save_path):
    """Zoomed comparison: basic colour-mask moments vs edge-refined circle fit."""
    cx, cy, r = res["cx"], res["cy"], res["r"]
    mx, my = res["moments_cx"], res["moments_cy"]
    h, w = frame.shape[:2]

    pad = 45
    x0 = max(0, int(cx - r - pad))
    y0 = max(0, int(cy - r - pad))
    x1 = min(w, int(cx + r + pad))
    y1 = min(h, int(cy + r + pad))

    rgb_crop = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    contour = res["contour"].reshape(-1, 2) - [x0, y0]
    edges = res["edge_points"] - [x0, y0]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))

    # Left: Colour-mask contour + moments centroid
    axes[0].imshow(rgb_crop)
    axes[0].plot(contour[:, 0], contour[:, 1], color="lime", linewidth=1.8, label="HSV colour contour")
    axes[0].plot(mx - x0, my - y0, "yo", markersize=9, markeredgecolor="black",
                 label=f"Moments ({mx:.1f}, {my:.1f})")
    axes[0].set_title("Baseline: Colour Mask Moments\n(Rim glare bites into mask contour)")
    axes[0].legend(loc="lower center", fontsize=9)
    axes[0].axis("off")

    # Right: Edge-refined circle fit
    axes[1].imshow(rgb_crop)
    axes[1].scatter(edges[:, 0], edges[:, 1], s=10, color="lime", label="Detected rim edges (360°)")
    circle = plt.Circle((cx - x0, cy - y0), r, color="cyan", fill=False, linewidth=2, label="Fitted circle")
    axes[1].add_patch(circle)
    axes[1].plot(cx - x0, cy - y0, "ro", markersize=9, markeredgecolor="white",
                 label=f"Circle centre ({cx:.1f}, {cy:.1f})")
    axes[1].plot(mx - x0, my - y0, "yo", markersize=7, alpha=0.8, markeredgecolor="black",
                 label=f"Moments shift: ({mx - cx:+.1f}, {my - cy:+.1f}) px")
    axes[1].set_title("Refined: Edge-Based Circle Fit\n(Bridges glare & locks onto full rim)")
    axes[1].legend(loc="lower center", fontsize=9)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_failure_case(frame, res_good, save_path):
    """Show a realistic failure case: fixed high-saturation HSV threshold failing
    under cooler Arducam white balance / overexposure."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # A strict saturation threshold (S >= 100) that worked on warmer cameras
    # drops most of the sphere on the cooler-balanced Arducam image.
    strict_mask = cv2.inRange(hsv, (0, 100, 110), (30, 255, 255))
    contours, _ = cv2.findContours(strict_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bad_cx = bad_cy = None
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        M = cv2.moments(biggest)
        if M["m00"] > 0:
            bad_cx, bad_cy = M["m10"] / M["m00"], M["m01"] / M["m00"]

    vis = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    axes[0].imshow(strict_mask, cmap="gray")
    axes[0].set_title("Failure Case: Strict Colour Mask (S ≥ 100)\nCool white balance & bright glare break mask")
    axes[0].axis("off")

    axes[1].imshow(vis)
    axes[1].plot(res_good["cx"], res_good["cy"], "c+", markersize=14, markeredgewidth=2.5,
                 label=f"True centre ({res_good['cx']:.1f}, {res_good['cy']:.1f})")
    if bad_cx is not None:
        err = ((bad_cx - res_good["cx"]) ** 2 + (bad_cy - res_good["cy"]) ** 2) ** 0.5
        axes[1].plot(bad_cx, bad_cy, "ro", markersize=9, markeredgecolor="white",
                     label=f"Failed moments ({bad_cx:.1f}, {bad_cy:.1f}) — error {err:.1f} px")
    axes[1].set_title("Resulting Centroid Error Under Broken Mask")
    axes[1].legend(loc="lower right", fontsize=9)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Q2a: Find the AO geometric centre in a single frame.")
    parser.add_argument("--video", default=DEFAULT_VIDEO, help="Path to the input video")
    parser.add_argument("--frame", type=int, default=0, help="Frame index for the main result")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    raw_frame = read_frame(args.video, args.frame)
    maps = make_undistort_maps(raw_frame.shape, CAMERA_MATRIX, DIST_COEFFS)

    t0 = time.perf_counter()
    frame = undistort_frame(raw_frame, maps=maps)
    res = find_ao_centroid(frame)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Also measure raw (distorted) frame to quantify calibration effect
    res_raw = find_ao_centroid(raw_frame)

    if res is None:
        print(f"Frame {args.frame}: AO not detected.")
        return

    print(f"=== Q2a Single-Frame Result (Frame {args.frame}, Undistorted Arducam) ===")
    print(f"  Refined circle centre : ({res['cx']:.2f}, {res['cy']:.2f}) px, radius = {res['r']:.2f} px")
    if res_raw is not None:
        print(f"  Before undistortion   : ({res_raw['cx']:.2f}, {res_raw['cy']:.2f}) px, radius = {res_raw['r']:.2f} px")
        print(f"  Undistortion shift    : ({res['cx'] - res_raw['cx']:+.2f}, {res['cy'] - res_raw['cy']:+.2f}) px, Δr = {res['r'] - res_raw['r']:+.2f} px")
    print(f"  Basic moments centre  : ({res['moments_cx']:.2f}, {res['moments_cy']:.2f}) px")
    print(f"  Rim inlier points     : {len(res['edge_points'])} / 180 rays")
    print(f"  Processing time       : {elapsed_ms:.1f} ms (undistort + detect)")

    save_main_result(frame, res, os.path.join(OUT_DIR, "q2a_centroid.png"))
    save_method_comparison(frame, res, os.path.join(OUT_DIR, "q2a_moments_vs_circle.png"))
    save_failure_case(frame, res, os.path.join(OUT_DIR, "q2a_failure_case.png"))

    print(f"\nSaved figures to: {OUT_DIR}")


if __name__ == "__main__":
    main()
