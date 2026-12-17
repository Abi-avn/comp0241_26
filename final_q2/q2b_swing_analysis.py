"""Q2b: Assess the Movement (Swinging) of the AO's Centre Over Time (Arducam).

What this script does:
1. Undistorts every sampled frame using the calibrated Arducam camera matrix
   and distortion coefficients (fast precomputed remap tables).
2. Tracks the AO centroid across the entire video (default: 1 sample every ~2s).
3. Checks a fixed background architectural window patch (outside the AO region)
   to confirm the camera remained static.
4. Tracks a 2-minute high-rate window (~5 samples/sec) around the largest swing
   so we can plot the smooth oscillation and measure its period accurately.
5. Reports displacement in both pixels and calibrated angles (degrees), and
   saves CSV data + clean report-ready plots into outputs/.

Run:
    python q2b_swing_analysis.py
"""

import argparse
import csv
import os
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np

from ao_centroid import (
    CAMERA_MATRIX,
    DIST_COEFFS,
    find_ao_centroid,
    make_roi_from_result,
    make_undistort_maps,
    pixels_to_angle_deg,
    undistort_frame,
)


# DEFAULT_VIDEO = "/home/paradox/Videos/rec_00_colour.avi"
DEFAULT_VIDEO = "/home/paradox/Videos/suntest1234.mp4"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def save_csv(path, rows):
    """Save tracked centroid rows to a CSV file."""
    header = ["frame", "time_s", "cx", "cy", "radius", "moments_cx", "moments_cy"]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in rows:
            writer.writerow([int(r[0])] + [f"{val:.3f}" for val in r[1:]])


def choose_static_bg_box(frame_shape, ao_roi):
    """Pick a high-contrast background patch that does not overlap the AO ROI."""
    h, w = frame_shape[:2]
    ax0, ay0, ax1, ay1 = ao_roi
    # Candidate window regions (upper-right, upper-left, lower-right)
    candidates = [
        (int(w * 0.77), int(h * 0.12), int(w * 0.98), int(h * 0.45)),
        (int(w * 0.05), int(h * 0.12), int(w * 0.24), int(h * 0.45)),
        (int(w * 0.77), int(h * 0.55), int(w * 0.98), int(h * 0.88)),
    ]
    for bx0, by0, bx1, by1 in candidates:
        overlaps = not (bx1 <= ax0 or bx0 >= ax1 or by1 <= ay0 or by0 >= ay1)
        if not overlaps:
            return (bx0, by0, bx1, by1)
    return candidates[0]


def track_video(video_path, step=64, start_frame=0, end_frame=None, check_camera=True):
    """Track undistorted AO centroid across [start_frame, end_frame) every `step` frames."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)]).upper()

    if end_frame is None or end_frame > total_frames:
        end_frame = total_frames

    # On MJPG (every frame is a keyframe), direct seeking is fast for large steps.
    # On H.264/MP4, sequential grab() is much faster because it avoids keyframe re-decoding.
    use_seek = (codec == "MJPG") and (step >= 15)

    maps = None
    roi = None
    bg_box = None
    bg_ref = None
    bg_shifts = []
    first_valid_frame = None
    rows = []
    skipped = 0

    def process_frame(idx, raw_frame):
        nonlocal maps, roi, bg_box, bg_ref, first_valid_frame, skipped
        if maps is None:
            maps = make_undistort_maps(raw_frame.shape, CAMERA_MATRIX, DIST_COEFFS)

        frame = undistort_frame(raw_frame, maps=maps)
        res = find_ao_centroid(frame, roi=roi)
        if res is None:
            skipped += 1
            return

        if roi is None:
            roi = make_roi_from_result(res, frame.shape, pad=90)
            first_valid_frame = frame.copy()
            if check_camera:
                bg_box = choose_static_bg_box(frame.shape, roi)

        if check_camera and bg_box is not None:
            bx0, by0, bx1, by1 = bg_box
            patch = cv2.cvtColor(frame[by0:by1, bx0:bx1], cv2.COLOR_BGR2GRAY).astype(np.float32)
            if bg_ref is None:
                bg_ref = patch
                bg_shifts.append((0.0, 0.0))
            else:
                (dx, dy), _ = cv2.phaseCorrelate(bg_ref, patch)
                bg_shifts.append((dx, dy))

        rows.append((
            idx, idx / fps,
            res["cx"], res["cy"], res["r"],
            res["moments_cx"], res["moments_cy"],
        ))

    if use_seek:
        for idx in range(start_frame, end_frame, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, raw_frame = cap.read()
            if not ok:
                break
            process_frame(idx, raw_frame)
    else:
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for idx in range(start_frame, end_frame):
            if not cap.grab():
                break
            if (idx - start_frame) % step != 0:
                continue
            ok, raw_frame = cap.retrieve()
            if not ok:
                break
            process_frame(idx, raw_frame)

    cap.release()
    return {
        "rows": np.array(rows, dtype=np.float64),
        "skipped": skipped,
        "fps": fps,
        "total_frames": total_frames,
        "bg_shifts": np.array(bg_shifts, dtype=np.float64) if bg_shifts else None,
        "sample_frame": first_valid_frame,
    }


def estimate_dominant_period(time_s, signal):
    """Estimate the main oscillation period (seconds) using FFT."""
    t_grid = np.linspace(time_s[0], time_s[-1], len(time_s))
    y = np.interp(t_grid, time_s, signal)
    y = y - np.mean(y)
    dt = t_grid[1] - t_grid[0]

    freqs = np.fft.rfftfreq(len(y), d=dt)
    amps = 2.0 * np.abs(np.fft.rfft(y)) / len(y)

    # Ignore DC (0 Hz) and very slow drift (period > 60 s)
    valid = freqs >= (1.0 / 60.0)
    if not np.any(valid):
        return np.nan, freqs, amps

    best_idx = np.where(valid)[0][np.argmax(amps[valid])]
    return 1.0 / freqs[best_idx], freqs, amps


def plot_trajectory_over_time(full_rows, save_path):
    """Plot cx(t), cy(t), and radius r(t) over the entire video."""
    t_min = full_rows[:, 1] / 60.0
    cx, cy, r = full_rows[:, 2], full_rows[:, 3], full_rows[:, 4]

    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)

    series = [
        (cx, "Horizontal centre x (px)", "tab:blue"),
        (cy, "Vertical centre y (px)", "tab:orange"),
        (r, "Apparent radius r (px)", "tab:green"),
    ]
    for ax, (vals, ylabel, color) in zip(axes, series):
        mean_v = np.mean(vals)
        span_v = np.ptp(vals)
        std_v = np.std(vals)
        ax.plot(t_min, vals, color=color, linewidth=0.9)
        ax.axhline(mean_v, color="black", linestyle="--", linewidth=1, alpha=0.7)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.text(
            0.01, 0.86,
            f"mean = {mean_v:.2f} px | std = {std_v:.2f} px | peak-to-peak = {span_v:.2f} px",
            transform=ax.transAxes,
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85),
        )

    axes[0].set_title("Q2b: AO Centroid Position and Radius Over Time (Undistorted Arducam)")
    axes[-1].set_xlabel("Time (minutes)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_trajectory_2d(full_rows, sample_frame, save_path):
    """Plot 2D centroid trajectory both on the AO image and zoomed in."""
    t_min = full_rows[:, 1] / 60.0
    cx, cy = full_rows[:, 2], full_rows[:, 3]
    mean_x, mean_y = np.mean(cx), np.mean(cy)
    mean_r = np.mean(full_rows[:, 4])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))

    # Left: Overlaid on the AO image (cropped around the sphere, like Figure 3 in brief)
    h, w = sample_frame.shape[:2]
    pad = 40
    x0 = max(0, int(mean_x - mean_r - pad))
    y0 = max(0, int(mean_y - mean_r - pad))
    x1 = min(w, int(mean_x + mean_r + pad))
    y1 = min(h, int(mean_y + mean_r + pad))

    rgb_crop = cv2.cvtColor(sample_frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    axes[0].imshow(rgb_crop)
    axes[0].scatter(cx - x0, cy - y0, c=t_min, cmap="plasma", s=10, alpha=0.8)
    axes[0].plot(mean_x - x0, mean_y - y0, "c+", markersize=12, markeredgewidth=2, label="Mean centre")
    axes[0].set_title("Centroid Trajectory Overlaid on AO")
    axes[0].legend(loc="lower right")
    axes[0].axis("off")

    # Right: Zoomed-in 2D scatter showing exact pixel shift from mean
    dx = cx - mean_x
    dy = cy - mean_y
    sc1 = axes[1].scatter(dx, dy, c=t_min, cmap="plasma", s=14, alpha=0.8)
    axes[1].plot(0, 0, "k+", markersize=12, markeredgewidth=2, label="Mean centre (0, 0)")
    axes[1].axhline(0, color="gray", linestyle=":", linewidth=1)
    axes[1].axvline(0, color="gray", linestyle=":", linewidth=1)
    axes[1].invert_yaxis()  # Match image y-axis direction (down is positive)
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].set_xlabel("Horizontal shift Δx (pixels)")
    axes[1].set_ylabel("Vertical shift Δy (pixels)")
    axes[1].set_title("Zoomed 2D Centroid Displacement (Undistorted)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")
    cbar = plt.colorbar(sc1, ax=axes[1])
    cbar.set_label("Time (minutes)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_closeup_and_spectrum(closeup_rows, period_s, freqs, amps, save_path):
    """Plot a smooth 2-minute zoomed swing wave and its full-video frequency spectrum."""
    t_s = closeup_rows[:, 1]
    t_rel = t_s - t_s[0]
    cx, cy, r = closeup_rows[:, 2], closeup_rows[:, 3], closeup_rows[:, 4]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # Left: Smooth oscillations in dx, dy, dr
    axes[0].plot(t_rel, cx - np.mean(cx), label="Horizontal Δx (px)", linewidth=1.6)
    axes[0].plot(t_rel, cy - np.mean(cy), label="Vertical Δy (px)", linewidth=1.6)
    axes[0].plot(t_rel, r - np.mean(r), label="Radius Δr (px)", linewidth=1.4, linestyle="--")
    axes[0].axhline(0, color="gray", linestyle=":", linewidth=1)
    axes[0].set_xlabel(f"Elapsed time from t = {t_s[0]:.0f} s (seconds)")
    axes[0].set_ylabel("Shift from local mean (pixels)")
    axes[0].set_title("Zoomed 2-Minute Window (~5 Hz): Clear Swinging Motion")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # Right: Frequency spectrum of horizontal swing
    mask = (freqs > 0) & (freqs <= 0.25)
    axes[1].plot(freqs[mask], amps[mask], color="tab:blue", linewidth=1.6)
    if not np.isnan(period_s):
        peak_f = 1.0 / period_s
        axes[1].axvline(peak_f, color="red", linestyle="--", linewidth=1.3,
                        label=f"Dominant period ≈ {period_s:.1f} s ({peak_f:.3f} Hz)")
        axes[1].legend(loc="upper right", fontsize=9)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Horizontal oscillation amplitude (pixels)")
    axes[1].set_title("Swing Frequency Spectrum (Horizontal Δx)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Q2b: Track AO centroid movement over time.")
    parser.add_argument("--video", default=DEFAULT_VIDEO, help="Path to the input video")
    parser.add_argument("--step", type=int, default=64,
                        help="Frame stride for full video scan (64 ≈ 1 sample every 2s at 32fps)")
    parser.add_argument("--closeup-sec", type=int, default=120,
                        help="Duration (seconds) of the high-rate ~5 Hz close-up window")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Full-video scan
    print(f"Scanning full video ({args.video}) every {args.step} frames (with undistortion)...")
    t0 = time.time()
    full = track_video(args.video, step=args.step, check_camera=True)
    rows = full["rows"]
    print(f"Done in {time.time() - t0:.1f}s — tracked {len(rows)} frames, skipped {full['skipped']} frames.")

    save_csv(os.path.join(OUT_DIR, "q2b_trajectory.csv"), rows)

    # 2. Pick a full close-up window around the peak 2D displacement for a smooth ~5 Hz plot
    cx_all, cy_all = rows[:, 2], rows[:, 3]
    peak_i = int(np.argmax(np.hypot(cx_all - np.mean(cx_all), cy_all - np.mean(cy_all))))
    peak_t = rows[peak_i, 1]
    fps = full["fps"]
    win_len = int(args.closeup_sec * fps)
    win_start = max(0, min(int((peak_t - args.closeup_sec / 2.0) * fps), full["total_frames"] - win_len))
    win_end = min(full["total_frames"], win_start + win_len)

    print(f"\nTracking {args.closeup_sec}s close-up window around t={peak_t:.0f}s at ~5 Hz...")
    t1 = time.time()
    closeup = track_video(args.video, step=6, start_frame=win_start, end_frame=win_end, check_camera=False)
    c_rows = closeup["rows"]
    print(f"Done in {time.time() - t1:.1f}s — tracked {len(c_rows)} frames.")

    save_csv(os.path.join(OUT_DIR, "q2b_closeup.csv"), c_rows)

    # 3. Compute summary statistics (in pixels and calibrated camera angles)
    cx, cy, r = rows[:, 2], rows[:, 3], rows[:, 4]
    mean_x, mean_y, mean_r = np.mean(cx), np.mean(cy), np.mean(r)
    dist_from_mean = np.hypot(cx - mean_x, cy - mean_y)
    span_x, span_y = np.ptp(cx), np.ptp(cy)
    deg_x, deg_y = pixels_to_angle_deg(span_x, span_y, CAMERA_MATRIX)
    period_s, freqs, amps = estimate_dominant_period(rows[:, 1], rows[:, 2])

    print("\n================ Q2b Summary Statistics (Undistorted) ================")
    print(f"  Video duration        : {full['total_frames'] / fps / 60.0:.1f} min ({full['total_frames']} frames @ {fps:.2f} fps)")
    print(f"  Valid / skipped frames: {len(rows)} valid, {full['skipped']} skipped")
    print(f"  Mean centre (cx, cy)  : ({mean_x:.2f}, {mean_y:.2f}) px")
    print(f"  Mean radius           : {mean_r:.2f} px (std = {np.std(r):.2f}, span = {np.ptp(r):.2f} px)")
    print(f"  Horizontal shift (x)  : std = {np.std(cx):.2f} px, peak-to-peak = {span_x:.2f} px ({deg_x:.2f}°)")
    print(f"  Vertical shift   (y)  : std = {np.std(cy):.2f} px, peak-to-peak = {span_y:.2f} px ({deg_y:.2f}°)")
    print(f"  Max 2D shift from mean: {np.max(dist_from_mean):.2f} px (RMS = {np.sqrt(np.mean(dist_from_mean**2)):.2f} px)")
    print(f"  Dominant swing period : {period_s:.2f} s")
    if full["bg_shifts"] is not None:
        bg_dx = np.max(np.abs(full["bg_shifts"][:, 0]))
        bg_dy = np.max(np.abs(full["bg_shifts"][:, 1]))
        print(f"  Camera stability check: max background drift = ({bg_dx:.2f}, {bg_dy:.2f}) px")
    print("======================================================================")

    # 4. Generate plots
    plot_trajectory_over_time(rows, os.path.join(OUT_DIR, "q2b_trajectory_over_time.png"))
    plot_trajectory_2d(rows, full["sample_frame"], os.path.join(OUT_DIR, "q2b_trajectory_2d.png"))
    plot_closeup_and_spectrum(c_rows, period_s, freqs, amps, os.path.join(OUT_DIR, "q2b_swing_frequency.png"))
    print(f"Saved plots and CSVs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
