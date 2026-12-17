# Final Project — Question 2 (Centroid & Swing Analysis)

Simple, clean scripts for **Q2a** (finding the AO's geometric centre) and **Q2b** (tracking its movement over time from a static calibrated Arducam camera).

## Files

- `ao_centroid.py` — Core calibration and detection module:
  1. Undistorts each frame using the calibrated Arducam camera matrix and distortion coefficients (`CAMERA_MATRIX`, `DIST_COEFFS`) with fast precomputed remap tables.
  2. Segments the warm yellow/orange AO using HSV colour thresholds.
  3. Fits an initial circle to the outer convex hull (skipping rim glare).
  4. Refines the circle using the outer drop in the `(Red - Blue)` warmth channel around all 360° (which ignores cool walls and bright white ceiling lights).
- `q2a_centroid.py` — Runs on a single undistorted frame, compares raw vs undistorted centres, compares basic colour-mask moments vs the edge-refined circle fit, and shows a colour-threshold failure case.
- `q2b_swing_analysis.py` — Tracks the undistorted centroid across the full video, verifies that the camera stayed static on a background window patch, tracks a 2-minute high-rate (~5 Hz) close-up window, reports shifts in both pixels and calibrated angles (degrees), exports CSVs, and saves report-ready plots.
- `q2_dataset25_centroid.py` — Finds the AO centroid on uncalibrated `Dataset_25` (Gaia) images using Lab 2 & Lab 3 methods (K-means colour segmentation, cloud/region expansion, connected components, Sobel edge detection, and RANSAC circle/ellipse fitting). Evaluates all 355 images (`Easy`, `Medium`, `Hard`) against ground-truth masks and saves plots/CSVs into `outputs_dataset25/`.
- `dataset25_centroid_walkthrough.ipynb` — Interactive step-by-step Jupyter notebook walking through every stage of `q2_dataset25_centroid.py` with inline visualizations, intermediate metrics, tricky-case comparisons, and a parameter sandbox.
- `sun_centroid_walkthrough.ipynb` — Interactive step-by-step Jupyter notebook walking through every stage of the calibrated Arducam Sun centroid pipeline (`ao_centroid.py`) with lens-undistortion visuals, polar rim unwrapping, a 60-second swing check, and an experiment sandbox.
- `q2c_height_stereo.py` — Estimates the vertical height of the AO's lowest point above the ground plane from the ground-floor upward-facing stereo video (`stereo_frames/video_left_000.mp4` & `video_right_000.mp4`), using stereo rectification, sub-pixel circle triangulation, a direct south-pole surface dot cross-check, and optional `--camera-height` / `--baseline-mm` flags. Outputs go into `outputs_q2c/`.

## How to Run

From this folder (using the `comp_vis` environment):

```bash
# Q2a: Single-frame centroid + comparison + failure case
../../comp_vis/bin/python q2a_centroid.py

# Q2b: Full-video centroid movement & swing analysis
../../comp_vis/bin/python q2b_swing_analysis.py
```

Optional flags:
- `--video /path/to/video.mp4` to run on another recording.
- `--frame N` on `q2a_centroid.py` to test a different frame.
- `--step 32` on `q2b_swing_analysis.py` for denser sampling (default `64` ≈ 1 sample every 2 seconds at 32 fps).

All plots and CSV data are saved into `outputs/`.
