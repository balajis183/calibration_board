# Camera Calibration & Homography Pipeline

Classical OpenCV pipeline for camera calibration, undistortion, and homography-based measurement.

---

## File Structure

```
vision_calibration/
│
├── 01_capture_checkerboard.py      # Live capture tool — save calibration images
├── 02_calibrate_camera.py          # Detect corners, run calibrateCamera(), save results
├── 03_undistort.py                 # Apply undistortion, side-by-side comparison
├── 04_select_homography_points.py  # Click 4 reference points on undistorted image
├── 05_compute_homography.py        # Compute H matrix from image → real-world mm
├── 06_warp_perspective.py          # Apply warpPerspective(), get top-down metric view
├── 07_validate_homography.py       # Measure known objects, check accuracy
├── 08_debug_checklist.py           # Diagnostics: reprojection errors, point order, fixes
│
├── calibration_images/             # (created by you) checkerboard images
├── test_images/                    # (created by you) images to undistort/measure
├── calibration_data/               # (auto-created) .npy calibration outputs
└── output/                         # (auto-created) undistorted and warped images
```

---

## Run Order

```
Step 1:  01_capture_checkerboard.py   → collect 15–25 checkerboard images
Step 2:  02_calibrate_camera.py       → get camera_matrix + dist_coeffs
Step 3:  03_undistort.py              → undistort your working image
Step 4:  04_select_homography_points.py → click 4 corners of known rectangle
Step 5:  05_compute_homography.py     → compute H matrix
Step 6:  06_warp_perspective.py       → warp to top-down metric view
Step 7:  07_validate_homography.py    → validate with ruler or A4 sheet
Step 8:  08_debug_checklist.py        → run if anything looks wrong
```

---

## Key Settings to Edit

| File | Variable | What to set |
|------|----------|-------------|
| 01, 02, 02-copy, 08 | `BOARD_SIZE` | Inner corners of your checkerboard — **must be identical in all files** e.g. `(7, 7)` |
| 01 | `CAMERA_INDEX` | `0` default webcam, try `1` or `2` if not detected |
| 03 | `INPUT_IMAGE` | Path to your working image to undistort |
| 03 | `OUTPUT_NAME` | Fixed output filename — **do not change**, 04 and 06 depend on it |
| 05 | `dst_points` | Real-world mm coords of your 4 reference points |
| 06, 07 | `CANVAS_W_MM`, `CANVAS_H_MM` | Size of your reference rectangle in mm — **must match `dst_points` in 05** |
| 06, 07 | `SCALE` | Pixels per mm in output — **must be identical in both files** (default: `2`) |

---

## Validity Conditions

- Homography is only valid for objects on the **same flat plane** as your reference points
- Do **not** move the camera after computing homography — recompute if camera moves
- Always undistort before computing or applying homography
- Reprojection error target: **< 0.5 px** (acceptable: < 1.0 px)

---

## Requirements

```
pip install opencv-python numpy
```
