"""
02_calibrate_camera copy.py
----------------------------
Detects checkerboard corners in all calibration images,
runs cv2.calibrateCamera(), and saves the calibration data.

Outputs saved to: calibration_data/
  - camera_matrix.npy
  - dist_coeffs.npy
  - calibration_results.npz  (full data including rvecs, tvecs)
"""

import cv2
import numpy as np
import glob
import os

# --- CONFIG ---
BOARD_SIZE = (7, 7)       # inner corners (columns, rows) — must match 01_capture_checkerboard.py
IMAGES_DIR = "calibration_images/*.jpg"
OUTPUT_DIR = "calibration_data"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Prepare object points: (0,0,0), (1,0,0), ..., (8,5,0)
# Units are in checkerboard squares (scale doesn't affect calibration)
objp = np.zeros((BOARD_SIZE[0] * BOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:BOARD_SIZE[0], 0:BOARD_SIZE[1]].T.reshape(-1, 2)

obj_points = []  # 3D world points
img_points = []  # 2D image points

images = glob.glob(IMAGES_DIR)
if not images:
    raise FileNotFoundError(f"No images found at: {IMAGES_DIR}")

print(f"Found {len(images)} images. Detecting corners...")

img_size = None
failed = []

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if img_size is None:
        img_size = gray.shape[::-1]  # (width, height)

    ret, corners = cv2.findChessboardCorners(gray, BOARD_SIZE, None)

    if ret:
        # Refine to sub-pixel accuracy
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        obj_points.append(objp)
        img_points.append(corners_refined)
        print(f"  [OK] {os.path.basename(fname)}")
    else:
        failed.append(fname)
        print(f"  [FAIL] {os.path.basename(fname)} — corners not detected")

print(f"\nDetected corners in {len(obj_points)}/{len(images)} images.")
if failed:
    print(f"Failed images: {[os.path.basename(f) for f in failed]}")

if len(obj_points) < 10:
    raise RuntimeError("Too few valid images. Need at least 10. Recapture with better coverage.")

# --- RUN CALIBRATION ---
print("\nRunning calibration...")
ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    obj_points, img_points, img_size, None, None
)

print("\n=== CALIBRATION RESULTS ===")
print(f"Camera Matrix:\n{camera_matrix}")
print(f"\nDistortion Coefficients:\n{dist_coeffs.ravel()}")
print(f"\nImage size used: {img_size}")

# --- REPROJECTION ERROR ---
total_error = 0
for i in range(len(obj_points)):
    projected, _ = cv2.projectPoints(
        obj_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
    )
    error = cv2.norm(img_points[i], projected, cv2.NORM_L2) / len(projected)
    total_error += error

mean_error = total_error / len(obj_points)
print(f"\nMean Reprojection Error: {mean_error:.4f} pixels")
if mean_error < 0.5:
    print("Quality: GOOD (< 0.5 px)")
elif mean_error < 1.0:
    print("Quality: ACCEPTABLE (< 1.0 px)")
else:
    print("Quality: POOR (> 1.0 px) — consider recapturing images")

# --- SAVE RESULTS ---
np.save(os.path.join(OUTPUT_DIR, "camera_matrix.npy"), camera_matrix)
np.save(os.path.join(OUTPUT_DIR, "dist_coeffs.npy"), dist_coeffs)
np.savez(
    os.path.join(OUTPUT_DIR, "calibration_results.npz"),
    camera_matrix=camera_matrix,
    dist_coeffs=dist_coeffs,
    rvecs=np.array(rvecs, dtype=object),
    tvecs=np.array(tvecs, dtype=object),
    img_size=img_size,
    reprojection_error=mean_error
)

print(f"\nCalibration data saved to: {OUTPUT_DIR}/")
