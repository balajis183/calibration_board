"""
03_undistort.py
---------------
Loads calibration data and applies undistortion to an input image.
"""

import cv2
import numpy as np
import os

# --- CONFIG ---
# INPUT_IMAGE = r"C:\Users\krishna\Desktop\vision_calibration\calibration_images\img1.jpg"
INPUT_IMAGE = os.path.join("calibration_images", "img1.jpg")
OUTPUT_DIR  = "output"
OUTPUT_NAME = "test_undistorted.jpg"
ALPHA = 0

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- LOAD CALIBRATION DATA ---
try:
    camera_matrix = np.load("calibration_data/camera_matrix.npy")
    dist_coeffs = np.load("calibration_data/dist_coeffs.npy")
except FileNotFoundError:
    raise FileNotFoundError("Calibration data not found. Run 02_calibrate_camera.py first.")

print(f"Camera Matrix:\n{camera_matrix}")
print(f"\nDistortion Coefficients:\n{dist_coeffs.ravel()}")

# --- LOAD IMAGE ---
img = cv2.imread(INPUT_IMAGE)
if img is None:
    raise FileNotFoundError(f"Image not found: {INPUT_IMAGE}")

h, w = img.shape[:2]
print(f"\nImage size: {w}x{h}")

# --- UNDISTORT ---
new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
    camera_matrix, dist_coeffs, (w, h), alpha=ALPHA
)

undistorted = cv2.undistort(img, camera_matrix, dist_coeffs, None, new_camera_matrix)

# Crop
x, y, w_roi, h_roi = roi
undistorted_cropped = undistorted[y:y+h_roi, x:x+w_roi]

# --- SAVE ---
out_path = os.path.join(OUTPUT_DIR, OUTPUT_NAME)
cv2.imwrite(out_path, undistorted_cropped)
print(f"\nUndistorted image saved to: {out_path}")

# --- DISPLAY ---
display_h = 600
scale = display_h / h

orig_resized = cv2.resize(img, (int(w * scale), display_h))
undist_resized = cv2.resize(undistorted_cropped,
                           (int(undistorted_cropped.shape[1] * scale), display_h))

cv2.putText(orig_resized, "ORIGINAL", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
cv2.putText(undist_resized, "UNDISTORTED", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

comparison = np.hstack([orig_resized, undist_resized])

cv2.imshow("Original vs Undistorted", comparison)
cv2.waitKey(0)
cv2.destroyAllWindows()
print("\nTip: Lines should look slightly straighter in undistorted image.")