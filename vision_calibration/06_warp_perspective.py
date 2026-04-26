"""
06_warp_perspective.py
----------------------
Applies the homography to warp the undistorted image into a
top-down, metric view (1 pixel = SCALE mm).

Output: a rectified top-down image saved to output/

Also demonstrates how to transform individual points from
image coordinates to real-world mm.
"""

import cv2
import numpy as np
import os

# --- CONFIG ---
INPUT_IMAGE = "output/test_undistorted.jpg"  # undistorted image from step 03
OUTPUT_DIR = "output"

# Real-world canvas size (must match your dst_points in step 05)
CANVAS_W_MM = 210   # width in mm  (e.g., A4 width)  — must match dst_points in 05
CANVAS_H_MM = 297   # height in mm (e.g., A4 height) — must match dst_points in 05
SCALE = 2           # pixels per mm — must match SCALE in 07_validate_homography.py

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- LOAD DATA ---
try:
    H = np.load("calibration_data/homography_matrix.npy")
except FileNotFoundError:
    raise FileNotFoundError("homography_matrix.npy not found. Run 05_compute_homography.py first.")

img = cv2.imread(INPUT_IMAGE)
if img is None:
    raise FileNotFoundError(f"Image not found: {INPUT_IMAGE}")

print(f"Homography Matrix:\n{H}")
print(f"\nOutput scale: {SCALE} px/mm")
print(f"Output canvas: {CANVAS_W_MM}mm x {CANVAS_H_MM}mm "
      f"→ {int(CANVAS_W_MM*SCALE)}x{int(CANVAS_H_MM*SCALE)} pixels")

# --- SCALE HOMOGRAPHY FOR OUTPUT RESOLUTION ---
# If dst_points were defined in mm, scale H so that 1 unit = SCALE pixels
S = np.array([
    [SCALE, 0,     0],
    [0,     SCALE, 0],
    [0,     0,     1]
], dtype=np.float64)

H_scaled = S @ H  # now maps image pixels → output pixels

output_w = int(CANVAS_W_MM * SCALE)
output_h = int(CANVAS_H_MM * SCALE)

# --- WARP ---
warped = cv2.warpPerspective(img, H_scaled, (output_w, output_h))

out_path = os.path.join(OUTPUT_DIR, "warped_topdown.jpg")
cv2.imwrite(out_path, warped)
print(f"\nWarped image saved to: {out_path}")

# --- POINT TRANSFORMATION UTILITY ---
def image_to_world_mm(pt_image, H):
    """
    Transform a single image pixel coordinate to real-world mm.
    pt_image: (x, y) in pixels
    H: homography matrix (maps image → mm)
    Returns: (x_mm, y_mm)
    """
    pt_h = np.array([pt_image[0], pt_image[1], 1.0], dtype=np.float64)
    world_h = H @ pt_h
    return world_h[:2] / world_h[2]

# Example usage — depends on your image content
# pt_image = (320, 240)  # some pixel in your image
# world_mm = image_to_world_mm(pt_image, H)
# print(f"Pixel {pt_image} → {world_mm} mm")

# --- DISPLAY ---
display_h = 700
scale_disp = display_h / warped.shape[0]
warped_display = cv2.resize(warped, (int(warped.shape[1] * scale_disp), display_h))
cv2.putText(warped_display, f"Top-down view ({SCALE}px/mm)", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
cv2.imshow("Warped Top-Down", warped_display)
cv2.waitKey(0)
cv2.destroyAllWindows()
