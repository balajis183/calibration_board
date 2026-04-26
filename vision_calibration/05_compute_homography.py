"""
05_compute_homography.py
------------------------
Computes the homography matrix from 4 image points (src) to
4 real-world coordinates (dst) in mm.

Edit the REAL_WORLD_POINTS section to match your reference object.

Outputs saved to: calibration_data/
  - homography_matrix.npy
  - homography_config.npz
"""

import cv2
import numpy as np
import os

# --- CONFIG ---
OUTPUT_DIR = "calibration_data"

# --- LOAD SOURCE POINTS (from step 04) ---
try:
    src_points = np.load(os.path.join(OUTPUT_DIR, "src_points.npy"))
except FileNotFoundError:
    raise FileNotFoundError("src_points.npy not found. Run 04_select_homography_points.py first.")

print("Source points (image pixels):\n", src_points)

# --- DEFINE REAL-WORLD COORDINATES (in mm) ---
# Edit this to match your actual reference object.
# Order MUST match the click order from step 04:
#   Top-Left → Top-Right → Bottom-Right → Bottom-Left

# Example 1: A4 sheet (210mm x 297mm)
dst_points = np.array([
    [0,   0  ],   # Top-Left
    [210, 0  ],   # Top-Right
    [210, 297],   # Bottom-Right
    [0,   297],   # Bottom-Left
], dtype=np.float32)

# Example 2: 100mm x 100mm square tile — uncomment to use
# dst_points = np.array([
#     [0,   0  ],
#     [100, 0  ],
#     [100, 100],
#     [0,   100],
# ], dtype=np.float32)

# Example 3: Custom rectangle — replace with your measurements
# dst_points = np.array([
#     [0,   0  ],
#     [W_mm, 0  ],
#     [W_mm, H_mm],
#     [0,   H_mm],
# ], dtype=np.float32)

print("\nDestination points (real-world mm):\n", dst_points)

# --- COMPUTE HOMOGRAPHY ---
H, mask = cv2.findHomography(src_points, dst_points)

print("\nHomography Matrix H:\n", H)
print("\nH maps image pixel coordinates → real-world mm coordinates")

# --- SAVE ---
os.makedirs(OUTPUT_DIR, exist_ok=True)
np.save(os.path.join(OUTPUT_DIR, "homography_matrix.npy"), H)
np.savez(
    os.path.join(OUTPUT_DIR, "homography_config.npz"),
    H=H,
    src_points=src_points,
    dst_points=dst_points
)
print(f"\nHomography data saved to: {OUTPUT_DIR}/")

# --- QUICK VALIDATION: project src points through H ---
print("\n=== VALIDATION: src → H → world (should match dst_points) ===")
for i, pt in enumerate(src_points):
    pt_h = np.array([pt[0], pt[1], 1.0])
    world_h = H @ pt_h
    world = world_h[:2] / world_h[2]
    expected = dst_points[i]
    err = np.linalg.norm(world - expected)
    print(f"  Point {i+1}: image{tuple(pt.astype(int))} → world{tuple(world.round(2))} "
          f"| expected{tuple(expected)} | error={err:.4f} mm")
