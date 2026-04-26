"""
04_select_homography_points.py
------------------------------
Interactive tool to click 4 reference points on the undistorted image.
Points must be corners of a known real-world rectangle (e.g., A4 sheet).

Click order: Top-Left → Top-Right → Bottom-Right → Bottom-Left (clockwise)

Saves selected points to: calibration_data/src_points.npy
"""

import cv2
import numpy as np
import os

# --- CONFIG ---
INPUT_IMAGE = "output/test_undistorted.jpg"  # use the undistorted image
OUTPUT_DIR = "calibration_data"

os.makedirs(OUTPUT_DIR, exist_ok=True)

clicked_points = []
LABELS = ["TL (Top-Left)", "TR (Top-Right)", "BR (Bottom-Right)", "BL (Bottom-Left)"]
COLORS = [
    (255, 0,   0  ),  # Blue  — TL
    (0,   255, 0  ),  # Green — TR
    (0,   0,   255),  # Red   — BR
    (0,   255, 255),  # Cyan  — BL
]

img = cv2.imread(INPUT_IMAGE)
if img is None:
    raise FileNotFoundError(f"Image not found: {INPUT_IMAGE}")

img_display = img.copy()

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(clicked_points) < 4:
        idx = len(clicked_points)
        clicked_points.append([x, y])
        color = COLORS[idx]
        label = LABELS[idx]

        cv2.circle(img_display, (x, y), 8, color, -1)
        cv2.putText(img_display, f"{idx+1}:{label.split()[0]}", (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        print(f"Point {idx+1} ({label}): ({x}, {y})")

        # Draw polygon as points are added
        if len(clicked_points) > 1:
            pts = np.array(clicked_points, dtype=np.int32)
            cv2.polylines(img_display, [pts], isClosed=(len(clicked_points)==4),
                          color=(255, 255, 0), thickness=2)

        cv2.imshow("Select 4 Points", img_display)

        if len(clicked_points) == 4:
            print("\nAll 4 points selected.")
            print("Points (pixel coords):", clicked_points)

print("=== POINT SELECTION ===")
print("Click in this order:")
for i, label in enumerate(LABELS):
    print(f"  {i+1}. {label}")
print("\nPress any key after selecting all 4 points to save and exit.")

cv2.imshow("Select 4 Points", img_display)
cv2.setMouseCallback("Select 4 Points", click_event)
cv2.waitKey(0)
cv2.destroyAllWindows()

if len(clicked_points) != 4:
    raise RuntimeError(f"Expected 4 points, got {len(clicked_points)}. Please rerun and click exactly 4.")

src_points = np.array(clicked_points, dtype=np.float32)
save_path = os.path.join(OUTPUT_DIR, "src_points.npy")
np.save(save_path, src_points)
print(f"\nSource points saved to: {save_path}")
print("Points:\n", src_points)
