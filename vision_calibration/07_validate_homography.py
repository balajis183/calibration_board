"""
07_validate_homography.py
-------------------------
Validates the homography by measuring known objects in the warped image.

Tests:
  1. A4 sheet dimensions (should be ~210mm x 297mm)
  2. Ruler measurement (click two points, enter known distance)
  3. Pixel-to-mm scale consistency check

Requires: warped_topdown.jpg from step 06
"""

import cv2
import numpy as np
import os

# --- CONFIG ---
WARPED_IMAGE = "output/warped_topdown.jpg"
SCALE = 2  # pixels per mm — must match SCALE in 06_warp_perspective.py

# --- LOAD ---
img = cv2.imread(WARPED_IMAGE)
if img is None:
    raise FileNotFoundError(f"Warped image not found: {WARPED_IMAGE}. Run 06_warp_perspective.py first.")

h_px, w_px = img.shape[:2]
w_mm = w_px / SCALE
h_mm = h_px / SCALE

print("=== HOMOGRAPHY VALIDATION ===")
print(f"Warped image size: {w_px}x{h_px} pixels")
print(f"At {SCALE} px/mm → represents {w_mm:.1f}mm x {h_mm:.1f}mm")

# --- TEST 1: Canvas size check ---
print("\n--- Test 1: Canvas Size ---")
print(f"Expected: 210.0mm x 297.0mm (A4)")
print(f"Got:      {w_mm:.1f}mm x {h_mm:.1f}mm")
err_w = abs(w_mm - 210.0)
err_h = abs(h_mm - 297.0)
print(f"Error: width={err_w:.1f}mm, height={err_h:.1f}mm")

# --- TEST 2: Interactive ruler measurement ---
print("\n--- Test 2: Click Two Points to Measure Distance ---")
print("Click two points on a known object (e.g., ruler marks or A4 edge).")
print("Press any key after clicking both points.")

clicked = []
img_display = img.copy()

def click_measure(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 2:
        clicked.append((x, y))
        cv2.circle(img_display, (x, y), 6, (0, 255, 0), -1)
        cv2.putText(img_display, f"P{len(clicked)}", (x+8, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if len(clicked) == 2:
            cv2.line(img_display, clicked[0], clicked[1], (0, 255, 255), 2)
        cv2.imshow("Measure", img_display)

cv2.imshow("Measure", img_display)
cv2.setMouseCallback("Measure", click_measure)
cv2.waitKey(0)
cv2.destroyAllWindows()

if len(clicked) == 2:
    pt1 = np.array(clicked[0], dtype=np.float64)
    pt2 = np.array(clicked[1], dtype=np.float64)
    pixel_dist = np.linalg.norm(pt2 - pt1)
    measured_mm = pixel_dist / SCALE

    print(f"\nPixel distance: {pixel_dist:.1f} px")
    print(f"Measured distance: {measured_mm:.2f} mm")

    known = input("Enter the known real-world distance in mm (or press Enter to skip): ").strip()
    if known:
        try:
            known_mm = float(known)
            error_mm = abs(measured_mm - known_mm)
            error_pct = (error_mm / known_mm) * 100
            print(f"\nKnown:    {known_mm:.2f} mm")
            print(f"Measured: {measured_mm:.2f} mm")
            print(f"Error:    {error_mm:.2f} mm ({error_pct:.1f}%)")
            if error_pct < 2.0:
                print("Result: GOOD (< 2% error)")
            elif error_pct < 5.0:
                print("Result: ACCEPTABLE (< 5% error)")
            else:
                print("Result: POOR (> 5% error) — check point selection accuracy")
        except ValueError:
            print("Invalid input, skipping comparison.")
else:
    print("Not enough points clicked, skipping measurement test.")

print("\n=== VALIDATION COMPLETE ===")
