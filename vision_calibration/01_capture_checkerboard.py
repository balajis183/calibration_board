"""
01_capture_checkerboard.py
--------------------------
Live camera capture tool for collecting checkerboard calibration images.
Press SPACE to save a frame, ESC to quit.
"""

import cv2
import os

# --- CONFIG ---
SAVE_DIR = "calibration_images"
BOARD_SIZE = (7, 7)
CAMERA_INDEX = 0  # try 0, 1, 2 if camera not detected

os.makedirs(SAVE_DIR, exist_ok=True)

# 🔹 FIX: use CAP_DSHOW (important for Windows)
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

# 🔹 CHECK if camera opened
if not cap.isOpened():
    raise RuntimeError("❌ Camera not opening. Try CAMERA_INDEX = 1 or 2.")

count = 0

print("Press SPACE to capture, ESC to quit.")
print(f"Images will be saved to: {SAVE_DIR}/")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, BOARD_SIZE, None)

    display = frame.copy()

    if found:
        # 🔹 Subpixel refinement
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        cv2.drawChessboardCorners(display, BOARD_SIZE, corners, found)
        cv2.putText(display, "Board detected - SPACE to capture",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        cv2.putText(display, "Board NOT detected",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.putText(display, f"Captured: {count}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow("Capture Checkerboard", display)

    key = cv2.waitKey(1)
    if key == 27:  # ESC
        break
    elif key == 32:  # SPACE
        filename = os.path.join(SAVE_DIR, f"calib_{count:03d}.jpg")
        cv2.imwrite(filename, frame)

        
        print(f"Saved: {filename}")
        count += 1

cap.release()
cv2.destroyAllWindows()
print(f"Total images captured: {count}")