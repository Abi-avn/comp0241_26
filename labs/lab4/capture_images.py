import cv2
import time
from pathlib import Path

# --- Config ---
CAMERA_INDEX = 2          # Same Arducam index as video_cap.py
WIDTH, HEIGHT = 1280, 720
FPS = 30
MAX_IMAGES = 28           # Lab 4 requires fewer than 30 images
AUTO_INTERVAL = 1.5       # Seconds between shots when auto-capture is on
OUTPUT_DIR = Path(__file__).parent / "example" / "my_dataset" / "images"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
if not cap.isOpened():
    raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}")

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, FPS)

print(f"Saving up to {MAX_IMAGES} images to: {OUTPUT_DIR}")
print("Controls: [SPACE] snap photo | [a] toggle auto-capture | [q] quit")

count = 0
auto_mode = False
last_capture_time = 0.0

try:
    while count < MAX_IMAGES:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame, stopping.")
            break

        now = time.time()
        should_capture = auto_mode and (now - last_capture_time >= AUTO_INTERVAL)

        # Draw status overlay on a copy so saved images stay clean
        preview = frame.copy()
        mode_text = f"AUTO ({AUTO_INTERVAL}s)" if auto_mode else "MANUAL"
        status = f"Captured: {count}/{MAX_IMAGES} | Mode: {mode_text} | SPACE: snap  A: auto  Q: quit"
        cv2.putText(preview, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Lab 4 Image Capture", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("a"):
            auto_mode = not auto_mode
            last_capture_time = now
            print(f"Auto-capture {'ON' if auto_mode else 'OFF'}")
        elif key == ord(" "):
            should_capture = True

        if should_capture:
            count += 1
            filepath = OUTPUT_DIR / f"img_{count:02d}.jpg"
            cv2.imwrite(str(filepath), frame)
            last_capture_time = now
            print(f"Saved {filepath.name} ({count}/{MAX_IMAGES})")
finally:
    cap.release()
    cv2.destroyAllWindows()
    print(f"Done! Captured {count} images in {OUTPUT_DIR}")
