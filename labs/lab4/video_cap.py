import cv2
import time

# --- Config ---
CAMERA_INDEX = 3          # Change if Arducam is /dev/video2, etc.
WIDTH, HEIGHT = 1280, 720
FPS = 30
OUTPUT_FILE = f"arducam_{time.strftime('%Y%m%d_%H%M%S')}.mp4"

# Open camera with V4L2 backend (recommended for Arducam on Linux)
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
if not cap.isOpened():
    raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}")

# Request MJPG, resolution, and FPS
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, FPS)

# Read back actual negotiated settings so VideoWriter matches
actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
print(f"Recording {actual_w}x{actual_h} @ {actual_fps:.1f} FPS -> {OUTPUT_FILE}")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_FILE, fourcc, actual_fps, (actual_w, actual_h))

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame, stopping.")
            break

        out.write(frame)
        cv2.imshow("Arducam Recording (press 'q' to stop)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Saved to {OUTPUT_FILE}")