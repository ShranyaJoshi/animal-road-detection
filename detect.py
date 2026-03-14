"""
detect.py - Standalone real-time animal detection using webcam (Iriun / laptop cam).

USAGE:
    python detect.py

CONTROLS:
    Q  — quit the detection window

IRIUN WEBCAM NOTES:
    The Iriun app makes your phone camera appear as a normal webcam.
    If the wrong camera opens, change WEBCAM_INDEX below:
        0 = usually the laptop built-in webcam
        1 = first external/virtual webcam (try this for Iriun)
        2 = second external webcam

REQUIREMENTS:
    Train the model first:  python train.py
"""

import cv2
from ultralytics import YOLO

# ==============================================================
#  WEBCAM INDEX — change if Iriun camera does not open
# ==============================================================
WEBCAM_INDEX = 0     # Try 1 or 2 if this opens the wrong camera
# ==============================================================

# ==============================================================
#  MODEL PATH — path to your trained weights
# ==============================================================
MODEL_PATH = "models/animal_detect/weights/best.pt"
# If training is not done yet, you can test with the base model:
# MODEL_PATH = "yolov8n.pt"
# ==============================================================

# Confidence threshold — detections below this % are ignored
CONFIDENCE_THRESHOLD = 0.40

# Bounding box colour (BGR format)
BOX_COLOR    = (0, 255, 80)    # bright green
TEXT_COLOR   = (255, 255, 255) # white
WARN_COLOR   = (0, 0, 255)     # red for warning overlay


def run_detection():
    print("=" * 60)
    print("  Animal Road Detection — Live Webcam")
    print("=" * 60)
    print(f"\n[INFO] Loading model  : {MODEL_PATH}")
    print(f"[INFO] Webcam index   : {WEBCAM_INDEX}")
    print(f"[INFO] Confidence     : {CONFIDENCE_THRESHOLD}\n")

    # Load the trained YOLO model
    model = YOLO(MODEL_PATH)

    # Open the webcam
    cap = cv2.VideoCapture(WEBCAM_INDEX)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open webcam index {WEBCAM_INDEX}.")
        print("        Try changing WEBCAM_INDEX to 1 or 2 at the top of detect.py")
        return

    print("[INFO] Camera opened. Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to read frame. Retrying…")
            continue

        # Run YOLO inference on the frame
        results = model.predict(
            source     = frame,
            conf       = CONFIDENCE_THRESHOLD,
            device     = "cpu",
            verbose    = False,   # suppress per-frame console spam
        )

        animal_detected = False

        # Draw detections on the frame
        for result in results:
            for box in result.boxes:
                # Bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Class name and confidence
                class_id   = int(box.cls[0])
                class_name = model.names[class_id]
                confidence = float(box.conf[0])

                animal_detected = True

                # Draw rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)

                # Label text: "dog  87%"
                label = f"{class_name}  {confidence * 100:.0f}%"
                (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - lh - baseline - 4), (x1 + lw, y1), BOX_COLOR, -1)
                cv2.putText(frame, label, (x1, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)

        # Show warning banner if any animal is found
        if animal_detected:
            print("⚠  WARNING: Animal detected on road!")
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), WARN_COLOR, -1)
            cv2.putText(frame, "WARNING: Animal detected on road!",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Show FPS hint in corner
        cv2.putText(frame, "Press Q to quit", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("Animal Road Detection", frame)

        # Quit on 'q' key
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Detection stopped.")


if __name__ == "__main__":
    run_detection()
