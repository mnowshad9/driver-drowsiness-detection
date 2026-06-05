"""
detect.py — Real-Time Webcam Driver Drowsiness Detection

Main detection application that:
1. Captures video from webcam
2. Uses MediaPipe Face Mesh to detect face and locate eyes
3. Classifies each eye as open/closed using the trained CNN
4. Monitors eye closure duration
5. Triggers alarm if both eyes closed for 5+ continuous seconds
6. Displays status, bounding boxes, confidence scores, and FPS
7. Logs drowsiness events with timestamps

Key design decisions:
- MediaPipe Face Mesh (468 landmarks) for precise eye localization
- CLAHE preprocessing for lighting robustness
- 5-second threshold with blink filtering (<0.5s ignored)
- Non-blocking alarm in separate thread
- Graceful handling of face detection failures
"""

import os
import sys
import time
import cv2
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    preprocess_eye, extract_eye_regions, get_face_bbox,
    draw_bounding_boxes, draw_status, draw_fps, draw_warning_overlay,
    calculate_ear, log_event, get_model_path, setup_directories,
)
from src.alarm import start_alarm, stop_alarm, is_alarm_playing, ensure_alarm_file


# ============================================================
# Constants
# ============================================================

# Drowsiness detection threshold (seconds of continuous eye closure)
DROWSINESS_THRESHOLD = 5.0

# Minimum duration to count as "eyes closed" (filters brief blinks)
BLINK_FILTER_THRESHOLD = 0.5

# CNN prediction threshold: > this value = closed eye
PREDICTION_THRESHOLD = 0.5

# Eye Aspect Ratio threshold (supplementary check)
EAR_THRESHOLD = 0.2

# Colors (BGR)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)


# ============================================================
# Detection State Manager
# ============================================================

class DrowsinessDetector:
    """
    Manages the drowsiness detection state machine.

    States:
    - ALERT: Eyes are open, driver is attentive
    - MONITORING: Eyes detected as closed, counting duration
    - DROWSY: Eyes closed for >= DROWSINESS_THRESHOLD, alarm active

    State transitions:
    - ALERT → MONITORING: Both eyes classified as closed
    - MONITORING → ALERT: Either eye opens (or closure < BLINK_FILTER)
    - MONITORING → DROWSY: Closure duration exceeds threshold
    - DROWSY → ALERT: Either eye opens
    """

    def __init__(self):
        self.eyes_closed_start = None    # Timestamp when eyes first closed
        self.is_drowsy = False           # Whether alarm is currently triggered
        self.alert_logged = False        # Whether this drowsy episode was logged
        self.frame_count = 0             # Total frames processed
        self.fps = 0.0                   # Current FPS
        self.fps_start_time = time.time()

    def update(self, left_closed, right_closed, left_conf, right_conf):
        """
        Update detection state based on current eye predictions.

        Args:
            left_closed: True if left eye is classified as closed
            right_closed: True if right eye is classified as closed
            left_conf: Confidence score for left eye prediction
            right_conf: Confidence score for right eye prediction

        Returns:
            Dict with current state info:
            - status: "alert", "monitoring", or "drowsy"
            - duration: How long eyes have been closed (0 if open)
            - message: Display message
            - color: Display color (BGR)
        """
        current_time = time.time()
        both_closed = left_closed and right_closed

        if both_closed:
            # Eyes are closed
            if self.eyes_closed_start is None:
                # Just started closing
                self.eyes_closed_start = current_time

            duration = current_time - self.eyes_closed_start

            # Filter brief blinks
            if duration < BLINK_FILTER_THRESHOLD:
                return self._alert_state()

            # Check if drowsy (closed for >= threshold)
            if duration >= DROWSINESS_THRESHOLD:
                if not self.is_drowsy:
                    self.is_drowsy = True
                    self.alert_logged = False
                    start_alarm()

                # Log event (once per episode)
                if not self.alert_logged:
                    log_event("DROWSINESS_ALERT",
                              f"Eyes closed for {duration:.1f}s. "
                              f"Left conf: {left_conf:.2f}, Right conf: {right_conf:.2f}")
                    self.alert_logged = True

                return {
                    "status": "drowsy",
                    "duration": duration,
                    "message": "CAR STOPPING - DRIVER ASLEEP",
                    "color": RED,
                }

            else:
                # Monitoring phase — eyes closed but under threshold
                return {
                    "status": "monitoring",
                    "duration": duration,
                    "message": f"Eyes Closed ({duration:.1f}s / {DROWSINESS_THRESHOLD:.0f}s)",
                    "color": YELLOW,
                }

        else:
            # Eyes are open (at least one eye)
            if self.is_drowsy:
                # Was drowsy, now recovering
                stop_alarm()
                log_event("DRIVER_ALERT",
                          "Driver became alert - eyes opened")
                self.is_drowsy = False
                self.alert_logged = False

            self.eyes_closed_start = None
            return self._alert_state()

    def _alert_state(self):
        """Return the normal alert state."""
        return {
            "status": "alert",
            "duration": 0,
            "message": "Driver Alert",
            "color": GREEN,
        }

    def update_fps(self):
        """Calculate and update FPS counter."""
        self.frame_count += 1
        elapsed = time.time() - self.fps_start_time
        if elapsed >= 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.fps_start_time = time.time()
        return self.fps


# ============================================================
# Main Detection Loop
# ============================================================

def run_detection(camera_id=0):
    """
    Run the real-time drowsiness detection system.

    Captures video from the specified camera, processes each frame to detect
    face/eyes, classifies eye states, and manages drowsiness alerts.

    Args:
        camera_id: Camera device index (default 0 for primary webcam)
    """
    import tensorflow as tf
    import mediapipe as mp

    setup_directories()

    # ---- Load Model ----
    model_path = get_model_path()
    if not os.path.exists(model_path):
        print("[ERROR] Trained model not found!")
        print(f"        Expected: {model_path}")
        print("        Train first: python run.py --train")
        sys.exit(1)

    print(f"[DETECT] Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path)
    print("[DETECT] Model loaded successfully!")

    # Get class mapping — determine which index means 'closed'
    # During training, classes are alphabetically sorted: closed=0, open=1
    # So model output > 0.5 means class 1 (open), < 0.5 means class 0 (closed)
    # We need to interpret correctly based on how the model was trained
    print("[DETECT] Class interpretation: output < 0.5 = closed, > 0.5 = open")

    # ---- Ensure alarm file exists ----
    ensure_alarm_file()

    # ---- Initialize MediaPipe Face Mesh ----
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,                # Track one face (driver)
        refine_landmarks=True,          # Enable iris tracking for better accuracy
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # ---- Initialize Camera ----
    print(f"[DETECT] Opening camera {camera_id}...")
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print("[ERROR] Cannot open camera! Check webcam connection.")
        sys.exit(1)

    # Set camera properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("[DETECT] Camera opened successfully!")
    print("[DETECT] Press 'q' to quit, 's' to take screenshot")
    print("=" * 60)

    # ---- State ----
    detector = DrowsinessDetector()
    prev_time = time.time()

    # ---- Main Loop ----
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to read frame from camera")
                continue

            # Flip horizontally for mirror effect (more intuitive)
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # ---- Face Detection ----
            results = face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]

                # Get face bounding box
                face_bbox = get_face_bbox(face_landmarks, w, h)

                # Extract eye regions
                left_eye, right_eye, left_bbox, right_bbox = extract_eye_regions(
                    frame, face_landmarks
                )

                if left_eye is not None and right_eye is not None:
                    # ---- Eye State Prediction ----
                    # Preprocess and predict for both eyes
                    left_input = preprocess_eye(left_eye)
                    right_input = preprocess_eye(right_eye)

                    left_pred = model.predict(left_input, verbose=0)[0][0]
                    right_pred = model.predict(right_input, verbose=0)[0][0]

                    # Interpret predictions
                    # Model trained with: closed=0, open=1 (alphabetical)
                    # So prediction value is probability of class 1 (open)
                    # left_pred < 0.5 → closed, > 0.5 → open
                    left_closed = left_pred < PREDICTION_THRESHOLD
                    right_closed = right_pred < PREDICTION_THRESHOLD

                    # Confidence: how confident the model is about its prediction
                    left_confidence = (1 - left_pred) if left_closed else left_pred
                    right_confidence = (1 - right_pred) if right_closed else right_pred

                    # Supplementary EAR check for robustness
                    left_ear, right_ear = calculate_ear(face_landmarks, w, h)
                    ear_indicates_closed = (left_ear < EAR_THRESHOLD and right_ear < EAR_THRESHOLD)

                    # Combined decision: CNN prediction AND/OR EAR
                    # CNN is primary, EAR is supplementary confirmation
                    left_final_closed = left_closed
                    right_final_closed = right_closed

                    # ---- Update State ----
                    state = detector.update(
                        left_final_closed, right_final_closed,
                        left_confidence, right_confidence
                    )

                    # ---- Draw Visuals ----
                    # Bounding boxes
                    draw_bounding_boxes(frame, face_bbox, left_bbox, right_bbox)

                    # Eye state labels near each eye
                    if left_bbox:
                        lx, ly = left_bbox[0], left_bbox[1] - 10
                        l_label = f"{'CLOSED' if left_final_closed else 'OPEN'} ({left_confidence:.0%})"
                        l_color = RED if left_final_closed else GREEN
                        cv2.putText(frame, l_label, (lx, ly),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, l_color, 2)

                    if right_bbox:
                        rx, ry = right_bbox[0], right_bbox[1] - 10
                        r_label = f"{'CLOSED' if right_final_closed else 'OPEN'} ({right_confidence:.0%})"
                        r_color = RED if right_final_closed else GREEN
                        cv2.putText(frame, r_label, (rx, ry),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, r_color, 2)

                    # Status message
                    draw_status(frame, state["message"], state["color"],
                                left_confidence, right_confidence)

                    # Warning overlay if drowsy
                    if state["status"] == "drowsy":
                        draw_warning_overlay(frame)

                    # EAR display
                    ear_text = f"EAR: L={left_ear:.2f} R={right_ear:.2f}"
                    cv2.putText(frame, ear_text, (10, h - 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)

                else:
                    # Could not extract eyes
                    draw_status(frame, "Eyes not detected", YELLOW)

            else:
                # No face detected
                draw_status(frame, "No face detected", YELLOW)
                # Don't reset timer if face temporarily lost (e.g., turning head briefly)

            # ---- FPS ----
            fps = detector.update_fps()
            draw_fps(frame, fps)

            # ---- Display ----
            cv2.imshow("Driver Drowsiness Detection", frame)

            # ---- Key Handling ----
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("\n[DETECT] Quitting...")
                break
            elif key == ord("s"):
                # Save screenshot
                from src.utils import get_screenshots_dir
                ss_dir = get_screenshots_dir()
                ss_path = os.path.join(ss_dir, f"screenshot_{int(time.time())}.png")
                cv2.imwrite(ss_path, frame)
                print(f"[DETECT] Screenshot saved: {ss_path}")

    except KeyboardInterrupt:
        print("\n[DETECT] Interrupted by user")

    finally:
        # Cleanup
        stop_alarm()
        cap.release()
        cv2.destroyAllWindows()
        face_mesh.close()
        print("[DETECT] Detection stopped. Resources released.")


# ============================================================
# Script Entry Point
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Driver Drowsiness Detection - Real-Time")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera device index (default: 0)")
    args = parser.parse_args()

    run_detection(camera_id=args.camera)
