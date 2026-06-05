"""
utils.py — Utility Functions for Driver Drowsiness Detection System

Provides helper functions for:
- Image preprocessing (resize, grayscale, CLAHE normalization)
- Eye region extraction from MediaPipe Face Mesh landmarks
- Bounding box drawing on frames
- Event logging to CSV
- Eye Aspect Ratio (EAR) calculation
- Directory setup
"""

import os
import csv
import cv2
import numpy as np
from datetime import datetime

# ============================================================
# Constants
# ============================================================

# Target size for eye images fed into the CNN
EYE_IMG_SIZE = (64, 64)

# MediaPipe Face Mesh landmark indices for left and right eyes
# These define the contour around each eye for ROI extraction
LEFT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133,
                    173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249,
                     263, 466, 388, 387, 386, 385, 384, 398]

# EAR landmark indices (6 points per eye for aspect ratio)
LEFT_EYE_EAR = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]

# Log file path
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
LOG_FILE = os.path.join(LOG_DIR, "drowsiness_log.csv")


# ============================================================
# Directory Setup
# ============================================================

def setup_directories(base_dir=None):
    """
    Create all required project directories if they don't exist.
    
    Args:
        base_dir: Root directory of the project. If None, uses parent of src/.
    """
    if base_dir is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    dirs = [
        os.path.join(base_dir, "dataset", "train", "open"),
        os.path.join(base_dir, "dataset", "train", "closed"),
        os.path.join(base_dir, "dataset", "test", "open"),
        os.path.join(base_dir, "dataset", "test", "closed"),
        os.path.join(base_dir, "models", "checkpoints"),
        os.path.join(base_dir, "logs"),
        os.path.join(base_dir, "screenshots"),
    ]

    for d in dirs:
        os.makedirs(d, exist_ok=True)


# ============================================================
# Image Preprocessing
# ============================================================

def preprocess_eye(image, target_size=EYE_IMG_SIZE):
    """
    Preprocess an eye region image for CNN prediction.

    Steps:
        1. Convert to grayscale (if color)
        2. Apply CLAHE for lighting normalization
        3. Resize to target dimensions
        4. Normalize pixel values to [0, 1]
        5. Reshape for model input (batch_size, height, width, channels)

    Args:
        image: BGR or grayscale eye region image (numpy array)
        target_size: Tuple (width, height) for resize

    Returns:
        Preprocessed image array of shape (1, height, width, 1) ready for prediction
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # This normalizes lighting variations across different conditions
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)

    # Resize to model input size
    resized = cv2.resize(enhanced, target_size, interpolation=cv2.INTER_AREA)

    # Normalize to [0, 1] range
    normalized = resized.astype(np.float32) / 255.0

    # Reshape: add batch and channel dimensions → (1, 64, 64, 1)
    return normalized.reshape(1, target_size[1], target_size[0], 1)


def preprocess_eye_for_training(image, target_size=EYE_IMG_SIZE):
    """
    Preprocess eye image for training dataset preparation (without batch dimension).

    Args:
        image: BGR or grayscale eye image
        target_size: Tuple (width, height) for resize

    Returns:
        Preprocessed grayscale image of shape (height, width) as uint8
    """
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)
    resized = cv2.resize(enhanced, target_size, interpolation=cv2.INTER_AREA)

    return resized


# ============================================================
# Eye Region Extraction
# ============================================================

def extract_eye_regions(frame, face_landmarks, padding=10):
    """
    Extract left and right eye regions from a frame using MediaPipe Face Mesh landmarks.

    Uses the landmark indices to compute a bounding rectangle around each eye,
    adds padding for context, and crops the region from the frame.

    Args:
        frame: BGR video frame (numpy array)
        face_landmarks: MediaPipe face landmarks object
        padding: Extra pixels around the eye bounding box for context

    Returns:
        Tuple of (left_eye_img, right_eye_img, left_eye_bbox, right_eye_bbox)
        where each bbox is (x, y, w, h). Returns (None, None, None, None)
        if extraction fails.
    """
    h, w = frame.shape[:2]

    try:
        # Extract left eye region
        left_eye_img, left_bbox = _extract_single_eye(
            frame, face_landmarks, LEFT_EYE_INDICES, w, h, padding
        )

        # Extract right eye region
        right_eye_img, right_bbox = _extract_single_eye(
            frame, face_landmarks, RIGHT_EYE_INDICES, w, h, padding
        )

        return left_eye_img, right_eye_img, left_bbox, right_bbox

    except Exception:
        return None, None, None, None


def _extract_single_eye(frame, face_landmarks, indices, img_w, img_h, padding):
    """
    Extract a single eye region given its landmark indices.

    Args:
        frame: Video frame
        face_landmarks: MediaPipe landmarks
        indices: List of landmark indices for this eye
        img_w: Frame width
        img_h: Frame height
        padding: Padding pixels

    Returns:
        Tuple of (eye_image, (x, y, w, h)) bounding box
    """
    # Get pixel coordinates for all eye landmarks
    points = []
    for idx in indices:
        lm = face_landmarks.landmark[idx]
        x = int(lm.x * img_w)
        y = int(lm.y * img_h)
        points.append((x, y))

    points = np.array(points)

    # Compute bounding rectangle with padding
    x_min = max(0, np.min(points[:, 0]) - padding)
    y_min = max(0, np.min(points[:, 1]) - padding)
    x_max = min(img_w, np.max(points[:, 0]) + padding)
    y_max = min(img_h, np.max(points[:, 1]) + padding)

    # Crop the eye region
    eye_img = frame[y_min:y_max, x_min:x_max]

    # Ensure the crop is valid
    if eye_img.size == 0:
        return None, None

    bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
    return eye_img, bbox


def get_face_bbox(face_landmarks, img_w, img_h, padding=20):
    """
    Compute a bounding box around the entire face from MediaPipe landmarks.

    Args:
        face_landmarks: MediaPipe face landmarks
        img_w: Frame width
        img_h: Frame height
        padding: Extra padding pixels

    Returns:
        Tuple (x, y, w, h) for the face bounding box
    """
    xs = [int(lm.x * img_w) for lm in face_landmarks.landmark]
    ys = [int(lm.y * img_h) for lm in face_landmarks.landmark]

    x_min = max(0, min(xs) - padding)
    y_min = max(0, min(ys) - padding)
    x_max = min(img_w, max(xs) + padding)
    y_max = min(img_h, max(ys) + padding)

    return (x_min, y_min, x_max - x_min, y_max - y_min)


# ============================================================
# Drawing Functions
# ============================================================

def draw_bounding_boxes(frame, face_bbox, left_eye_bbox, right_eye_bbox):
    """
    Draw colored bounding boxes around the face and both eyes.

    Colors:
        - Face: Green (0, 255, 0)
        - Left eye: Cyan (255, 255, 0)
        - Right eye: Yellow (0, 255, 255)

    Args:
        frame: BGR video frame to draw on (modified in-place)
        face_bbox: (x, y, w, h) for face
        left_eye_bbox: (x, y, w, h) for left eye
        right_eye_bbox: (x, y, w, h) for right eye
    """
    # Draw face bounding box (green)
    if face_bbox:
        x, y, w, h = face_bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Draw left eye bounding box (cyan)
    if left_eye_bbox:
        x, y, w, h = left_eye_bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)

    # Draw right eye bounding box (yellow)
    if right_eye_bbox:
        x, y, w, h = right_eye_bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)


def draw_status(frame, status_text, color, confidence_left=None, confidence_right=None):
    """
    Draw status text and confidence scores on the frame.

    Args:
        frame: BGR video frame to draw on
        status_text: Main status message (e.g., "Driver Alert")
        color: BGR color tuple for the text
        confidence_left: Confidence score for left eye (0-1)
        confidence_right: Confidence score for right eye (0-1)
    """
    h, w = frame.shape[:2]

    # Main status text — large, centered at top
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2 if len(status_text) < 30 else 0.8
    thickness = 3

    # Get text size for centering
    (text_w, text_h), _ = cv2.getTextSize(status_text, font, font_scale, thickness)
    x = (w - text_w) // 2
    y = 50

    # Draw shadow for better visibility
    cv2.putText(frame, status_text, (x + 2, y + 2), font, font_scale, (0, 0, 0), thickness + 2)
    cv2.putText(frame, status_text, (x, y), font, font_scale, color, thickness)

    # Confidence scores
    if confidence_left is not None:
        conf_text = f"Left Eye: {confidence_left:.1%}"
        cv2.putText(frame, conf_text, (10, h - 60), font, 0.6, (255, 255, 255), 2)

    if confidence_right is not None:
        conf_text = f"Right Eye: {confidence_right:.1%}"
        cv2.putText(frame, conf_text, (10, h - 30), font, 0.6, (255, 255, 255), 2)


def draw_fps(frame, fps):
    """
    Draw FPS counter on the top-right corner of the frame.

    Args:
        frame: BGR video frame
        fps: Current frames per second value
    """
    w = frame.shape[1]
    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(frame, fps_text, (w - 150, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


def draw_warning_overlay(frame):
    """
    Draw a pulsing red border overlay to emphasize danger state.

    Args:
        frame: BGR video frame (modified in-place)
    """
    h, w = frame.shape[:2]
    # Red border overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), 15)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)


# ============================================================
# Eye Aspect Ratio (EAR)
# ============================================================

def calculate_ear(face_landmarks, img_w, img_h):
    """
    Calculate Eye Aspect Ratio (EAR) for both eyes.

    EAR is a supplementary metric that measures how "open" an eye is based on
    the ratio of the eye's vertical opening to its horizontal span.
    EAR ≈ 0.25-0.3 for open eyes, drops below 0.2 for closed eyes.

    Formula: EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)

    Args:
        face_landmarks: MediaPipe face landmarks
        img_w: Frame width
        img_h: Frame height

    Returns:
        Tuple (left_ear, right_ear) float values
    """
    def _ear_for_eye(indices):
        coords = []
        for idx in indices:
            lm = face_landmarks.landmark[idx]
            coords.append((lm.x * img_w, lm.y * img_h))

        # Vertical distances
        v1 = np.linalg.norm(np.array(coords[1]) - np.array(coords[5]))
        v2 = np.linalg.norm(np.array(coords[2]) - np.array(coords[4]))
        # Horizontal distance
        h = np.linalg.norm(np.array(coords[0]) - np.array(coords[3]))

        if h == 0:
            return 0.0
        return (v1 + v2) / (2.0 * h)

    left_ear = _ear_for_eye(LEFT_EYE_EAR)
    right_ear = _ear_for_eye(RIGHT_EYE_EAR)

    return left_ear, right_ear


# ============================================================
# Event Logging
# ============================================================

def log_event(event_type, details=""):
    """
    Log a drowsiness event with timestamp to a CSV file.

    Creates the log file with headers if it doesn't exist.

    Args:
        event_type: Type of event (e.g., "DROWSINESS_ALERT", "EYES_OPENED")
        details: Additional details about the event
    """
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

    file_exists = os.path.exists(LOG_FILE)

    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "event_type", "details"])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            event_type,
            details
        ])

    print(f"[LOG] {datetime.now().strftime('%H:%M:%S')} - {event_type}: {details}")


# ============================================================
# Model Path Helpers
# ============================================================

def get_project_root():
    """Get the project root directory (parent of src/)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_model_path():
    """Get the path to the best saved model."""
    return os.path.join(get_project_root(), "models", "best_model.keras")


def get_checkpoint_dir():
    """Get the path to the checkpoints directory."""
    return os.path.join(get_project_root(), "models", "checkpoints")


def get_dataset_dir():
    """Get the path to the dataset directory."""
    return os.path.join(get_project_root(), "dataset")


def get_screenshots_dir():
    """Get the path to the screenshots directory."""
    return os.path.join(get_project_root(), "screenshots")
