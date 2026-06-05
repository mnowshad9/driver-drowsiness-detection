# 🚗 Driver Drowsiness Detection System

> AI-powered real-time driver drowsiness detection using computer vision and deep learning. Monitors the driver's eyes through a webcam and triggers an alarm when signs of drowsiness are detected.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Model Details](#model-details)
- [Performance](#performance)
- [How It Works](#how-it-works)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## 🔍 Overview

This system uses a combination of **MediaPipe Face Mesh** for facial landmark detection and a **Convolutional Neural Network (CNN)** for eye-state classification to determine whether a driver is drowsy. If both eyes remain closed for more than **5 seconds**, the system:

- Displays a **"CAR STOPPING - DRIVER ASLEEP"** warning
- Triggers an **audible alarm**
- **Logs the event** with timestamp

The system is designed to handle multiple lighting conditions, filter out brief blinks, and provide real-time performance with FPS monitoring.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎯 **Real-time Eye Tracking** | MediaPipe Face Mesh with 468 landmarks for precise eye localization |
| 🧠 **Deep Learning Classification** | Lightweight CNN for open/closed eye classification |
| ⏱️ **5-Second Threshold** | Triggers alarm only after 5+ seconds of continuous eye closure |
| 🔔 **Audible Alarm** | Cross-platform alarm sound (auto-generated WAV) |
| 📊 **Confidence Scores** | Displays prediction confidence for each eye |
| 📐 **Bounding Boxes** | Color-coded boxes around face and each eye |
| 💡 **Lighting Robustness** | CLAHE histogram equalization for varying conditions |
| 👁️ **Blink Filtering** | Ignores brief blinks (< 0.5 seconds) |
| 📈 **FPS Counter** | Real-time frame rate display |
| 📝 **Event Logging** | CSV log with timestamps for all drowsiness events |
| 🎮 **GPU Support** | Automatic GPU detection and utilization |
| 📉 **Training Graphs** | Accuracy/loss curves and confusion matrix |
| 🔄 **Early Stopping** | Prevents overfitting with patience-based stopping |
| 💾 **Model Checkpointing** | Saves best model during training |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    WEBCAM INPUT                         │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│              MEDIAPIPE FACE MESH                        │
│         (468 Facial Landmarks Detection)                │
└──────────────────────┬──────────────────────────────────┘
                       │
              ┌────────┴────────┐
              ▼                 ▼
┌──────────────────┐  ┌──────────────────┐
│   LEFT EYE ROI   │  │  RIGHT EYE ROI   │
│  (Crop & Resize) │  │  (Crop & Resize) │
└────────┬─────────┘  └────────┬─────────┘
         │                     │
         ▼                     ▼
┌──────────────────────────────────────────┐
│          CLAHE PREPROCESSING             │
│    (Lighting Normalization, 64×64)       │
└──────────────────────┬───────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────┐
│             CNN CLASSIFIER               │
│   (Conv2D → BatchNorm → ReLU → Pool)×4  │
│   → GlobalAvgPool → Dense → Sigmoid     │
└──────────────────────┬───────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────┐
│          DROWSINESS LOGIC                │
│  Both eyes closed > 5 sec? → ALARM!     │
│  Blink filter: ignore < 0.5 sec         │
└──────────────────────┬───────────────────┘
                       │
              ┌────────┴────────┐
              ▼                 ▼
┌──────────────────┐  ┌──────────────────┐
│  VISUAL DISPLAY  │  │   ALARM SYSTEM   │
│ • Status text    │  │ • Sound alert    │
│ • Bounding boxes │  │ • Event logging  │
│ • Confidence %   │  │ • CSV timestamps │
│ • FPS counter    │  │                  │
└──────────────────┘  └──────────────────┘
```

---

## 🛠️ Installation

### Prerequisites

- **Python 3.8+** (Python 3.10 recommended)
- **Webcam** (for real-time detection)
- **pip** (Python package manager)

### Quick Start (All Platforms)

```bash
# 1. Clone or download the project
cd driver-drowsiness-detection

# 2. (Optional) Create a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run everything (download → train → evaluate → detect)
python run.py --all
```

### Platform-Specific Notes

#### Windows
```bash
# If you encounter Visual C++ errors during OpenCV install:
pip install opencv-python-headless
# Then reinstall:
pip install opencv-python
```

#### Linux
```bash
# Install system dependencies first:
sudo apt-get update
sudo apt-get install python3-pip python3-venv libgl1-mesa-glx libglib2.0-0

# For audio playback:
sudo apt-get install libasound2-dev
```

#### macOS
```bash
# Install Homebrew if not installed:
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install Python:
brew install python
```

### GPU Support (Optional)

For NVIDIA GPU acceleration:
```bash
# Install CUDA Toolkit 11.8+ and cuDNN 8.6+
# Then install TensorFlow with GPU support:
pip install tensorflow[and-cuda]
```

---

## 🚀 Usage

### Step-by-Step

```bash
# Step 1: Download and prepare the dataset
python run.py --download

# Step 2: Train the model
python run.py --train

# Step 3: Evaluate model performance
python run.py --evaluate

# Step 4: Run real-time detection
python run.py --detect
```

### All-in-One

```bash
python run.py --all
```

### Advanced Options

```bash
# Train with custom parameters
python run.py --train --epochs 100 --batch-size 64

# Use a different camera
python run.py --detect --camera 1

# Skip dependency check
python run.py --train --skip-install
```

### Keyboard Controls (During Detection)

| Key | Action |
|-----|--------|
| `q` | Quit the application |
| `s` | Save a screenshot |

---

## 📁 Project Structure

```
driver-drowsiness-detection/
│
├── dataset/                    # Training and test data
│   ├── train/
│   │   ├── open/              # Open eye images
│   │   └── closed/            # Closed eye images
│   └── test/
│       ├── open/
│       └── closed/
│
├── models/                     # Saved trained models
│   ├── best_model.keras       # Best model by validation accuracy
│   ├── final_model.keras      # Final model after training
│   └── checkpoints/           # Epoch-wise checkpoints
│
├── src/                        # Source code
│   ├── __init__.py
│   ├── train.py               # Training pipeline with CNN
│   ├── detect.py              # Real-time webcam detection
│   ├── utils.py               # Utility functions
│   ├── alarm.py               # Cross-platform alarm system
│   └── download_dataset.py    # Dataset downloader & generator
│
├── logs/                       # Event logs
│   └── drowsiness_log.csv     # Timestamped drowsiness events
│
├── screenshots/                # Saved outputs
│   ├── training_history.png   # Accuracy/loss curves
│   ├── confusion_matrix.png   # Model confusion matrix
│   └── evaluation_metrics.txt # Precision, recall, F1 scores
│
├── requirements.txt            # Python dependencies
├── run.py                      # Main CLI entry point
├── architecture.png            # System architecture diagram
└── README.md                   # This file
```

---

## 🧠 Model Details

### Architecture

| Layer | Output Shape | Parameters |
|-------|-------------|------------|
| Conv2D (32 filters, 3×3) | 64×64×32 | 320 |
| BatchNorm + ReLU + MaxPool | 32×32×32 | 128 |
| Conv2D (64 filters, 3×3) | 32×32×64 | 18,496 |
| BatchNorm + ReLU + MaxPool | 16×16×64 | 256 |
| Conv2D (128 filters, 3×3) | 16×16×128 | 73,856 |
| BatchNorm + ReLU + MaxPool | 8×8×128 | 512 |
| Conv2D (256 filters, 3×3) | 8×8×256 | 295,168 |
| BatchNorm + ReLU | 8×8×256 | 1,024 |
| GlobalAveragePooling2D | 256 | 0 |
| Dense (128) + Dropout(0.5) | 128 | 32,896 |
| Dense (1, sigmoid) | 1 | 129 |
| **Total** | | **~422K** |

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (lr=0.001) |
| Loss | Binary Cross-Entropy |
| LR Schedule | ReduceLROnPlateau (factor=0.5, patience=5) |
| Early Stopping | patience=10, monitor=val_loss |
| Data Augmentation | rotation, shift, zoom, brightness, flip |
| Input Size | 64×64×1 (grayscale) |
| Batch Size | 32 |
| Max Epochs | 50 |

---

## 📊 Performance

After training, the model evaluation generates:

- **Accuracy, Precision, Recall, F1-Score** — printed to console and saved to `screenshots/evaluation_metrics.txt`
- **Training History** — accuracy and loss curves saved to `screenshots/training_history.png`
- **Confusion Matrix** — saved to `screenshots/confusion_matrix.png`

---

## 🔧 How It Works

### Detection Pipeline

1. **Frame Capture**: Webcam captures frames at 30 FPS
2. **Face Detection**: MediaPipe Face Mesh detects 468 facial landmarks
3. **Eye Extraction**: Landmarks are used to crop left and right eye regions
4. **Preprocessing**: CLAHE normalization → resize to 64×64 → grayscale
5. **CNN Prediction**: Model outputs probability of each eye being open/closed
6. **Drowsiness Logic**:
   - If both eyes closed → start timer
   - If closure < 0.5s → ignore (blink)
   - If closure ≥ 5.0s → **ALARM!**
   - If either eye opens → reset timer
7. **Display**: Status, bounding boxes, confidence, and FPS

### Alarm System

- Generates a siren-like WAV file (two alternating frequencies)
- Plays in a separate thread (non-blocking)
- Cross-platform: Windows (`winsound`), Linux/macOS (`playsound`)
- Stops automatically when eyes open

---

## ⚙️ Configuration

Key parameters can be modified in `src/detect.py`:

```python
DROWSINESS_THRESHOLD = 5.0       # Seconds before alarm triggers
BLINK_FILTER_THRESHOLD = 0.5     # Seconds to filter blinks
PREDICTION_THRESHOLD = 0.5       # CNN confidence threshold
EAR_THRESHOLD = 0.2              # Eye Aspect Ratio threshold
```

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| Camera not detected | Check webcam connection, try `--camera 1` |
| TensorFlow GPU errors | Install matching CUDA/cuDNN versions |
| Low FPS | Close other applications, reduce resolution |
| False alarms | Adjust `PREDICTION_THRESHOLD` in detect.py |
| playsound errors | Install `simpleaudio` as alternative |
| Import errors | Run `pip install -r requirements.txt` |

---

## 📄 License

This project is licensed under the MIT License.

---

## 🙏 Acknowledgments

- [MediaPipe](https://mediapipe.dev/) — Face Mesh for facial landmark detection
- [TensorFlow](https://www.tensorflow.org/) — Deep learning framework
- [OpenCV](https://opencv.org/) — Computer vision library
- MRL Eye Dataset — Training data for eye-state classification

---

*Built as an AI/ML portfolio project demonstrating real-time computer vision, deep learning, and cross-platform Python development.*
