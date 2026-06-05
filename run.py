"""
run.py — Main Entry Point for Driver Drowsiness Detection System

Provides a CLI interface to run all project components:
    python run.py --download    Download & prepare dataset
    python run.py --train       Train the model
    python run.py --evaluate    Evaluate the saved model
    python run.py --detect      Run real-time webcam detection
    python run.py --all         Run everything in sequence

Also handles automatic dependency installation if packages are missing.
"""

import os
import sys
import subprocess
import argparse


# ============================================================
# Auto-Install Dependencies
# ============================================================

def check_and_install_dependencies():
    """
    Check if required packages are installed and install missing ones.

    Reads from requirements.txt and attempts to import each package.
    Missing packages are installed automatically via pip.
    """
    print("=" * 60)
    print("  CHECKING DEPENDENCIES")
    print("=" * 60)

    # Map package names (pip) to import names (Python)
    package_import_map = {
        "opencv-python": "cv2",
        "mediapipe": "mediapipe",
        "numpy": "numpy",
        "tensorflow": "tensorflow",
        "matplotlib": "matplotlib",
        "scikit-learn": "sklearn",
        "Pillow": "PIL",
        "playsound": "playsound",
        "tqdm": "tqdm",
        "gdown": "gdown",
    }

    missing = []

    for pkg_name, import_name in package_import_map.items():
        try:
            __import__(import_name)
            print(f"  [OK] {pkg_name}")
        except ImportError:
            print(f"  [X] {pkg_name} -- NOT INSTALLED")
            missing.append(pkg_name)

    if missing:
        print(f"\n  Installing {len(missing)} missing package(s)...")
        req_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements.txt")

        if os.path.exists(req_file):
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "-r", req_file
            ])
        else:
            for pkg in missing:
                subprocess.check_call([
                    sys.executable, "-m", "pip", "install", pkg
                ])

        print("\n  [OK] All dependencies installed!")
    else:
        print("\n  [OK] All dependencies already installed!")

    print("=" * 60 + "\n")


# ============================================================
# CLI Commands
# ============================================================

def cmd_download():
    """Download and prepare the dataset."""
    from src.download_dataset import download_and_prepare_dataset
    download_and_prepare_dataset()


def cmd_train(epochs=50, batch_size=32):
    """Train the eye-state classification model."""
    from src.train import train_model
    train_model(epochs=epochs, batch_size=batch_size)


def cmd_evaluate():
    """Evaluate the trained model on the test set."""
    from src.train import evaluate_saved_model
    evaluate_saved_model()


def cmd_detect(camera_id=0):
    """Run real-time webcam drowsiness detection."""
    from src.detect import run_detection
    run_detection(camera_id=camera_id)


def cmd_all(epochs=50, batch_size=32, camera_id=0):
    """Run everything: download → train → evaluate → detect."""
    print("\n" + "=" * 60)
    print("  RUNNING FULL PIPELINE")
    print("=" * 60 + "\n")

    print("\n" + "-" * 60)
    print("  STEP 1/4: DOWNLOAD DATASET")
    print("-" * 60)
    cmd_download()

    print("\n" + "-" * 60)
    print("  STEP 2/4: TRAIN MODEL")
    print("-" * 60)
    cmd_train(epochs=epochs, batch_size=batch_size)

    print("\n" + "-" * 60)
    print("  STEP 3/4: EVALUATE MODEL")
    print("-" * 60)
    cmd_evaluate()

    print("\n" + "-" * 60)
    print("  STEP 4/4: REAL-TIME DETECTION")
    print("-" * 60)
    print("  Press 'q' in the video window to quit.\n")
    cmd_detect(camera_id=camera_id)


# ============================================================
# Main
# ============================================================

def main():
    """Parse CLI arguments and execute the appropriate command."""
    parser = argparse.ArgumentParser(
        description="Driver Drowsiness Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --download              Download & prepare dataset
  python run.py --train                 Train the model
  python run.py --train --epochs 100    Train for 100 epochs
  python run.py --evaluate              Evaluate saved model
  python run.py --detect                Run webcam detection
  python run.py --detect --camera 1     Use camera device 1
  python run.py --all                   Run full pipeline
        """
    )

    # Action arguments (mutually exclusive)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--download", action="store_true",
                        help="Download and prepare the dataset")
    action.add_argument("--train", action="store_true",
                        help="Train the eye-state classification model")
    action.add_argument("--evaluate", action="store_true",
                        help="Evaluate the trained model")
    action.add_argument("--detect", action="store_true",
                        help="Run real-time webcam detection")
    action.add_argument("--all", action="store_true",
                        help="Run everything: download → train → evaluate → detect")

    # Optional parameters
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs (default: 50)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Training batch size (default: 32)")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera device index (default: 0)")
    parser.add_argument("--skip-install", action="store_true",
                        help="Skip automatic dependency installation")

    args = parser.parse_args()

    # Print banner (ASCII-safe for Windows console)
    print("""
    ============================================================
    |                                                          |
    |     DRIVER DROWSINESS DETECTION SYSTEM                   |
    |                                                          |
    |     AI-Powered Real-Time Eye State Monitoring            |
    |                                                          |
    ============================================================
    """)

    # Auto-install dependencies
    if not args.skip_install:
        check_and_install_dependencies()

    # Execute command
    if args.download:
        cmd_download()
    elif args.train:
        cmd_train(epochs=args.epochs, batch_size=args.batch_size)
    elif args.evaluate:
        cmd_evaluate()
    elif args.detect:
        cmd_detect(camera_id=args.camera)
    elif args.all:
        cmd_all(epochs=args.epochs, batch_size=args.batch_size, camera_id=args.camera)


if __name__ == "__main__":
    main()
