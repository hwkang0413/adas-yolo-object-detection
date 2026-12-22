"""Settings shared by train.py, h_train.py and tune.py."""
import argparse
from datetime import datetime
from getpass import getuser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_SIZES = ["n", "s", "m", "l", "x"]


def parse_args(description, model_size, batch, gpus="0,1,2,3"):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--user", default=getuser(), help="Name used in the result folder")
    parser.add_argument("--size", default=model_size, choices=MODEL_SIZES, help="YOLO11 model size")
    parser.add_argument("--batch", type=int, default=batch, help="Total batch size")
    parser.add_argument("--gpus", default=gpus, help="GPU ids separated by commas")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "data.yaml", help="Dataset settings")
    parser.add_argument("--project", type=Path, default=REPO_ROOT / "model", help="Folder for the results")
    args = parser.parse_args()
    args.gpus = [int(gpu) for gpu in args.gpus.split(",") if gpu.strip()]
    args.weights = f"yolo11{args.size}.pt"
    return args


def run_name(user, size, tag=""):
    """inference.py reads the model name from this format: <user>_<model>_<time>."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return "_".join(part for part in (user, f"yolo11{size}", tag, timestamp) if part)


def print_settings(title, **settings):
    print(f"\n{'=' * 50}\n[INFO] {title}")
    for name, value in settings.items():
        print(f"[INFO] {name}: {value}")
    print("=" * 50 + "\n")
