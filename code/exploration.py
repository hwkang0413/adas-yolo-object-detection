"""Generate inference settings and run inference.py with each of them to compare speed."""
import argparse
import itertools
import json
import subprocess
import sys
from getpass import getuser
from pathlib import Path

INFERENCE_SCRIPT = Path(__file__).resolve().parent / "inference.py"

BASELINE = {
    "device": 0,
    "half": True,
    "imgsz": 640,
    "conf": 0.25,
    "iou": 0.7,
    "max_det": 300,
    "batch": 1,
    "stream": False,
    "verbose": False,
    "augment": False,
    "agnostic_nms": False,
    "save_txt": True,
    "save_conf": False,
    "save_crop": False,
    "exist_ok": True,
    "show_video": False,
    "save_video": False,
    "video_fps": 30,
    "classes": None,
}

# full: 모든 조합을 실행 (576개)
FULL_GRID = {
    "half": [True, False],
    "imgsz": [640, 1280],
    "conf": [0.25, 0.5, 0.75],
    "iou": [0.7, 0.45, 0.9],
    "max_det": [50, 100, 300, 500],
    "augment": [False, True],
    "agnostic_nms": [False, True],
}

# selective: 기본 설정에서 한 번에 한 값만 바꿈
SINGLE_CHANGES = {
    "half": [True, False],
    "batch": [1, 8, 16, 32],
    "conf": [0.1, 0.25, 0.5, 0.75],
    "iou": [0.45, 0.7, 0.9],
    "augment": [False, True],
    "agnostic_nms": [False, True],
}


def number(configs):
    return [{**config, "config_id": index} for index, config in enumerate(configs)]


def full_configs():
    return number({**BASELINE, **dict(zip(FULL_GRID, values))}
                  for values in itertools.product(*FULL_GRID.values()))


def selective_configs():
    changes = [{name: value} for name, values in SINGLE_CHANGES.items() for value in values]
    return number({**BASELINE, **change} for change in [{}, *changes])


def save_configs(configs, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for config in configs:
        path = folder / f"config_{config['config_id']:04d}.json"
        path.write_text(json.dumps(config, indent=4), encoding="utf-8")
        paths.append(path)
    return paths


def run_all(config_paths, args):
    """Run inference.py once per setting. Returns the settings that failed."""
    failed = []
    for index, config_path in enumerate(config_paths, 1):
        print(f"\n[INFO] Experiment {index}/{len(config_paths)}: {config_path}")
        result = subprocess.run([
            sys.executable, str(INFERENCE_SCRIPT),
            "--mode", "predict",
            "--model_path", args.model_path,
            "--data_path", args.data_path,
            "--config_path", str(config_path),
            "--save_root_dir", args.save_root_dir,
            "--csv_path", args.csv_path,
            "--run_mode", args.run_mode,
            "--user", args.user,
            "--suffix", config_path.stem,
        ])
        if result.returncode != 0:
            failed.append(config_path)
            print(f"[ERROR] inference.py failed for {config_path}")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="selective", choices=["full", "selective"],
                        help="Every combination, or one change at a time")
    parser.add_argument("--model_path", help="Weights or engine")
    parser.add_argument("--data_path", help="Image folder or video file")
    parser.add_argument("--config_dir", default="exp/configs", help="Folder for the generated settings")
    parser.add_argument("--csv_path", default="exp/speed.csv", help="CSV file for the speed statistics")
    parser.add_argument("--save_root_dir", default="exp", help="Folder for the results")
    parser.add_argument("--run_mode", default="iterative", choices=["single", "iterative"])
    parser.add_argument("--user", default=getuser(), help="Name used in the result folders")
    parser.add_argument("--generate_only", action="store_true", help="Write the settings without running them")
    args = parser.parse_args()
    if not args.generate_only and not (args.model_path and args.data_path):
        parser.error("--model_path and --data_path are required unless --generate_only is used")

    configs = full_configs() if args.mode == "full" else selective_configs()
    config_paths = save_configs(configs, args.config_dir)
    print(f"[INFO] Saved {len(configs)} settings to {args.config_dir}")
    if args.generate_only:
        return 0

    failed = run_all(config_paths, args)
    print(f"\n[INFO] {len(config_paths) - len(failed)} of {len(config_paths)} experiments succeeded. "
          f"Results: {args.csv_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
