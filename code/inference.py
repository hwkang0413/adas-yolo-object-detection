"""Build a TensorRT engine from YOLO weights, or run inference and record its speed."""
import argparse
import csv
import json
import os
from datetime import datetime
from getpass import getuser
from pathlib import Path

import cv2
from ultralytics import YOLO

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")

BUILD_DEFAULTS = {
    "device": 0,
    "half": True,        # FP16 (속도 증가, 정확도 약간 감소)
    "imgsz": 640,
    "dynamic": False,    # 동적 shape (False 권장)
    "workspace": 4,      # TensorRT 작업 메모리 (GB)
    "batch": 1,
    "int8": False,       # INT8 양자화 (속도 크게 증가, 정확도 감소)
    "simplify": True,    # ONNX 모델 단순화
}

PREDICT_DEFAULTS = {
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
    "save_txt": False,
    "save_conf": False,
    "save_crop": False,
    "exist_ok": True,
    "show_video": False,
    "save_video": False,
    "video_fps": 10,
    "classes": None,
}

STAGES = ("preprocess", "inference", "postprocess")


class SpeedMeter:
    """Adds up the time that YOLO reports for each image, in milliseconds."""

    def __init__(self):
        self.count = 0
        self.totals = dict.fromkeys(STAGES, 0)

    def add(self, speed):
        self.count += 1
        for stage in STAGES:
            self.totals[stage] += speed[stage]

    def summary(self):
        averages = {f"avg_{stage}": total / self.count if self.count else 0
                    for stage, total in self.totals.items()}
        total = sum(averages.values())
        return {"total_items": self.count, **averages, "fps": 1000 / total if total > 0 else 0}


def is_video(path):
    return str(path).lower().endswith(VIDEO_EXTENSIONS)


def list_images(folder):
    images = sorted(name for name in os.listdir(folder) if name.lower().endswith(IMAGE_EXTENSIONS))
    if not images:
        raise ValueError(f"No image files found in {folder}")
    return [os.path.join(folder, name) for name in images]


def model_name_from_path(model_path):
    """model/<user>_<model>_<time>/weights/best.pt -> <model>. Other paths give the file name."""
    path = Path(model_path)
    if len(path.parts) >= 3:
        run = path.parts[-3].split("_")
        if len(run) >= 2:
            return run[1]
    return path.stem


def resolve_options(config, video, run_mode):
    """Fill in the defaults, so that the recorded values are the ones really used."""
    options = {name: config.get(name, default) for name, default in PREDICT_DEFAULTS.items()}
    if video:
        options["batch"] = 1
        if run_mode == "single":
            options["show_video"] = config.get("show_video", True)
            options["stream"] = False
    return options


def draw_fps(image, speed):
    total = sum(speed[stage] for stage in STAGES)
    text = f"FPS: {1000 / total if total > 0 else 0:.2f}"
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(image, (10, 10), (20 + width, 20 + height + baseline), (0, 0, 0), -1)
    cv2.putText(image, text, (15, 15 + height), font, scale, (0, 255, 0), thickness)
    return image


class VideoFile:
    """An MP4 file. Frames of another size are resized, because OpenCV drops them without an error."""

    def __init__(self, save_dir, fps, size):
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "inference_video.mp4")
        self.size = size
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, image):
        height, width = image.shape[:2]
        if (width, height) != self.size:
            image = cv2.resize(image, self.size)
        self.writer.write(image)

    def release(self):
        self.writer.release()


def source_size(source):
    """Width and height of a video, or of the first image in a folder."""
    if is_video(source):
        capture = cv2.VideoCapture(source)
        size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        capture.release()
        return size
    height, width = cv2.imread(list_images(source)[0]).shape[:2]
    return width, height


def predict_first_image(model, source, options, save_root, save_name):
    model.predict(
        source=list_images(source)[0],
        save_txt=options["save_txt"],
        project=save_root,
        name=save_name,
        exist_ok=options["exist_ok"],
        device=options["device"],
        half=options["half"],
        imgsz=options["imgsz"],
    )


def predict_frame_by_frame(model, source, options, save_dir, video_fps=None):
    """Read a video one frame at a time, as a live camera would deliver it. Keys: q quits, p pauses."""
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise ValueError(f"Failed to open video file: {source}")
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    options["video_fps"] = video_fps if video_fps is not None else source_fps

    writer = VideoFile(save_dir, options["video_fps"], source_size(source)) if options["save_video"] else None
    inference_options = {name: options[name] for name in
                         ("device", "half", "imgsz", "conf", "iou", "max_det", "classes")}
    meter = SpeedMeter()

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        result = model.predict(source=frame, verbose=False, stream=False, **inference_options)[0]
        meter.add(result.speed)

        if writer is not None or options["show_video"]:
            image = draw_fps(result.plot(), result.speed)
            if writer is not None:
                writer.write(image)
            if options["show_video"]:
                cv2.imshow("YOLO Inference - Real-time", image)
                key = cv2.waitKey(int(1000 / source_fps) if source_fps > 0 else 33) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("p"):
                    cv2.waitKey(0)

        if meter.count % 30 == 0:
            print(f"[INFO] Processed {meter.count}/{total_frames} frames")

    capture.release()
    close_outputs(writer, options)
    return meter


def predict_batch(model, source, options, save_root, save_name):
    """Pass the whole video or image folder to YOLO at once."""
    save_dir = os.path.join(save_root, save_name)
    writer = VideoFile(save_dir, options["video_fps"], source_size(source)) if options["save_video"] else None
    inference_options = {name: value for name, value in options.items()
                         if name not in ("show_video", "save_video", "video_fps")}
    meter = SpeedMeter()

    for result in model.predict(source=source, project=save_root, name=save_name, **inference_options):
        meter.add(result.speed)

        if writer is not None or options["show_video"]:
            image = draw_fps(result.plot(), result.speed)
            if writer is not None:
                writer.write(image)
            if options["show_video"]:
                cv2.imshow("YOLO Inference", image)
                if cv2.waitKey(33) & 0xFF == ord("q"):
                    break

        if meter.count % 100 == 0:
            print(f"[INFO] Processed {meter.count} items")

    close_outputs(writer, options)
    return meter


def close_outputs(writer, options):
    if writer is not None:
        writer.release()
    if options["show_video"]:
        cv2.destroyAllWindows()


def print_summary(summary):
    print("\n[INFO] Inference statistics")
    print(f"  Items: {summary['total_items']}")
    for stage in STAGES:
        print(f"  Average {stage}: {summary[f'avg_{stage}']:.2f} ms")
    print(f"  FPS: {summary['fps']:.2f}")


def save_stats(csv_path, stats):
    """Append one row. A file with other columns is left alone and a new file is started."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(stats)
    if path.exists():
        with open(path, newline="", encoding="utf-8") as file:
            if next(csv.reader(file), None) != columns:
                path = path.with_name(f"{path.stem}_{stats['timestamp']}{path.suffix}")
                print(f"[WARNING] {csv_path} has different columns.")

    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        if is_new:
            writer.writeheader()
        writer.writerow(stats)
    print(f"[INFO] Statistics saved to {path}")


def build(args, config):
    print("[INFO] Building TensorRT engine...")
    options = {name: config.get(name, default) for name, default in BUILD_DEFAULTS.items()}
    YOLO(args.model_path).export(format="engine", **options)


def predict(args, config):
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found at {args.model_path}. Please build the engine first.")
    model = YOLO(args.model_path)
    video = is_video(args.data_path)
    options = resolve_options(config, video, args.run_mode)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = model_name_from_path(args.model_path)
    save_name = "_".join(part for part in (args.user, model_name, timestamp, args.suffix) if part)
    save_dir = os.path.join(args.save_root_dir, save_name)

    if args.run_mode == "single" and not video:
        # 이미지 한 장의 시간은 의미가 없으므로 통계를 저장하지 않음
        predict_first_image(model, args.data_path, options, args.save_root_dir, save_name)
        print(f"[INFO] Results saved to {save_dir}")
        return

    if args.run_mode == "single":
        meter = predict_frame_by_frame(model, args.data_path, options, save_dir, config.get("video_fps"))
    else:
        meter = predict_batch(model, args.data_path, options, args.save_root_dir, save_name)

    summary = meter.summary()
    print_summary(summary)
    save_stats(args.csv_path, {
        **summary,
        **options,
        "classes": "" if options["classes"] is None else str(options["classes"]),
        "timestamp": timestamp,
        "user": args.user,
        "model_name": model_name,
        "model_path": args.model_path,
        "data_path": args.data_path,
        "run_mode": args.run_mode,
        "is_video": video,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="predict", choices=["build", "predict"],
                        help="Build a TensorRT engine, or run inference")
    parser.add_argument("--model_path", required=True, help="Weights (.pt) or engine (.engine)")
    parser.add_argument("--data_path", help="Image folder or video file (required for predict)")
    parser.add_argument("--config_path", help="JSON file that overrides the default options")
    parser.add_argument("--run_mode", default="iterative", choices=["single", "iterative"],
                        help="single: one image, or a video frame by frame; iterative: everything at once")
    parser.add_argument("--save_root_dir", default="./exp", help="Folder for the results")
    parser.add_argument("--csv_path", default="exp/speed.csv", help="CSV file for the speed statistics")
    parser.add_argument("--user", default=getuser(), help="Name used in the result folder")
    parser.add_argument("--suffix", help="Suffix for the result folder")
    args = parser.parse_args()
    if args.mode == "predict" and not args.data_path:
        parser.error("--data_path is required for predict")

    config = {}
    if args.config_path is not None:
        with open(args.config_path, encoding="utf-8") as file:
            config = json.load(file)

    if args.mode == "build":
        build(args, config)
    else:
        predict(args, config)


if __name__ == "__main__":
    main()
