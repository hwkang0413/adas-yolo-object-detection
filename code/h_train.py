"""Train YOLO11 at high resolution, with settings chosen for small objects."""
import torch
from ultralytics import YOLO

from training_common import parse_args, print_settings, run_name

HYPERPARAMETERS = {
    # 작은 객체는 학습이 어려워 에포크와 조기 종료 기준을 늘림
    "epochs": 150,
    "patience": 50,
    # 해상도가 낮으면 작은 객체의 픽셀이 사라짐
    "imgsz": 1024,
    "workers": 8,
    "optimizer": "auto",
    "cos_lr": True,
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,
    # 작은 객체에 불리한 증강(축소, 회전, 비틀기)을 줄임
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 0.0,
    "translate": 0.1,
    "scale": 0.2,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.5,
    # Mosaic은 객체를 1/4로 축소하므로 확률을 낮춤
    "mosaic": 0.5,
    "mixup": 0.1,
    # 객체를 복사해 붙여 넣어 작은 객체의 학습 빈도를 높임
    "copy_paste": 0.3,
}


def available_gpus(requested):
    """요청한 GPU 중 실제로 있는 것만 사용"""
    found = torch.cuda.device_count()
    usable = [gpu for gpu in requested if gpu < found]
    if len(usable) < len(requested):
        print(f"[WARNING] Requested GPUs {requested}, but only {found} found. Using {usable}.")
    return usable


def main():
    # 해상도를 키운 만큼 메모리 부족을 막기 위해 배치를 줄임
    args = parse_args(__doc__, model_size="x", batch=16)
    gpus = available_gpus(args.gpus)
    name = run_name(args.user, args.size)
    print_settings("High-resolution training", model=args.weights, gpus=gpus, output=name)

    YOLO(args.weights).train(
        data=str(args.data.resolve()),
        project=str(args.project.resolve()),
        name=name,
        batch=args.batch,
        device=gpus,
        exist_ok=True,
        pretrained=True,
        verbose=True,
        **HYPERPARAMETERS,
    )


if __name__ == "__main__":
    main()
