"""Train YOLO11 on KITTI with the hyperparameters found by tune.py."""
from ultralytics import YOLO

from training_common import parse_args, print_settings, run_name

# 튜닝으로 찾은 값. 나머지(증강, 손실 가중치 등)는 ultralytics 기본값을 사용
BEST_HYPERPARAMETERS = {
    "optimizer": "SGD",
    "lr0": 0.0023212750181555836,
    "weight_decay": 4.8606556162235835e-05,
    "momentum": 0.9169929265813977,
    "warmup_epochs": 1,
}


def main():
    args = parse_args(__doc__, model_size="m", batch=96)
    name = run_name(args.user, args.size)
    print_settings("Training", model=args.weights, gpus=args.gpus, output=name)

    YOLO(args.weights).train(
        data=str(args.data.resolve()),
        project=str(args.project.resolve()),
        name=name,
        epochs=100,
        patience=100,
        batch=args.batch,
        imgsz=640,
        device=args.gpus,
        workers=16,
        exist_ok=True,
        pretrained=True,
        verbose=True,
        seed=0,
        deterministic=True,
        save=True,
        **BEST_HYPERPARAMETERS,
    )


if __name__ == "__main__":
    main()
