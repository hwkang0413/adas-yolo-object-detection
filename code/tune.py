"""Search YOLO11 hyperparameters on a 10% sample of KITTI."""
from ultralytics import YOLO

from training_common import parse_args, print_settings, run_name

DATA_FRACTION = 0.1
IMAGE_SIZE = 640

# 학습 성능에 직접 영향을 주는 값만 탐색하고, 증강 관련 값은 제외
SEARCH_SPACE = {
    "lr0": (1e-5, 1e-2),
    "lrf": (0.01, 1.0),
    "momentum": (0.6, 0.98),
    "weight_decay": (0.0001, 0.001),
    "box": (0.05, 10.0),
    "cls": (0.2, 4.0),
}


def main():
    args = parse_args(__doc__, model_size="m", batch=96)
    name = run_name(args.user, args.size, tag="FAST_TUNE")
    project = args.project.resolve()
    print_settings("Tuning", model=args.weights, gpus=args.gpus, image_size=IMAGE_SIZE,
                   data_fraction=DATA_FRACTION, output=name)

    YOLO(args.weights).tune(
        data=str(args.data.resolve()),
        project=str(project),
        name=name,
        epochs=20,
        iterations=15,
        space=SEARCH_SPACE,
        device=args.gpus,
        batch=args.batch,
        workers=16,
        exist_ok=True,
        imgsz=IMAGE_SIZE,
        fraction=DATA_FRACTION,
        rect=True,  # KITTI 이미지는 가로로 길어 직사각형 학습이 유리함
        optimizer="auto",
        degrees=0.0,
        flipud=0.0,
        val=True,
        plots=False,
        save=False,
    )
    print(f"\n[INFO] Done. See {project / name / 'best_hyperparameters.yaml'}")


if __name__ == "__main__":
    main()
