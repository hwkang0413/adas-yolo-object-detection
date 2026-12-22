"""Split the images at random and write train.txt and val.txt. Run from the data folder."""
import argparse
import random
from pathlib import Path

from kitti import IMAGE_EXTENSIONS


def split(paths, ratio, seed=None):
    paths = sorted(paths)
    random.Random(seed).shuffle(paths)
    index = int(len(paths) * ratio)
    return paths[:index], paths[index:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", default="train/images", help="Training images")
    parser.add_argument("--ratio", type=float, default=0.6, help="Share of the images used for training")
    parser.add_argument("--seed", type=int, help="Set this to get the same split every time")
    args = parser.parse_args()

    # 실행 위치가 바뀌어도 이미지를 찾을 수 있게 절대 경로로 저장
    images = [str(path.resolve()) for path in Path(args.images).iterdir()
              if path.suffix.lower() in IMAGE_EXTENSIONS]
    train, val = split(images, args.ratio, args.seed)
    Path("train.txt").write_text("\n".join(train))
    Path("val.txt").write_text("\n".join(val))
    print(f"[INFO] {len(images)} images: {len(train)} for training, {len(val)} for validation")


if __name__ == "__main__":
    main()
