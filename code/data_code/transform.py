"""Convert KITTI labels to YOLO format. Run from the data folder."""
import argparse
from pathlib import Path

import cv2
from tqdm import tqdm

from kitti import CLASSES, find_image, kitti_to_yolo


def convert_label(lines, width, height):
    """Convert the lines of one KITTI label file. Classes outside CLASSES are skipped."""
    converted = []
    for line in lines:
        parts = line.split()
        if len(parts) < 8 or parts[0] not in CLASSES:
            continue
        try:
            box = [float(value) for value in parts[4:8]]
        except ValueError:
            continue
        values = " ".join(f"{value:.6f}" for value in kitti_to_yolo(box, width, height))
        converted.append(f"{CLASSES.index(parts[0])} {values}")
    return converted


def convert_folder(label_dir, image_dir, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for label_path in tqdm(sorted(Path(label_dir).glob("*.txt"))):
        image_path = find_image(image_dir, label_path.stem)
        image = cv2.imread(image_path) if image_path else None
        if image is None:
            continue
        height, width = image.shape[:2]
        converted = convert_label(label_path.read_text().splitlines(), width, height)
        if converted:
            (output_dir / label_path.name).write_text("\n".join(converted))
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitti-labels", default="train/kitti_labels", help="Original KITTI labels")
    parser.add_argument("--images", default="train/images", help="Training images")
    # YOLO는 이미지 경로의 images를 labels로 바꿔 라벨을 찾음
    parser.add_argument("--output", default="train/labels", help="Folder for the YOLO labels")
    args = parser.parse_args()

    count = convert_folder(args.kitti_labels, args.images, args.output)
    print(f"[INFO] Converted {count} files to {args.output}")


if __name__ == "__main__":
    main()
