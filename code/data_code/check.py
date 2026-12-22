"""Draw YOLO labels on random images to check the conversion. Run from the data folder."""
import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면이 없는 서버에서도 저장할 수 있게 함
import cv2
import matplotlib.pyplot as plt

from kitti import CLASSES, find_image, yolo_to_pixels


def draw_labels(image, lines):
    height, width = image.shape[:2]
    for line in lines:
        class_id, *box = line.split()
        x1, y1, x2, y2 = yolo_to_pixels([float(value) for value in box], width, height)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, CLASSES[int(class_id)], (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", default="train/images", help="Training images")
    parser.add_argument("--labels", default="train/labels", help="YOLO labels")
    parser.add_argument("--samples", type=int, default=4, help="Number of images to draw")
    parser.add_argument("--output", default="check_result.png", help="Result image")
    args = parser.parse_args()

    labels = list(Path(args.labels).glob("*.txt"))
    if not labels:
        parser.error(f"No label files in {args.labels}")
    samples = random.sample(labels, min(len(labels), args.samples))

    plt.figure(figsize=(15, 5 * len(samples)))
    for index, label_path in enumerate(samples, 1):
        image_path = find_image(args.images, label_path.stem)
        image = cv2.imread(image_path) if image_path else None
        if image is None:
            continue
        draw_labels(image, label_path.read_text().splitlines())
        plt.subplot(len(samples), 1, index)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title(label_path.name)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(args.output)
    print(f"[INFO] Saved {args.output}")


if __name__ == "__main__":
    main()
