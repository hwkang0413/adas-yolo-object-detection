"""KITTI classes and helpers shared by the data scripts."""
import os

# 순서가 YOLO 클래스 ID가 되므로 data.yaml의 names와 같아야 함
CLASSES = ["Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram"]
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def find_image(folder, file_id):
    for extension in IMAGE_EXTENSIONS:
        path = os.path.join(folder, file_id + extension)
        if os.path.exists(path):
            return path
    return None


def kitti_to_yolo(box, width, height):
    """(x1, y1, x2, y2) in pixels -> (center x, center y, width, height) from 0 to 1."""
    x1, y1, x2, y2 = box
    x_scale, y_scale = 1 / width, 1 / height
    return ((x1 + x2) / 2 * x_scale, (y1 + y2) / 2 * y_scale, (x2 - x1) * x_scale, (y2 - y1) * y_scale)


def yolo_to_pixels(box, width, height):
    cx, cy, w, h = box
    return (int((cx - w / 2) * width), int((cy - h / 2) * height),
            int((cx + w / 2) * width), int((cy + h / 2) * height))
