from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

import kitti
import split
import transform

CAR = "Car 0.00 0 -1.57 100.0 50.0 300.0 150.0 1 1 1 1 1 1 1"


def test_label_is_converted_to_center_and_size():
    assert transform.convert_label([CAR], width=1000, height=200) == ["0 0.200000 0.500000 0.200000 0.500000"]


@pytest.mark.parametrize("line", [
    "", "Car 0 0", CAR.replace("Car", "DontCare"), CAR.replace("Car", "Misc"), CAR.replace("100.0", "x"),
])
def test_unusable_labels_are_skipped(line):
    assert transform.convert_label([line], 1000, 200) == []


def test_pixel_conversion_reverses_yolo_conversion():
    box = (100, 50, 300, 150)
    assert kitti.yolo_to_pixels(kitti.kitti_to_yolo(box, 1024, 256), 1024, 256) == box


def test_folder_conversion_needs_an_image_and_an_object(tmp_path):
    labels, images = tmp_path / "kitti", tmp_path / "images"
    labels.mkdir()
    images.mkdir()
    for name, text in {"1": CAR, "2": CAR, "3": CAR.replace("Car", "DontCare")}.items():
        (labels / f"{name}.txt").write_text(text)
    for name in ("1", "3"):
        cv2.imwrite(str(images / f"{name}.png"), np.zeros((200, 1000, 3), np.uint8))

    assert transform.convert_folder(labels, images, tmp_path / "out") == 1
    assert [path.name for path in (tmp_path / "out").iterdir()] == ["1.txt"]


def test_split_uses_every_image_once():
    paths = [f"{index}.png" for index in range(10)]
    train, val = split.split(paths, 0.6, seed=1)
    assert (len(train), len(val)) == (6, 4)
    assert sorted(train + val) == paths
    assert split.split(paths, 0.6, seed=1) == (train, val)


def test_dataset_settings_match_the_class_order():
    path = Path(kitti.__file__).with_name("data.yaml")
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert settings["names"] == kitti.CLASSES
    assert settings["nc"] == len(kitti.CLASSES)
