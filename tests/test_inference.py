import csv
import json

import cv2
import numpy as np
import pytest

import exploration
import inference

MODEL = "model/kim_yolo11l_20251124/weights/best.pt"


def rows(path="exp/speed.csv"):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_image_folder_speed_is_recorded(workspace, calls, run):
    run(inference, "--model_path", MODEL, "--data_path", "images")

    name, options = calls[0]
    assert (name, options["source"], options["imgsz"], options["conf"]) == ("predict", "images", 640, 0.25)
    row, = rows()
    assert (row["total_items"], row["fps"], row["model_name"]) == ("3", "125.0", "yolo11l")
    assert row["imgsz"] == "640"


def test_settings_file_overrides_defaults(workspace, calls, run):
    (workspace / "config.json").write_text(json.dumps({"imgsz": 1280, "batch": 8, "classes": [0, 3]}))
    run(inference, "--model_path", MODEL, "--data_path", "images", "--config_path", "config.json")

    options = calls[0][1]
    assert (options["imgsz"], options["batch"], options["classes"]) == (1280, 8, [0, 3])
    assert rows()[0]["classes"] == "[0, 3]"


def test_video_is_read_frame_by_frame(workspace, calls, run):
    (workspace / "config.json").write_text(json.dumps({"show_video": False, "save_video": True}))
    run(inference, "--model_path", MODEL, "--data_path", "video.mp4", "--run_mode", "single",
        "--config_path", "config.json")

    assert [name for name, _ in calls] == ["predict"] * 3
    assert rows()[0]["total_items"] == "3"
    assert len(list(workspace.glob("exp/*/inference_video.mp4"))) == 1


def test_frames_of_another_size_are_kept_in_the_video(tmp_path):
    video = inference.VideoFile(tmp_path, 10, (64, 48))
    for width in (64, 70, 60):
        video.write(np.zeros((48, width, 3), np.uint8))
    video.release()

    capture = cv2.VideoCapture(str(tmp_path / "inference_video.mp4"))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3


def test_single_image_does_not_record_speed(workspace, calls, run):
    run(inference, "--model_path", MODEL, "--data_path", "images", "--run_mode", "single")
    assert len(calls) == 1
    assert not (workspace / "exp/speed.csv").exists()


def test_csv_with_other_columns_is_not_changed(workspace, calls, run):
    (workspace / "exp").mkdir()
    (workspace / "exp/speed.csv").write_text("old,columns\n1,2\n")
    run(inference, "--model_path", MODEL, "--data_path", "images")

    assert (workspace / "exp/speed.csv").read_text() == "old,columns\n1,2\n"
    assert len(list(workspace.glob("exp/speed_*.csv"))) == 1


def test_missing_model_is_reported(workspace, calls, run):
    with pytest.raises(FileNotFoundError):
        run(inference, "--model_path", "none.pt", "--data_path", "images")


def test_engine_is_built_with_fp16(workspace, calls, run):
    run(inference, "--mode", "build", "--model_path", MODEL)
    name, options = calls[0]
    assert (name, options["format"], options["half"], options["imgsz"]) == ("export", "engine", True, 640)


@pytest.mark.parametrize("path, name", [
    (MODEL, "yolo11l"), ("best.pt", "best"), ("a/run/weights/best.pt", "best"),
])
def test_model_name(path, name):
    assert inference.model_name_from_path(path) == name


def test_exploration_settings():
    assert len(exploration.full_configs()) == 576
    configs = exploration.selective_configs()
    assert len(configs) == 18
    assert [config["config_id"] for config in configs] == list(range(18))
    for config in configs:
        changed = [name for name, value in exploration.BASELINE.items() if config[name] != value]
        assert len(changed) <= 1
