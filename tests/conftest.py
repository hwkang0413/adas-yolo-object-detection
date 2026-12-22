"""The tests replace ultralytics with a recorder, so they need no GPU, weights, or KITTI."""
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path[:0] = [str(CODE), str(CODE / "data_code")]


class FakeResult:
    speed = {"preprocess": 1.0, "inference": 4.0, "postprocess": 3.0}

    def plot(self):
        return np.zeros((48, 64, 3), np.uint8)


class FakeYOLO:
    calls = []

    def __init__(self, path):
        self.path = path

    def _record(self, name, options):
        FakeYOLO.calls.append((name, options))

    def export(self, **options):
        self._record("export", options)

    def train(self, **options):
        self._record("train", options)

    def tune(self, **options):
        self._record("tune", options)

    def predict(self, **options):
        self._record("predict", options)
        return [FakeResult() for _ in range(3 if options.get("project") else 1)]


sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=FakeYOLO)
sys.modules.setdefault("torch", types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: 2)))


@pytest.fixture
def calls():
    FakeYOLO.calls.clear()
    return FakeYOLO.calls


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A folder with three images, a three-frame video, and a model file."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "images").mkdir()
    for index in range(3):
        cv2.imwrite(f"images/{index:06d}.png", np.zeros((48, 64, 3), np.uint8))
    writer = cv2.VideoWriter("video.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    weights = tmp_path / "model" / "kim_yolo11l_20251124" / "weights"
    weights.mkdir(parents=True)
    (weights / "best.pt").write_text("")
    return tmp_path


@pytest.fixture
def run(monkeypatch):
    def run_main(module, *args):
        monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, args)])
        return module.main()
    return run_main
