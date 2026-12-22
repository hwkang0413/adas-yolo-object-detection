import h_train
import train
import training_common
import tune


def test_training_uses_the_tuned_values(calls, run):
    run(train, "--user", "kim")
    name, options = calls[0]
    assert name == "train"
    assert (options["epochs"], options["imgsz"], options["batch"], options["device"]) == (100, 640, 96, [0, 1, 2, 3])
    assert (options["optimizer"], options["lr0"]) == ("SGD", 0.0023212750181555836)
    assert options["name"].startswith("kim_yolo11m_")
    assert options["data"] == str(training_common.REPO_ROOT / "data" / "data.yaml")


def test_high_resolution_training_uses_only_existing_gpus(calls, run, monkeypatch):
    monkeypatch.setattr(h_train.torch.cuda, "device_count", lambda: 2)
    run(h_train, "--size", "l")
    options = calls[0][1]
    assert (options["imgsz"], options["batch"], options["device"]) == (1024, 16, [0, 1])
    assert "_yolo11l_" in options["name"]


def test_tuning_searches_six_values(calls, run):
    run(tune)
    name, options = calls[0]
    assert name == "tune"
    assert set(options["space"]) == {"lr0", "lrf", "momentum", "weight_decay", "box", "cls"}
    assert (options["fraction"], options["iterations"]) == (0.1, 15)
