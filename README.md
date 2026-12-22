# ADAS YOLO Object Detection

> Accurate, low-latency 2D object detection for driver assistance, trained on KITTI and optimized with TensorRT.

| | |
|---|---|
| **Type** | Team project (Daegu Innovation Academy, Future Mobility program) |
| **Period** | Nov 2025 |
| **Stack** | Python, PyTorch, Ultralytics YOLO11, TensorRT, OpenCV |

## Overview

Driver assistance systems need detections that are both accurate and fast. This project trains YOLO11 models of different sizes on the KITTI 2D object detection dataset, compares their speed and accuracy, and converts the selected model to a TensorRT engine for real-time inference.

## Key Features

- **KITTI preprocessing**: converts KITTI labels to YOLO format and splits the data 60:40 into training and validation sets.
- **Training and tuning**: scripts for multi-GPU training, a high-resolution variant, and hyperparameter search.
- **TensorRT export**: builds an FP16 engine from trained weights.
- **Speed measurement**: runs batches of inference settings and records the timing in a CSV file.

Classes: Car, Van, Truck, Pedestrian, Person_sitting, Cyclist, Tram.

## Results

| Metric | Result |
|---|---|
| mAP@50-95 | **0.887** |
| Inference speed on GPU | **about 150 FPS**, 7.5 times the target |
| Selected model | YOLO11-Large with TensorRT FP16 |

Trained weights and measurement logs are not included in this repository.

## Architecture

```
KITTI labels ── transform.py ── split.py ── train.py ── inference.py --mode build ── inference.py --mode predict
                                              ▲                 (TensorRT engine)          (detections, speed CSV)
                                           tune.py
```

## Repository Structure

```
adas-yolo-object-detection/
├── code/
│   ├── data_code/           # Label conversion, split, label check, and dataset settings
│   ├── train.py             # Training
│   ├── h_train.py           # Training at higher resolution
│   ├── tune.py              # Hyperparameter search
│   ├── training_common.py   # Options shared by the three training scripts
│   ├── inference.py         # TensorRT build and inference
│   ├── exploration.py       # Comparison of inference settings
│   └── run_exploration.sh   # Full comparison for several models
├── tests/                   # Tests that need no GPU, weights, or KITTI
├── env/server_packages.txt  # Record of the packages on the original server
├── init.sh                  # Setup script
└── requirements.txt
```

## Getting Started

### Prerequisites

- Linux with an NVIDIA GPU, CUDA 12.1, and TensorRT 8.6
- Python 3.10
- The [KITTI 2D object detection dataset](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d)

### Installation

```bash
git clone https://github.com/hwkang0413/adas-yolo-object-detection.git
cd adas-yolo-object-detection
bash init.sh
source .venv/bin/activate
```

If the data is on a shared disk, pass its folder to `init.sh` to link `data`, `exp`, and `model`.

### Usage

Every script lists its options with `--help`.

**1. Prepare the data.** Place the KITTI images in `data/train/images/` and the original labels in `data/train/kitti_labels/`. The YOLO labels are written to `data/train/labels/`.

```bash
cp code/data_code/data.yaml data/data.yaml    # then set its path value
cd data
python ../code/data_code/transform.py
python ../code/data_code/split.py
python ../code/data_code/check.py             # optional: draws labels on sample images
cd ..
```

`code/data_code/train.txt` and `val.txt` record the split used in the project.

**2. Train.** Results are saved in `model/`.

```bash
python code/train.py --size l --gpus 0,1,2,3 --batch 96
```

**3. Build the TensorRT engine and run inference.** Speed statistics are added to `exp/speed.csv`.

```bash
python code/inference.py --mode build --model_path model/<run>/weights/best.pt
python code/inference.py --model_path model/<run>/weights/best.engine --data_path <image_folder>
```

**4. (Optional) Compare inference settings.**

```bash
python code/exploration.py --model_path model/<run>/weights/best.engine --data_path <image_folder>
```

**Run the tests.**

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Limitations

- The weights are not included, so the results above cannot be reproduced without training again.
- The tests replace YOLO with a recorder. They check the options and the data conversion, not the accuracy or speed.
- `data_code/model_jy.yaml` is an unfinished custom model. No script uses it.

## Team

Hyunwoo Kang, Kyowoong Koo (from the commit history)

## License and Acknowledgements

No license has been specified for this repository. The project uses the [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) and [Ultralytics YOLO](https://github.com/ultralytics/ultralytics).
