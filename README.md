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
│   ├── data_code/        # Label conversion, split, and dataset settings
│   ├── train.py          # Training
│   ├── h_train.py        # Training at higher resolution
│   ├── tune.py           # Hyperparameter search
│   ├── inference.py      # TensorRT build and inference
│   └── exploration.py    # Comparison of inference settings
├── env/requirements.txt  # Packages of the original server
└── init.sh               # Setup script for the original server
```

## Getting Started

### Prerequisites

- Linux with an NVIDIA GPU, CUDA 12.1, and TensorRT 8.6
- Python 3.10
- The [KITTI 2D object detection dataset](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d)

### Installation

`env/requirements.txt` is a full export of the original server and includes Ubuntu system packages, so install the main packages directly:

```bash
git clone https://github.com/hwkang0413/adas-yolo-object-detection.git
cd adas-yolo-object-detection
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.3.1 torchvision==0.18.1 ultralytics==8.3.231 opencv-python==4.12.0.88 \
    onnx==1.19.1 onnxslim==0.1.75 onnxruntime-gpu==1.23.2 tensorrt==8.6.1
```

### Usage

**1. Prepare the data.** Place KITTI under `data/`, set the paths at the top of `transform.py` and `split.py`, and run them from `data/`. Copy `code/data_code/data.yaml` to `data/data.yaml` and change its `path` value.

```bash
cd data
python ../code/data_code/transform.py
python ../code/data_code/split.py
```

**2. Train.** Set the model size, GPUs, and batch size at the top of the script. Results are saved in `model/`.

```bash
cd ../code
python train.py
cd ..
```

**3. Build the TensorRT engine and run inference.**

```bash
python code/inference.py --mode build --model_path model/<run>/weights/best.pt
python code/inference.py --mode predict --model_path model/<run>/weights/best.engine --data_path <image_folder>
```

## Limitations

- `init.sh`, `run_exloration.sh`, `data.yaml`, and the default script arguments contain paths from the original server.
- The weights are not included, so the results above cannot be reproduced without training again.
- There are no automated tests.

## Team

Hyunwoo Kang, Kyowoong Koo (from the commit history)

## License and Acknowledgements

No license has been specified for this repository. The project uses the [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) and [Ultralytics YOLO](https://github.com/ultralytics/ultralytics).
