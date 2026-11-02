# Simple Gesture Recognition

This repository contains a lightweight hand-gesture recognition pipeline built around MediaPipe landmark extraction and small machine-learning models for embedded deployment.

The source dataset is expected to use names like:

```text
train_val_like
train_val_dislike
train_val_stop
train_val_indexleft
train_val_indexright
```

Typical structure:

```text
~/Desktop/model/
├── img/
│   ├── source/
│   │   ├── train_val_like/
│   │   ├── train_val_dislike/
│   │   ├── train_val_stop/
│   │   ├── train_val_indexleft/
│   │   ├── train_val_indexright/
│   │   └── ...
│   ├── train/
│   │   ├── like/
│   │   ├── dislike/
│   │   ├── stop/
│   │   ├── indexleft/
│   │   └── indexright/
│   └── test/
│       ├── like/
│       ├── dislike/
│       ├── stop/
│       ├── indexleft/
│       └── indexright/
├── cache/
├── backup/
└── hand_landmarker.task
```

## Included scripts

- `split_dataset.py` : splits images into train/test folders per class.
- `gesture_common.py` : shared MediaPipe extraction, caching, plots, and export helpers.
- `train_rf.py` : Random Forest training and ESP32 header export.
- `train_mlp_cnn.py` : hybrid MLP + 1D-CNN training and TFLite export.
- `requirements.txt` : dependency list.

## Quick start

1. Put your source folders under `~/Desktop/model/img/source`.
2. Use folder names like `train_val_like`, `train_val_dislike`, etc.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Split the images:

```bash
python split_dataset.py
```

If your dataset is not in the default location, either pass `--src` or edit the `DEFAULT_SRC` value in the script:

```bash
python split_dataset.py --src "D:/somewhere/my_dataset" --clean
```

5. Train a model:

```bash
python train_rf.py
```

or

```bash
python train_mlp_cnn.py
```

## Notes

- Folder names must match the pattern `train_val_<class>`.
- The code will also accept flat files like `train_val_like_001.jpg`.
- This is the initial version 1 baseline for the project.
