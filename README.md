# 🐾 Animal Road Detection System
### College Mini Project — YOLOv8 Nano + Flask + Iriun Webcam

---

## Project Overview

This project detects animals on roads in real time using a **YOLOv8 Nano** model
and a **mobile phone camera** connected to the laptop via the **Iriun Webcam** app.
A **Flask web interface** streams the live annotated video with bounding boxes,
labels, confidence scores, and a road-status warning panel.

---

## Technologies Used

| Technology | Role |
|---|---|
| **YOLOv8 Nano** (`yolov8n.pt`) | Lightweight object detection |
| **Ultralytics** | YOLOv8 Python API |
| **OpenCV** | Video capture & frame drawing |
| **Flask** | Web server / live stream interface |
| **Iriun Webcam** | Turns phone into a laptop webcam |
| **PyTorch (CPU)** | Model inference — no GPU needed |
| **Python 3.9+** | Core language |

---

## Project Folder Structure

```
animal-road-detection/
│
├── app.py                  # Flask web interface (main entry point)
├── train.py                # Model training script
├── detect.py               # Standalone webcam detection (no browser)
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
├── final_dataset/          # ← Your pre-prepared dataset goes here
│   ├── images/
│   │   ├── train/          # Training images (.jpg / .png)
│   │   └── val/            # Validation images
│   ├── labels/
│   │   ├── train/          # Training labels (.txt, YOLO format)
│   │   └── val/            # Validation labels
│   └── dataset.yaml        # Dataset configuration file
│
└── models/
    └── animal_detect/
        └── weights/
            ├── best.pt     # ← Best trained weights (created after training)
            └── last.pt
```

---

## Dataset Description

The dataset (`final_dataset/`) is already pre-processed and follows **YOLO format**:

- Each image has a corresponding `.txt` label file with the same name.
- Each line in the label file: `class_id  cx  cy  w  h` (all values 0–1 normalised).
- `dataset.yaml` defines class names and directory paths.

**Edit `final_dataset/dataset.yaml`** to match the animal classes in your dataset.

---

## ⚡ Quick Start

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2 — Configure dataset path

Open `train.py` and set the path to your dataset:

```python
# At the top of train.py
dataset_path = "final_dataset"          # edit this if needed
```

Open `final_dataset/dataset.yaml` and confirm class names match your labels.

### Step 3 — Train the model

```bash
python train.py
```

- Expected time: **30–60 minutes** on CPU
- Epochs: 15 (edit in `train.py` if needed)
- Best weights saved to: `models/animal_detect/weights/best.pt`

### Step 4 — Run the Flask web app

```bash
python app.py
```

### Step 5 — Open browser

```
http://127.0.0.1:5000
```

You will see the live detection stream with the sidebar status panel.

---

## 📱 Iriun Webcam Setup

Iriun makes your phone camera appear as a normal webcam on the laptop.

| Step | Action |
|---|---|
| 1 | Install **Iriun Webcam** on your phone (Android / iOS) |
| 2 | Install **Iriun Webcam PC driver** on your laptop (iriun.com) |
| 3 | Connect both devices to the **same WiFi network** |
| 4 | Open the Iriun app on your phone — it connects automatically |
| 5 | The phone camera now appears as a webcam device on your laptop |

### Changing the camera index

If the laptop's built-in camera opens instead of your phone camera,
change `WEBCAM_INDEX` at the top of `app.py` (and `detect.py`):

```python
WEBCAM_INDEX = 0   # built-in laptop cam (default)
WEBCAM_INDEX = 1   # try this for Iriun phone cam
WEBCAM_INDEX = 2   # try this if index 1 doesn't work
```

---

## Standalone Detection (no browser)

To run detection directly in an OpenCV window without Flask:

```bash
python detect.py
```

Press **Q** to quit.

---

## Performance

| Metric | Value |
|---|---|
| Model | YOLOv8 Nano (yolov8n.pt) |
| Parameters | ~3.2 M |
| Training time (CPU) | ~30–60 min / 15 epochs |
| Inference device | CPU |
| Image size | 640 × 640 |
| Batch size | 4 |

---

## Console Warning

When an animal is detected the terminal prints:

```
⚠  WARNING: Animal detected on road!
```

A red banner also appears on the video stream and the sidebar switches to **ALERT** status.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `dataset.yaml not found` | Set `dataset_path` correctly in `train.py` |
| Wrong camera opens | Change `WEBCAM_INDEX` in `app.py` / `detect.py` |
| `best.pt not found` | Run `train.py` first before `app.py` |
| Very slow training | Reduce `epochs` to 10 or `imgsz` to 416 in `train.py` |
| Low detection accuracy | Increase `epochs` to 20 or reduce `CONFIDENCE_THRESHOLD` |

---

*Built with ❤ using Ultralytics YOLOv8, Flask, and OpenCV.*
