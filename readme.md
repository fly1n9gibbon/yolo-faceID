# YOLO11 Face Recognition

Two-stage face recognition pipeline built with YOLO11. A detection model finds faces in the frame, crops them, and passes each crop to a classification model that identifies the person. Tested against challenging conditions — harsh lighting, partial obstructions (glasses, masks, hats).

## How it works

```
Input → [YOLO11 Detection] → Face crops → [YOLO11 Classification] → Name + Confidence
```

The detection model locates all faces in a frame and crops them out. Each crop is then independently passed to the classification model, which returns a predicted identity and a confidence score. Results below the confidence threshold are discarded. Outputs are saved to a per-run folder with images sorted by person and a CSV log.

Multiple classification models were trained with different augmentation strategies to handle specific conditions. Training used a warmup phase followed by a main run with heavier augmentations to improve convergence.

## Project structure

```
yolo-faceID/
├── yolo_face_recognizer.py              # main script — detection + classification pipeline
├── yolo_config.py                       # model paths, thresholds, output settings
├── analyze_logs.py                      # analyze recognition run logs
├── analyze_yolo_classification_runs.py  # compare training runs, generate HTML report
├── models/
│   ├── yolo11_detection_model/          # fine-tuned face detector
│   └── yolo11l_cls_models/
│       ├── main/                        # final trained classifiers
│       └── warmup/                      # warmup checkpoints
└── training-colab-notebooks/           # Colab training notebooks
```

## Setup

**1. Install dependencies**
```bash
pip install ultralytics opencv-python pandas matplotlib seaborn plotly pyyaml
```

**2. Add your models**

Place your trained `.pt` model files in the `models/` directory and update the paths in `yolo_config.py`:

```python
YOLO_DETECTION_MODEL_PATH = 'models/yolo11_detection_model/your_detector.pt'
YOLO_RECOGNITION_MODEL_PATH = 'models/yolo11_cls_models/main/your_classifier.pt'
```

The detection model expects a YOLO11 object detection model fine-tuned on faces. The classification model expects a YOLO11 classification model trained on your target identities — one class per person.

**3. Set the confidence threshold** (optional)

```python
YOLO_RECOGNITION_CONFIDENCE_THRESHOLD = 0.70  # raise to reduce false positives
```

Can also be overridden at runtime with `-t`.

**4. Camera index** (for live mode, optional)

```python
VIDEO_SOURCE = 0  # 0 = default webcam, change if using an external camera
```

## Usage

**Live camera**
```bash
python yolo_face_recognizer.py -s live [-vs CAMERA_INDEX] [-t THRESHOLD]
```

**Batch folder**
```bash
python yolo_face_recognizer.py -s folder -i /path/to/images [-t THRESHOLD]
```

Results are saved to `recognition_runs/`, sorted into per-person folders with a CSV log.

**Analyze results**
```bash
python analyze_logs.py -i recognition_runs/
python analyze_yolo_classification_runs.py --runs-dir training_runs/ --out-dir analysis/
```
