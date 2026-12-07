# Note20 YOLO

Real-time, offline object detection on the Galaxy Note20 Ultra 5G. A custom Android app runs YOLOX-Nano on the phone’s DSP and overlays bounding boxes, class names and confidence scores on the rear-camera preview.

> This project was developed for *Graduation Project 1* in the Department of Computer Science and Engineering at Konkuk University.  
> 본 프로젝트는 건국대학교 컴퓨터공학부 졸업프로젝트1 결과물임.

## Device and model

| Component | Configuration |
|---|---|
| Phone | Samsung Galaxy Note20 Ultra 5G · SM-N986N |
| Platform | Snapdragon 865+ / SM8250-AB · Android 13 · arm64 |
| Accelerator | Hexagon DSP v66 · Qualcomm AI Runtime 2.40.0.251030 |
| Model | YOLOX-Nano · 416 × 416 input · 8-bit quantization |
| Classes | 80 COCO object classes |
| Camera | 640 × 480 · 30 FPS |

## Results

The app meets the project’s target of at least 24 FPS, sustaining approximately 30 FPS on the tested phone.

| Measurement | Result |
|---|---:|
| Live detection updates, 305-second run | **29.92 FPS** |
| Lowest 5-second window | 29.74 FPS |
| DSP graph inference, mean / p95 | 14.81 / 15.89 ms |
| Camera callback to display submission, mean | 31.70 ms |
| Detection precision / recall | 82.29% / 39.60% |

FPS counts newly inferred results submitted to the display. Timing was measured on one phone while USB charging, with 100 runs for graph inference. Quality was evaluated on a fixed 64-image COCO val2017 sample using score ≥ 0.30, NMS IoU 0.30 and class-matched IoU ≥ 0.50. Full-dataset mAP remains unmeasured.

## Run

Download **[note20-yolo.apk](https://github.com/able08176/note20-yolo/releases/latest)** from Releases, install it on the tested Snapdragon Note20 model, open **Note20 YOLO**, and allow camera access. The app runs in landscape mode. The model and runtime are bundled, so inference works offline and independently of a PC.

## Build

Linux x86-64 with Miniforge/conda, Docker, Python 3, curl, tar and unzip is required. From the repository root, run the following commands to download the pinned dependencies, convert the model and build the APK.

```bash
env/setup.sh
env/setup-yolox.sh
python3 env/setup-android.py
models/port/build.sh
app/build.sh
```

The signed APK is written to `build/android/note20-yolo.apk`. A local development signing key is generated during the build.

The Java camera app and C++ inference code are in `app/`, model conversion is in `models/`, and environment setup is in `env/`.

## Credits

Based on [Megvii YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) and Qualcomm AI Runtime. Bundled component licenses are listed in [Third-party notices](THIRD_PARTY_NOTICES.md).
