# doYOLOngo

*Voice-directed, real-time object detection on iOS.*

[Project page](https://jeonghoonpark.com/project/doYOLOngo)

## Abstract

doYOLOngo combines on-device YOLO inference with speech recognition so a user can ask the camera to locate a specific object. The application compares FP32, FP16, and INT8 TensorFlow Lite models under a common capture and logging pipeline, keeping inference and interaction on the phone.

https://github.com/user-attachments/assets/0300fa75-6a0d-4395-b54b-dd1725f4f051

<p align="center">
  <img src="figures/live_detection.png" alt="Live object detection interface" width="24%">
  <img src="figures/fps_comparison.png" alt="Inference throughput comparison" width="74%">
</p>

## System

- AVFoundation streams camera frames into the inference pipeline.
- TensorFlow Lite executes FP32, FP16, or INT8 YOLO models on device.
- Speech recognition turns natural-language requests into target classes.
- Session logging records throughput, latency, detections, and memory use.

## Representative Results

Measurements below use an iPhone 15 Pro Max in the bright-light condition.

| Precision | FPS | Mean latency (ms) | Memory (MB) |
|---|---:|---:|---:|
| FP32 | 9.06 | 109.42 | 118.9 |
| FP16 | 8.65 | 114.32 | 138.8 |
| INT8 | **9.13** | **103.81** | **109.8** |

The report includes the corresponding dim-light evaluation.

## Build and Run

```bash
cd src
pod install
open doYOLOngo.xcworkspace
```

Open the workspace rather than the project, configure signing for the `doYOLOngo` target, and run on a physical iPhone with camera and microphone access.

## Repository

| Path | Role |
|---|---|
| [`src/doYOLOngo/Services/`](src/doYOLOngo/Services/) | Camera, speech, inference, and logging services |
| [`src/doYOLOngo/Views/Live/`](src/doYOLOngo/Views/Live/) | Live detection interface |
| [`src/doYOLOngo/Views/Benchmark/`](src/doYOLOngo/Views/Benchmark/) | Precision and latency experiments |
| [`src/doYOLOngo/Models/`](src/doYOLOngo/Models/) | Application models and class metadata |
| [`src/doYOLOngo.xcworkspace`](src/doYOLOngo.xcworkspace/) | CocoaPods-enabled Xcode workspace |
| [`figures/`](figures/) | Interface and benchmark figures |

## Materials

[Report](report.pdf) · [`Podfile`](src/Podfile) · [`Podfile.lock`](src/Podfile.lock)
