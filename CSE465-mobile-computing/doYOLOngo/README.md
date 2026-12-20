<div align="center">

# doYOLOngo
### Voice-Directed Object Detection with On-Device YOLO on iOS

**Jeonghoon Park**<br>
UNIST · CSE465

<a href="https://jeonghoonpark.com/doyolongo/"><img src="../../docs/projects/project-page-button.png" width="176" height="42" alt="Project Page"></a>

[Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

</div>

**Ask the camera to find an object, then see where it is.** doYOLOngo turns a spoken request into a target class and highlights matching objects live. On an iPhone 15 Pro Max in dim light, INT8 YOLO reduced mean inference latency from **116.34 ms to 109.06 ms (6.3%)** versus FP32, while increasing throughput from **8.54 to 8.86 FPS**.

https://github.com/user-attachments/assets/0300fa75-6a0d-4395-b54b-dd1725f4f051

## Method

- AVFoundation streams camera frames into the inference pipeline.
- TensorFlow Lite executes FP32, FP16, or INT8 YOLO models on device.
- Speech recognition turns natural-language requests into target classes.
- Session logging records throughput, latency, detections, and memory use.

<p align="center">
  <a href="docs/report.pdf#page=3"><img src="docs/figures/app-screens.png" width="660" alt="Three iPhone screens showing live object detection, the benchmark dashboard, and result export"></a>
</p>

*Live detection, model benchmarking, and result export use the same camera and inference pipeline.*

## Results

Both lighting conditions use an iPhone 15 Pro Max.

| Lighting | Precision | FPS ↑ | Mean latency (ms) ↓ | Memory (MB) ↓ |
| --- | --- | ---: | ---: | ---: |
| Dim | FP32 | 8.54 | 116.34 | 119.1 |
| Dim | FP16 | 8.19 | 120.41 | 138.8 |
| Dim | INT8 | **8.86** | **109.06** | **109.9** |
| Bright | FP32 | 9.06 | 109.42 | 118.9 |
| Bright | FP16 | 8.65 | 114.32 | 138.8 |
| Bright | INT8 | **9.13** | **103.81** | **109.8** |

The report also compares detection counts and tail latency. [Report, Table 2](docs/report.pdf#page=4)

## Reproduce the results

Install the CocoaPods dependencies and open the workspace.

```bash
cd src
pod install
open doYOLOngo.xcworkspace
```

Configure signing for the doYOLOngo target, run on a physical iPhone, and allow camera and microphone access. Use the benchmark view to compare FP32, FP16, and INT8 under the same lighting and capture conditions.

| Goal | Entry point |
| --- | --- |
| Match the device and lighting protocol | [Report, Section 5](docs/report.pdf#page=3) |
| Inspect the inference and benchmarking paths | [Camera, speech, inference, and logging](src/doYOLOngo/Services/) · [Benchmark view](src/doYOLOngo/Views/Benchmark/) |
| Inspect the bundled model inputs | [FP32, FP16, and INT8 models](data/models/) |
| Check dependency versions | [CocoaPods lockfile](src/Podfile.lock) |

## Citation

```bibtex
@techreport{park2026doyolongo,
  title        = {{doYOLOngo}: An On-Device Voice-Driven {YOLO} Detector},
  author       = {Park, Jeonghoon},
  institution  = {Ulsan National Institute of Science and Technology},
  year         = {2026},
  url          = {https://github.com/hoonably/coursework/blob/main/CSE465-mobile-computing/doYOLOngo/docs/report.pdf}
}
```
