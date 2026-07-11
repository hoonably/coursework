# HARmony

*Real-time human activity recognition from smartphone inertial sensors.*

[Project page](https://jeonghoonpark.com/project/harmony)

## Abstract

HARmony is an iOS application for collecting, visualizing, and classifying synchronized accelerometer and gyroscope streams. A compact rule-based classifier supports dense on-device inference without a network dependency. The project ranked first in the course evaluation.

https://github.com/user-attachments/assets/8f2721d0-d26c-4be7-a1b5-bb688907dcb5

<p align="center">
  <img src="src/analysis/report_figures/raw_signals_group1.png" alt="Representative inertial signals, group one" width="49%">
  <img src="src/analysis/report_figures/raw_signals_group2.png" alt="Representative inertial signals, group two" width="49%">
</p>

## System

- `CoreMotion` provides synchronized accelerometer and gyroscope samples.
- The collection interface records labeled sensor windows for offline analysis.
- The detection interface applies a hand-tuned classifier in real time.
- Live charts expose raw signals and classifier behavior on the device.

## Build and Run

1. Open `src/HARmony.xcodeproj` in Xcode 15 or later.
2. Set `DEVELOPMENT_TEAM` and `PRODUCT_BUNDLE_IDENTIFIER` in `src/Config.xcconfig`.
3. Select a physical iPhone for sensor access and run the `HARmony` scheme.

The analysis scripts are kept as a self-contained workspace:

```bash
cd src/analysis
python analysis.py
```

## Repository

| Path | Role |
|---|---|
| [`src/HARmony/`](src/HARmony/) | Swift application source and assets |
| [`src/HARmony/ActivityClassifier.swift`](src/HARmony/ActivityClassifier.swift) | Rule-based activity classifier |
| [`src/HARmony/MotionManager.swift`](src/HARmony/MotionManager.swift) | Sensor acquisition and synchronization |
| [`src/analysis/`](src/analysis/) | Feature analysis, datasets, and archived results |
| [`src/HARmony.xcodeproj`](src/HARmony.xcodeproj/) | Xcode project metadata |

## Materials

[Report](report.pdf)
