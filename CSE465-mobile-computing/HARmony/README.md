<div align="center">

# HARmony
### Real-Time Activity Recognition from iPhone Motion Sensors

**Jeonghoon Park**<br>
UNIST · CSE465

<a href="https://jeonghoonpark.com/harmony/"><img src="../../docs/projects/project-page-button.png" width="176" height="42" alt="Project Page"></a>

[Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

</div>

**How much motion history does a phone need to recognize an activity?** HARmony classifies six activities on-device using accelerometer and gyroscope data. The app used a **1.8 s window** and achieved **82.54% accuracy** on a separately collected test set. The best offline window, **2.4 s**, reached **84.23%**.

https://github.com/user-attachments/assets/8f2721d0-d26c-4be7-a1b5-bb688907dcb5

## Method

- `CoreMotion` provides synchronized accelerometer and gyroscope samples.
- The collection interface records labeled sensor windows for offline analysis.
- The detection interface applies a hand-tuned classifier in real time.
- Live charts expose raw signals and classifier behavior on the device.

<p align="center">
  <img src="docs/figures/raw_signals_group1.png" alt="Raw motion signals for still, walking, and running" width="49%">
  <img src="docs/figures/raw_signals_group2.png" alt="Raw motion signals for stairs up, stairs down, and moonwalk" width="49%">
</p>

*Accelerometer and gyroscope traces for each of the six activities.*

<p align="center">
  <a href="docs/report.pdf#page=5"><img src="docs/figures/ios-screens.png" width="560" alt="HARmony on iPhone, showing live motion signals, collection controls, and activity recognition"></a>
</p>

*The iPhone app records labeled sensor data and shows live signals alongside its current activity prediction.*

## Results

| Activity | F1 at 1.8 s (app) | F1 at 2.4 s (offline) |
| --- | ---: | ---: |
| Still | 1.00 | 1.00 |
| Walk | 0.64 | 0.63 |
| Running | 1.00 | 1.00 |
| Stairs Up | 0.72 | 0.74 |
| Stairs Down | 0.97 | 0.94 |
| Moonwalk | 0.57 | 0.74 |
| **Overall accuracy** | **82.54%** | **84.23%** |

The app uses the shorter window for more responsive updates. The test recordings were held apart from threshold tuning. [Report, Table 1](docs/report.pdf#page=4)

The project placed first in the course evaluation.

## Reproduce the results

Open [HARmony.xcodeproj](src/HARmony.xcodeproj/) in Xcode 15 or later. Set `DEVELOPMENT_TEAM` and `PRODUCT_BUNDLE_IDENTIFIER` in [Config.xcconfig](src/Config.xcconfig), then run the HARmony scheme on a physical iPhone.

To regenerate the offline window-size comparison, extract features from the archived test recordings and run the classifier analysis.

```bash
cd src/analysis
uv run --no-project --with pandas --with numpy --with scipy python feature_extraction.py
uv run --no-project --with pandas --with numpy --with matplotlib --with seaborn --with scikit-learn --with scipy python analysis.py
```

| Goal | Entry point |
| --- | --- |
| Inspect activity recognition on device | [Motion capture](src/HARmony/MotionManager.swift) · [Activity classifier](src/HARmony/ActivityClassifier.swift) |
| Inspect the offline comparison | [Analysis script](src/analysis/analysis.py) · [Archived results](results/evaluation/) |

## Citation

```bibtex
@techreport{park2026harmony,
  title        = {{HARmony}},
  author       = {Park, Jeonghoon},
  institution  = {Ulsan National Institute of Science and Technology},
  year         = {2026},
  url          = {https://github.com/hoonably/coursework/blob/main/CSE465-mobile-computing/HARmony/docs/report.pdf}
}
```
