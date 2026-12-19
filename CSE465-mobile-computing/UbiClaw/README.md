<div align="center">

# UbiClaw
### Foreground-Preserving Background LLM Inference on Apple Silicon

**Jeonghoon Park** · **Jaemin Kim** · **Seongwoon Jo** · **Jongwon Lee**<br>
UNIST · CSE465

[![Report (PDF)](https://img.shields.io/badge/Report-PDF-285E59?style=flat-square)](docs/report.pdf) [![Slides (Google Slides)](https://img.shields.io/badge/Slides-Online-385C85?style=flat-square)](https://docs.google.com/presentation/d/e/2PACX-1vSAO-N-gveVLR_gMnv4WLcAizFNVs1CONNIiPV7jL9MpsSgX6Yh6jMqfAMZFSIUEQ/pub?start=false)

[Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

</div>

**Can a local LLM share the machine without making the foreground app stutter?** On 2D and 3D rendering workloads, UbiClaw reduced cumulative frame-rate shortfall by **96.8%** and **94.4%**, respectively, compared with unthrottled inference. It sustained **10.4** and **9.6 tokens/s** while adapting decode delay and scheduling priority to foreground pressure.

https://github.com/user-attachments/assets/bdf7fbd3-572e-4c91-9000-89634bc16d86

## Method

UbiClaw profiles the foreground workload alone to set a frame-rate target and establish its CPU, GPU, and memory pressure. During overlap, it responds to frame-rate shortfall by adding delay at token boundaries or lowering the LLM worker’s scheduling priority. It restores throughput as headroom returns. The benchmark records a foreground-only reference, an overlap run, and standalone LLM throughput. Overlap traces mark the lead-in, concurrent inference, and recovery phases.

[![UbiClaw profiles a foreground workload, then uses measured pressure to control background inference.](docs/figures/control-overview.png)](docs/report.pdf#page=4)

*The controller profiles the app first, then raises or lowers throttling as the foreground workload’s headroom changes.*

## Results

| Foreground workload | LLM policy | Cumulative SLO deficit ↓ | Time below target (s) ↓ | Tokens/s ↑ |
| --- | --- | ---: | ---: | ---: |
| 2D rendering | Unthrottled | 486.8 ± 93.5 | 31.1 ± 2.4 | 19.2 ± 0.2 |
| 2D rendering | 150 ms static delay | 2.7 ± 1.8 | 2.1 ± 1.1 | 6.3 ± 0.0 |
| 2D rendering | UbiClaw | **15.5 ± 5.7** | **5.4 ± 1.4** | **10.4 ± 0.2** |
| 3D rendering | Unthrottled | 1,250.0 ± 140.6 | 42.6 ± 1.9 | 19.3 ± 0.1 |
| 3D rendering | 150 ms static delay | 11.5 ± 9.3 | 3.6 ± 1.5 | 6.3 ± 0.0 |
| 3D rendering | UbiClaw | **70.1 ± 18.7** | **14.2 ± 2.3** | **9.6 ± 0.3** |

Mean ± sample standard deviation over five runs per configuration. Static delay protects the foreground more aggressively at the cost of lower generation throughput. [Report, Tables 2–3](docs/report.pdf#page=5)

[![2D rendering trade-off: UbiClaw and static baselines compared on background LLM throughput, cumulative SLO deficit, and violation time.](docs/figures/foreground-tradeoff.png)](docs/report.pdf#page=5)

*2D rendering. The left panel captures the depth and duration of frame-rate drops. The right panel measures time below the foreground target. Higher LLM throughput is better.*

## Reproduce the results

Use an Apple Silicon Mac with macOS 15 or later, Xcode 26 or later, a static [llama.cpp](https://github.com/ggml-org/llama.cpp) build at `src/llama.cpp/`, and a GGUF checkpoint in `data/models/`.

Open [UbiClaw.xcodeproj](src/UbiClaw.xcodeproj/), select the UbiClaw scheme, and adjust include and library paths if your build uses different locations. Select the rendering workload, scenario, model, and control policy in the app. CSV traces are written to `results/logs/`.

Prepare the optional HexGL workload from the project directory with:

```bash
./src/scripts/setup_hexgl.sh
```

| Goal | Entry point |
| --- | --- |
| Match the evaluation settings | [Report, Sections 5–6](docs/report.pdf#page=4) |
| Inspect scheduling and decode pacing | [Controller](src/UbiClaw/Scenario/PoliteLLMController.swift) · [Inference engines](src/UbiClaw/LLM/) |
| Trace the recorded measurements | [Instruments hooks](src/UbiClaw/Instrumentation/) · [CSV logging](src/UbiClaw/Logging/) |

## Citation

```bibtex
@techreport{park2026ubiclaw,
  title        = {{UbiClaw}: Foreground-Preserving Background {LLM} Inference for On-Device Systems},
  author       = {Park, Jeonghoon and Kim, Jaemin and Jo, Seongwoon and Lee, Jongwon},
  institution  = {Ulsan National Institute of Science and Technology},
  year         = {2026},
  url          = {https://github.com/hoonably/coursework/blob/main/CSE465-mobile-computing/UbiClaw/docs/report.pdf}
}
```
