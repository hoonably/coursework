# UbiClaw

*SLO-aware foreground benchmarking and polite local LLM control on Apple Silicon.*

[Project page](https://jeonghoonpark.com/project/ubiclaw)

## Abstract

UbiClaw measures how local language-model inference interferes with interactive foreground workloads on macOS. It combines reproducible workload phases, in-process or external `llama.cpp` inference, Xcode signposts, and structured CSV telemetry. A controller can throttle and recover LLM execution when foreground service-level objectives come under pressure.

https://github.com/user-attachments/assets/bdf7fbd3-572e-4c91-9000-89634bc16d86

## Experimental Design

| Scenario | Purpose |
|---|---|
| `foreground_only` | Establish foreground latency and throughput without LLM interference |
| `overlap` | Run the foreground workload and LLM inference concurrently |
| `llm_inference_only` | Measure standalone language-model throughput |

Overlap runs include a foreground lead-in, concurrent inference, and a recovery period. Instruments signposts and CSV events preserve the phase boundaries for later analysis.

## Requirements

- Apple Silicon Mac running macOS 15 or later
- Xcode 26 or later
- A local static build of [`llama.cpp`](https://github.com/ggerganov/llama.cpp) at `src/llama.cpp/`
- A GGUF model checkpoint

The optional HexGL workload is prepared from the project root with:

```bash
./src/scripts/setup_hexgl.sh
```

The script prepares the pinned checkout at `src/HexGL/`. Place GGUF files in `src/Models/` and optional video workloads in `src/Videos/`. Generated telemetry is written to `src/Logs/`; the model and log directories retain only their placeholder `.gitignore` files in the archive.

## Build and Run

Open `src/UbiClaw.xcodeproj`, select the `UbiClaw` scheme, and configure the local `llama.cpp` include and library paths if they differ from the defaults in the project. The interface can then select a foreground workload, scenario, model, and control policy.

## Repository

| Path | Role |
|---|---|
| [`src/UbiClaw/App/`](src/UbiClaw/App/) | Application entry point and controls |
| [`src/UbiClaw/Scenario/`](src/UbiClaw/Scenario/) | Phase and scenario orchestration |
| [`src/UbiClaw/Workloads/`](src/UbiClaw/Workloads/) | UI, graphics, memory, video, and HexGL workloads |
| [`src/UbiClaw/LLM/`](src/UbiClaw/LLM/) | In-process and external inference engines |
| [`src/UbiClaw/Instrumentation/`](src/UbiClaw/Instrumentation/) | Instruments signposts and telemetry hooks |
| [`src/UbiClaw/Logging/`](src/UbiClaw/Logging/) | Structured CSV logging |
| [`src/UbiClaw.xcodeproj`](src/UbiClaw.xcodeproj/) | Xcode project metadata |
| [`src/Models/`](src/Models/) | Local GGUF model location |
| [`src/Logs/`](src/Logs/) | Generated experiment telemetry |
| [`src/scripts/setup_hexgl.sh`](src/scripts/setup_hexgl.sh) | Pinned HexGL setup and compatibility patch |

## Materials

[Report](report.pdf)
