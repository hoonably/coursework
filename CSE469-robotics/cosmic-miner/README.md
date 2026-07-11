# CosmicMiner Robotics

*Control, autonomous navigation, and multi-agent exploration in Unity.*

[Project page](https://jeonghoonpark.com/project/cosmicminer-robotics)

## Abstract

This archive contains three robotics projects developed on the CosmicMiner simulation framework. The sequence moves from direct rocket control to waypoint navigation and finally to coordinated multi-drone exploration. The implemented work centers on control logic, simulated sensing, path assignment, and deployable mechanisms rather than the Unity environment itself.

https://github.com/user-attachments/assets/59b4587c-8ea5-40d2-82bc-0040ec75b10e

## Projects

### Project 1 · Rocket Control

An Arduino-style joystick controls engine state, thrust-vectoring servos, and brakes with dead-zone filtering. The project placed first in the course performance evaluation.

Core implementation: [`src/project1/ControlUnit.cs`](src/project1/ControlUnit.cs)

### Project 2 · GPS Navigation

A single drone follows GPS waypoints, tracks checkpoints, estimates velocity, and schedules braking from the remaining stopping distance.

Core implementation: [`src/project2/DroneControlUnit.cs`](src/project2/DroneControlUnit.cs)

### Project 3 · Multi-Agent Exploration

A carrier deploys multiple drones that coordinate takeoff, path allocation, exploration, and shared map updates.

Core implementations: [`ControlUnit.cs`](src/project3/ControlUnit.cs), [`DroneControlUnit.cs`](src/project3/DroneControlUnit.cs), [`ServoBehave.cs`](src/project3/ServoBehave.cs), and [`DroneSilo_behave.cs`](src/project3/DroneSilo_behave.cs)

## Unity Setup

1. Create a Unity project and configure the scripting runtime for the .NET Framework.
2. Import the package for the project being reproduced.
3. Replace or inspect the corresponding scripts under `src/project1`, `src/project2`, or `src/project3`.

<p align="center">
  <img src="figures/unity-1.png" width="48%" alt="Unity project setup">
  <img src="figures/unity-2.png" width="48%" alt="Unity .NET Framework setting">
</p>

## Repository

| Path | Role |
|---|---|
| [`src/project1/`](src/project1/) | Rocket control system |
| [`src/project2/`](src/project2/) | Single-drone waypoint navigation |
| [`src/project3/`](src/project3/) | Multi-agent exploration and deployment |
| [`src/project1.unitypackage`](src/project1.unitypackage) | Project 1 Unity package |
| [`src/project2.unitypackage`](src/project2.unitypackage) | Project 2 Unity package |
| [`src/project3.unitypackage`](src/project3.unitypackage) | Project 3 Unity package |

## Materials

[Project 1 report](report_project1.pdf) · [Project 2 report](report_project2.pdf) · [Project 3 report](report_project3.pdf)

## Attribution

Built on the [CosmicMiner starter framework](https://github.com/nshbae/CosmicMiner). The starter code and this archive are distributed under the [MIT License](LICENSE).
