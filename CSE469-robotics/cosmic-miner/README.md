<div align="center">

# CosmicMiner Robotics
### From Manual Control to Cooperative Exploration in Unity

**Wooyoung Song** · **Seong-Ji Yang** · **Jeonghoon Park**<br>
UNIST · CSE469

[Report](report_project3.pdf) · [Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

</div>

**What changes when three drones share an exploration map?** In the Project 3 simulation comparison, the team reduced mission time from **67.93 s to 57.69 s** and collected **5 bonus items instead of 2**. The three course projects progress from manual controls to waypoint navigation and then coordinated exploration.

https://github.com/user-attachments/assets/59b4587c-8ea5-40d2-82bc-0040ec75b10e

## Method

Project 3 builds on the waypoint follower from Project 2. It tracks explored passages in a shared map and allocates different branches to the lead drones. The third drone holds at a junction until a lead drone confirms a route or frees a branch by finding a dead end.

[![Two Unity views of branch coordination, with one drone waiting at a junction and then joining the confirmed route.](figures/wait-and-join.png)](report_project3.pdf#page=9)

*Wait-and-join in the Project 3 simulation. On the left, two leads explore while the third waits. On the right, it joins the confirmed route after a lead discovers a dead end.*

## Results

| Project 3 configuration | Mission time | Bonus items collected |
| --- | ---: | ---: |
| Single drone | 67.93 s | 2 |
| Three drones with a shared map | **57.69 s** | **5** |

This is the single-versus-team verification case in the Unity simulation. [Project 3 report](report_project3.pdf#page=8)

[![Unity map views after exploration by one drone and by three drones sharing a map.](figures/single-vs-team-exploration.png)](report_project3.pdf#page=8)

*Project 3’s verification case. The left view records the single-drone run. The right shows the map from the three-drone run.*

## Reproduce the results

Create a Unity project with the .NET Framework scripting runtime, then import the package for the exercise you want to run. The archive contains the corresponding C# control scripts alongside each package.

| Goal | Entry point |
| --- | --- |
| Run manual flight control | [Unity package](src/project1.unitypackage) · [Scripts](src/project1/) · [Report](report_project1.pdf) |
| Run single-drone waypoint navigation | [Unity package](src/project2.unitypackage) · [Scripts](src/project2/) · [Report](report_project2.pdf) |
| Run cooperative exploration | [Unity package](src/project3.unitypackage) · [Scripts](src/project3/) · [Report](report_project3.pdf) |
| Check the Unity setup | [New project](figures/unity-1.png) · [Runtime setting](figures/unity-2.png) |

Built on the [CosmicMiner starter framework](https://github.com/nshbae/CosmicMiner) and distributed under the [MIT License](LICENSE).

## Citation

```bibtex
@misc{songyangparkcosmicminer,
  title        = {{CosmicMiner Robotics}: From Manual Control to Cooperative Exploration in {Unity}},
  author       = {Song, Wooyoung and Yang, Seong-Ji and Park, Jeonghoon},
  howpublished = {Ulsan National Institute of Science and Technology CSE469 course project archive},
  url          = {https://github.com/hoonably/coursework/tree/main/CSE469-robotics/cosmic-miner}
}
```
