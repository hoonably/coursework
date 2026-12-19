# DeltaAgents demo

[한국어 시연 가이드](README.ko.md) · [한국어 데모 HTML](../docs/demo-ko.html)

Start on **Overview**. Advance with the right arrow key. Each row represents one mutant and orange cells mark witnesses. The **CLI-37** tab opens the code example for test #3 on M11. For a ten-minute session, spend two minutes here and eight on the walkthrough below.

## Commons CLI-37 code walkthrough

Download the [English demo](../docs/demo.html) or the [Korean demo](../docs/demo-ko.html) and open it in a browser. Use **Download raw file** on GitHub. The arrow keys and the bottom buttons walk through one example. The five headings jump to a chapter. Switching languages keeps your place. All 11 views work offline without an API key or GPU.

| Time | What to show |
| --- | --- |
| 2–3 min · Commit | Switch from **Before commit** to **After commit**. The developer changed how the parser checks an option name. Watch the highlight grow from the first letter of `-azc` to all three. The test defines `-a`, but no option called `azc`. |
| 3–5 min · Mutation | Switch from **Original** to **Mutant**. In a temporary copy of each revision, we change the last AND to OR on line 233. With no current option, the original stops at the first condition. The mutant can still evaluate `isArgument`. |
| 5–6 min · Test selection | Follow the 23rd digit in the saved Sol reply. The score of 3 out of 4 puts `testStopBursting` at rank 3 after sorting and breaking ties. The method is inherited, so Sol saw only the class and method names for this test. Show the actual test body next. The top 79 tests run separately on each of the 20 selected mutants. |
| 6–9 min · Java execution | Click the four JUnit outcomes, ending with the new mutant. Crossed-out expressions were skipped. The two mutants return different values for `isArgument("-azc")`. Only the new one reaches line 235 and throws `NullPointerException`. |
| 9–10 min · Evidence | Both original programs pass. Reusing the old mutant's pass would have hidden the injected error. ReMT and DeltaAgents both selected this test and found all eight known pairs on this commit. Word overlap missed them. |

The code excerpts keep the source line numbers. `...` marks omissions. The markers show the evaluation order at presentation speed. The report's archived scores determine the schedule. The [saved branch trace](traces/cli37.json) comes from a separate JUnit run that logged conditions on temporary source copies. To refresh it, use Git and JDK 17 to run `python3 -B demo/capture_cli37.py` and regenerate both HTML exports. The capture checks all four outcomes against the archived results.

## Start locally

From the repository root, use Python 3.12 or newer.

```sh
python3 demo/serve.py
```

Open **http://127.0.0.1:8765/en** for English. The root URL opens in Korean. The server reads the committed study archives directly. Use **EN / 한국어** in the header to switch languages. The interface, the archived model decisions and the fonts work offline. No dataset setup, model, GPU, Python package installation or API key is required for replay.

To enable a fresh Commons CLI test run, install **Git and JDK 17**, put `javac` and `java` on your path or set `JAVA_HOME` to the JDK directory, and start the server with this command.

```sh
python3 demo/serve.py --live
```

Open **Java execution**, then **Rerun in Java**. The button refreshes the four JUnit results. The highlighted trace stays tied to the saved diagnostic run. The **Witness replay** tab also offers **Run native test** on Commons CLI-37. The app checks out two pinned revisions from the local source bundle, compiles the original and mutated program on both, and runs one JUnit method on all four. It compares the fresh outcomes with the archive. Build files live in a temporary directory. The same check works in a terminal with `python3 demo/live.py`.

If the server is on a different machine, forward its port from the presentation laptop using `ssh -N -L 8765:127.0.0.1:8765 YOUR_SSH_HOST`. Open the same localhost address on the laptop. Specify another server port with `--port` if necessary.

## Optional model replay and inference

The model screens cover separate exploratory examples. On the local server open
[Sol](http://127.0.0.1:8765/#model?model=sol) or [Qwen](http://127.0.0.1:8765/#model?model=qwen).
For an offline file, append `#model?model=sol` or `#model?model=qwen` to its address.


**Sol API** shows the eight ranked mutants, their grades, and the API run's own response timeline. Use **Replay** for the saved answer or **Run API** to send the same input again. **Qwen** shows how 14 test-group scores place a witness relative to the 5% and 10% budgets. Use **Replay** for the saved run or **Run live** for a fresh response. The latter starts the local engine and includes initialization and model loading in its elapsed time.

Start the server with the command below to enable fresh Sol runs, or use `python3 demo/serve.py --live` for Qwen and Java. Open **Sol API** or **Qwen**, switch to live mode, and press the start button. Each request streams its response and then renders the resulting ranking or budget.

| Model | Where it runs | What the audience sees |
| --- | --- | --- |
| GPT-6.2 Sol | OpenAI Responses API with Low reasoning and Fast service. | Eight anonymous mutants in rank order, their grades from 0 to 4, and response timing. |
| Qwen3-8B | A vLLM worker loads the pinned weights on physical GPU 0, runs the four original prompts as one batch, and releases the GPU afterward. Use `--qwen-gpu 1` to select GPU 1. | The featured response scores 14 test groups for each of five mutants. The demo applies the study's grade order and fixed hash tie-break to show where `cut/049` falls among 104 tests and whether the 5% and 10% budgets include it. The live clock includes model loading. |

**Start from a terminal or chat.** On the demo server, run `python3 demo/trigger.py sol` or `python3 demo/trigger.py qwen`. The same commands work from a Codex chat connected to that server. Open the model view to follow the run. Refreshing the page reconnects to the same response. **Cancel run** stops the request for all viewers. The server runs one model at a time.

**Qwen host setup.** For Qwen, use the study environment or pass `--qwen-python /path/to/python` with vLLM 0.26.0. The worker uses the cached `Qwen/Qwen3-8B` snapshot at revision `b968826d9c46dd6066d109eabc6255188de91218` in the Hugging Face cache. If the server is remote, forward port 8765 as described above.

**OpenAI API setup.** With your key saved in `~/.config/openai/api-key`, start the server from the repository root.

```sh
OPENAI_API_KEY="$(cat ~/.config/openai/api-key)" \
  python3 demo/serve.py --live --sol-provider api --api-model gpt-6.2-sol --api-service-tier fast
```

Open **Sol API → Run API**. The API uses the same fixed prompt and output schema as the saved replay, with Low reasoning effort. Fast is requested per call. Omit `--api-service-tier fast` to use the project's default. The key stays on the server.

## Optional exploratory views

On the local server, start from [Witness replay](http://127.0.0.1:8765/#trace?case=commons-cli-37), or append `#trace?case=commons-cli-37` to the address of an offline file.


| Stop | What to do | What to point out |
| --- | --- | --- |
| Coreutils-12 | Open **Witness replay → Start guided walkthrough**. On the code block, point at `!= → ==`. | The commit adds `cut --complement`. The study injects a separate edit into the existing option-parsing loop on *both* revisions. It ranks first among the 20 selected mutants by parent kill count. |
| Follow one test | Step from **5%** to **10%**. The diamonds track `cut/049 --complement -c 1` in every saved order. **Replay** steps through each policy’s prefix. | Qwen’s first witness is ninth. Six tests at 5% miss it; eleven at 10% reach it. Fixed hash puts the featured test first. The study’s hand-built suite has 48 option-bearing invocations among 104 tests. |
| Watch the model decide | Open **Qwen** and press **Run Qwen**, or select **Recorded replay → Play at 1×** offline. Follow the highlighted seventh digit for the featured mutant. Open **Sol API** to see the paired-source ranking task. | In the archived run, Qwen gives the new-option group 3 and the first eight plain tests 4. That places the featured witness beyond six slots. Sol ranks eight different candidate edits by tier. The population results use the archived decisions. |
| Commons CLI-37 | Switch the case and inspect `testStopBursting`. Compare **Option / identifier overlap** with **Parent kill / reach** at 25%. For a live demonstration, press **Run native test**. | The inherited test supplies `-azc`. The lexical order leaves it out of all 79 saved slots. History puts it at #17. The new mutant fails while the new original and parent mutant pass. |
| Original proposal | In **History & feedback**, switch between Qwen3-8B and GPT-6.2 Sol (Low). | The pipeline summarizes its own executions on up to three earlier commits from the same project. Model and stage matter. In the complete pipeline, history plus feedback moves discoveries from 9 to 18 for Qwen and from 28 to 25 for GPT. Both the selected mutants and the scheduled tests can change. |

The walkthrough advances on **Next step**, supports **Back**, and closes with **Escape**. Reducing motion in the OS keeps the budget line, inspected-test diamonds and the final evidence visible. Manual controls work throughout. Choosing another eligible test updates the four-way comparison and its location in each policy’s saved order. Expand the receipt to see what was actually recorded.

## Reading the evidence

- A **witness** is one stable test on which the new mutant behaves differently from the new original *and* differently from the parent mutant. One witness suffices to discover a mutant. Several tests can therefore count as separate witness pairs for the same discovery.
- The Coreutils archive stores fingerprints of exit status, stdout, stderr and filesystem observations. Equal letter labels in the matrix mean equal fingerprints **within the inspected test**. Commons CLI preserves JUnit PASS/FAIL outcomes.
- The 25% schedules have native build/test receipts. The 5% and 10% views recompute their prefixes, rounding the per-mutant allowance up. A diamond beyond the cutoff is evidence visible in the longer saved order. A test absent from that saved order has no reported exact rank.
- Gold labels validate the replay after a policy has chosen an order. The reference matrix can also show an eligible test that the selected policy never scheduled. Uniform random is an analytical expectation. The fresh Java run checks the featured method and mutant only.
- For the broader result, the fixed order’s five-discovery lead over Qwen at 5% came from Coreutils-12. The lexical rule was designed after inspecting this change. Commons CLI-37 illustrates its opposite failure mode.

## Measured time and on-demand model responses

The response player starts idle. Play, pause, resume, or reveal the final text. Playback uses local copies of visible model responses: no inference call, subscription or tokens are required. Each model received its own original blinded request for Coreutils-12. The traces record a fresh run against that request so the page can preserve the arrival times. Browser frames can coalesce chunks that arrived close together.

| Captured task | First visible text | Request to completion | What the player shows |
| --- | ---: | ---: | --- |
| Qwen3-8B grades test groups | 1.146 s | 2.349 s | 149 visible deltas, 150 generated token IDs. The featured request had 7,284 input tokens. The same four requests ran in one batch. Timing covers submission through completion with the model already loaded. |
| GPT-6.2 Sol (Low + Fast) ranks eight mutants | 3.992 s | 4.729 s | 131 visible text deliveries and 247 output tokens. The API ranking and grades are shown above the response player. |

The Qwen response reproduced every grade in the archived packet. The saved API response ranks all eight candidate mutants. The demo keeps the recorded evaluation and the two fresh measurements distinct. Open **Trace provenance** to inspect the input checksum. For Qwen, `python3 -B demo/qwen_capture.py --verify-only` verifies the four request signatures, the saved answer, token sequence and timings using the tracked files and Python’s standard library.

**Witness replay** steps through test ranks at a presentation pace. The 5% and 10% prefixes have no separately measured wall time. At 25%, selecting a policy shows the recorded decision, native build/test and total for all selected mutants *in that commit*. **History & feedback** reports both per-commit median and summed end-to-end time. A fresh **Run native test** timestamps its own four JVM invocations (including startup) and local wall time on the presentation machine.

## Offline copy

For the fastest setup, save the [ready-to-open HTML file](../docs/demo.html) from the repository. On GitHub, use **Download raw file**. To regenerate it after changing a view or a receipt, run this command.

```sh
python3 demo/serve.py --export docs/demo.html
```

Double-click the file on the presentation laptop. The study views, walkthrough and replay work without a server or network. The native JUnit button is available on the live local server. For a still image, choose a case, budget and test, then close the walkthrough to keep the selected evidence on screen. The address bar on the served version retains those choices when you copy its link.

[Final presentation](../publication/DeltaAgents-Presentation.pdf) · [Final report](../publication/DeltaAgents-Report.pdf) · [Native scheduling results](../reproduction/main/project-20/test-reserve/README.md)
