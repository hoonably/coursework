import csv
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SOURCE_ROOT = PROJECT_ROOT / "src"
INPUT_FILE = PROJECT_ROOT / "data" / "n0100000_random.txt"
RESULTS_DIR = PROJECT_ROOT / "results" / "memory"
GRAPH_DIR = RESULTS_DIR / "memory_graph"
MAIN_TEMPLATE = Path(__file__).with_name("main.cpp")

ALGORITHMS = {
    "merge_sort": SOURCE_ROOT / "basic_sorting" / "merge_sort.cpp",
    "heap_sort": SOURCE_ROOT / "basic_sorting" / "heap_sort.cpp",
    "bubble_sort": SOURCE_ROOT / "basic_sorting" / "bubble_sort.cpp",
    "insertion_sort": SOURCE_ROOT / "basic_sorting" / "insertion_sort.cpp",
    "selection_sort": SOURCE_ROOT / "basic_sorting" / "selection_sort.cpp",
    "quick_sort": SOURCE_ROOT / "basic_sorting" / "quick_sort.cpp",
    "library_sort": SOURCE_ROOT / "advanced_sorting" / "library_sort.cpp",
    "tim_sort": SOURCE_ROOT / "advanced_sorting" / "tim_sort.cpp",
    "cocktail_shaker_sort": SOURCE_ROOT / "advanced_sorting" / "cocktail_shaker_sort.cpp",
    "comb_sort": SOURCE_ROOT / "advanced_sorting" / "comb_sort.cpp",
    "tournament_sort": SOURCE_ROOT / "advanced_sorting" / "tournament_sort.cpp",
    "intro_sort": SOURCE_ROOT / "advanced_sorting" / "intro_sort.cpp",
}


def compile_with_main(algo_name: str, algo_path: Path, build_dir: Path):
    code = MAIN_TEMPLATE.read_text()
    code = code.replace("// #include PLACEHOLDER", f'#include "{algo_path}"')
    code = code.replace("// run_sort(data);", f"{algo_name}(data);")

    generated_main = build_dir / f"{algo_name}_main.cpp"
    executable = build_dir / algo_name
    generated_main.write_text(code)
    result = subprocess.run(
        ["g++", "-O2", "-std=c++17", "-o", str(executable), str(generated_main)]
    )
    return executable if result.returncode == 0 else None


def parse_memory_values_from_stdout(stdout):
    memory = {"before_vector": None, "after_vector": None, "sorting_peak": None}
    usage = []
    phases = []
    current_phase = "UNKNOWN"

    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if "MAKING VECTOR" in line:
                current_phase = "MAKING VECTOR"
            if "SORTING" in line:
                current_phase = "SORTING"
            if "MEM_BEFORE_VECTOR" in line:
                memory["before_vector"] = float(line.split()[-1])
            if "MEM_AFTER_VECTOR" in line:
                memory["after_vector"] = float(line.split()[-1])
            if "MEM_SORTING_PEAK" in line:
                memory["sorting_peak"] = float(line.split()[-1])
            continue
        try:
            usage.append(float(line))
            phases.append(current_phase)
        except ValueError:
            continue
    return memory, usage, phases


def plot_memory_log(algorithm_name, memory_usage, phases):
    if not memory_usage:
        return

    phase_colors = {
        "MAKING VECTOR": "blue",
        "SORTING": "red",
        "UNKNOWN": "gray",
    }
    x_values = np.arange(len(memory_usage)) * 0.01

    plt.figure(figsize=(10, 4))
    start = 0
    while start < len(memory_usage):
        current = phases[start]
        end = start
        while end < len(memory_usage) and phases[end] == current:
            end += 1
        plt.plot(
            x_values[start:end],
            memory_usage[start:end],
            color=phase_colors.get(current, "black"),
            linewidth=1.4,
        )
        start = end

    plt.title(f"Memory Usage with Phases - {algorithm_name}")
    plt.xlabel("Time (ms)")
    plt.ylabel("Memory (KB)")
    plt.grid(True)
    plt.tight_layout()

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    png_file = GRAPH_DIR / f"{algorithm_name}.png"
    pdf_file = GRAPH_DIR / f"{algorithm_name}.pdf"
    plt.savefig(png_file)
    plt.savefig(pdf_file)
    plt.close()
    print(f"    Saved graph to {png_file} and {pdf_file}")


def run_and_collect(algo_name, executable: Path, repeat=10):
    print(f"[+] Benchmarking {algo_name} x {repeat}")
    before_values, after_values, peak_values = [], [], []

    for iteration in range(repeat):
        result = subprocess.run(
            [str(executable), str(INPUT_FILE)], capture_output=True, text=True
        )
        if result.returncode != 0:
            print(f"    Runtime error on iteration {iteration + 1}")
            return None

        memory, usage, phases = parse_memory_values_from_stdout(result.stdout)
        if iteration == repeat - 1:
            plot_memory_log(algo_name, usage, phases)

        before = memory["before_vector"]
        after = memory["after_vector"]
        peak = memory["sorting_peak"]
        if None in (before, after, peak):
            print(f"    Incomplete data on iteration {iteration + 1}")
            return None

        before_values.append(before)
        after_values.append(after)
        peak_values.append(peak)

    mean_before = round(sum(before_values) / repeat, 2)
    mean_after = round(sum(after_values) / repeat, 2)
    mean_peak = round(sum(peak_values) / repeat, 2)
    return [
        algo_name,
        mean_before,
        mean_after,
        mean_peak,
        round(mean_after - mean_before, 2),
        round(mean_peak - mean_after, 2),
    ]


def save_memory_csv(data):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_file = RESULTS_DIR / "memory_stats.csv"
    with output_file.open("w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            [
                "algorithm",
                "before_vector",
                "after_vector",
                "sorting_peak",
                "vector_only",
                "sort_overhead",
            ]
        )
        writer.writerows(data)
    print(f"Saved memory statistics to {output_file}")


def full_benchmark():
    results = []
    with tempfile.TemporaryDirectory(prefix="sorting-memory-") as temp_dir:
        build_dir = Path(temp_dir)
        for algo_name, algo_path in ALGORITHMS.items():
            executable = compile_with_main(algo_name, algo_path, build_dir)
            if executable is None:
                print(f"    Compile failed for {algo_name}")
                continue
            row = run_and_collect(algo_name, executable)
            if row:
                results.append(row)

    save_memory_csv(results)


if __name__ == "__main__":
    full_benchmark()
