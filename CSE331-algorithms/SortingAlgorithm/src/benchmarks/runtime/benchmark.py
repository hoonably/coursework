import csv
import subprocess
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SOURCE_ROOT = PROJECT_ROOT / "src"
INPUT_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results" / "runtime" / "csv"
MAIN_TEMPLATE = Path(__file__).with_name("main.cpp")
REPEAT = 10

ALGORITHMS = {
    "merge_sort": SOURCE_ROOT / "basic_sorting" / "merge_sort.cpp",
    "heap_sort": SOURCE_ROOT / "basic_sorting" / "heap_sort.cpp",
    "bubble_sort": SOURCE_ROOT / "basic_sorting" / "bubble_sort.cpp",
    "insertion_sort": SOURCE_ROOT / "basic_sorting" / "insertion_sort.cpp",
    "selection_sort": SOURCE_ROOT / "basic_sorting" / "selection_sort.cpp",
    "quick_sort": SOURCE_ROOT / "basic_sorting" / "quick_sort.cpp",
    "quick_sort_random": SOURCE_ROOT / "basic_sorting" / "quick_sort_random.cpp",
    "library_sort": SOURCE_ROOT / "advanced_sorting" / "library_sort.cpp",
    "cocktail_shaker_sort": SOURCE_ROOT / "advanced_sorting" / "cocktail_shaker_sort.cpp",
    "tim_sort": SOURCE_ROOT / "advanced_sorting" / "tim_sort.cpp",
    "comb_sort": SOURCE_ROOT / "advanced_sorting" / "comb_sort.cpp",
    "tournament_sort": SOURCE_ROOT / "advanced_sorting" / "tournament_sort.cpp",
    "intro_sort": SOURCE_ROOT / "advanced_sorting" / "intro_sort.cpp",
}


def run_once(executable: Path, input_file: Path):
    result = subprocess.run(
        [str(executable), str(input_file)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return -1, 0.0

    try:
        elapsed, accuracy = result.stdout.strip().split()[:2]
        return float(elapsed), float(accuracy)
    except (ValueError, IndexError):
        return -1, 0.0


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


def save_results_to_csv(results, algo_name: str):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / f"{algo_name}.csv"
    with csv_path.open("w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["algo_name", "input_file", "time_sec", "accuracy"])
        for input_file, (time_sec, accuracy) in results.items():
            writer.writerow(
                [algo_name, input_file, f"{time_sec:.7f}", f"{accuracy:.4f}"]
            )
    print(f"Results for {algo_name} saved to {csv_path}")


def benchmark_all():
    input_files = sorted(INPUT_DIR.glob("*.txt"))

    with tempfile.TemporaryDirectory(prefix="sorting-runtime-") as temp_dir:
        build_dir = Path(temp_dir)

        for algo_name, algo_cpp in ALGORITHMS.items():
            print(f"\n[+] Benchmarking {algo_name}")
            executable = compile_with_main(algo_name, algo_cpp, build_dir)
            if executable is None:
                print(f"    Compile failed for {algo_name}")
                continue

            results = {}
            for input_file in input_files:
                subprocess.run(
                    [str(executable), str(input_file)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

                timings = []
                accuracies = []
                for _ in range(REPEAT):
                    elapsed, accuracy = run_once(executable, input_file)
                    if elapsed < 0:
                        break
                    timings.append(elapsed)
                    accuracies.append(accuracy)

                if not timings:
                    print(f"    {input_file.name:<25}: execution failed")
                    results[input_file.name] = (-1, -1)
                    continue

                mean_time = round(sum(timings) / len(timings), 7)
                mean_accuracy = round(
                    sum(accuracies) * 100 / len(accuracies), 4
                )
                print(
                    f"    {input_file.name:<25}: {mean_time:.7f} sec, "
                    f"accuracy {mean_accuracy:.4f}%"
                )
                results[input_file.name] = (mean_time, mean_accuracy)

            save_results_to_csv(results, algo_name)


if __name__ == "__main__":
    benchmark_all()
