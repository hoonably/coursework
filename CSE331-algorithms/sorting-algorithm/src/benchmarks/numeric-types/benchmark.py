import csv
import subprocess
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SOURCE_ROOT = PROJECT_ROOT / "src"
INPUT_FILE = PROJECT_ROOT / "data" / "n1000000_random.txt"
RESULTS_DIR = PROJECT_ROOT / "results" / "type"
MAIN_TEMPLATE = Path(__file__).with_name("main.cpp")
TYPES = ["int", "long long", "float", "double"]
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


def compile_main_template(algo_name: str, algo_path: Path, build_dir: Path):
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


def run_n_times(executable: Path, type_name: str):
    times = []
    accuracies = []
    for _ in range(REPEAT):
        result = subprocess.run(
            [str(executable), type_name, str(INPUT_FILE)],
            capture_output=True,
            text=True,
        )
        try:
            time_value, accuracy = result.stdout.strip().split()
            times.append(float(time_value))
            accuracies.append(float(accuracy))
        except (ValueError, IndexError):
            times.append(-1.0)
            accuracies.append(0.0)

    return round(sum(times) / REPEAT, 7), round(sum(accuracies) / REPEAT, 4)


def benchmark_all():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sorting-types-") as temp_dir:
        build_dir = Path(temp_dir)
        for algo_name, algo_path in ALGORITHMS.items():
            print(f"\n[+] Benchmarking {algo_name}")
            executable = compile_main_template(algo_name, algo_path, build_dir)
            if executable is None:
                print("    Compile failed")
                continue

            rows = []
            for type_name in TYPES:
                elapsed, accuracy = run_n_times(executable, type_name)
                print(
                    f"    {type_name:<10}: {elapsed:.7f} sec, "
                    f"accuracy {accuracy:.4f}"
                )
                rows.append([algo_name, type_name, elapsed, accuracy])

            csv_path = RESULTS_DIR / f"{algo_name}.csv"
            with csv_path.open("w", newline="") as output_file:
                writer = csv.writer(output_file)
                writer.writerow(["algorithm", "type", "time_sec", "accuracy"])
                writer.writerows(rows)
            print(f"    Saved to {csv_path}")


if __name__ == "__main__":
    benchmark_all()
