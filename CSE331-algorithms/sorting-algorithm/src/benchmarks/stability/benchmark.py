import csv
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SOURCE_ROOT = PROJECT_ROOT / "src"
INPUT_FILE = PROJECT_ROOT / "data" / "stability" / "stability_1000.txt"
RESULTS_DIR = PROJECT_ROOT / "results" / "stability"
OUTPUT_DIR = RESULTS_DIR / "output"
MAIN_TEMPLATE = Path(__file__).with_name("main.cpp")
REPEAT = 10

ALGORITHMS = {
    "merge_sort": SOURCE_ROOT / "basic_sorting" / "merge_sort.cpp",
    "heap_sort": SOURCE_ROOT / "basic_sorting" / "heap_sort.cpp",
    "bubble_sort": SOURCE_ROOT / "basic_sorting" / "bubble_sort.cpp",
    "insertion_sort": SOURCE_ROOT / "basic_sorting" / "insertion_sort.cpp",
    "selection_sort": SOURCE_ROOT / "basic_sorting" / "selection_sort.cpp",
    "quick_sort": SOURCE_ROOT / "basic_sorting" / "quick_sort.cpp",
    "library_sort": SOURCE_ROOT / "advanced_sorting" / "library_sort.cpp",
    "cocktail_shaker_sort": SOURCE_ROOT / "advanced_sorting" / "cocktail_shaker_sort.cpp",
    "tim_sort": SOURCE_ROOT / "advanced_sorting" / "tim_sort.cpp",
    "comb_sort": SOURCE_ROOT / "advanced_sorting" / "comb_sort.cpp",
    "tournament_sort": SOURCE_ROOT / "advanced_sorting" / "tournament_sort.cpp",
    "intro_sort": SOURCE_ROOT / "advanced_sorting" / "intro_sort.cpp",
}


def read_struct_input(filepath: Path):
    data = []
    with filepath.open() as input_file:
        for line in input_file:
            value, index = map(int, line.strip().split())
            data.append((value, index))
    return data


def is_stable(original, sorted_data):
    original_groups = defaultdict(list)
    sorted_groups = defaultdict(list)
    for value, index in original:
        original_groups[value].append(index)
    for value, index in sorted_data:
        sorted_groups[value].append(index)
    return all(original_groups[value] == sorted_groups[value] for value in original_groups)


def compile_with_main(algo_name: str, algo_path: Path, build_dir: Path):
    generated_main = build_dir / "main.cpp"
    generated_algo = build_dir / "algorithm.cpp"
    executable = build_dir / algo_name

    code = MAIN_TEMPLATE.read_text()
    code = code.replace("// #include PLACEHOLDER", '#include "algorithm.cpp"')
    code = code.replace("// run_sort(data);", f"{algo_name}(data);")
    generated_main.write_text(code)

    algo_code = algo_path.read_text()
    algo_code = algo_code.replace(
        "std::numeric_limits<T>::max()",
        "{std::numeric_limits<int>::max(), -1}",
    )
    generated_algo.write_text(algo_code)

    result = subprocess.run(
        ["g++", "-O2", "-std=c++17", "-o", str(executable), str(generated_main)]
    )
    return executable if result.returncode == 0 else None


def benchmark_stability():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    original_data = read_struct_input(INPUT_FILE)
    results = []

    with tempfile.TemporaryDirectory(prefix="sorting-stability-") as temp_dir:
        build_dir = Path(temp_dir)
        for algo_name, algo_cpp in ALGORITHMS.items():
            print(f"\n[+] Checking stability: {algo_name}")
            executable = compile_with_main(algo_name, algo_cpp, build_dir)
            if executable is None:
                print(f"    Compile failed for {algo_name}")
                continue

            output_file = OUTPUT_DIR / f"{algo_name}.txt"
            stable_in_every_run = True
            for _ in range(REPEAT):
                run = subprocess.run(
                    [str(executable), str(INPUT_FILE), str(output_file)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if run.returncode != 0 or not is_stable(
                    original_data, read_struct_input(output_file)
                ):
                    stable_in_every_run = False
                    break

            result = "Stable" if stable_in_every_run else "Unstable"
            print(f"    {result}")
            results.append((algo_name, result))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "stability.csv").open("w", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["algorithm", "stability"])
        writer.writerows(results)


if __name__ == "__main__":
    benchmark_stability()
