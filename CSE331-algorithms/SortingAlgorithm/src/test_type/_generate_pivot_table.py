import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PROJECT_ROOT / "src"
RESULTS_DIR = SOURCE_ROOT / "results" / "type"
INPUT_FILE = RESULTS_DIR / "__combined_results.csv"
OUTPUT_FILE = RESULTS_DIR / "__pivot_table.csv"

DESIRED_TYPES = ["int", "long long", "float", "double"]
DESIRED_ALGOS = [
    "merge_sort",
    "heap_sort",
    "bubble_sort",
    "insertion_sort",
    "selection_sort",
    "quick_sort",
    "quick_sort_random",
    "library_sort",
    "cocktail_shaker_sort",
    "tim_sort",
    "comb_sort",
    "tournament_sort",
    "intro_sort",
]


def generate_pivot_table():
    data = defaultdict(dict)
    with INPUT_FILE.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        for row in reader:
            data[row["algorithm"]][row["type"]] = f'{float(row["time_sec"]):.6f}'

    with OUTPUT_FILE.open("w", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["algorithm", *DESIRED_TYPES])
        for algorithm in DESIRED_ALGOS:
            writer.writerow(
                [algorithm, *(data[algorithm].get(name, "") for name in DESIRED_TYPES)]
            )
    print(f"Pivot table saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    generate_pivot_table()
