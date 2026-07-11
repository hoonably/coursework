import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PROJECT_ROOT / "src"
RESULTS_DIR = SOURCE_ROOT / "results" / "type"
OUTPUT_FILE = RESULTS_DIR / "__combined_results.csv"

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


def merge_all_csv_files():
    merged_rows = []
    header = None
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for csv_path in sorted(RESULTS_DIR.glob("*.csv")):
        if csv_path.name in {OUTPUT_FILE.name, "__pivot_table.csv"}:
            continue
        with csv_path.open(newline="") as input_file:
            reader = csv.reader(input_file)
            file_header = next(reader)
            if header is None:
                header = file_header
            merged_rows.extend(reader)

    if header is None:
        raise RuntimeError(f"No per-algorithm CSV files found in {RESULTS_DIR}")

    algo_index = header.index("algorithm")
    type_index = header.index("type")

    def sort_key(row):
        algorithm = row[algo_index]
        type_name = row[type_index]
        return (
            DESIRED_ALGOS.index(algorithm)
            if algorithm in DESIRED_ALGOS
            else float("inf"),
            DESIRED_TYPES.index(type_name)
            if type_name in DESIRED_TYPES
            else float("inf"),
        )

    merged_rows.sort(key=sort_key)
    with OUTPUT_FILE.open("w", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(header)
        writer.writerows(merged_rows)
    print(f"Merged and sorted results into {OUTPUT_FILE}")


if __name__ == "__main__":
    merge_all_csv_files()
