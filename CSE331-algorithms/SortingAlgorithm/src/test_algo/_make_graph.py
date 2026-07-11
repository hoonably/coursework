import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PROJECT_ROOT / "src"
RESULTS_DIR = SOURCE_ROOT / "results" / "runtime"
CSV_DIR = RESULTS_DIR / "csv"
GRAPH_DIR = RESULTS_DIR / "graph"
CATEGORIES = ["sorted_asc", "sorted_desc", "random", "partial_50", "partial_80"]

plt.rc("font", size=14)
plt.rc("axes", titlesize=16, labelsize=14)
plt.rc("xtick", labelsize=12)
plt.rc("ytick", labelsize=12)
plt.rc("legend", fontsize=12)
plt.rc("figure", titlesize=16)


def load_csv(filepath: Path):
    data = {category: [] for category in CATEGORIES}
    with filepath.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        for row in reader:
            try:
                elapsed = float(row["time_sec"])
            except ValueError:
                continue
            match = re.match(r"n0*([0-9]+)_(.+)\.txt", row["input_file"])
            if not match:
                continue
            size = int(match.group(1))
            category = match.group(2)
            if category in data:
                data[category].append((size, elapsed))
    return data


def plot_one_algorithm(csv_path: Path):
    algorithm = csv_path.stem
    print(f"Plotting {algorithm}...")
    series = load_csv(csv_path)

    plt.figure(figsize=(10, 6))
    for category, points in series.items():
        if not points:
            continue
        points.sort()
        plt.plot(
            [size for size, _ in points],
            [elapsed for _, elapsed in points],
            marker="o",
            label=category,
        )

    plt.xlabel("Input Size (n)")
    plt.ylabel("Execution Time (sec)")
    plt.title(f"Execution Time by Input Type: {algorithm}")
    plt.xscale("log")
    plt.yscale("log")
    plt.grid(True, which="both", linestyle="--")
    plt.legend()
    plt.tight_layout()

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(GRAPH_DIR / f"{algorithm}.pdf", bbox_inches="tight")
    plt.savefig(GRAPH_DIR / f"{algorithm}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_all():
    for csv_path in sorted(CSV_DIR.glob("*.csv")):
        if csv_path.name != "__combined_results.csv":
            plot_one_algorithm(csv_path)


if __name__ == "__main__":
    plot_all()
