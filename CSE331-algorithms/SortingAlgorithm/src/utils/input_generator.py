import random
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PROJECT_ROOT / "src"
OUTPUT_DIR = SOURCE_ROOT / "input"

def generate_sorted(n, descending=False):
    data = list(range(n))
    if descending:
        data.reverse()
    return data

def generate_random(n):
    data = list(range(n))
    random.shuffle(data)
    return data

# Generates a partially sorted array with a given ratio of sorted elements
def generate_partially_sorted(n, sorted_ratio):
    sorted_part = list(range(int(n * sorted_ratio)))
    unsorted_part = list(range(int(n * sorted_ratio), n))
    random.shuffle(unsorted_part)
    return sorted_part + unsorted_part

def save_to_file(data, filename):
    Path(filename).write_text(" ".join(map(str, data)) + "\n")

def generate_all(n, output_dir, prefix):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate different types of input files
    save_to_file(generate_sorted(n), output_dir / f"{prefix}_sorted_asc.txt")
    save_to_file(
        generate_sorted(n, descending=True),
        output_dir / f"{prefix}_sorted_desc.txt",
    )
    save_to_file(generate_random(n), output_dir / f"{prefix}_random.txt")
    save_to_file(
        generate_partially_sorted(n, 0.5), output_dir / f"{prefix}_partial_50.txt"
    )
    save_to_file(
        generate_partially_sorted(n, 0.8), output_dir / f"{prefix}_partial_80.txt"
    )

if __name__ == "__main__":
    sizes = [1000, 10000, 100000, 1000000]  # 1K ~ 1M
    for n in sizes:
        generate_all(n, output_dir=OUTPUT_DIR, prefix=f"n{n}")
