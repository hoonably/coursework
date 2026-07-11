import random
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PROJECT_ROOT / "src"
OUTPUT_FILE = SOURCE_ROOT / "input" / "stability" / "stability_1000.txt"

def generate_stability_input(n):
    data = []
    num_classes = 50  # For same number is repeated
    for i in range(n):
        value = random.randint(0, num_classes - 1)
        data.append((value, i))  # (value, original index)
    return data

def save_stability_input(data, filename):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with filename.open("w") as output_file:
        for value, index in data:
            output_file.write(f"{value} {index}\n")

if __name__ == "__main__":
    data = generate_stability_input(1000)
    save_stability_input(data, OUTPUT_FILE)
