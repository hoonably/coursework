import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PROJECT_ROOT / "src"
CSV_DIR = SOURCE_ROOT / "results" / "runtime" / "csv"
OUTPUT_FILE = CSV_DIR / "__combined_results.csv"


def merge_all_csv_files():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    header_written = False
    with OUTPUT_FILE.open("w", newline="") as output_file:
        writer = csv.writer(output_file)
        for csv_path in sorted(CSV_DIR.glob("*.csv")):
            if csv_path == OUTPUT_FILE:
                continue
            with csv_path.open(newline="") as input_file:
                reader = csv.reader(input_file)
                header = next(reader)
                if not header_written:
                    writer.writerow(header)
                    header_written = True
                writer.writerows(reader)
    print(f"Merged results into {OUTPUT_FILE}")


if __name__ == "__main__":
    merge_all_csv_files()
