from pathlib import Path
import shutil


SOURCE_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = SOURCE_ROOT / "dataset" / "fingertip-20k"


def main() -> None:
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset not found: {DATASET_ROOT}")

    for user_dir in sorted(DATASET_ROOT.iterdir()):
        if not user_dir.is_dir():
            continue

        nested = user_dir / user_dir.name
        if not nested.is_dir():
            continue

        for item in nested.iterdir():
            destination = user_dir / item.name
            if destination.exists():
                print(f"Skipping existing path: {destination}")
                continue
            shutil.move(str(item), str(destination))

        nested.rmdir()
        print(f"Flattened {nested}")


if __name__ == "__main__":
    main()
