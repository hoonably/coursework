from pathlib import Path
import shutil

import kagglehub


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET = PROJECT_ROOT / "data" / "fingertip-20k"


def main() -> None:
    if TARGET.exists():
        raise FileExistsError(f"Dataset already exists: {TARGET}")

    downloaded = Path(kagglehub.dataset_download("qinglongyang/fingertip-20k"))
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(downloaded), str(TARGET))
    print(f"Dataset ready at {TARGET}")


if __name__ == "__main__":
    main()
