"""Compatibility entry point for the LLM experiment."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ours.llm_augmentation.pipeline import main

    main()
