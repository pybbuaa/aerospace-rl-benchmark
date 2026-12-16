"""Compatibility entry point for the versioned experiment runner."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_experiment import main  # noqa: E402

if __name__ == "__main__":
    main()
