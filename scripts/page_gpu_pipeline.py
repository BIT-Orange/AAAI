#!/usr/bin/env python
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cache_grpo.page_gpu_pipeline import main


if __name__ == "__main__":
    main()

