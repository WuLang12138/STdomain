from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sidmgf_repro.experiment import run_training_track  # noqa: E402


if __name__ == "__main__":
    print(json.dumps(run_training_track("paper_description"), indent=2, ensure_ascii=False, default=str))
