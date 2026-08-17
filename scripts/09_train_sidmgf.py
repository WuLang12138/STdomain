from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sidmgf_repro.experiment import run_paper_target, run_training_track  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["repo_default", "paper_description", "paper_target"], required=True)
    args = parser.parse_args()
    result = run_paper_target() if args.track == "paper_target" else run_training_track(args.track)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
