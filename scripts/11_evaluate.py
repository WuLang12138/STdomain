"""Run the independent metric recomputation used by quality control."""
from __future__ import annotations
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).with_name("19_quality_control.py")),run_name="__main__")
