"""Required numbered entry point for the environment audit."""
from __future__ import annotations
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).with_name("check_environment.py")), run_name="__main__")
