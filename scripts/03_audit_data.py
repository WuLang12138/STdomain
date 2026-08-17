"""Required numbered entry point for the complete local data audit."""
from __future__ import annotations
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).with_name("audit_local_data.py")), run_name="__main__")
