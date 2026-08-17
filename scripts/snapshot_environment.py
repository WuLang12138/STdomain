"""Write immutable environment and machine snapshots for the active track."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENV_DIR = ROOT / "environment"
PROV = ROOT / "provenance"
CONDA = Path(r"D:\Anaconda\Scripts\conda.exe")
ENV_NAME = "sidmgf_repro"
ENV_PYTHON = Path(r"D:\Anaconda\envs\sidmgf_repro\python.exe")


def run(args: list[str], timeout: int = 180) -> str:
    completed = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed ({completed.returncode}): {args!r}\n{completed.stderr}")
    return completed.stdout


def main() -> None:
    ENV_DIR.mkdir(parents=True, exist_ok=True)
    PROV.mkdir(parents=True, exist_ok=True)
    env_export = run([str(CONDA), "env", "export", "-n", ENV_NAME, "--no-builds"])
    explicit = run([str(CONDA), "list", "-n", ENV_NAME, "--explicit"])
    conda_list = run([str(CONDA), "list", "-n", ENV_NAME])
    pip_freeze = run([str(ENV_PYTHON), "-m", "pip", "freeze"])
    pip_check = subprocess.run(
        [str(ENV_PYTHON), "-m", "pip", "check"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
    )
    nvidia = "nvidia-smi not found"
    nvidia_path = shutil.which("nvidia-smi")
    if nvidia_path:
        nvidia = run([nvidia_path], timeout=30)

    (ENV_DIR / "environment.yml").write_text(env_export, encoding="utf-8")
    (ENV_DIR / "conda_explicit.txt").write_text(explicit, encoding="utf-8")
    (ENV_DIR / "requirements-lock.txt").write_text(pip_freeze, encoding="utf-8")
    (ENV_DIR / "package_versions.txt").write_text(
        "# conda list\n" + conda_list + "\n# pip check\n" + pip_check.stdout + pip_check.stderr,
        encoding="utf-8",
    )
    system = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "python_executable": str(ENV_PYTHON),
        "environment": ENV_NAME,
        "nvidia_smi": nvidia,
    }
    (ENV_DIR / "system_info.txt").write_text(json.dumps(system, indent=2, ensure_ascii=False), encoding="utf-8")
    (PROV / "sidmgf_repro_conda_after.txt").write_text(conda_list, encoding="utf-8")
    (PROV / "sidmgf_repro_packages_after.json").write_text(
        json.dumps(
            {
                "generated_utc": system["generated_utc"],
                "pip_check_returncode": pip_check.returncode,
                "pip_check_stdout": pip_check.stdout,
                "pip_check_stderr": pip_check.stderr,
                "pip_freeze": pip_freeze.splitlines(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"environment": ENV_NAME, "pip_check_returncode": pip_check.returncode, "outputs": 7}))


if __name__ == "__main__":
    main()
