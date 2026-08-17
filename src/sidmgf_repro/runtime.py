"""Runtime guards for the reproducible Windows/Conda execution track."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def configure_environment() -> None:
    temp = ROOT / "tmp"
    numba = temp / "numba"
    temp.mkdir(parents=True, exist_ok=True)
    numba.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TEMP", str(temp))
    os.environ.setdefault("TMP", str(temp))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(numba))
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def patch_threadpoolctl() -> None:
    """Avoid a Windows DLL introspection failure without changing math kernels.

    Scanpy loads an MKL compatibility DLL for which threadpoolctl's exported
    thread-count probe raises WinError 0xc06d007f. Thread counts are already
    fixed to one through environment variables, so the controller callbacks
    can safely become no-ops. This is an API/runtime compatibility patch only.
    """

    import threadpoolctl

    classes = [
        threadpoolctl.OpenBLASController,
        threadpoolctl.MKLController,
        threadpoolctl.OpenMPController,
        threadpoolctl.BLISController,
        threadpoolctl.FlexiBLASController,
    ]
    for controller in classes:
        controller.get_num_threads = lambda self: 1
        controller.set_num_threads = lambda self, value: None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


configure_environment()
