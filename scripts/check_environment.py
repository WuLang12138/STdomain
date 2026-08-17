from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path


MODULES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "pandas": "pandas",
    "torch": "torch",
    "sklearn": "sklearn",
    "scanpy": "scanpy",
    "squidpy": "squidpy",
    "anndata": "anndata",
    "igraph": "igraph",
    "leidenalg": "leidenalg",
    "networkx": "networkx",
    "h5py": "h5py",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "gseapy": "gseapy",
    "ot": "ot",
    "rpy2": "rpy2",
}


def module_version(module: object) -> str:
    return str(getattr(module, "__version__", "unknown"))


def import_checks() -> dict[str, dict[str, object]]:
    results: dict[str, dict[str, object]] = {}
    for label, module_name in MODULES.items():
        code = (
            "import importlib, json; "
            f"m=importlib.import_module({module_name!r}); "
            "print(json.dumps({'version': str(getattr(m, '__version__', 'unknown'))}))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
        )
        if completed.returncode == 0:
            try:
                payload = json.loads(completed.stdout.strip().splitlines()[-1])
            except Exception:
                payload = {"version": "unknown"}
            results[label] = {"ok": True, **payload}
        else:
            results[label] = {
                "ok": False,
                "returncode": completed.returncode,
                "error": completed.stderr.strip() or completed.stdout.strip(),
            }
    return results


def torch_smoke() -> dict[str, object]:
    try:
        import torch

        torch.manual_seed(0)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2)
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        x = torch.arange(24, dtype=torch.float32, device=device).reshape(6, 4) / 10
        y = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        output = model(x)
        loss = torch.nn.functional.cross_entropy(output, y)
        loss.backward()
        optimizer.step()
        result: dict[str, object] = {
            "ok": True,
            "version": torch.__version__,
            "device": str(device),
            "loss": float(loss.detach().cpu()),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "device_count": int(torch.cuda.device_count()),
        }
        if torch.cuda.is_available():
            result.update(
                {
                    "gpu_name": torch.cuda.get_device_name(0),
                    "gpu_total_memory_bytes": int(
                        torch.cuda.get_device_properties(0).total_memory
                    ),
                    "gpu_allocated_bytes": int(torch.cuda.memory_allocated(0)),
                }
            )
        return result
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }


def scientific_smoke() -> dict[str, object]:
    try:
        import anndata as ad
        import numpy as np
        import pandas as pd
        import scipy.sparse as sp
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score

        matrix = sp.csr_matrix(np.arange(24, dtype=np.float32).reshape(6, 4))
        obs = pd.DataFrame(index=[f"spot_{i}" for i in range(matrix.shape[0])])
        var = pd.DataFrame(index=[f"gene_{i}" for i in range(matrix.shape[1])])
        adata = ad.AnnData(X=matrix, obs=obs, var=var)
        adata.obsm["spatial"] = np.arange(12, dtype=float).reshape(6, 2)
        labels = KMeans(n_clusters=2, random_state=0, n_init=10).fit_predict(
            np.asarray(adata.X.todense())
        )
        ari = adjusted_rand_score([0, 0, 0, 1, 1, 1], labels)
        return {
            "ok": True,
            "shape": list(adata.shape),
            "sparse": bool(sp.issparse(adata.X)),
            "spatial_shape": list(adata.obsm["spatial"].shape),
            "kmeans_ari": float(ari),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }


def graph_smoke() -> dict[str, object]:
    result: dict[str, object] = {}
    try:
        import igraph as ig
        import leidenalg

        graph = ig.Graph.Ring(12)
        partition = leidenalg.find_partition(
            graph, leidenalg.ModularityVertexPartition, seed=0
        )
        result["igraph_leiden"] = {
            "ok": True,
            "vertices": graph.vcount(),
            "edges": graph.ecount(),
            "clusters": len(partition),
        }
    except Exception as exc:  # noqa: BLE001
        result["igraph_leiden"] = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

    return result


def unicode_path_smoke(project_root: Path) -> dict[str, object]:
    target_dir = project_root / "state"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "python_unicode_smoke_中文.txt"
    payload = "Unicode path OK: 吴浪 / 空间转录组\n"
    target.write_text(payload, encoding="utf-8")
    observed = target.read_text(encoding="utf-8")
    return {
        "ok": observed == payload,
        "path": str(target),
        "resolved": str(target.resolve()),
        "roundtrip": observed,
    }


def command_check(executable: str, args: list[str]) -> dict[str, object]:
    path = shutil.which(executable)
    if not path and executable.lower() == "rscript":
        candidate = Path(sys.prefix) / "Lib" / "R" / "bin" / "Rscript.exe"
        if candidate.exists():
            path = str(candidate)
    if not path:
        return {"ok": False, "available": False, "error": "not found on PATH"}
    try:
        completed = subprocess.run(
            [path, *args], capture_output=True, text=True, timeout=60, check=False
        )
        return {
            "ok": completed.returncode == 0,
            "available": True,
            "path": path,
            "returncode": completed.returncode,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "available": True,
            "path": path,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the active SiDMGF environment")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    project_root = args.project_root.resolve()

    result: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "prefix": sys.prefix,
            "platform": platform.platform(),
            "architecture": platform.architecture(),
            "filesystem_encoding": sys.getfilesystemencoding(),
            "default_encoding": sys.getdefaultencoding(),
        },
        "environment": {
            "conda_prefix": os.environ.get("CONDA_PREFIX", ""),
            "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV", ""),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        },
        "imports": import_checks(),
        "unicode_path_smoke": unicode_path_smoke(project_root),
        "scientific_smoke": scientific_smoke(),
        "torch_smoke": torch_smoke(),
        "graph_smoke": graph_smoke(),
        "rscript": command_check("Rscript", ["--version"]),
    }

    output = args.output or project_root / "logs" / "environment_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
