"""Resume-safe sequential validation suites for the SRT-aligned implementation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / "scripts" / "innovation_appnp" / "srt_aligned" / "01_run.py"


def completed(dataset: str, sample: str, fragment: str) -> bool:
    parent = ROOT / "runs" / "innovation_appnp" / "srt_aligned" / dataset / sample
    for path in parent.glob(f"*{fragment}*/completion.json"):
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("status") == "complete":
                return True
        except Exception:
            continue
    return False


def invoke(arguments: list[str], *, dataset: str, sample: str, fragment: str) -> None:
    if completed(dataset, sample, fragment):
        print(f"SKIP complete: {dataset}/{sample}/{fragment}", flush=True)
        return
    command = [sys.executable, str(RUNNER), *arguments]
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        choices=["151507_multiseed", "donor3_k1_multiseed"],
        required=True,
    )
    args = parser.parse_args()
    seeds = [0, 1, 2, 3, 42]
    if args.suite == "151507_multiseed":
        samples = ["151507"]
        K, alpha = 20, 0.1
        selections = ["ari_oracle", "loss"]
        run_tag = "exact_reference"
    else:
        samples = ["151673", "151674", "151675", "151676"]
        K, alpha = 1, 0.05
        selections = ["loss"]
        run_tag = "srt_informed_k1_transfer"

    for sample in samples:
        for selection in selections:
            evaluation = "srt_raw" if selection == "ari_oracle" else "frozen"
            for seed in seeds:
                for encoder in ["appnp", "gcn"]:
                    fragment = (
                        f"{encoder}_{sample}_{run_tag}_{selection}_Ks{K}_as{str(alpha).replace('.', 'p')}_"
                        f"Kf{K}_af{str(alpha).replace('.', 'p')}_seed{seed}"
                    )
                    invoke(
                        [
                            "--dataset", "DLPFC",
                            "--sample", sample,
                            "--encoder", encoder,
                            "--selection", selection,
                            "--evaluation", evaluation,
                            "--epochs", "500",
                            "--seed", str(seed),
                            "--K-spatial", str(K),
                            "--alpha-spatial", str(alpha),
                            "--K-signal", str(K),
                            "--alpha-signal", str(alpha),
                            "--run-tag", run_tag,
                        ],
                        dataset="DLPFC",
                        sample=sample,
                        fragment=fragment,
                    )


if __name__ == "__main__":
    main()

