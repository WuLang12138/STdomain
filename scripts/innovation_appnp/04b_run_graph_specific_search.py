"""Bounded graph-specific APPNP search around the shared 151507 oracle."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def invoke(Ks: int, alphas: float, Kf: int, alphaf: float, epochs: int, tag: str) -> None:
    command = [
        sys.executable, str(ROOT / "scripts" / "innovation_appnp" / "03_run_fixed_appnp.py"),
        "--sample", "151507", "--epochs", str(epochs),
        "--K-spatial", str(Ks), "--alpha-spatial", str(alphas),
        "--K-signal", str(Kf), "--alpha-signal", str(alphaf),
        "--run-tag", tag, "--method", "ORACLE_APPNP", "--ari-guided-parameters",
    ]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    history_path = ROOT / "metrics" / "innovation_appnp" / "oracle_appnp_trials.csv"
    K_values = [8, 12, 16]
    alpha_values = [0.05, 0.10]
    planned = [(Ks, alphas, Kf, alphaf) for Ks in K_values for alphas in alpha_values for Kf in K_values for alphaf in alpha_values]
    for Ks, alphas, Kf, alphaf in planned:
        run_id = f"oracle_appnp_151507_graph_specific_e100_Ks{Ks}_as{alphas}_Kf{Kf}_af{alphaf}_seed42".replace(".", "p")
        if history_path.exists() and run_id in set(pd.read_csv(history_path)["run_id"].astype(str)):
            continue
        invoke(Ks, alphas, Kf, alphaf, 100, "graph_specific_e100")
    history = pd.read_csv(history_path)
    candidates = history[history["run_id"].str.contains("graph_specific_e100", regex=False)].sort_values(["ARI", "NMI"], ascending=False)
    for row in candidates.head(4).itertuples(index=False):
        invoke(int(row.K_spatial), float(row.alpha_spatial), int(row.K_signal), float(row.alpha_signal), 500, "graph_specific_formal")
    history = pd.read_csv(history_path)
    formal = history[history["run_id"].str.contains("graph_specific_formal", regex=False)].sort_values(["ARI", "NMI"], ascending=False)
    output = ROOT / "metrics" / "innovation_appnp" / "oracle_graph_specific_151507.csv"
    pd.concat([candidates, formal]).to_csv(output, index=False)
    selected = formal.iloc[0].to_dict()
    (output.with_suffix(".json")).write_text(json.dumps({"planned": len(planned), "formal_confirmations": len(formal), "selected": selected, "label_guided_oracle": True}, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"screen": len(candidates), "formal": len(formal), "selected_ARI": selected["ARI"], "Ks": selected["K_spatial"], "as": selected["alpha_spatial"], "Kf": selected["K_signal"], "af": selected["alpha_signal"]}))


if __name__ == "__main__":
    main()
