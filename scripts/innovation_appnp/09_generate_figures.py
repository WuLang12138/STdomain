"""Generate all reusable figures required by the innovation specification."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.sidmgf_repro.runtime import ROOT

OUT = ROOT / "figures" / "innovation_appnp"
COLORS = {"GCN": "#4C78A8", "Fixed APPNP": "#F2A541", "Adaptive APPNP": "#3A9D5D", "Oracle APPNP": "#B279A2"}
matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 8, "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.8, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=260, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    main = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "main_results.csv")
    labels = [str(x) for x in main["sample"]]
    x = np.arange(len(main))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for offset, (method, col) in zip([-0.3, -0.1, 0.1, 0.3], [("GCN", "baseline_ARI"), ("Fixed APPNP", "fixed_APPNP_ARI"), ("Adaptive APPNP", "adaptive_APPNP_ARI"), ("Oracle APPNP", "oracle_APPNP_ARI")]):
        ax.bar(x + offset, main[col], width=0.19, label=method, color=COLORS[method])
    ax.set_xticks(x, labels, rotation=30, ha="right"); ax.set_ylabel("ARI"); ax.set_title("Held-out encoder-only comparison"); ax.legend(frameon=False, ncol=2)
    save(fig, "01_gcn_fixed_adaptive_oracle_ari")

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#D1495B" if v < 0 else "#3A9D5D" for v in main.DeltaARI_adaptive]
    ax.bar(labels, main.DeltaARI_adaptive, color=colors); ax.axhline(0.01, color="black", ls="--", lw=1, label="+0.01 target"); ax.axhline(0, color="grey", lw=.8)
    ax.set_ylabel("Adaptive APPNP − locked GCN ARI"); ax.set_title("Held-out absolute ARI gain"); ax.legend(frameon=False); ax.tick_params(axis="x", rotation=30)
    save(fig, "02_dataset_delta_ari")

    dlpfc = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "dlpfc_12_slice_paired.csv")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    dx = np.arange(len(dlpfc))
    for idx, row in enumerate(dlpfc.itertuples(index=False)):
        ax.plot([idx, idx], [row.baseline_ARI, row.ARI], color="#9B9B9B", lw=1)
    ax.scatter(dx, dlpfc.baseline_ARI, label="Locked GCN", color=COLORS["GCN"], s=35)
    ax.scatter(dx, dlpfc.ARI, label="Adaptive APPNP", color=COLORS["Adaptive APPNP"], s=35)
    ax.set_xticks(dx, dlpfc["sample"].astype(str), rotation=45); ax.set_ylabel("ARI"); ax.set_title("DLPFC 12-slice paired comparison"); ax.legend(frameon=False)
    save(fig, "03_dlpfc_12_slice_paired")

    dev = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "controller_development_table.csv")
    properties = [("median_genes_per_cell", "Median detected genes"), ("zero_fraction", "Zero fraction"), ("pathway_gene_coverage", "Pathway gene coverage"), ("graph_density_spatial", "Spatial graph density")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, (feature, label) in zip(axes.ravel(), properties):
        ax.scatter(dev[feature], dev.K_spatial, c=dev.alpha_spatial, cmap="viridis", s=45); ax.set_xlabel(label); ax.set_ylabel("Oracle K"); ax.grid(alpha=.2)
    fig.suptitle("Development properties versus oracle propagation depth (association only)")
    save(fig, "04_K_vs_dataset_properties")

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, (feature, label) in zip(axes.ravel(), properties):
        ax.scatter(dev[feature], dev.alpha_spatial, c=dev.K_spatial, cmap="plasma", s=45); ax.set_xlabel(label); ax.set_ylabel("Oracle alpha"); ax.grid(alpha=.2)
    fig.suptitle("Development properties versus oracle alpha (association only)")
    save(fig, "05_alpha_vs_dataset_properties")

    fig, ax = plt.subplots(figsize=(5, 5)); ax.scatter(dev.K_spatial, dev.K_signal, c=dev.alpha_spatial, cmap="viridis", s=60)
    limit = [min(dev.K_spatial.min(), dev.K_signal.min()) - 1, max(dev.K_spatial.max(), dev.K_signal.max()) + 1]
    ax.plot(limit, limit, ls="--", color="grey"); ax.set(xlabel="K spatial", ylabel="K signal", title="Graph-specific oracle selections");
    save(fig, "06_K_spatial_vs_K_signal")

    dynamics = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "propagation_dynamics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    graph_colors = {"spatial": "#F58518", "signal": "#4C78A8"}
    for (dataset, sample, graph), group in dynamics.groupby(["dataset", "sample", "graph"]):
        color = graph_colors[graph]
        axes[0].plot(group.step, group.global_similarity, marker="o", color=color, alpha=.45, lw=1)
        axes[1].plot(group.step, group.effective_rank, marker="o", color=color, alpha=.45, lw=1)
        axes[2].plot(group.step, group.local_graph_smoothness, marker="o", color=color, alpha=.45, lw=1)
    axes[0].set_ylabel("Global cosine similarity"); axes[1].set_ylabel("Effective rank"); axes[2].set_ylabel("Edge Dirichlet-like energy")
    for ax in axes: ax.set_xlabel("Propagation step k"); ax.grid(alpha=.2)
    handles = [plt.Line2D([0], [0], color=color, marker="o", label=graph) for graph, color in graph_colors.items()]
    axes[0].legend(handles=handles, frameon=False); fig.suptitle("Per-dataset propagation trajectories (no cross-depth composition averaging)")
    depth = OUT / "propagation_depth"; depth.mkdir(parents=True, exist_ok=True)
    save(fig, "propagation_depth/07_propagation_depth_oversmoothing")

    fig, ax = plt.subplots(figsize=(6, 5)); ax.scatter(main.adaptive_APPNP_ARI, main.oracle_APPNP_ARI, s=60, color=COLORS["Oracle APPNP"])
    lo = min(main.adaptive_APPNP_ARI.min(), main.oracle_APPNP_ARI.min()) - .02; hi = max(main.adaptive_APPNP_ARI.max(), main.oracle_APPNP_ARI.max()) + .02
    ax.plot([lo, hi], [lo, hi], ls="--", color="grey")
    for row in main.itertuples(index=False): ax.annotate(str(row.sample), (row.adaptive_APPNP_ARI, row.oracle_APPNP_ARI), xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Adaptive APPNP ARI", ylabel="Oracle APPNP ARI", title="Oracle–adaptive gap")
    save(fig, "08_oracle_vs_adaptive_gap")

    fig, ax = plt.subplots(figsize=(6, 5)); ax.scatter(main.fixed_APPNP_ARI, main.adaptive_APPNP_ARI, s=60, color=COLORS["Adaptive APPNP"])
    lo = min(main.fixed_APPNP_ARI.min(), main.adaptive_APPNP_ARI.min()) - .02; hi = max(main.fixed_APPNP_ARI.max(), main.adaptive_APPNP_ARI.max()) + .02
    ax.plot([lo, hi], [lo, hi], ls="--", color="grey")
    for row in main.itertuples(index=False): ax.annotate(str(row.sample), (row.fixed_APPNP_ARI, row.adaptive_APPNP_ARI), xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Global fixed APPNP ARI", ylabel="Adaptive APPNP ARI", title="Fixed versus adaptive APPNP")
    save(fig, "09_fixed_vs_adaptive_appnp")

    resources = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "runtime_memory.csv")
    resource_summary = resources.groupby("method", as_index=False).agg(runtime=("training_runtime_seconds", "mean"), vram=("peak_VRAM_bytes", "mean"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].barh(resource_summary.method, resource_summary.runtime, color="#4C78A8"); axes[0].set_xlabel("Mean training runtime (s)")
    axes[1].barh(resource_summary.method, resource_summary.vram / 2**30, color="#F2A541"); axes[1].set_xlabel("Mean peak VRAM (GiB)")
    fig.suptitle("Runtime and memory comparison (available matched records)")
    save(fig, "10_runtime_vram_comparison")

    # Correlation heatmap supplements the requested property analysis.
    rel = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "dataset_property_vs_K_alpha.csv")
    table = rel.pivot(index="feature", columns="target", values="spearman_rho")
    fig, ax = plt.subplots(figsize=(6, 5)); image = ax.imshow(table, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(np.arange(len(table.columns)), table.columns, rotation=30, ha="right"); ax.set_yticks(np.arange(len(table.index)), table.index, fontsize=8)
    fig.colorbar(image, ax=ax, label="Spearman rho"); ax.set_title("Dataset property–parameter associations")
    save(fig, "11_property_parameter_correlation_heatmap")
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
