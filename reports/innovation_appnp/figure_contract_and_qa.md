# Figure contract and QA

## Contract

- **Core conclusion:** In the strictly frozen encoder-only comparison, the evaluated adaptive APPNP replacement does not outperform the validated SiDMGF GCN baseline; the complete figures must show the negative aggregate result, its consistency, potential oracle ceiling, mechanism diagnostics, and resource cost.
- **Archetype:** quantitative grid, delivered as ten independent reusable panels plus one association heatmap.
- **Backend:** Python / matplotlib exclusively for drawing, preview, export, and QA.
- **Output:** editable PDF/SVG, 600-dpi TIFF, and PNG preview; source data are the tracked CSV tables in `metrics/innovation_appnp` and the plotting script is `scripts/innovation_appnp/09_generate_figures.py`.
- **Hero evidence:** held-out four-way ARI comparison and per-dataset absolute gain.
- **Validation:** DLPFC 12-slice paired comparison; five-seed numeric results are in the paired-seed tables and report rather than being treated as biological replicates.
- **Mechanism:** dataset-property/parameter association, graph-specific K comparison, and per-step oversmoothing diagnostics.
- **Controls:** oracle gap, fixed-versus-adaptive, and resource comparison.
- **Reviewer risk:** only five primary held-out datasets (four correlated DLPFC slices plus one cross-platform dataset); seed 42 is shown in primary figures; oracle is label-guided; correlations at n=10 are exploratory and non-causal; locked GCN resource records did not uniformly capture inference/propagation time.

## QA record

- Method colors are invariant across panels; negative/positive direction also differs by sign and baseline line rather than color alone.
- Axes start at scientifically appropriate values; paired and scatter plots preserve exact continuous values.
- No best-seed selection is plotted. Primary panels use the frozen seed-42 protocol; technical seed distributions remain fully tabulated.
- Every quantitative panel is traceable to a CSV generated from retained run artifacts.
- PDF uses editable TrueType text, SVG retains text, TIFF is exported at 600 dpi, and PNG previews are included.
- There are no microscopy images, crops, contrast changes, or image-integrity manipulations in this figure set.
- Statistical definition: DLPFC `n=12` slices, paired difference, 10,000 bootstrap samples at seed 20260813, two-sided Wilcoxon signed-rank, paired Cohen's dz. Held-out macro `n=5` dataset/slice units; seeds are technical variation, not biological replication.
