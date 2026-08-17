suppressPackageStartupMessages({
  library(GSVA)
  library(BiocParallel)
})

log_path <- Sys.getenv("SIDMGF_GSVA_LOG", unset = "")
if (nzchar(log_path)) {
  dir.create(dirname(log_path), recursive = TRUE, showWarnings = FALSE)
  sink(log_path, split = TRUE)
  on.exit(sink(), add = TRUE)
}

set.seed(2020)
expr <- matrix(
  c(
    5, 4, 0, 1,
    4, 5, 1, 0,
    0, 1, 5, 4,
    1, 0, 4, 5,
    2, 2, 2, 2,
    3, 1, 3, 1
  ),
  nrow = 6,
  byrow = TRUE,
  dimnames = list(
    paste0("gene_", seq_len(6)),
    paste0("spot_", seq_len(4))
  )
)
gene_sets <- list(
  pathway_a = c("gene_1", "gene_2", "gene_5"),
  pathway_b = c("gene_3", "gene_4", "gene_6")
)
param <- gsvaParam(
  exprData = expr,
  geneSets = gene_sets,
  kcdf = "Poisson",
  minSize = 2,
  maxSize = 5
)
scores <- gsva(param, BPPARAM = SerialParam(progressbar = FALSE))
stopifnot(identical(dim(scores), c(2L, 4L)))
stopifnot(all(is.finite(scores)))
cat("GSVA_VERSION=", as.character(packageVersion("GSVA")), "\n", sep = "")
cat("BIOCPARALLEL_VERSION=", as.character(packageVersion("BiocParallel")), "\n", sep = "")
cat("DIM=", paste(dim(scores), collapse = "x"), "\n", sep = "")
cat("FINITE=TRUE\n")
