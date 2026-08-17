args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5L || length(args) > 7L) {
  stop("usage: 07_compute_gsva.R INPUT_H5 GMT OUTPUT_H5 LOG THREADS [MIN_SIZE] [MAX_SIZE]")
}

input_h5 <- normalizePath(args[[1]], winslash = "/", mustWork = TRUE)
gmt_path <- normalizePath(args[[2]], winslash = "/", mustWork = TRUE)
output_h5 <- normalizePath(args[[3]], winslash = "/", mustWork = FALSE)
log_path <- normalizePath(args[[4]], winslash = "/", mustWork = FALSE)
threads <- max(1L, as.integer(args[[5]]))
min_size <- if (length(args) >= 6L) as.integer(args[[6]]) else 10L
max_size <- if (length(args) >= 7L) as.integer(args[[7]]) else 500L

dir.create(dirname(output_h5), recursive = TRUE, showWarnings = FALSE)
dir.create(dirname(log_path), recursive = TRUE, showWarnings = FALSE)
sink(log_path, split = TRUE)
on.exit(sink(), add = TRUE)

suppressPackageStartupMessages({
  library(rhdf5)
  library(GSEABase)
  library(GSVA)
  library(BiocParallel)
})

cat("start=", format(Sys.time(), tz = "UTC", usetz = TRUE), "\n", sep = "")
cat("GSVA=", as.character(packageVersion("GSVA")), "\n", sep = "")
cat("input=", input_h5, "\n", sep = "")
cat("gmt=", gmt_path, "\n", sep = "")
cat("requested_threads=", threads, "\n", sep = "")
cat("min_size=", min_size, " max_size=", max_size, "\n", sep = "")

expr <- h5read(input_h5, "expression")
genes <- as.character(h5read(input_h5, "genes"))
spots <- as.character(h5read(input_h5, "spots"))
cat("hdf5_expression_dim=", paste(dim(expr), collapse = "x"), "\n", sep = "")
cat("gene_count=", length(genes), " spot_count=", length(spots), "\n", sep = "")
if (identical(as.integer(dim(expr)), c(length(spots), length(genes)))) {
  expr <- t(expr)
  cat("hdf5_orientation_fix=transposed\n")
}
if (!identical(as.integer(dim(expr)), c(length(genes), length(spots)))) {
  stop(
    "unexpected expression shape: ", paste(dim(expr), collapse = "x"),
    "; expected ", length(genes), "x", length(spots)
  )
}
rownames(expr) <- genes
colnames(expr) <- spots
gene_sets <- getGmt(gmt_path)

cat("expression_dim=", paste(dim(expr), collapse = "x"), "\n", sep = "")
cat("gene_sets_raw=", length(gene_sets), "\n", sep = "")

param <- gsvaParam(
  exprData = expr,
  geneSets = gene_sets,
  kcdf = "Poisson",
  minSize = min_size,
  maxSize = max_size,
  maxDiff = TRUE
)

# The paper does not define parallelism. Use a Windows-safe SOCK cluster only
# when explicitly requested; SerialParam remains the deterministic default.
bpparam <- if (threads > 1L) {
  SnowParam(workers = threads, type = "SOCK", progressbar = TRUE, stop.on.error = TRUE)
} else {
  SerialParam(progressbar = TRUE)
}
cat("BiocParallel=", class(bpparam)[[1]], "\n", sep = "")
scores <- gsva(param, verbose = TRUE, BPPARAM = bpparam)
stopifnot(all(is.finite(scores)))

if (file.exists(output_h5)) {
  file.remove(output_h5)
}
h5createFile(output_h5)
h5write(scores, output_h5, "scores")
h5write(rownames(scores), output_h5, "pathways")
h5write(colnames(scores), output_h5, "spots")
cat("output_dim=", paste(dim(scores), collapse = "x"), "\n", sep = "")
cat("finish=", format(Sys.time(), tz = "UTC", usetz = TRUE), "\n", sep = "")
