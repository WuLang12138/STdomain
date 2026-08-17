args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) {
  stop("usage: Rscript r_environment_snapshot.R OUTPUT")
}

output <- normalizePath(args[[1]], winslash = "/", mustWork = FALSE)
dir.create(dirname(output), recursive = TRUE, showWarnings = FALSE)
sink(output)
on.exit(sink(), add = TRUE)

cat("R environment snapshot\n")
cat("generated=", format(Sys.time(), tz = "UTC", usetz = TRUE), "\n", sep = "")
cat("R_HOME=", R.home(), "\n", sep = "")
cat("library_paths=", paste(.libPaths(), collapse = ";"), "\n", sep = "")
cat("\nSelected packages\n")
for (pkg in c("GSVA", "GSEABase", "BiocParallel", "BiocManager", "optparse")) {
  if (requireNamespace(pkg, quietly = TRUE)) {
    cat(pkg, "=", as.character(packageVersion(pkg)), "\n", sep = "")
  } else {
    cat(pkg, "=MISSING\n", sep = "")
  }
}
cat("\nsessionInfo()\n")
print(sessionInfo())
