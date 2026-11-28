#!/usr/bin/env Rscript
# Black-box observation behind lab/wiki/parity/bart-r.md, "The divergence":
# the frequency of every tree structure that wbart (BART 2.9.10) visits on a
# one-predictor, one-tree problem, from the `treedraws` component of its
# result. Called by wbart_tree_frequencies.jl, which compares the
# frequencies with the exact posterior under the specification's target.
#
#   Rscript wbart_tree_frequencies.R <output.tsv>
#
# The data are tiny_p1 of test/m4_tiny_problems.jl with one tree instead of
# two: 20 rows, four distinct values of x repeated five times, cutpoints 0.5,
# 1.5 and 2.5. Six runs of 40,000 draws, 50 iterations apart, after 5,000
# burn-in iterations; the standard error of a frequency is taken across the
# six runs. Output: one line per structure, `key <TAB> frequency <TAB> se`,
# with keys in the format of the package's `tree_key`.
#
# The engine is run through its documented interface and nothing else.

suppressPackageStartupMessages(library(BART))
out <- commandArgs(trailingOnly = TRUE)[1]

x <- matrix(rep(c(0, 1, 2, 3), each = 5), ncol = 1)
y <- c(-0.31, -0.77, 0.68, -0.57, 0.81, 0.09, 2.65, 0.98, 1.87, 0.59, -1.16, -0.48, 0.36,
       0.95, 1.26, 0.66, -2.84, -0.25, -0.18, -2.0)
scale <- max(y) - min(y)
offset <- (max(y) + min(y)) / 2
k <- 1.5; m <- 1; nu <- 3; q <- 0.9; sigest <- 1
tau2 <- 0.25 / (k^2 * m)
lambda <- (sigest / scale)^2 * qchisq(1 - q, nu) / nu
xinfo <- matrix(c(0.5, 1.5, 2.5), 1, 3)
ndraws <- 40000L

tables <- list()
for (seed in 1:6) {
  set.seed(seed)
  invisible(capture.output(
    fit <- wbart(x, y, xinfo = xinfo, sigdf = nu, lambda = scale^2 * lambda,
                 sigmaf = scale * sqrt(tau2 * m), fmean = offset, base = 0.5, power = 2,
                 ntree = 1L, numcut = 3L, ndpost = ndraws, nskip = 5000L, keepevery = 50L,
                 printevery = .Machine$integer.max)))
  lines <- strsplit(fit$treedraws$trees, "\n")[[1]]
  keys <- character(ndraws)
  i <- 2L
  draw <- 0L
  while (i <= length(lines)) {
    count <- as.integer(lines[i])
    nodes <- do.call(rbind, lapply(strsplit(lines[(i + 1L):(i + count)], " "), as.numeric))
    i <- i + count + 1L
    ids <- nodes[, 1]
    # A node is internal when its left child, labelled twice its own label,
    # is present.
    key <- function(id) {
      if (!((2 * id) %in% ids)) return(".")
      row <- nodes[ids == id, ]
      paste0("(", row[2] + 1, ":", row[3] + 1, " ", key(2 * id), " ", key(2 * id + 1), ")")
    }
    draw <- draw + 1L
    keys[draw] <- key(1)
  }
  tables[[seed]] <- table(keys)
}
structures <- unique(unlist(lapply(tables, names)))
frequency <- sapply(tables, function(t) {
  v <- t[structures]
  v[is.na(v)] <- 0
  as.numeric(v) / ndraws
})
estimate <- rowMeans(frequency)
se <- apply(frequency, 1, sd) / sqrt(ncol(frequency))
order <- order(-estimate)
writeLines(sprintf("%s\t%.6f\t%.6f", structures[order], estimate[order], se[order]), out)
