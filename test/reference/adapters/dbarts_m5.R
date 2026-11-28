#!/usr/bin/env Rscript
# Black-box runs of dbarts 0.9-34 for the M5 oracle comparisons
# (test/reference/m5-oracle-manifest.json): probit and precision weights, the
# engine restricted to grow and prune moves, supplied cutpoints. Public API
# only (dbarts::bart with sampleronly = TRUE, setCutPoints, run); the engine
# is run, not read.
#
#   Rscript dbarts_m5.R <workload directory>
#
# The directory holds X.tsv, y.tsv, probes.tsv, cuts_<j>.tsv, optionally
# weights.tsv, and settings.tsv (key, value). The script writes draws.tsv
# with one row per chain and retained draw: chain, draw, one column per
# probe (the engine's test fit: f(x) + binaryOffset on the latent scale for
# a binary response, f(x) in original units otherwise), sigma (original
# units; one for a binary response) and splits (the number of internal
# nodes of the ensemble, from varcount). It also writes realized.tsv with the
# settings the sampler reports, which the Julia side checks.

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
suppressPackageStartupMessages(library(dbarts))

read_matrix <- function(name) as.matrix(utils::read.table(file.path(dir, name), header = FALSE))
settings <- utils::read.table(file.path(dir, "settings.tsv"), header = FALSE, sep = "\t",
                              stringsAsFactors = FALSE)
setting <- function(key) settings[[2]][settings[[1]] == key]
num <- function(key) as.numeric(setting(key))

X <- read_matrix("X.tsv")
y <- as.numeric(read_matrix("y.tsv"))
probes <- read_matrix("probes.tsv")
p <- ncol(X)
cuts <- lapply(seq_len(p), function(j) as.numeric(read_matrix(sprintf("cuts_%d.tsv", j))))
weights <- if (file.exists(file.path(dir, "weights.tsv"))) as.numeric(read_matrix("weights.tsv")) else NULL
binary <- identical(setting("outcome"), "probit")
chains <- as.integer(num("chains")); burn <- as.integer(num("burn"))
thin <- as.integer(num("thin")); nsave <- as.integer(num("nsave"))
seed_label <- as.numeric(setting("seed_label"))
probs <- c(birth_death = 1 - 1e-12, swap = 5e-13, change = 5e-13, birth = 0.5)

rows <- list()
realized <- NULL
for (chain in seq_len(chains)) {
  set.seed((seed_label %% 2000000) * 1000 + chain)
  arguments <- list(x.train = X, y.train = y, x.test = probes, k = num("k"),
    power = num("beta"), base = num("alpha"), ntree = as.integer(num("ntrees")),
    ndpost = nsave * thin, nskip = burn, keepevery = thin, keeptrainfits = FALSE,
    usequants = TRUE, numcut = max(lengths(cuts)), verbose = FALSE,
    printevery = 100L * thin, nchain = 1L, nthread = 1L, sampleronly = TRUE,
    proposalprobs = probs)
  if (binary) {
    arguments$binaryOffset <- num("offset")
  } else {
    arguments$sigest <- num("sigest"); arguments$sigdf <- num("nu")
    arguments$sigquant <- num("q")
    if (!is.null(weights)) arguments$weights <- weights
  }
  sampler <- do.call(dbarts::bart, arguments)
  for (j in seq_len(p)) sampler$setCutPoints(cuts[[j]], j)
  model <- sampler$model
  realized <- c(binary = as.integer(sampler$control@binary), ntrees = sampler$control@n.trees,
    base = model@tree.prior@base, power = model@tree.prior@power,
    p_birth_death = model@p.birth_death, p_change = model@p.change, p_swap = model@p.swap,
    offset = if (binary) sampler$data@offset[1] else NA,
    weights_match = if (is.null(weights)) NA else
      tryCatch(as.integer(isTRUE(all.equal(as.numeric(sampler$data@weights), weights, tolerance = 0))),
               error = function(e) NA))
  run <- sampler$run(burn %/% thin, nsave)
  test <- matrix(run$test, nrow = nrow(probes))
  splits <- colSums(matrix(run$varcount, nrow = p))
  for (d in seq_len(nsave)) {
    rows[[length(rows) + 1]] <- c(chain, d, test[, d], run$sigma[d], splits[d])
  }
}
out <- do.call(rbind, rows)
colnames(out) <- c("chain", "draw", sprintf("probe_%d", seq_len(nrow(probes))), "sigma", "splits")
utils::write.table(out, file.path(dir, "draws.tsv"), sep = "\t", row.names = FALSE,
                   quote = FALSE)
utils::write.table(data.frame(key = names(realized), value = format(realized, digits = 17)),
                   file.path(dir, "realized.tsv"), sep = "\t", row.names = FALSE,
                   col.names = FALSE, quote = FALSE)
