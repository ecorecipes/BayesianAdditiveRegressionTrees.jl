#!/usr/bin/env Rscript
# Black-box runs of BART 2.9.10 for the M8 equivalence screen
# (test/reference/m8-equivalence-manifest.json): pbart, gbart (logit),
# mbart, mbart2, surv.bart, abart and wbart with standard-deviation
# multipliers; by amendment 1 also crisk.bart, crisk2.bart and recur.bart
# (for "recur", y.tsv and status.tsv are the N x J times and delta matrices,
# NA-padded, and tx_test.tsv receives the engine's prediction design).
# Public interface only; the engine is run, not read. The
# settings passed are those the approved specifications list
# (lab/wiki/specs/bart-r-*.md).
#
#   Rscript bart_r_m8.R <workload directory>
#
# The directory holds settings.tsv (key, value), X.tsv (training covariates;
# for "surv" and "aft" one row per subject), y.tsv (labels, responses or
# times), status.tsv (survival status, "surv" and "aft"), w.tsv (multipliers,
# "wbart_sd"), probes.tsv (test covariates), xinfo.tsv (the cutpoint grid:
# one row per column of the engine's design, padded with NA). The script
# writes draws.tsv (chain, draw, one column per functional, and splits, the
# number of internal nodes of the ensemble summed over the models) and
# realized.tsv (what the engine reports of the requested settings).

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
suppressPackageStartupMessages(library(BART))

read_matrix <- function(name) as.matrix(utils::read.table(file.path(dir, name), header = FALSE))
settings <- utils::read.table(file.path(dir, "settings.tsv"), header = FALSE, sep = "\t",
                              stringsAsFactors = FALSE)
setting <- function(key) settings[[2]][settings[[1]] == key]
num <- function(key) as.numeric(setting(key))

model <- setting("model")
X <- read_matrix("X.tsv")
y <- as.numeric(read_matrix("y.tsv"))
probes <- read_matrix("probes.tsv")
xinfo <- read_matrix("xinfo.tsv")
numcut <- ncol(xinfo)
chains <- as.integer(num("chains")); burn <- as.integer(num("burn"))
thin <- as.integer(num("thin")); nsave <- as.integer(num("nsave"))
seed_label <- as.numeric(setting("seed_label"))
ntree <- as.integer(num("ntrees"))
common <- list(xinfo = xinfo, usequants = FALSE, rm.const = TRUE, k = num("k"),
  power = num("beta"), base = num("alpha"), ntree = ntree, numcut = numcut,
  ndpost = nsave, nskip = burn, keepevery = thin, printevery = 1000000L)
quiet <- function(expr) { utils::capture.output(value <- expr); value }
splits_of <- function(varcount) rowSums(as.matrix(varcount))

rows <- list()
realized <- NULL
for (chain in seq_len(chains)) {
  set.seed((seed_label %% 2000000) * 1000 + chain)
  if (model == "pbart") {
    fit <- quiet(do.call(BART::pbart, c(list(x.train = X, y.train = y, x.test = probes,
      binaryOffset = num("offset"), sparse = FALSE, cont = FALSE), common)))
    values <- fit$prob.test
    splits <- splits_of(fit$varcount)
    realized <- list(offset = fit$binaryOffset, ndraws = nrow(values))
  } else if (model == "lbart") {
    fit <- quiet(do.call(BART::gbart, c(list(x.train = X, y.train = y, x.test = probes,
      type = "lbart", offset = num("offset"), tau.num = num("tau_numerator"),
      sparse = FALSE), common)))
    values <- fit$prob.test
    splits <- splits_of(fit$varcount)
    realized <- list(offset = fit$offset, ndraws = nrow(values))
  } else if (model %in% c("mbart", "mbart2")) {
    offsets <- as.numeric(strsplit(setting("offsets"), ",")[[1]])
    f <- if (model == "mbart") BART::mbart else BART::mbart2
    fit <- quiet(do.call(f, c(list(x.train = X, y.train = as.integer(y), x.test = probes,
      type = setting("type"), offset = offsets, sparse = FALSE), common)))
    values <- fit$prob.test
    splits <- Reduce(`+`, lapply(fit$varcount, splits_of))
    realized <- list(K = fit$K, offsets = paste(sprintf("%.17g", fit$offset), collapse = ","),
      ndraws = nrow(values))
  } else if (model == "surv") {
    status <- as.numeric(read_matrix("status.tsv"))
    fit <- quiet(do.call(BART::surv.bart, c(list(x.train = X, times = y, delta = status,
      x.test = probes, K = as.integer(num("K")), type = "pbart", offset = num("offset")),
      common)))
    values <- fit$surv.test
    splits <- splits_of(fit$varcount)
    realized <- list(offset = fit$offset, K = fit$K, times = paste(sprintf("%.17g", fit$times),
      collapse = ","), ndraws = nrow(values))
  } else if (model == "aft") {
    status <- as.numeric(read_matrix("status.tsv"))
    fit <- quiet(do.call(BART::abart, c(list(x.train = X, times = y, delta = status,
      x.test = probes, offset = num("offset"), sigest = num("sigest"), sigdf = num("nu"),
      sigquant = num("q"), sparse = FALSE), common)))
    sigma <- fit$sigma[burn + seq_len(nsave) * thin]
    values <- cbind(fit$yhat.test, sigma^2)
    splits <- splits_of(fit$varcount)
    realized <- list(offset = fit$offset, nsigma = length(fit$sigma), ndraws = nrow(values))
  } else if (model %in% c("crisk", "crisk2")) {
    # Amendments 1 and 2. The call fails in the engine's model-matrix step
    # when xinfo is given, and the cause-2 model does not use xinfo2, so each
    # model gets its default grid with numcut above every column's distinct
    # count: the midpoint grid of its own rows (wbart page, "Cutpoints"), the
    # package's default. Both grids are written out and checked.
    status <- as.numeric(read_matrix("status.tsv"))
    offsets <- as.numeric(strsplit(setting("offsets"), ",")[[1]])
    f <- if (model == "crisk") BART::crisk.bart else BART::crisk2.bart
    args <- common
    args$xinfo <- NULL
    args$numcut <- 100000L
    fit <- quiet(do.call(f, c(list(x.train = X, times = y, delta = status, x.test = probes,
      K = as.integer(num("K")), type = "pbart", offset = offsets[1], offset2 = offsets[2]),
      args)))
    values <- cbind(fit$surv.test, fit$cif.test, fit$cif.test2, splits_of(fit$varcount2))
    splits <- splits_of(fit$varcount)
    grid_text <- function(cuts) vapply(cuts, function(v) paste(sprintf("%.17g", v),
      collapse = ","), "")
    writeLines(c(grid_text(fit$treedraws$cutpoints), grid_text(fit$treedraws2$cutpoints)),
      file.path(dir, "grids.txt"))
    realized <- list(offset = fit$offset, offset2 = fit$offset2, K = fit$K,
      times = paste(sprintf("%.17g", fit$times), collapse = ","), ndraws = nrow(values))
  } else if (model == "recur") {
    # Amendment 1. recur.bart builds its own test design from x.train.
    times <- as.matrix(utils::read.table(file.path(dir, "y.tsv"), header = FALSE))
    delta <- read_matrix("status.tsv")
    fit <- quiet(do.call(BART::recur.bart, c(list(x.train = X, times = times, delta = delta,
      type = "pbart", offset = num("offset")), common)))
    values <- fit$cum.test
    splits <- splits_of(fit$varcount)
    tx <- matrix(sprintf("%.17g", fit$tx.test), nrow(fit$tx.test))
    utils::write.table(tx, file.path(dir, "tx_test.tsv"), sep = "\t",
      row.names = FALSE, col.names = FALSE, quote = FALSE)
    realized <- list(offset = fit$offset, K = fit$K,
      times = paste(sprintf("%.17g", fit$times), collapse = ","), ndraws = nrow(values))
  } else if (model == "wbart_sd") {
    w <- as.numeric(read_matrix("w.tsv"))
    fit <- quiet(do.call(BART::wbart, c(list(x.train = X, y.train = y, x.test = probes,
      w = w, sigdf = num("nu"), sigmaf = num("sigmaf"), lambda = num("lambda"),
      fmean = num("fmean"), sparse = FALSE, cont = FALSE), common)))
    sigma <- fit$sigma[burn + seq_len(nsave) * thin]
    values <- cbind(fit$yhat.test, sigma^2)
    splits <- splits_of(fit$varcount)
    realized <- list(fmean = if (is.null(fit$mu)) NA else fit$mu, nsigma = length(fit$sigma),
      ndraws = nrow(values))
  } else {
    stop("unknown model ", model)
  }
  stopifnot(nrow(values) == nsave, length(splits) == nsave)
  for (d in seq_len(nsave)) rows[[length(rows) + 1]] <- c(chain, d, values[d, ], splits[d])
}
out <- do.call(rbind, rows)
colnames(out) <- c("chain", "draw", sprintf("v_%d", seq_len(ncol(out) - 3)), "splits")
utils::write.table(out, file.path(dir, "draws.tsv"), sep = "\t", row.names = FALSE,
                   quote = FALSE)
# Numbers with 17 significant digits, which round-trip every double.
text <- vapply(realized, function(v)
  if (is.double(v)) sprintf("%.17g", v) else as.character(v), "")
utils::write.table(data.frame(key = names(realized), value = text),
                   file.path(dir, "realized.tsv"), sep = "\t", row.names = FALSE,
                   col.names = FALSE, quote = FALSE)
