#!/usr/bin/env Rscript
# Black-box runs of flexBART 2.0.6 for the M9 equivalence screen
# (test/reference/m9-flexbart-manifest.json). Public interface only; the
# engine is run, not read. The settings are those the approved specification
# lab/wiki/specs/flexbart.md documents.
#
#   Rscript flexbart_m9.R <workload directory>
#
# The directory holds settings.tsv (key, value), train.tsv (header; Y, the
# predictors and, for a varying-coefficient model, the modifier z; "NA" is
# missing), probes.tsv (the test rows) and, for a network predictor,
# adjacency.tsv (a header of levels, then the 0/1 matrix). The script writes
# draws.tsv (chain, draw, one column per functional) and realized.tsv (what
# the engine reports).

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
suppressPackageStartupMessages(library(flexBART))

settings <- utils::read.table(file.path(dir, "settings.tsv"), header = FALSE, sep = "\t",
                              stringsAsFactors = FALSE, quote = "", comment.char = "")
setting <- function(key) {
  v <- settings[[2]][settings[[1]] == key]
  if (length(v) == 0) NA_character_ else v
}
num <- function(key) as.numeric(setting(key))

factors <- strsplit(setting("factors"), ",")[[1]]
read_rows <- function(name) {
  d <- utils::read.delim(file.path(dir, name), header = TRUE, na.strings = "NA",
                         stringsAsFactors = FALSE, colClasses = "character")
  for (col in names(d)) {
    if (!(col %in% factors)) d[[col]] <- as.numeric(d[[col]])
  }
  d
}
train <- read_rows("train.tsv")
probes <- read_rows("probes.tsv")
for (col in factors) {
  lev <- sort(unique(train[[col]][!is.na(train[[col]])]))
  train[[col]] <- factor(train[[col]], levels = lev)
  probes[[col]] <- factor(probes[[col]], levels = lev)
}

formula <- stats::as.formula(setting("formula"))
M <- as.integer(strsplit(setting("ntrees"), ",")[[1]])
R <- length(M)
y <- train$Y
ytil <- (y - mean(y)) / stats::sd(y)
tau <- if (R == 1) diff(range(ytil)) / (4 * sqrt(M)) else 0.5 / sqrt(M)
chains <- as.integer(num("chains")); burn <- as.integer(num("burn"))
nsave <- as.integer(num("nsave")); seed_base <- num("seed_base")

extra <- list()
if (!is.na(setting("adjacency"))) {
  lines <- readLines(file.path(dir, "adjacency.tsv"))
  lev <- strsplit(lines[1], "\t")[[1]]
  A <- do.call(rbind, lapply(lines[-1], function(l) as.numeric(strsplit(l, "\t")[[1]])))
  dimnames(A) <- list(lev, lev)
  extra$adjacency_list <- stats::setNames(list(A), setting("adjacency"))
  extra$graph_cut_type <- 2
}
if (identical(setting("nest"), "option0")) {
  extra$nest_v <- TRUE
  extra$nest_v_option <- 0
  extra$nest_c <- TRUE
}

warnings_seen <- character()
messages_seen <- character()
rows <- list()
for (chain in seq_len(chains)) {
  set.seed(seed_base + chain)
  fit <- withCallingHandlers(
    do.call(flexBART, c(list(formula = formula, train_data = train, test_data = probes,
                             M_vec = M, tau_vec = tau, sigest = num("sigest"),
                             sparse = FALSE, n.chains = 1, nd = nsave, burn = burn,
                             thin = 1, verbose = FALSE), extra)),
    warning = function(w) {
      warnings_seen <<- c(warnings_seen, conditionMessage(w))
      invokeRestart("muffleWarning")
    },
    message = function(m) {
      messages_seen <<- c(messages_seen, trimws(conditionMessage(m)))
      invokeRestart("muffleMessage")
    })
  yhat <- fit$yhat.test
  stopifnot(nrow(yhat) == nsave, ncol(yhat) == nrow(probes))
  out <- data.frame(chain = chain, draw = seq_len(nsave))
  for (q in seq_len(ncol(yhat))) out[[sprintf("f(probe:%d)", q)]] <- yhat[, q]
  if (R > 1) {
    beta <- fit$beta.test
    nlev <- nrow(probes) / 2
    for (r in seq_len(R)) for (q in seq_len(nlev)) {
      out[[sprintf("f(beta%d, probe:%d)", r - 1, q)]] <- beta[, q, r]
    }
  }
  stopifnot(length(fit$sigma) == nsave)
  out[["sigma2"]] <- fit$sigma^2
  vc <- fit$varcounts
  rules <- if (length(dim(vc)) == 3) apply(vc, 1, sum) else
           if (is.matrix(vc)) rowSums(vc) else as.numeric(vc)
  out[["tree_size"]] <- 1 + rules / sum(M)
  rows[[chain]] <- out
}
draws <- do.call(rbind, rows)
utils::write.table(draws, file.path(dir, "draws.tsv"), sep = "\t", quote = FALSE,
                   row.names = FALSE)
realized <- c(
  version = as.character(utils::packageVersion("flexBART")),
  ndraws = as.character(nsave),
  ntrees = paste(fit$M, collapse = ","),
  tau = paste(format(tau, digits = 17), collapse = ","),
  y_mean = format(fit$scaling_info$y_mean, digits = 17),
  y_sd = format(fit$scaling_info$y_sd, digits = 17),
  warnings = paste(unique(warnings_seen), collapse = " | "),
  messages = paste(unique(messages_seen), collapse = " | "))
writeLines(paste(names(realized), gsub("[\t\n]", " ", realized), sep = "\t"),
           file.path(dir, "realized.tsv"))
