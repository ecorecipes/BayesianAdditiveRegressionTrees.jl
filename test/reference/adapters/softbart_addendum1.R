#!/usr/bin/env Rscript
# Black-box runs of SoftBart 1.0.3 for the equivalence screen of the
# addendum-1 options (test/reference/softbart-addendum1-manifest.json).
# Public interface only (Hypers, Opts, softbart, MakeForest and its
# documented methods, vc_softbart_regression, gsoftbart_regression), plus the
# `update_num_tree` element of the Opts list that the approved addendum
# documents; the engine is run, not read.
#
#   Rscript softbart_addendum1.R <workload directory> <first chain> <last chain>
#
# The directory holds settings.tsv (key, value), X.tsv, y.tsv, probes.tsv and,
# by mode, w.tsv (weights), z.tsv / zprobes.tsv (the modifier or the linear
# covariates and their probe values). Chains first..last are run serially,
# chain c after set.seed((seed_label mod 2000000) * 1000 + c), and written
# to draws_<first>.tsv (a header row of column names) and
# realized_<first>.tsv (what the engine reports of the requested settings).
#
# Modes:
# "softbart": softbart(X, y, probes, hypers, opts); X on the grid of the
#   manifest, so the stacked rank map is the identity; y already spans
#   [-0.5, 0.5], so the response map is the identity up to rounding.
# "forest_ntrees": a forest object with the list element update_num_tree set,
#   run one iteration per do_gibbs call; sigma_mu fixed, so the number of
#   trees is ntrees * (sigma_mu_init / sigma_mu)^2.
# "forest_weighted": a forest object run one iteration per do_gibbs_weighted
#   call with the known weights.
# "vc": vc_softbart_regression(y ~ x1 + ..., "z", ...).
# "gs": gsoftbart_regression(y ~ x1 + ..., ~ z1 + ..., ...).

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
first <- as.integer(args[2]); last <- as.integer(args[3])
suppressPackageStartupMessages(library(SoftBart))

read_matrix <- function(name) as.matrix(utils::read.table(file.path(dir, name), header = FALSE))
settings <- utils::read.table(file.path(dir, "settings.tsv"), header = FALSE, sep = "\t",
                              stringsAsFactors = FALSE)
setting <- function(key) settings[[2]][settings[[1]] == key]
num <- function(key) as.numeric(setting(key))
flag <- function(key) identical(setting(key), "true")

mode <- setting("mode")
X <- read_matrix("X.tsv")
colnames(X) <- paste0("x", seq_len(ncol(X)))
y <- as.numeric(read_matrix("y.tsv"))
probes <- read_matrix("probes.tsv")
colnames(probes) <- colnames(X)
burn <- as.integer(num("burn")); thin <- as.integer(num("thin")); nsave <- as.integer(num("nsave"))
seed_label <- as.numeric(setting("seed_label"))
ntree <- as.integer(num("ntrees"))
quiet <- function(expr) { utils::capture.output(value <- expr); value }
nq <- nrow(probes)

base_hypers <- function(Xh, yh, ...) {
  Hypers(Xh, yh, sigma_hat = num("sigma_hat"), gamma = num("gamma"), beta = num("beta"),
         width = num("width"), num_tree = ntree, tau_rate = num("tau_rate"), alpha = 1, ...)
}
base_opts <- function() {
  Opts(num_burn = burn, num_thin = thin, num_save = nsave, num_print = 1000000000L,
       update_sigma = TRUE, update_sigma_mu = flag("update_sigma_mu"),
       update_s = TRUE, update_alpha = TRUE,
       update_beta = flag("update_beta"), update_gamma = flag("update_gamma"),
       update_tau = flag("update_tau"), update_tau_mean = flag("update_tau_mean"),
       cache_trees = FALSE)
}

rows <- list()
realized <- NULL
header <- NULL
for (chain in first:last) {
  set.seed((seed_label %% 2000000) * 1000 + chain)
  if (mode == "softbart") {
    extra <- list()
    if (flag("weighted")) extra$weights <- as.numeric(read_matrix("w.tsv"))
    extra$temperature <- num("temperature")
    hypers <- do.call(base_hypers, c(list(X, y), extra))
    opts <- base_opts()
    fit <- quiet(softbart(X, y, probes, hypers, opts, verbose = FALSE))
    counts <- as.matrix(fit$var_counts)
    block <- cbind(chain, seq_len(nsave), as.matrix(fit$y_hat_test), as.numeric(fit$sigma),
                   as.numeric(fit$sigma_mu), as.numeric(fit$beta), as.numeric(fit$gamma),
                   as.numeric(fit$tau_rate), as.numeric(fit$num_tree), counts)
    header <- c("chain", "draw", paste0("probe_", seq_len(nq)), "sigma", "sigma_mu", "beta",
                "gamma", "tau_rate", "num_tree", paste0("count_", seq_len(ncol(counts))))
    rows[[length(rows) + 1L]] <- block
    if (is.null(realized)) {
      realized <- list(sigma_hat = hypers$sigma_hat, gamma = hypers$gamma, beta = hypers$beta,
                       width = hypers$width, tau_rate = hypers$tau_rate,
                       num_tree = hypers$num_tree, alpha = hypers$alpha,
                       alpha_scale = hypers$alpha_scale, temperature = hypers$temperature,
                       weights_sum = if (is.null(hypers$weights)) NA else sum(hypers$weights),
                       first_sigma_mu = fit$sigma_mu[1],
                       y_range = max(y) - min(y))
    }
  } else if (mode == "forest_ntrees" || mode == "forest_weighted") {
    hypers <- base_hypers(X, y)
    hypers$sigma_mu <- num("sigma_mu")
    opts <- base_opts()
    if (mode == "forest_ntrees") {
      hypers$num_tree_prob <- num("num_tree_prob")
      opts$update_num_tree <- TRUE
    } else {
      w <- as.numeric(read_matrix("w.tsv"))
    }
    forest <- MakeForest(hypers, opts, warn = FALSE)
    smu0 <- forest$get_sigma_mu()
    kept <- 0L
    out <- matrix(NA_real_, nsave, 2L + nq + 3L)
    for (it in seq_len(burn + thin * nsave)) {
      pred <- if (mode == "forest_ntrees") quiet(forest$do_gibbs(X, y, probes, 1L)) else
        quiet(forest$do_gibbs_weighted(X, y, w, probes, 1L))
      if (it > burn && (it - burn) %% thin == 0L) {
        kept <- kept + 1L
        smu <- forest$get_sigma_mu()
        out[kept, ] <- c(chain, kept, as.numeric(pred), forest$get_sigma(), smu,
                         ntree * (smu0 / smu)^2)
      }
    }
    header <- c("chain", "draw", paste0("probe_", seq_len(nq)), "sigma", "sigma_mu", "num_tree")
    rows[[length(rows) + 1L]] <- out
    if (is.null(realized)) {
      realized <- list(sigma_hat = hypers$sigma_hat, sigma_mu = smu0, gamma = hypers$gamma,
                       beta = hypers$beta, width = hypers$width, num_tree = hypers$num_tree,
                       num_tree_prob = hypers$num_tree_prob, alpha_scale = hypers$alpha_scale,
                       temperature = hypers$temperature,
                       update_num_tree = isTRUE(opts$update_num_tree))
    }
    realized$num_gibbs <- forest$num_gibbs
  } else if (mode == "vc" || mode == "gs") {
    data <- data.frame(X)
    data$y <- y
    test <- data.frame(probes)
    test$y <- 0
    Z <- read_matrix("z.tsv"); Zp <- read_matrix("zprobes.tsv")
    znames <- if (mode == "vc") "z" else paste0("z", seq_len(ncol(Z)))
    for (j in seq_len(ncol(Z))) { data[[znames[j]]] <- Z[, j]; test[[znames[j]]] <- Zp[, j] }
    rhs <- paste(colnames(X), collapse = " + ")
    hypers <- Hypers(X, (y - mean(y)) / stats::sd(y), sigma_hat = num("sigma_hat"),
                     gamma = num("gamma"), beta = num("beta"), width = num("width"),
                     tau_rate = num("tau_rate"), alpha = 1, alpha_scale = ncol(X))
    opts <- base_opts()
    if (mode == "vc") {
      fit <- quiet(vc_softbart_regression(stats::as.formula(paste("y ~", rhs)), "z", data, test,
                                          num_tree = ntree, k = num("k"),
                                          hypers_intercept = hypers, opts = opts,
                                          verbose = FALSE, warn = FALSE))
      block <- cbind(chain, seq_len(nsave), as.matrix(fit$alpha_test),
                     as.matrix(fit$beta_test), as.numeric(fit$sigma))
      header <- c("chain", "draw", paste0("alpha_", seq_len(nq)), paste0("beta_", seq_len(nq)),
                  "sigma")
      if (is.null(realized)) {
        realized <- list(sigma_mu_alpha_first = fit$sigma_mu_alpha[1],
                         sigma_mu_beta_first = fit$sigma_mu_beta[1], mu_Y = fit$mu_Y,
                         sd_Y = fit$sd_Y, ndraws = nrow(as.matrix(fit$alpha_test)))
      }
    } else {
      fit <- quiet(gsoftbart_regression(stats::as.formula(paste("y ~", rhs)),
                                        stats::as.formula(paste("~", paste(znames, collapse = " + "))),
                                        data, test, num_tree = ntree, k = num("k"),
                                        hypers = hypers, opts = opts, remove_intercept = TRUE,
                                        verbose = FALSE, warn = FALSE))
      b <- as.matrix(fit$beta)
      block <- cbind(chain, seq_len(nsave), as.matrix(fit$mu_test), as.numeric(fit$sigma), b)
      header <- c("chain", "draw", paste0("mu_", seq_len(nq)), "sigma",
                  paste0("b_", seq_len(ncol(b))))
      if (is.null(realized)) {
        realized <- list(sigma_mu_first = fit$sigma_mu[1], mu_Y = fit$mu_Y, sd_Y = fit$sd_Y,
                         ncoef = ncol(b), ndraws = nrow(b))
      }
    }
    rows[[length(rows) + 1L]] <- block
  } else {
    stop("unknown mode ", mode)
  }
}

draws <- do.call(rbind, rows)
colnames(draws) <- header
utils::write.table(draws, file.path(dir, paste0("draws_", first, ".tsv")), sep = "\t",
                   row.names = FALSE, col.names = TRUE, quote = FALSE)
realized$version <- as.character(utils::packageVersion("SoftBart"))
writeLines(paste(names(realized), vapply(realized, function(v) format(v, digits = 17), ""),
                 sep = "\t"), file.path(dir, paste0("realized_", first, ".tsv")))
