#!/usr/bin/env Rscript
# Black-box adapter for the StochTree bcf() screen of the completed BCF
# (test/reference/bcf-stochtree-manifest.json): StochTree 0.4.5's bcf with a
# treatment intercept, a probit outcome, a treatment matrix, random effects
# or a variance forest, through the documented R interface only.
#
#   Rscript stochtree_bcf.R <work directory> <output.tsv>
#
# The work directory, written by test/reference/run_bcf_stochtree_screen.jl,
# holds
#   settings.tsv   key <TAB> value
#   data.tsv       columns x1, x2, z1, z2, y, pi, g (header row; z2 is used
#                  only with treatment_columns = 2, pi only with a
#                  propensity, g only with groups)
#   probes.tsv     columns id, kind, col, x1, x2, pi (header row); kind is
#                  mu, cate, p0, p1 or csd
# The output has one row per run and functional: seed <TAB> functional <TAB>
# value. Only base R and the engine are used.

suppressMessages(library(stochtree))

args <- commandArgs(trailingOnly = TRUE)
work <- args[1]
out <- args[2]
settings <- read.delim(file.path(work, "settings.tsv"), header = FALSE,
                       colClasses = "character")
S <- setNames(settings[[2]], settings[[1]])
num <- function(key) as.numeric(S[[key]])
flag <- function(key) identical(S[[key]], "true")
data <- read.delim(file.path(work, "data.tsv"))
probes <- read.delim(file.path(work, "probes.tsv"), colClasses = c(id = "character",
                     kind = "character"))
stopifnot(identical(utils::packageDescription("stochtree")$Version, "0.4.5"))

n <- nrow(data)
X <- as.matrix(data[, c("x1", "x2")])
q <- as.integer(num("treatment_columns"))
Z <- if (q == 1) data$z1 else as.matrix(data[, c("z1", "z2")])
probit <- S[["outcome"]] == "probit"
with_pi <- S[["propensity"]] == "prognostic"
has_rfx <- flag("rfx")
has_var <- as.integer(num("ntrees_variance")) > 0
seeds <- as.integer(strsplit(S[["seeds"]], ",")[[1]])

treatment_rows <- function(value, m) {
  if (q == 1) rep(value, m) else matrix(value, m, q)
}

# predict() of a fit with random effects requires group labels even for the
# forests' terms; the probes take the first group (the random effects of a
# custom basis are not part of 'cate', and no probe of such a fit asks for
# 'y_hat').
pred <- function(fit, X, Z, propensity, ...) {
  if (!has_rfx) return(predict(fit, X = X, Z = Z, propensity = propensity, ...))
  m <- nrow(X)
  suppressWarnings(predict(fit, X = X, Z = Z, propensity = propensity,
                           rfx_group_ids = rep(sort(unique(data$g))[1], m),
                           rfx_basis = matrix(1, m, 1), ...))
}

rows <- list()
emit <-function(seed, id, value) {
  rows[[length(rows) + 1]] <<- data.frame(seed = seed, functional = id, value = value)
}

for (seed in seeds) {
  general <- list(random_seed = seed, num_threads = 1, standardize = TRUE,
                  adaptive_coding = FALSE,
                  propensity_covariate = if (with_pi) "prognostic" else "none")
  if (probit) {
    general$outcome_model <- OutcomeModel(outcome = "binary", link = "probit")
    general$sample_sigma2_global <- FALSE
  } else if (has_var) {
    general$sample_sigma2_global <- FALSE
    general$sigma2_global_init <- num("sigma2_init")
  } else {
    general$sigma2_global_shape <- num("sigma2_shape")
    general$sigma2_global_scale <- num("sigma2_scale")
  }
  mu_params <- list(num_trees = num("ntrees_mu"), alpha = 0.95, beta = 2,
                    min_samples_leaf = 1, max_depth = -1, sample_sigma2_leaf = FALSE,
                    sigma2_leaf_init = num("leaf_mu"))
  tau_params <- list(num_trees = num("ntrees_tau"), alpha = 0.25, beta = 3,
                     min_samples_leaf = 1, max_depth = -1, sample_sigma2_leaf = FALSE,
                     sample_intercept = flag("tau0"))
  if (S[["leaf_tau"]] != "delta_max_default") {
    v <- num("leaf_tau")
    tau_params$sigma2_leaf_init <- if (q == 1) v else diag(rep(v, q))
  }
  if (flag("tau0")) tau_params$tau_0_prior_var <- num("tau0_prior_var")
  variance_params <- list()
  if (has_var) {
    variance_params <- list(num_trees = num("ntrees_variance"), alpha = 0.95, beta = 2,
                            min_samples_leaf = 5, max_depth = -1,
                            var_forest_prior_shape = num("variance_shape"),
                            var_forest_prior_scale = num("variance_scale"))
  }
  rfx_params <- list()
  if (has_rfx) {
    rfx_params <- list(model_spec = "custom", working_parameter_prior_mean = 0,
                       group_parameter_prior_mean = 0, working_parameter_prior_cov = 1,
                       group_parameter_prior_cov = num("rfx_scale"),
                       variance_prior_shape = num("rfx_shape"),
                       variance_prior_scale = num("rfx_scale"))
  }
  fit <- suppressWarnings(bcf(
    X_train = X, Z_train = Z, y_train = data$y,
    propensity_train = if (with_pi) data$pi else NULL,
    rfx_group_ids_train = if (has_rfx) data$g else NULL,
    rfx_basis_train = if (has_rfx) matrix(1, n, 1) else NULL,
    num_gfr = 0, num_burnin = num("nburn"), num_mcmc = num("nsave"),
    general_params = general, prognostic_forest_params = mu_params,
    treatment_effect_forest_params = tau_params,
    variance_forest_params = variance_params, random_effects_params = rfx_params))
  stopifnot(identical(fit$model_params$sample_tau_0, flag("tau0")))
  stopifnot(identical(fit$model_params$adaptive_coding, FALSE))

  # Functionals at the probes.
  for (kind in unique(probes$kind)) {
    P <- probes[probes$kind == kind, , drop = FALSE]
    XP <- as.matrix(P[, c("x1", "x2")])
    m <- nrow(P)
    pr <- if (with_pi) P$pi else NULL
    if (kind == "mu") {
      d <- pred(fit, X = XP, Z = treatment_rows(0, m), propensity = pr,
                   type = "posterior", terms = "y_hat")
      v <- rowMeans(d)
    } else if (kind == "cate") {
      d <- pred(fit, X = XP, Z = treatment_rows(1, m), propensity = pr,
                   type = "posterior", terms = "cate")
      v <- if (q == 1) rowMeans(d) else sapply(seq_len(m), function(i) mean(d[i, P$col[i], ]))
    } else if (kind == "p0" || kind == "p1") {
      d <- pred(fit, X = XP, Z = treatment_rows(if (kind == "p1") 1 else 0, m),
                   propensity = pr, type = "posterior", terms = "y_hat",
                   scale = "probability")
      v <- rowMeans(d)
    } else if (kind == "csd") {
      d <- pred(fit, X = XP, Z = treatment_rows(0, m), propensity = pr,
                   type = "posterior", terms = "variance_forest")
      v <- rowMeans(sqrt(d))
    } else {
      stop("unknown probe kind ", kind)
    }
    for (i in seq_len(m)) emit(seed, P$id[i], v[i])
  }

  # Functionals over the training rows and parameters.
  if (q == 1) {
    emit(seed, if (probit) "ate_latent" else "ate", mean(fit$tau_hat_train))
  } else {
    for (a in seq_len(q)) emit(seed, sprintf("ate%d", a), mean(fit$tau_hat_train[, a, ]))
  }
  if (probit) {
    pr <- if (with_pi) data$pi else NULL
    p1 <- pred(fit, X = X, Z = treatment_rows(1, n), propensity = pr,
                  type = "posterior", terms = "y_hat", scale = "probability")
    p0 <- pred(fit, X = X, Z = treatment_rows(0, n), propensity = pr,
                  type = "posterior", terms = "y_hat", scale = "probability")
    emit(seed, "ate_prob", mean(p1 - p0))
  }
  if (flag("tau0")) {
    t0 <- rowMeans(as.matrix(fit$tau_0_samples))
    if (q == 1) emit(seed, "tau0", t0) else for (a in seq_len(q)) emit(seed, sprintf("tau0_%d", a), t0[a])
  }
  if (!probit && !has_var) {
    emit(seed, "sigma", mean(sqrt(fit$sigma2_global_samples)))
  }
  if (has_rfx) {
    labels <- sort(unique(data$g))
    first <- sapply(labels, function(l) which(data$g == l)[1])
    effects <- fit$rfx_preds_train[first, , drop = FALSE]     # groups x draws
    centered <- sweep(effects, 2, colMeans(effects), "-")
    for (k in seq_along(labels)) emit(seed, sprintf("rfx_c%d", labels[k]), mean(centered[k, ]))
  }
}
write.table(do.call(rbind, rows), out, sep = "\t", quote = FALSE, row.names = FALSE)
