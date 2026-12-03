#!/usr/bin/env Rscript
# Black-box adapter for the StochTree tau0 rerun
# (test/reference/run_bcf_stochtree_tau0.jl): one run of StochTree 0.4.5's
# bcf() with the treatment intercept on a Gaussian outcome, a single
# treatment or a treatment matrix, through the documented R interface only.
# It follows test/reference/adapters/stochtree_bcf.R (the original screen's
# adapter) for the matched settings, and adds the thinning `keep_every` and
# a trace of tau_0, so that long runs fit in memory.
#
#   Rscript stochtree_bcf_tau0.R <work directory> <seed> <output.tsv> [<trace.tsv>]
#
# The work directory holds
#   settings.tsv   key <TAB> value: treatment_columns, propensity
#                  (prognostic or none), ntrees_mu, ntrees_tau, leaf_mu,
#                  leaf_tau, sigma2_shape, sigma2_scale, tau0_prior_var,
#                  nburn, nmcmc, keep_every
#   data.tsv       columns x1, x2, z1, z2, y, pi (header row)
# The output has one row per functional: seed <TAB> functional <TAB> value,
# the run's posterior means of tau0 (tau0_1, tau0_2 for two columns) and of
# the average treatment effect over the training rows (ate; ate1, ate2),
# both including tau_0, in original units. The optional trace has one row
# per kept draw: seed <TAB> iteration <TAB> tau0 values (one column per
# treatment column), the iteration counted from the first MCMC iteration
# after the burn-in. Only base R and the engine are used.

suppressMessages(library(stochtree))

args <- commandArgs(trailingOnly = TRUE)
work <- args[1]
seed <- as.integer(args[2])
out <- args[3]
trace <- if (length(args) >= 4) args[4] else NULL
settings <- read.delim(file.path(work, "settings.tsv"), header = FALSE,
                       colClasses = "character")
S <- setNames(settings[[2]], settings[[1]])
num <- function(key) as.numeric(S[[key]])
data <- read.delim(file.path(work, "data.tsv"))
stopifnot(identical(utils::packageDescription("stochtree")$Version, "0.4.5"))

n <- nrow(data)
X <- as.matrix(data[, c("x1", "x2")])
q <- as.integer(num("treatment_columns"))
Z <- if (q == 1) data$z1 else as.matrix(data[, c("z1", "z2")])
with_pi <- S[["propensity"]] == "prognostic"
keep_every <- as.integer(num("keep_every"))

general <- list(random_seed = seed, num_threads = 1, standardize = TRUE,
                adaptive_coding = FALSE, keep_every = keep_every,
                propensity_covariate = if (with_pi) "prognostic" else "none",
                sigma2_global_shape = num("sigma2_shape"),
                sigma2_global_scale = num("sigma2_scale"))
mu_params <- list(num_trees = num("ntrees_mu"), alpha = 0.95, beta = 2,
                  min_samples_leaf = 1, max_depth = -1, sample_sigma2_leaf = FALSE,
                  sigma2_leaf_init = num("leaf_mu"))
v <- num("leaf_tau")
tau_params <- list(num_trees = num("ntrees_tau"), alpha = 0.25, beta = 3,
                   min_samples_leaf = 1, max_depth = -1, sample_sigma2_leaf = FALSE,
                   sigma2_leaf_init = if (q == 1) v else diag(rep(v, q)),
                   sample_intercept = TRUE, tau_0_prior_var = num("tau0_prior_var"))
fit <- suppressWarnings(bcf(
  X_train = X, Z_train = Z, y_train = data$y,
  propensity_train = if (with_pi) data$pi else NULL,
  num_gfr = 0, num_burnin = num("nburn"), num_mcmc = num("nmcmc"),
  general_params = general, prognostic_forest_params = mu_params,
  treatment_effect_forest_params = tau_params))
stopifnot(identical(fit$model_params$sample_tau_0, TRUE))
stopifnot(identical(fit$model_params$adaptive_coding, FALSE))
stopifnot(fit$model_params$keep_every == keep_every)

t0 <- as.matrix(fit$tau_0_samples)                 # q x kept draws, original units
stopifnot(nrow(t0) == q, ncol(t0) == num("nmcmc"))
rows <- list()
emit <- function(id, value) {
  rows[[length(rows) + 1]] <<- data.frame(seed = seed, functional = id, value = value)
}
if (q == 1) {
  emit("tau0", mean(t0[1, ]))
  emit("ate", mean(fit$tau_hat_train))
} else {
  for (a in seq_len(q)) emit(sprintf("tau0_%d", a), mean(t0[a, ]))
  for (a in seq_len(q)) emit(sprintf("ate%d", a), mean(fit$tau_hat_train[, a, ]))
}
write.table(do.call(rbind, rows), out, sep = "\t", quote = FALSE, row.names = FALSE)
if (!is.null(trace)) {
  tr <- data.frame(seed = seed, iteration = seq_len(ncol(t0)) * keep_every, t(t0))
  names(tr) <- c("seed", "iteration", if (q == 1) "tau0" else sprintf("tau0_%d", seq_len(q)))
  write.table(tr, trace, sep = "\t", quote = FALSE, row.names = FALSE)
}
