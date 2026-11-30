#!/usr/bin/env Rscript
# Black-box adapter for the observation-weights screen
# (test/reference/weights-models-manifest.json): StochTree 0.4.5's bart with a
# leaf basis, and bcf, with observation_weights, through the documented R
# interface only.
#
#   Rscript stochtree_weights.R <work directory> <output.tsv>
#
# The work directory, written by test/reference/run_weights_screen.jl, holds
#   settings.tsv   key <TAB> value
#   data.tsv       columns x, z, y, w (header row)
#   probes.tsv     column x (basis workload only)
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
data <- read.delim(file.path(work, "data.tsv"))
stopifnot(identical(utils::packageDescription("stochtree")$Version, "0.4.5"))

X <- matrix(data$x, ncol = 1)
n <- nrow(X)
seeds <- as.integer(strsplit(S[["seeds"]], ",")[[1]])
rows <- list()
for (seed in seeds) {
  general <- list(random_seed = seed, num_threads = 1, standardize = TRUE,
                  sigma2_global_shape = num("sigma2_shape"),
                  sigma2_global_scale = num("sigma2_scale"))
  if (S[["model"]] == "bart_basis") {
    B <- cbind(1, data$z)
    v <- num("leaf_variance")
    fit <- bart(X_train = X, y_train = data$y, leaf_basis_train = B,
                num_gfr = 0, num_burnin = num("nburn"), num_mcmc = num("nsave"),
                general_params = general,
                mean_forest_params = list(num_trees = num("ntrees"), alpha = 0.95, beta = 2,
                                          min_samples_leaf = 1, max_depth = -1,
                                          sample_sigma2_leaf = FALSE,
                                          sigma2_leaf_init = diag(c(v, v))),
                observation_weights = data$w)
    probes <- read.delim(file.path(work, "probes.tsv"))$x
    P <- matrix(probes, ncol = 1)
    one <- predict(fit, X = P, leaf_basis = cbind(1, rep(1, length(probes))))$y_hat
    zero <- predict(fit, X = P, leaf_basis = cbind(1, rep(0, length(probes))))$y_hat
    slope <- rowMeans(one - zero)
    for (q in seq_along(probes)) {
      rows[[length(rows) + 1]] <- data.frame(seed = seed,
        functional = sprintf("slope_x%.1f", probes[q]), value = slope[q])
    }
  } else if (S[["model"]] == "bcf") {
    general$adaptive_coding <- FALSE
    fit <- bcf(X_train = X, Z_train = data$z, y_train = data$y,
               propensity_train = rep(0.5, n),
               num_gfr = 0, num_burnin = num("nburn"), num_mcmc = num("nsave"),
               general_params = general,
               prognostic_forest_params = list(num_trees = num("ntrees_mu"), alpha = 0.95,
                                               beta = 2, min_samples_leaf = 1,
                                               max_depth = -1, sample_sigma2_leaf = FALSE,
                                               sigma2_leaf_init = num("leaf_variance_mu")),
               treatment_effect_forest_params = list(num_trees = num("ntrees_tau"),
                                                     alpha = 0.25, beta = 3,
                                                     min_samples_leaf = 1, max_depth = -1,
                                                     sample_sigma2_leaf = FALSE,
                                                     sample_intercept = S[["sample_intercept"]] == "true",
                                                     sigma2_leaf_init = num("leaf_variance_tau")),
               observation_weights = data$w)
    stopifnot(identical(fit$model_params$propensity_covariate, "prognostic"))
    rows[[length(rows) + 1]] <- data.frame(seed = seed, functional = "ate",
                                           value = mean(colMeans(fit$tau_hat_train)))
  } else {
    stop("unknown model ", S[["model"]])
  }
  rows[[length(rows) + 1]] <- data.frame(seed = seed, functional = "sigma",
                                         value = mean(sqrt(fit$sigma2_global_samples)))
}
write.table(do.call(rbind, rows), out, sep = "\t", quote = FALSE, row.names = FALSE)
