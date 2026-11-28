#!/usr/bin/env Rscript
# Benchmark adapter for StochTree 0.4.5 (R), Gaussian BART by MCMC only
# (no grow-from-root warm start), through the public function stochtree::bart.
#
#   Rscript stochtree.R <workload directory> <output.json>
#   Rscript stochtree.R --capabilities
#
# Written for the benchmark kit (milestone M6, benchmark/run.jl). StochTree is
# MIT-licensed and on the port route, but this adapter uses only the
# documented interface (help page of bart, version 0.4.5).
#
# What the adapter requests: the engine's own standardization of the response
# (mean and standard deviation of the training response, read back and
# checked), with every prior converted to that scale from the workload's
# transformed-scale numbers: with c = (scale / sd(y))^2 the leaf variance is
# c * tau2 (fixed, sample_sigma2_leaf = FALSE), the global variance prior is
# IG(nu / 2, c * nu * lambda / 2) and it starts at (sigest / sd(y))^2. Also m
# trees with alpha, beta; min_samples_leaf = 1; no depth limit
# (max_depth = -1); one thread; burn-in, then nsave retained draws kept every
# thin-th iteration. The engine returns draws in original units.
#
# standardize = FALSE with the response already mapped by the workload's
# transform was tried first: on friedman1_n1000 (benchmark/data) the sampled
# variance grew to about 2e11 within 50 burn-in sweeps for every combination
# of the options above, while the engine's own standardization gave a
# variance near the true noise variance. The cause was not investigated.
#
# What it cannot request: the frozen cutpoint grid (the engine proposes its
# own cutpoints from the training values), the tree-prior normalization over
# legal rules, and the engine's proposal mixture. The target is therefore
# reported as unverified and the adapter runs the exact-predictive regime
# only. Burn-in and sampling are one engine call; they are not timed
# separately.

local({
  arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  source(file.path(dirname(normalizePath(sub("^--file=", "", arg[1]))), "common.R"))
})

QUANTITIES <- c("sigma2", "mean_function_probe", "variable_counts", "tree_size", "log_likelihood")

info <- function() {
  list(id = "stochtree", version = utils::packageDescription("stochtree")$Version,
       adapter_revision = "m6-1", license = "MIT",
       source_urls = c("https://cran.r-project.org/src/contrib/Archive/stochtree/stochtree_0.4.5.tar.gz"),
       capabilities = c("likelihood:gaussian_identity",
                        "target_profile:none(exact_predictive only, target unverified)",
                        "cutpoints:engine_own(not the supplied grid)",
                        "kernel:engine_default(MCMC only, num_gfr = 0)",
                        paste0("draws:", QUANTITIES),
                        "tree_size:derived_from_variable_counts",
                        "chains:sequential,one engine call per chain",
                        "thinning:native(keep_every)",
                        "timing:engine_call_wall"))
}

validate <- function(w) {
  check_common(w, QUANTITIES)
  if (!identical(w$regime, "exact_predictive")) {
    adapter_stop("model_mismatch", "target_unverified",
                 "the engine cannot be given the frozen cutpoint grid or the legal-rule tree prior, so its target is not verified; only exact_predictive is accepted",
                 "validation", w$regime)
  }
  if (!identical(w$kernel, "engine_default")) {
    adapter_stop("unsupported_configuration", "kernel",
                 "kernel must be engine_default", "validation", w$kernel)
  }
  profile <- list(
    forced_terminal_policy = "the engine's own: a node with no admissible split given min_samples_leaf = 1 is terminal; no depth limit",
    leaf_calibration = "leaf variance fixed at the workload's leaf_variance_transformed, converted to the engine's standardized scale (sample_sigma2_leaf = FALSE)",
    constraint_policy = "the engine's own (not verified against the workload's profile)",
    empty_leaf_policy = "min_samples_leaf = 1",
    additional_constraints = character(0),
    cutpoint_construction = "the engine's own cutpoints from the training values; the workload's frozen grid is not used",
    tie_policy = "the engine's own",
    variable_mass = "uniform_eligible_variables",
    blocked_rule_normalization = "the engine's own (not verified)",
    evidence = c("stochtree 0.4.5 help page of bart: general_params and mean_forest_params",
                 "realized offset and scale read back from model_params"))
  kernel <- list(engine_tag = "stochtree-0.4.5/mcmc",
    weights = c(grow = 0.5, prune = 0.5, change = 0, swap = 0),
    unavailable_moves = "the engine's own",
    rule_proposal = "the engine's own",
    evidence = "not verified; the proposal weights recorded here are nominal",
    initialization = "the engine's own root initialization; sigma2 starts at sigest^2 in original units",
    proposalprobs = NULL)
  matching <- list(target_match = "unverified", transition_match = "unverified",
    checked_fields = c("data hashes", "feature order",
                       "the engine's standardization read back; priors converted to its scale",
                       "m", "alpha, beta", "leaf variance fixed", "inverse-gamma shape and scale",
                       "min_samples_leaf = 1", "no maximum depth", "burn-in, thinning and saved-draw counts",
                       "output in original units"),
    unresolved_fields = c("cutpoints: the engine uses its own, not the frozen grid",
                          "tree prior normalization over legal rules not established",
                          "proposal mixture not established"))
  list(profile = profile, kernel = kernel, matching = matching,
       warnings = "benchmark adapter: the target of this record is not verified",
       rng_note = "; random_seed passed to the engine per chain, one thread")
}

run_chain <- function(w, seed, plan) {
  sdy <- stats::sd(w$y)
  c2 <- (w$scale / sdy)^2
  general <- list(random_seed = seed, standardize = TRUE, sample_sigma2_global = TRUE,
                  sigma2_global_init = (w$sigest / sdy)^2,
                  sigma2_global_shape = w$nu / 2, sigma2_global_scale = c2 * w$nu * w$lambda / 2,
                  num_threads = 1, num_chains = 1, keep_every = w$thin, keep_burnin = FALSE)
  forest <- list(num_trees = w$m, alpha = w$alpha, beta = w$beta, min_samples_leaf = 1L,
                 max_depth = -1L, sample_sigma2_leaf = FALSE, sigma2_leaf_init = c2 * w$tau2)
  model <- stochtree::bart(X_train = w$X, y_train = w$y, X_test = w$probes,
    num_gfr = 0, num_burnin = w$burn, num_mcmc = w$nsave,
    general_params = general, mean_forest_params = forest)
  mp <- model$model_params
  if (!isTRUE(mp$standardize) || !close_to(mp$outcome_mean, mean(w$y), 1e-12) ||
      !close_to(mp$outcome_scale, sdy, 1e-12) ||
      !close_to(mp$b_global, c2 * w$nu * w$lambda / 2, 1e-12) ||
      !close_to(as.numeric(mp$sigma2_leaf_init), c2 * w$tau2, 1e-12)) {
    adapter_stop("model_mismatch", "realized_settings",
                 "the engine does not report the standardization or the priors that were requested",
                 "initialization")
  }
  s2 <- as.numeric(model$sigma2_global_samples)
  if (length(s2) != w$nsave) {
    adapter_stop("engine_error", "draw_count", "the engine returned another number of draws",
                 "sampling_hot", length(s2))
  }
  counts <- model$mean_forests$get_granular_split_counts(w$p)   # draws x trees x p
  varcount <- apply(counts, c(1, 3), sum)
  # y_hat_train and y_hat_test are in original units (observations x draws).
  train <- t(matrix(model$y_hat_train, nrow = w$n, ncol = w$nsave))
  probe <- t(matrix(model$y_hat_test, nrow = nrow(w$probes), ncol = w$nsave))
  sigma <- sqrt(s2)
  list(sigma = sigma, probe = probe, varcount = matrix(varcount, w$nsave, w$p),
       loglik = gaussian_loglik(w$y, train, sigma))
}

suppressPackageStartupMessages(library(stochtree))
adapter_main(list(info = info, validate = validate, run_chain = run_chain), script_path())
