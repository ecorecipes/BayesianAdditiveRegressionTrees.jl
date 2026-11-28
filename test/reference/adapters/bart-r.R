#!/usr/bin/env Rscript
# Black-box adapter for BART 2.9.10, function wbart (continuous response,
# unit weights, sparse prior off).
#
#   Rscript bart-r.R <workload directory> <output.json>
#   Rscript bart-r.R --capabilities
#
# Written from lab/wiki/specs/bart-r-wbart-gaussian.md (approved), sections
# "Observable behaviour for black-box matching" and "Differences from the
# Julia MVP contract". The engine is run, not read.
#
# The target this adapter states and checks
# ("wbart_all_variables_min_leaf_5"): the response centred at `fmean` and not
# rescaled, with the leaf prior (`sigmaf`) and the noise prior (`lambda`,
# `sigdf`) supplied as numbers in original units; supplied cutpoints
# (`xinfo`); a rule's variable has mass 1/p over all columns and its cutpoint
# is uniform over the grid cutpoints the ancestors leave available; split
# probability zero only where no such cutpoint exists; every leaf of a
# non-root tree holds at least five training rows.
#
# The engine sends a value equal to a cutpoint right, the request sends it
# left. The adapter therefore refuses a workload in which a training or probe
# value equals a cutpoint of its feature.
#
# The only kernel is the engine's: grow and prune, 0.5 each.
#
# The target is never reported as verified. On the two exactly enumerable
# problems of the test suite the tree structures the engine visits do not
# have the frequencies of the target above (lab/wiki/parity/bart-r.md): trees
# with three or more leaves are about half as frequent, relative to the root
# and the stumps. The specification does not account for this. A request in
# the exact-target regime is therefore answered with `model_mismatch`, and a
# record is produced only in the exact-predictive regime, with the open point
# listed.

local({
  arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  source(file.path(dirname(normalizePath(sub("^--file=", "", arg[1]))), "common.R"))
})

QUANTITIES <- c("sigma2", "mean_function_probe", "variable_counts", "tree_size", "log_likelihood")

info <- function() {
  list(id = "bart-r", version = utils::packageDescription("BART")$Version,
       adapter_revision = "m4-1", license = "GPL (>= 2)",
       source_urls = c("https://cran.r-project.org/src/contrib/BART_2.9.10.tar.gz"),
       capabilities = c("likelihood:gaussian_identity",
                        "function:wbart",
                        "target_profile:wbart_all_variables_min_leaf_5(unverified)",
                        "cutpoints:supplied_grid(xinfo)",
                        "explicit_scales:fmean,sigmaf,lambda,sigdf",
                        "kernel:grow_prune_only(exact_predictive only)",
                        paste0("draws:", QUANTITIES),
                        "tree_size:derived_from_variable_counts",
                        "chains:sequential,set.seed per chain",
                        "thinning:native(keepevery)",
                        "timing:engine_call_wall"))
}

validate <- function(w) {
  check_common(w, QUANTITIES)
  check_profile(w, c(target_profile = "wbart_all_variables_min_leaf_5",
                     constraint_policy = "globally_conditioned_prior",
                     forced_terminal_policy = "no_grid_rule_or_max_depth",
                     variable_mass = "uniform_all_variables"))
  s <- w$settings
  if (setting_int(s, "min_leaf_n") != 5L || setting_int(s, "small_node_n") != 0L ||
      setting_num(s, "small_node_split_factor") != 1) {
    adapter_stop("model_mismatch", "support",
                 "the engine rejects a grow unless both children hold at least five training rows, and has no small-node factor",
                 "validation")
  }
  if (!identical(w$kernel, "grow_prune_only")) {
    adapter_stop("unsupported_configuration", "kernel",
                 "the engine has grow and prune moves only", "validation", w$kernel)
  }
  if (identical(w$regime, "exact_target_equivalence")) {
    adapter_stop("model_mismatch", "target_unverified",
      "black-box runs on exactly enumerable problems show that the engine does not produce the tree frequencies of the specification's target; the target cannot be reported as verified",
      "validation", "lab/wiki/parity/bart-r.md")
  }
  if (value_on_cutpoint(w)) {
    adapter_stop("model_mismatch", "routing",
                 "the engine sends a value equal to a cutpoint right; a training or probe value equals a cutpoint, so the rule x <= c left is not reproduced",
                 "validation")
  }
  if (any(lengths(w$cuts) < 1L)) {
    adapter_stop("unsupported_configuration", "cutpoints",
                 "every feature needs at least one cutpoint", "validation")
  }
  profile <- list(
    forced_terminal_policy = "split probability zero only where no variable has a grid cutpoint left between its ancestors' cuts",
    leaf_calibration = "tau = sigmaf / sqrt(m) in original units, supplied as a number; equal to 0.5 / (k sqrt(m)) times the response scale",
    constraint_policy = "nominal prior with rule mass 1/(p K) restricted to trees whose leaves each hold at least five training rows (globally conditioned)",
    empty_leaf_policy = "a grow is rejected unless both children hold at least five training rows",
    additional_constraints = "a root-only tree is always allowed",
    cutpoint_construction = "supplied grid, one ascending vector per feature, passed as xinfo",
    tie_policy = "the engine sends x < c left and x >= c right; the adapter verified that no training or probe value equals a cutpoint of its feature, so the rule agrees with x <= c on every row used",
    variable_mass = "explicit_profile",
    blocked_rule_normalization = "variable mass 1/p over all retained columns at every node, cutpoint uniform over the available grid cutpoints; the masses of a node sum to less than one where a variable has none left",
    evidence = c("lab/wiki/specs/bart-r-wbart-gaussian.md, sections Rule measure at a node, Minimum leaf size and support, Cutpoints",
                 "cutpoints, centre and retained columns read back from the fitted object"))
  kernel <- list(engine_tag = "BART-2.9.10/wbart",
    weights = c(grow = 0.5, prune = 0.5, change = 0, swap = 0),
    unavailable_moves = "grow with probability one at a root-only tree, prune with probability one when no leaf is eligible",
    rule_proposal = "variable uniform over all p columns, cutpoint uniform over its available grid cutpoints; a variable with none left gives a rejected proposal",
    evidence = "lab/wiki/specs/bart-r-wbart-gaussian.md, section Transition",
    initialization = "root-only trees with value zero; sigma starts at sqrt(lambda)")
  matching <- list(target_match = "unverified", transition_match = "unverified",
    checked_fields = c("data hashes", "feature order", "response centre fmean and unit scale",
      "m", "alpha, beta", "leaf variance through sigmaf", "inverse-gamma shape and scale through sigdf and lambda",
      "supplied cutpoints equal the grid the fitted object reports",
      "no training or probe value on a cutpoint (routing at equality)",
      "minimum of five rows per leaf by rejection", "no maximum depth",
      "unit weights, sparse prior off, no column removed",
      "burn-in, thinning and saved-draw counts; sigma taken at the retained iterations",
      "output in original units"),
    unresolved_fields = "tree-structure frequencies observed on exactly enumerable problems differ from those of the stated target (trees with three or more leaves about half as frequent); the specification does not account for the difference")
  list(profile = profile, kernel = kernel, matching = matching,
       warnings = "the target of this record is not verified: see matching.unresolved_fields",
       rng_note = "; the engine draws from the R session stream")
}

run_chain <- function(w, seed, plan) {
  width <- max(lengths(w$cuts))
  xinfo <- matrix(NA_real_, w$p, width)
  for (j in seq_len(w$p)) xinfo[j, seq_along(w$cuts[[j]])] <- w$cuts[[j]]
  # The engine prints its progress from compiled code; it is not part of the
  # record.
  printed <- utils::capture.output(
    fit <- BART::wbart(x.train = w$X, y.train = w$y, x.test = w$probes, sparse = FALSE,
      augment = FALSE, xinfo = xinfo, usequants = FALSE, cont = FALSE, rm.const = TRUE,
      sigdf = w$nu, sigmaf = w$scale * sqrt(w$tau2 * w$m), lambda = w$scale^2 * w$lambda,
      fmean = w$offset, power = w$beta, base = w$alpha, ntree = w$m, numcut = width,
      ndpost = w$nsave, nskip = w$burn, keepevery = w$thin,
      printevery = .Machine$integer.max))

  realized <- fit$treedraws$cutpoints
  ok <- length(realized) == w$p &&
    all(vapply(seq_len(w$p), function(j)
      identical(as.numeric(realized[[j]]), as.numeric(w$cuts[[j]])), TRUE)) &&
    identical(as.integer(fit$rm.const), seq_len(w$p)) &&
    isTRUE(all.equal(fit$mu, w$offset, tolerance = 0)) &&
    length(fit$sigma) == w$burn + w$nsave * w$thin
  if (!ok) {
    adapter_stop("model_mismatch", "realized_settings",
                 "the fitted object does not report the cutpoints, centre, columns or iteration count that were requested",
                 "sampling_hot")
  }
  # sigma is returned for every iteration, burn-in included; the retained
  # draws are the states after every `thin`-th post-burn-in iteration.
  sigma <- fit$sigma[w$burn + w$thin * seq_len(w$nsave)]
  list(sigma = sigma, probe = draws_by(fit$yhat.test, w$nsave, nrow(w$probes)),
       varcount = draws_by(fit$varcount, w$nsave, w$p),
       loglik = gaussian_loglik(w$y, draws_by(fit$yhat.train, w$nsave, w$n), sigma))
}

suppressPackageStartupMessages(library(BART))
adapter_main(list(info = info, validate = validate, run_chain = run_chain), script_path())
