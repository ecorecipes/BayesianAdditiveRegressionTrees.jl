#!/usr/bin/env Rscript
# Black-box adapter for BayesTree 0.3-1.5, function bart (continuous
# response).
#
#   Rscript bayestree.R <workload directory> <output.json>
#   Rscript bayestree.R --capabilities
#
# Written from lab/wiki/specs/bayestree-gaussian.md (approved), sections
# "Observable behaviour for black-box matching" and "Differences from the
# Julia MVP contract". The engine is run, not read.
#
# The target this adapter states ("bayestree_grid_conditioned_small_node"):
# response range mapped to [-0.5, 0.5]; leaf variance 0.25 / (k^2 m); noise
# prior from sigest, sigdf and sigquant; the grid of all adjacent midpoints
# (usequants = TRUE with numcut equal to the number of distinct values minus
# one; the engine takes no explicit cutpoints); rule measure normalized over
# the available grid cutpoints; split probability multiplied by 0.001 at
# nodes holding fewer than five training rows; every leaf non-empty.
#
# The move mixture (grow or prune 0.5, swap 0.1, change 0.4) cannot be
# changed, and the specification does not establish that the change and swap
# moves leave that target invariant. The adapter therefore never reports the
# target as verified: a request in the exact-target regime is answered with
# `model_mismatch`, and a record is produced only in the exact-predictive
# regime, with the open point listed.

local({
  arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  source(file.path(dirname(normalizePath(sub("^--file=", "", arg[1]))), "common.R"))
})

QUANTITIES <- c("sigma2", "mean_function_probe", "variable_counts", "tree_size", "log_likelihood")

info <- function() {
  list(id = "bayestree", version = utils::packageDescription("BayesTree")$Version,
       adapter_revision = "m4-1", license = "GPL (>= 2)",
       source_urls = c("https://cran.r-project.org/src/contrib/Archive/BayesTree/BayesTree_0.3-1.5.tar.gz"),
       capabilities = c("likelihood:gaussian_identity",
                        "target_profile:bayestree_grid_conditioned_small_node(unverified)",
                        "cutpoints:all_adjacent_midpoints(usequants)",
                        "kernel:engine_default(exact_predictive only)",
                        paste0("draws:", QUANTITIES),
                        "tree_size:derived_from_variable_counts",
                        "chains:sequential,set.seed per chain",
                        "thinning:native(keepevery)",
                        "timing:engine_call_wall"))
}

validate <- function(w) {
  check_common(w, QUANTITIES)
  check_profile(w, c(target_profile = "bayestree_grid_conditioned_small_node",
                     constraint_policy = "globally_conditioned_prior",
                     forced_terminal_policy = "no_grid_rule_or_max_depth",
                     variable_mass = "uniform_eligible_variables"))
  s <- w$settings
  if (setting_int(s, "min_leaf_n") != 1L || setting_int(s, "small_node_n") != 5L ||
      !close_to(setting_num(s, "small_node_split_factor"), 0.001, 1e-15)) {
    adapter_stop("model_mismatch", "support",
                 "the engine multiplies the split probability by 0.001 at nodes with fewer than five training rows and requires non-empty leaves",
                 "validation")
  }
  if (w$nu != round(w$nu)) {
    adapter_stop("model_mismatch", "noise_prior",
                 "the engine truncates sigdf to an integer", "validation", sprintf("%.17g", w$nu))
  }
  check_range_calibration(w)
  check_midpoint_grid(w)
  if (!identical(w$kernel, "engine_default")) {
    adapter_stop("unsupported_configuration", "kernel",
                 "the engine's move mixture cannot be changed; request kernel = engine_default",
                 "validation", w$kernel)
  }
  if (identical(w$regime, "exact_target_equivalence")) {
    adapter_stop("model_mismatch", "kernel_target",
      "the change and swap moves cannot be switched off and the specification does not establish that they leave the stated target invariant, so the target cannot be reported as verified",
      "validation", "lab/wiki/specs/bayestree-gaussian.md, Not established, item 2")
  }
  if (w$burn %% w$thin != 0L) {
    adapter_stop("unsupported_configuration", "schedule",
                 "burn-in must be a multiple of the thinning interval for this engine",
                 "validation", c(w$burn, w$thin))
  }
  profile <- list(
    forced_terminal_policy = "split probability zero only where no variable has a grid cutpoint left between its ancestors' cuts",
    leaf_calibration = "tau = 0.5 / (k sqrt(m)) on the response mapped to [-0.5, 0.5]",
    constraint_policy = "grid-normalized rule prior restricted to trees with no empty leaf (globally conditioned)",
    empty_leaf_policy = "a proposal that leaves a child without training rows is rejected",
    additional_constraints = "split probability multiplied by 0.001 at nodes holding fewer than 5 training rows",
    cutpoint_construction = "all adjacent midpoints of the sorted distinct training values, built by the engine (usequants = TRUE, numcut = distinct values - 1)",
    tie_policy = "x <= c goes left",
    variable_mass = "uniform_eligible_variables",
    blocked_rule_normalization = "uniform over variables with a grid cutpoint left at the node, then uniform over those cutpoints; training rows do not enter",
    evidence = c("lab/wiki/specs/bayestree-gaussian.md, sections Tree prior, Minimum leaf size and support, Cutpoints",
                 "cutoffs printed by the engine compared with the requested grid"))
  kernel <- list(engine_tag = "BayesTree-0.3-1.5/engine_default",
    weights = c(grow = 0.25, prune = 0.25, change = 0.4, swap = 0.1),
    unavailable_moves = "a move with nothing to propose leaves the tree unchanged; no redraw of the move type",
    rule_proposal = "grow: the prior rule measure; change and swap as the engine defines them, accepted on prior times likelihood with no proposal-density term",
    evidence = "lab/wiki/specs/bayestree-gaussian.md, section Transition",
    initialization = "root-only trees; sigma starts at sigest")
  matching <- list(target_match = "unverified", transition_match = "unverified",
    checked_fields = c("data hashes", "feature order", "response transform (training range)",
      "m", "alpha, beta", "leaf variance 0.25/(k^2 m)",
      "inverse-gamma shape and scale recomputed from sigest, sigdf, sigquant",
      "grid of all adjacent midpoints; cutoffs printed by the engine agree to the printed precision",
      "routing x <= c left", "no maximum depth", "numeric predictors",
      "burn-in, thinning and saved-draw counts", "output in original units"),
    unresolved_fields = "change and swap acceptance has no proposal-density term and the moves cannot be disabled; invariance of the stated target is not established (specification, Not established, item 2)")
  list(profile = profile, kernel = kernel, matching = matching,
       warnings = "the target of this record is not verified: see matching.unresolved_fields",
       rng_note = "; the engine draws from the R session stream")
}

# The cutoffs the engine prints with printcutoffs, per feature.
printed_cutoffs <- function(lines, p) {
  out <- vector("list", p)
  for (j in seq_len(p)) {
    hit <- grep(sprintf("^x\\(%d\\) cutoffs:", j), lines)
    if (length(hit) != 1L) return(NULL)
    text <- sub("^[^:]*:", "", lines[hit])
    # The values of one feature may continue on the following lines.
    k <- hit + 1L
    while (k <= length(lines) && grepl("^[ \t0-9.eE+-]+$", lines[k]) && nzchar(trimws(lines[k]))) {
      text <- paste(text, lines[k])
      k <- k + 1L
    }
    out[[j]] <- suppressWarnings(as.numeric(strsplit(trimws(text), "[ \t]+")[[1]]))
  }
  out
}

run_chain <- function(w, seed, plan) {
  counts <- lengths(w$cuts)
  printed <- utils::capture.output(
    fit <- BayesTree::bart(x.train = w$X, y.train = w$y, x.test = w$probes,
      sigest = w$sigest, sigdf = w$nu, sigquant = w$q, k = w$k, power = w$beta, base = w$alpha,
      ntree = w$m, ndpost = w$nsave * w$thin, nskip = w$burn, keepevery = w$thin,
      keeptrainfits = TRUE, usequants = TRUE, numcut = counts, printcutoffs = max(counts),
      verbose = TRUE, printevery = .Machine$integer.max))

  realized <- printed_cutoffs(printed, w$p)
  ok <- !is.null(realized) && all(vapply(seq_len(w$p), function(j) {
    r <- realized[[j]]
    length(r) == counts[j] && !anyNA(r) &&
      all(abs(r - w$cuts[[j]]) <= 1e-6 * pmax(1, abs(w$cuts[[j]])))
  }, TRUE))
  if (!ok) {
    adapter_stop("model_mismatch", "cutpoint_grid",
                 "the cutoffs printed by the engine are not the requested grid to the printed precision",
                 "sampling_hot")
  }
  if (!isTRUE(all.equal(fit$sigest, w$sigest, tolerance = 1e-12))) {
    adapter_stop("model_mismatch", "realized_settings",
                 "the fitted object does not report the requested sigest", "sampling_hot")
  }
  sigma <- as.numeric(fit$sigma)
  # With one column the engine returns a vector; the shapes are restored.
  list(sigma = sigma, probe = draws_by(fit$yhat.test, w$nsave, nrow(w$probes)),
       varcount = draws_by(fit$varcount, w$nsave, w$p),
       loglik = gaussian_loglik(w$y, draws_by(fit$yhat.train, w$nsave, w$n), sigma))
}

suppressPackageStartupMessages(library(BayesTree))
adapter_main(list(info = info, validate = validate, run_chain = run_chain), script_path())
