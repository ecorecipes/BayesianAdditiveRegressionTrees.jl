#!/usr/bin/env Rscript
# Black-box adapter for dbarts 0.9-34 (continuous response), through
# dbarts::bart(..., sampleronly = TRUE) and the sampler object it returns.
#
#   Rscript dbarts.R <workload directory> <output.json>
#   Rscript dbarts.R --capabilities
#
# Written from lab/wiki/specs/dbarts-gaussian.md (approved), sections
# "Observable behaviour for black-box matching" and "Differences from the
# Julia MVP contract". The engine is run, not read.
#
# The target this adapter states and checks ("dbarts_grid_conditioned"):
# response range mapped to [-0.5, 0.5]; leaf variance 0.25 / (k^2 m); noise
# prior from sigest, sigdf and sigquant; supplied cutpoints installed with
# setCutPoints; rule measure normalized over the grid cutpoints that the
# ancestors leave available; split probability zero only where no such
# cutpoint exists; every leaf holds at least one training row.
#
# Kernels:
#   grow_prune_only  proposal.probs with birth_death = 1 - 1e-12 (exactly one
#                    is refused by the engine); change and swap share 1e-12.
#   engine_default   birth_death 0.5, swap 0.1, change 0.4. The specification
#                    does not establish that the change and swap moves leave
#                    the target invariant, so this kernel is accepted only
#                    outside the exact-target regime and its target is
#                    reported as unverified.

local({
  arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  source(file.path(dirname(normalizePath(sub("^--file=", "", arg[1]))), "common.R"))
})

QUANTITIES <- c("sigma2", "mean_function_probe", "variable_counts", "tree_size", "log_likelihood")
GROW_PRUNE <- c(birth_death = 1 - 1e-12, swap = 5e-13, change = 5e-13, birth = 0.5)

info <- function() {
  list(id = "dbarts", version = utils::packageDescription("dbarts")$Version,
       adapter_revision = "m6-1", license = "GPL (>= 2)",
       source_urls = c("https://cran.r-project.org/src/contrib/Archive/dbarts/dbarts_0.9-34.tar.gz"),
       capabilities = c("likelihood:gaussian_identity",
                        "target_profile:dbarts_grid_conditioned",
                        "cutpoints:supplied_grid(setCutPoints)",
                        "kernel:grow_prune_only(birth_death=1-1e-12)",
                        "kernel:engine_default(exact_predictive only, target unverified)",
                        paste0("draws:", QUANTITIES),
                        "tree_size:derived_from_variable_counts",
                        "chains:sequential,set.seed per chain",
                        "thinning:native(n.thin)",
                        "timing:engine_call_wall",
                        "timing:burnin_sampling_split(opt-in setting benchmark_phases = split)"))
}

validate <- function(w) {
  check_common(w, QUANTITIES)
  check_profile(w, c(target_profile = "dbarts_grid_conditioned",
                     constraint_policy = "globally_conditioned_prior",
                     forced_terminal_policy = "no_grid_rule_or_max_depth",
                     variable_mass = "uniform_eligible_variables"))
  s <- w$settings
  if (setting_int(s, "min_leaf_n") != 1L || setting_int(s, "small_node_n") != 0L ||
      setting_num(s, "small_node_split_factor") != 1) {
    adapter_stop("model_mismatch", "support",
                 "the engine requires every leaf to hold at least one training row and has no small-node factor",
                 "validation")
  }
  check_range_calibration(w)
  if (w$burn %% w$thin != 0L) {
    adapter_stop("unsupported_configuration", "schedule",
                 "burn-in must be a multiple of the thinning interval for this engine",
                 "validation", c(w$burn, w$thin))
  }
  steps <- as.numeric(w$chains) * (w$burn + as.numeric(w$nsave) * w$thin) * w$m
  common_checked <- c("data hashes", "feature order", "response transform (training range)",
                      "m", "alpha, beta", "leaf variance 0.25/(k^2 m)",
                      "inverse-gamma shape and scale recomputed from sigest, sigdf, sigquant",
                      "supplied cutpoints installed; split values of the final trees lie in the grid",
                      "routing x <= c left", "min_leaf_n = 1 by rejection of empty leaves",
                      "no maximum depth", "no weights, no sparsity, numeric predictors",
                      "burn-in, thinning and saved-draw counts", "output in original units")
  profile <- list(
    forced_terminal_policy = "split probability zero only where no variable has a grid cutpoint left between its ancestors' cuts",
    leaf_calibration = "tau = 0.5 / (k sqrt(m)) on the response mapped to [-0.5, 0.5]",
    constraint_policy = "grid-normalized rule prior restricted to trees with no empty leaf (globally conditioned)",
    empty_leaf_policy = "a proposal that leaves a child without training rows is rejected",
    additional_constraints = character(0),
    cutpoint_construction = "supplied grid, one ascending vector per feature, installed with setCutPoints before sampling",
    tie_policy = "x <= c goes left",
    variable_mass = "uniform_eligible_variables",
    blocked_rule_normalization = "uniform over variables with a grid cutpoint left at the node, then uniform over those cutpoints; training rows do not enter",
    evidence = c("lab/wiki/specs/dbarts-gaussian.md, sections Tree prior, Minimum leaf size and support, Cutpoints",
                 "realized settings read back from the sampler's documented control, model and data fields"))
  if (identical(w$kernel, "grow_prune_only")) {
    kernel <- list(engine_tag = "dbarts-0.9-34/grow_prune_only",
      weights = c(grow = unname(GROW_PRUNE["birth_death"] * GROW_PRUNE["birth"]),
                  prune = unname(GROW_PRUNE["birth_death"] * (1 - GROW_PRUNE["birth"])),
                  change = unname(GROW_PRUNE["change"]), swap = unname(GROW_PRUNE["swap"])),
      unavailable_moves = "grow with probability one at a root-only tree, prune with probability one when no leaf is eligible; a move with nothing to propose leaves the tree unchanged",
      rule_proposal = "variable uniform over grid-available variables, cutpoint uniform over its available cutpoints (the prior rule measure)",
      evidence = c("lab/wiki/specs/dbarts-gaussian.md, section Transition",
                   "proposal.probs birth_death = 1 - 1e-12: the engine refuses exactly one"),
      initialization = "root-only trees; sigma starts at sigest",
      proposalprobs = GROW_PRUNE)
    matching <- list(target_match = "verified", transition_match = "different_valid_kernel",
      checked_fields = c(common_checked,
        "structure moves restricted to grow and prune (change and swap at total probability 1e-12)"),
      unresolved_fields = character(0))
    warnings <- sprintf(paste0("change and swap proposals keep a total probability of 1e-12 per tree update; ",
      "the expected number of such proposals in this record is %.3g"), steps * 1e-12)
  } else if (identical(w$kernel, "engine_default")) {
    if (identical(w$regime, "exact_target_equivalence")) {
      adapter_stop("model_mismatch", "kernel_target",
        "with the default move mixture the change and swap moves are active; the specification does not establish that they leave the stated target invariant, so the target cannot be reported as verified",
        "validation", "lab/wiki/specs/dbarts-gaussian.md, Not established, item 1")
    }
    kernel <- list(engine_tag = "dbarts-0.9-34/engine_default",
      weights = c(grow = 0.25, prune = 0.25, change = 0.4, swap = 0.1),
      unavailable_moves = "a move with nothing to propose leaves the tree unchanged; no redraw of the move type",
      rule_proposal = "grow: the prior rule measure; change and swap as the engine defines them, accepted on prior times likelihood with no proposal-density term",
      evidence = "lab/wiki/specs/dbarts-gaussian.md, sections Move types and default probabilities, Change, Swap",
      initialization = "root-only trees; sigma starts at sigest",
      proposalprobs = NULL)
    matching <- list(target_match = "unverified", transition_match = "unverified",
      checked_fields = common_checked,
      unresolved_fields = "change and swap acceptance has no proposal-density term; invariance of the stated target is not established (specification, Not established, item 1)")
    warnings <- "default move mixture: the target of this record is not verified"
  } else {
    adapter_stop("unsupported_configuration", "kernel",
                 "kernel must be grow_prune_only or engine_default", "validation", w$kernel)
  }
  list(profile = profile, kernel = kernel, matching = matching, warnings = warnings,
       rng_note = "; one chain, one thread per engine call")
}

run_chain <- function(w, seed, plan) {
  probs <- plan$kernel$proposalprobs
  sampler <- dbarts::bart(x.train = w$X, y.train = w$y, x.test = w$probes,
    sigest = w$sigest, sigdf = w$nu, sigquant = w$q, k = w$k, power = w$beta, base = w$alpha,
    ntree = w$m, ndpost = w$nsave * w$thin, nskip = w$burn, keepevery = w$thin,
    keeptrainfits = TRUE, usequants = TRUE, numcut = max(lengths(w$cuts)), verbose = FALSE,
    # Nothing is printed, but the engine refuses a print interval shorter
    # than the thinning interval.
    printevery = 100L * w$thin,
    nchain = 1L, nthread = 1L, sampleronly = TRUE, proposalprobs = probs)
  for (j in seq_len(w$p)) sampler$setCutPoints(w$cuts[[j]], j)

  # What the engine realized, from the documented fields of the sampler.
  control <- sampler$control
  model <- sampler$model
  expected <- if (is.null(probs)) c(birth_death = 0.5, swap = 0.1, change = 0.4, birth = 0.5) else probs
  realized <- c(birth_death = model@p.birth_death, swap = model@p.swap,
                change = model@p.change, birth = model@p.birth)
  ok <- control@n.trees == w$m && control@n.thin == w$thin && control@n.chains == 1L &&
    control@n.threads == 1L && !control@binary &&
    isTRUE(all.equal(model@tree.prior@base, w$alpha, tolerance = 0)) &&
    isTRUE(all.equal(model@tree.prior@power, w$beta, tolerance = 0)) &&
    isTRUE(all.equal(model@resid.prior@df, w$nu, tolerance = 0)) &&
    isTRUE(all.equal(model@resid.prior@quantile, w$q, tolerance = 0)) &&
    isTRUE(all.equal(sampler$data@sigma, w$sigest, tolerance = 0)) &&
    isTRUE(all.equal(unname(realized), unname(expected), tolerance = 0))
  if (!ok) {
    adapter_stop("model_mismatch", "realized_settings",
                 "the sampler does not report the settings that were requested", "initialization")
  }

  # With the opt-in setting benchmark_phases = split (written by the benchmark
  # runner, benchmark/run.jl) burn-in and retained sampling are two calls on
  # the same sampler object, which continues one chain, so that each can be
  # timed; otherwise one call, as in the M4 equivalence runs.
  phases <- NULL
  if (identical(w$settings[["benchmark_phases"]], "split")) {
    c0 <- clock()
    if (w$burn > 0L) sampler$run(w$burn %/% w$thin, 0L)
    c1 <- clock()
    run <- sampler$run(0L, w$nsave)
    c2 <- clock()
    phases <- list(burnin = c1 - c0, sampling_hot = c2 - c1)
  } else {
    run <- sampler$run(w$burn %/% w$thin, w$nsave)
  }

  trees <- sampler$getTrees()
  splits <- trees[trees$var > 0, , drop = FALSE]
  for (j in unique(splits$var)) {
    if (!all(splits$value[splits$var == j] %in% w$cuts[[j]])) {
      adapter_stop("engine_error", "cutpoints_not_honoured",
                   "a split value of the final trees is not one of the supplied cutpoints",
                   "sampling_hot", colnames(w$X)[j])
    }
  }
  if (any(trees$n[trees$var < 0] < 1)) {
    adapter_stop("engine_error", "empty_leaf", "a leaf of the final trees holds no training row",
                 "sampling_hot")
  }
  # The sampler returns one column per draw.
  fits <- t(matrix(run$train, nrow = w$n, ncol = w$nsave))
  list(sigma = as.numeric(run$sigma),
       probe = t(matrix(run$test, nrow = nrow(w$probes), ncol = w$nsave)),
       varcount = t(matrix(run$varcount, nrow = w$p, ncol = w$nsave)),
       loglik = gaussian_loglik(w$y, fits, as.numeric(run$sigma)),
       phases = phases)
}

suppressPackageStartupMessages(library(dbarts))
adapter_main(list(info = info, validate = validate, run_chain = run_chain), script_path())
