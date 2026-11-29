#!/usr/bin/env Rscript
# Black-box runs of bartMachine 1.4.2 for the M9 equivalence screen
# (test/reference/bartmachine-equivalence-manifest.json). Public interface
# only; the engine is run, not read. The settings passed are those the
# approved specification lab/wiki/specs/bartmachine.md lists.
#
#   Rscript bartmachine.R <workload directory>
#
# The directory holds settings.tsv (key, value), X.tsv and probes.tsv
# (predictors, header row, NA for a missing value) and y.tsv (response,
# header row). By `task`:
#
#   draws        one fit per chain; writes draws.tsv: chain, draw, f at each
#                probe (original units), sigma2 (original units squared) and
#                the split count of each model-matrix column; and
#                columns.tsv, the engine's model-matrix column names.
#   selection    var_selection_by_permute on a fit; writes selection.tsv
#                (threshold, column name) and props.tsv (observed and the
#                permutation matrix).
#   interaction  interaction_investigator on a fit; writes interaction.tsv
#                (replicate, a, b, count) with the raw counts.
#
# realized.tsv records what the engine reports of the requested settings.

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
settings <- utils::read.table(file.path(dir, "settings.tsv"), header = FALSE, sep = "\t",
                              stringsAsFactors = FALSE)
setting <- function(key) settings[[2]][settings[[1]] == key]
num <- function(key) as.numeric(setting(key))
flag <- function(key) identical(setting(key), "true")
# The Java heap: 4g unless the plan names another size (amendment 2 of the
# manifest: 125,000 iterations of 50 trees need more than 4g). The heap
# does not enter the engine's draws.
heap <- if (length(setting("java_heap")) == 1) setting("java_heap") else "4g"
# bartMachine 1.4.2's Java code uses the incubator vector API; without the
# module the first model fails with NoClassDefFoundError (observed).
options(java.parameters = c(paste0("-Xmx", heap), "--add-modules=jdk.incubator.vector"))
suppressPackageStartupMessages(library(bartMachine))
read_frame <- function(name) utils::read.table(file.path(dir, name), header = TRUE, sep = "\t",
                                               na.strings = "NA")

X <- read_frame("X.tsv")
y <- read_frame("y.tsv")[[1]]
probes <- read_frame("probes.tsv")
task <- setting("task")
seed_label <- as.numeric(setting("seed_label"))
chain_seed <- function(chain) (seed_label %% 2000000) * 1000 + chain

build <- function(seed, ntrees = as.integer(num("ntrees")), burn = as.integer(num("burn")),
                  nsave = as.integer(num("nsave"))) {
  set.seed(seed)
  bartMachine(X = X, y = y, num_trees = ntrees, num_burn_in = burn,
    num_iterations_after_burn_in = nsave, alpha = num("alpha"), beta = num("beta"),
    k = num("k"), q = num("q"), nu = num("nu"), use_missing_data = TRUE,
    use_missing_data_dummies_as_covars = flag("indicators"), use_xoshiro = flag("xoshiro"),
    run_in_sample = FALSE, seed = seed, verbose = FALSE)
}

realized <- list()
if (task == "draws") {
  rows <- list()
  # thin: the engine runs nsave * thin iterations after burn-in and every
  # thin-th is kept (the engine has no thinning of its own).
  thin <- if (length(setting("thin")) == 1) as.integer(num("thin")) else 1L
  nsave <- as.integer(num("nsave"))
  keep <- seq.int(thin, nsave * thin, by = thin)
  for (chain in seq_len(as.integer(num("chains")))) {
    bm <- build(chain_seed(chain), nsave = nsave * thin)
    post <- bart_machine_get_posterior(bm, probes)$y_hat_posterior_samples[, keep, drop = FALSE]
    sig <- get_sigsqs(bm)[keep]
    counts <- get_var_counts_over_chain(bm, type = "splits")[keep, , drop = FALSE]
    f <- t(post)
    colnames(f) <- paste0("f", seq_len(ncol(f)))
    colnames(counts) <- paste0("count:", colnames(counts))
    rows[[chain]] <- data.frame(chain = chain, draw = seq_len(nrow(f)), f, sigma2 = sig,
                                counts, check.names = FALSE)
    realized$columns <- paste(colnames(bm$model_matrix_training_data)[
      seq_len(ncol(bm$model_matrix_training_data) - 1)], collapse = ",")
    realized$ndraws <- nrow(f)
    realized$nsigsq <- length(sig)
    realized$num_trees <- bm$num_trees
    realized$thin <- thin
    if (thin > 1) {
      # Release the fit's Java objects before the next chain (long plans).
      rm(bm); invisible(gc())
    }
  }
  out <- do.call(rbind, rows)
  utils::write.table(out, file.path(dir, "draws.tsv"), sep = "\t", row.names = FALSE,
                     quote = FALSE)
} else if (task == "selection") {
  bm <- build(chain_seed(1))
  set.seed(chain_seed(2))
  sel <- var_selection_by_permute(bm, num_reps_for_avg = as.integer(num("nreplicates")),
    num_permute_samples = as.integer(num("npermutations")),
    num_trees_for_permute = as.integer(num("ntrees_permute")), alpha = num("sel_alpha"),
    plot = FALSE)
  out <- rbind(
    data.frame(threshold = "local", column = sel$important_vars_local_names),
    data.frame(threshold = "global_max", column = sel$important_vars_global_max_names),
    data.frame(threshold = "global_se", column = sel$important_vars_global_se_names))
  utils::write.table(out, file.path(dir, "selection.tsv"), sep = "\t", row.names = FALSE,
                     quote = FALSE)
  props <- rbind(sel$var_true_props_avg, sel$permute_mat)
  utils::write.table(data.frame(row = c("observed", paste0("perm", seq_len(nrow(props) - 1))),
                                props, check.names = FALSE),
                     file.path(dir, "props.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
} else if (task == "interaction") {
  bm <- build(chain_seed(1))
  set.seed(chain_seed(2))
  inter <- interaction_investigator(bm, plot = FALSE,
    num_replicates_for_avg = as.integer(num("nreplicates")),
    num_trees_bottleneck = as.integer(num("ntrees_bottleneck")))
  counts <- inter$interaction_counts
  names <- dimnames(counts)[[1]]
  if (is.null(names)) names <- colnames(bm$model_matrix_training_data)[seq_len(dim(counts)[1])]
  rows <- list()
  for (r in seq_len(dim(counts)[3])) for (a in seq_len(dim(counts)[1]))
    for (b in seq_len(dim(counts)[2])) {
      rows[[length(rows) + 1]] <- data.frame(replicate = r, a = names[a], b = names[b],
                                             count = counts[a, b, r])
    }
  utils::write.table(do.call(rbind, rows), file.path(dir, "interaction.tsv"), sep = "\t",
                     row.names = FALSE, quote = FALSE)
} else {
  stop("unknown task ", task)
}
realized$version <- as.character(utils::packageVersion("bartMachine"))
utils::write.table(data.frame(key = names(realized), value = unlist(lapply(realized, as.character))),
                   file.path(dir, "realized.tsv"), sep = "\t", row.names = FALSE,
                   col.names = FALSE, quote = FALSE)
