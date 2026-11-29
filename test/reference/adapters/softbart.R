#!/usr/bin/env Rscript
# Black-box runs of SoftBart 1.0.3 for the M9 equivalence screen
# (test/reference/m9-softbart-manifest.json). Public interface only
# (Hypers, Opts, MakeForest and its documented methods, softbart_probit);
# the engine is run, not read. The settings passed are those the approved
# specification lists (lab/wiki/specs/softbart.md).
#
#   Rscript softbart.R <workload directory>
#
# The directory holds settings.tsv (key, value), X.tsv (training covariates,
# already in [0, 1] for "forest"), y.tsv (response, or 0/1 labels for
# "probit") and probes.tsv. The script writes draws.tsv (chain, draw, the
# probe predictions, then sigma, sigma_mu, the number of leaves of the
# ensemble and the branch count of every column, where the engine reports
# them) and realized.tsv (what the engine reports of the requested settings).
#
# "forest": a forest object (MakeForest) run one iteration at a time with
# do_gibbs on the response as given; after each kept iteration its state is
# read with get_sigma, get_sigma_mu, get_tree_counts and get_counts.
# "probit": softbart_probit on a data frame of the covariates; it applies its
# own training-row normalisation of the covariates (specification).

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
suppressPackageStartupMessages(library(SoftBart))

read_matrix <- function(name) as.matrix(utils::read.table(file.path(dir, name), header = FALSE))
settings <- utils::read.table(file.path(dir, "settings.tsv"), header = FALSE, sep = "\t",
                              stringsAsFactors = FALSE)
setting <- function(key) settings[[2]][settings[[1]] == key]
num <- function(key) as.numeric(setting(key))
flag <- function(key) identical(setting(key), "true")

model <- setting("model")
X <- read_matrix("X.tsv")
colnames(X) <- paste0("x", seq_len(ncol(X)))
y <- as.numeric(read_matrix("y.tsv"))
probes <- read_matrix("probes.tsv")
colnames(probes) <- colnames(X)
chains <- as.integer(num("chains")); burn <- as.integer(num("burn"))
thin <- as.integer(num("thin")); nsave <- as.integer(num("nsave"))
seed_label <- as.numeric(setting("seed_label"))
ntree <- as.integer(num("ntrees"))
quiet <- function(expr) { utils::capture.output(value <- expr); value }

rows <- list()
realized <- NULL
for (chain in seq_len(chains)) {
  set.seed((seed_label %% 2000000) * 1000 + chain)
  if (model == "forest") {
    hypers <- Hypers(X, y, sigma_hat = num("sigma_hat"), gamma = num("alpha"),
                     beta = num("beta"), width = num("width"), num_tree = ntree,
                     tau_rate = num("tau_rate"), alpha = 1)
    hypers$sigma_mu <- num("sigma_mu")
    opts <- Opts(num_burn = burn, num_thin = thin, num_save = nsave,
                 num_print = 1000000000L,
                 update_sigma = flag("update_sigma"), update_sigma_mu = flag("update_sigma_mu"),
                 update_s = flag("update_s"), update_alpha = flag("update_alpha"),
                 update_beta = FALSE, update_gamma = FALSE,
                 update_tau = flag("update_tau"), update_tau_mean = FALSE,
                 cache_trees = FALSE)
    forest <- MakeForest(hypers, opts, warn = FALSE)
    if (is.null(realized)) {
      realized <- list(sigma = forest$get_sigma(), sigma_mu = forest$get_sigma_mu(),
                       gamma = hypers$gamma, beta = hypers$beta, width = hypers$width,
                       tau_rate = hypers$tau_rate, num_tree = hypers$num_tree,
                       alpha_scale = hypers$alpha_scale, alpha = hypers$alpha,
                       alpha_shape_1 = hypers$alpha_shape_1,
                       alpha_shape_2 = hypers$alpha_shape_2, temperature = hypers$temperature,
                       s = paste(forest$get_s(), collapse = ","))
    }
    kept <- 0L
    for (it in seq_len(burn + thin * nsave)) {
      pred <- quiet(forest$do_gibbs(X, y, probes, 1L))
      if (it > burn && (it - burn) %% thin == 0L) {
        kept <- kept + 1L
        tree_counts <- forest$get_tree_counts()
        leaves <- sum(colSums(as.matrix(tree_counts)) + 1)
        rows[[length(rows) + 1L]] <- c(chain, kept, as.numeric(pred), forest$get_sigma(),
                                       forest$get_sigma_mu(), leaves,
                                       as.numeric(forest$get_counts()))
      }
    }
    realized$ndraws <- kept
    realized$num_gibbs <- forest$num_gibbs
  } else if (model == "probit") {
    data <- data.frame(X)
    data$y <- factor(y, levels = c(0, 1))
    test <- data.frame(probes)
    test$y <- factor(rep(0, nrow(probes)), levels = c(0, 1))
    opts <- Opts(num_burn = burn, num_thin = thin, num_save = nsave,
                 num_print = 1000000000L, cache_trees = FALSE)
    fit <- quiet(softbart_probit(y ~ ., data = data, test_data = test, num_tree = ntree,
                                 k = num("k"), opts = opts, verbose = FALSE))
    p <- as.matrix(fit$p_test)
    counts <- as.matrix(fit$var_counts)
    for (d in seq_len(nrow(p))) {
      rows[[length(rows) + 1L]] <- c(chain, d, p[d, ], NA, fit$sigma_mu[d], NA, counts[d, ])
    }
    realized <- list(ndraws = nrow(p), offset = fit$offset,
                     sigma_mu_first = fit$sigma_mu[1])
  } else {
    stop("unknown model ", model)
  }
}

draws <- do.call(rbind, rows)
header <- c("chain", "draw", paste0("probe_", seq_len(nrow(probes))), "sigma", "sigma_mu",
            "leaves", paste0("count_", seq_len(ncol(draws) - 5L - nrow(probes))))
utils::write.table(draws, file.path(dir, "draws.tsv"), sep = "\t", row.names = FALSE,
                   col.names = header, quote = FALSE)
realized$version <- as.character(utils::packageVersion("SoftBart"))
writeLines(paste(names(realized), vapply(realized, function(v) format(v, digits = 17), ""),
                 sep = "\t"), file.path(dir, "realized.tsv"))
