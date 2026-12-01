#!/usr/bin/env Rscript
# Black-box adapter for the sampled-leaf-variance screen
# (test/reference/leaf-scale-manifest.json): StochTree 0.4.5's bart with
# sample_sigma2_leaf = TRUE, through the documented R interface only.
#
#   Rscript stochtree_leaf_scale.R <work directory> <output.tsv>
#
# The work directory, written by test/reference/run_leaf_scale_screen.jl,
# holds
#   settings.tsv   key <TAB> value
#   data.tsv       columns x1, x2, y (header row)
#   probes.tsv     columns x1, x2 (header row)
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
probes <- read.delim(file.path(work, "probes.tsv"))
stopifnot(identical(utils::packageDescription("stochtree")$Version, "0.4.5"))

X <- as.matrix(data[, c("x1", "x2")])
P <- as.matrix(probes[, c("x1", "x2")])
sdy <- sd(data$y)
seeds <- as.integer(strsplit(S[["seeds"]], ",")[[1]])
rows <- list()
for (seed in seeds) {
  general <- list(random_seed = seed, num_threads = 1, standardize = TRUE,
                  sigma2_global_shape = num("sigma2_shape"),
                  sigma2_global_scale = num("sigma2_scale"))
  fit <- bart(X_train = X, y_train = data$y, X_test = P,
              num_gfr = 0, num_burnin = num("nburn"), num_mcmc = num("nsave"),
              general_params = general,
              mean_forest_params = list(num_trees = num("ntrees"), alpha = 0.95, beta = 2,
                                        min_samples_leaf = 1, max_depth = -1,
                                        sample_sigma2_leaf = TRUE,
                                        sigma2_leaf_shape = num("leaf_shape"),
                                        sigma2_leaf_scale = num("leaf_scale"),
                                        sigma2_leaf_init = num("leaf_init")))
  stopifnot(length(fit$sigma2_leaf_samples) == num("nsave"))
  f <- rowMeans(fit$y_hat_test)
  for (q in seq_len(nrow(P))) {
    rows[[length(rows) + 1]] <- data.frame(seed = seed,
      functional = sprintf("f_x%.1f", P[q, 1]), value = f[q])
  }
  rows[[length(rows) + 1]] <- data.frame(seed = seed, functional = "sigma",
                                         value = mean(sqrt(fit$sigma2_global_samples)))
  rows[[length(rows) + 1]] <- data.frame(seed = seed, functional = "leaf_sd",
                                         value = mean(sqrt(fit$sigma2_leaf_samples)) * sdy)
}
write.table(do.call(rbind, rows), out, sep = "\t", quote = FALSE, row.names = FALSE)
