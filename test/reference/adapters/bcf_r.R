#!/usr/bin/env Rscript
# Black-box adapter for the P2 screen of bcf against R's bcf 2.0.2
# (test/reference/bcf-r-manifest.json): one chain of bcf() with the
# workload's include_pi, x_moderate and learned scales, then predict.bcf at
# the probes, through the documented R interface only (bcf is GPL; its source
# is not read).
#
#   Rscript bcf_r.R <work directory> <seed> <output.tsv>
#
# The work directory, written by test/reference/run_bcf_r_screen.jl, holds
#   settings.tsv   key <TAB> value
#   data.tsv       columns x1, x2, x3, z, y, pi (header row)
#   probes.tsv     columns id, kind, x1, x2, x3, pi (header row); kind is mu
#                  or cate
# The output has one row per functional: seed <TAB> functional <TAB> value,
# each value the chain's posterior mean. The chain's tree files are written
# to a directory of their own under the work directory and deleted after
# prediction. Only base R and the engine are used.

suppressMessages(library(bcf))

args <- commandArgs(trailingOnly = TRUE)
work <- args[1]
seed <- as.integer(args[2])
out <- args[3]
settings <- read.delim(file.path(work, "settings.tsv"), header = FALSE,
                       colClasses = "character")
S <- setNames(settings[[2]], settings[[1]])
num <- function(key) as.numeric(S[[key]])
flag <- function(key) identical(S[[key]], "true")
data <- read.delim(file.path(work, "data.tsv"))
probes <- read.delim(file.path(work, "probes.tsv"),
                     colClasses = c(id = "character", kind = "character"))
stopifnot(identical(utils::packageDescription("bcf")$Version, "2.0.2"))

X <- as.matrix(data[, c("x1", "x2", "x3")])
moderate_cols <- strsplit(S[["x_moderate"]], ",")[[1]]
Xm <- as.matrix(data[, moderate_cols, drop = FALSE])
P <- as.matrix(probes[, c("x1", "x2", "x3")])
Pm <- as.matrix(probes[, moderate_cols, drop = FALSE])

trees <- file.path(work, sprintf("trees-%d", seed))
dir.create(trees, showWarnings = FALSE)
fit <- bcf(y = data$y, z = data$z, x_control = X, x_moderate = Xm, pihat = data$pi,
           random_seed = seed, n_chains = 1, n_threads = 1,
           nburn = as.integer(num("nburn")), nsim = as.integer(num("nsim")), nthin = 1,
           ntree_control = as.integer(num("ntree_control")),
           ntree_moderate = as.integer(num("ntree_moderate")),
           lambda = num("lambda"), nu = num("nu"), include_pi = S[["include_pi"]],
           use_muscale = flag("use_muscale"), use_tauscale = flag("use_tauscale"),
           save_tree_directory = trees, log_file = file.path(trees, "log.txt"),
           verbose = FALSE)
nsim <- as.integer(num("nsim"))
stopifnot(nrow(fit$tau) == nsim, ncol(fit$tau) == nrow(data), length(fit$sigma) == nsim)

zp <- rep(c(0, 1), length.out = nrow(P))
p <- predict(fit, x_predict_control = P, x_predict_moderate = Pm, pi_pred = probes$pi,
             z_pred = zp, save_tree_directory = trees, n_cores = 1, verbose = FALSE,
             log_file = file.path(trees, "predict-log.txt"))
unlink(trees, recursive = TRUE)

values <- list()
for (i in seq_len(nrow(probes))) {
  id <- probes$id[i]
  values[[id]] <- if (probes$kind[i] == "mu") mean(p$mu[, i]) else mean(p$tau[, i])
}
values[["ate"]] <- mean(rowMeans(fit$tau))
values[["sigma"]] <- mean(fit$sigma)
if (flag("use_muscale")) values[["abs_m"]] <- mean(abs(fit$mu_scale))
values[["abs_b"]] <- mean(abs(fit$tau_scale))
# Two consistency checks of the returned draws (the note): tau_scale is
# b1 - b0, and yhat = mu + z tau on the training rows.
values[["check_tau_scale"]] <- max(abs(fit$tau_scale - (fit$b1 - fit$b0)))
values[["check_yhat"]] <- max(abs(fit$mu + sweep(fit$tau, 2, data$z, `*`) - fit$yhat))

lines <- vapply(names(values), function(k) {
  sprintf("%d\t%s\t%s", seed, k, format(values[[k]], digits = 17))
}, "")
writeLines(c("seed\tfunctional\tvalue", lines), out)
