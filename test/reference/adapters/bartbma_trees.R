#!/usr/bin/env Rscript
# Black-box runs of bartBMA 1.0 for the score-parity checks of backlog gap 20
# (test/reference/bartbma-comparison-manifest.json, "score_parity"). Public
# interface only; the engine is run, not read. Writes the retained models'
# trees as the fit returns them (sumoftrees), so that the package can rescore
# the engine's own models; and, where asked, the exact intervals and the
# treatment effects computed by the engine on those models.
#
#   Rscript bartbma_trees.R <workload directory>
#
# Reads X.tsv, y.tsv (header rows), optional Xtest.tsv, z.tsv and settings.tsv
# (key, value). Writes realized.tsv (version, lambda, sigma, bic), trees.tsv
# (model, tree, node, left, right, var, split, status, mean), and optionally
# pi.tsv (pred_ints_exact on Xtest) and ite.tsv / cate.tsv
# (ITEs_CATT_bartBMA_exact_par on the training covariates).

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
suppressPackageStartupMessages(library(bartBMA))
read_m <- function(name) as.matrix(utils::read.table(file.path(dir, name), header = TRUE, sep = "\t"))
X <- read_m("X.tsv"); y <- as.numeric(read_m("y.tsv"))
settings <- utils::read.table(file.path(dir, "settings.tsv"), header = FALSE, sep = "\t",
                              stringsAsFactors = FALSE)
setting <- function(key, default) {
  v <- settings[[2]][settings[[1]] == key]
  if (length(v) == 0) default else v
}
num_rounds <- as.integer(setting("ntrees", "5"))
gridpoint <- as.integer(identical(setting("rules", "pelt"), "grid"))
spike_tree <- as.integer(setting("spike_tree", "0"))
s_t_hyperprior <- as.integer(setting("s_t_hyperprior", "1"))
precision <- 1e-9
if (identical(setting("outcome", "gaussian"), "probit")) {
  fit <- bartBMA::probit_bartBMA(x.train = X, y.train = y, num_rounds = num_rounds,
                                 gridpoint = gridpoint, spike_tree = spike_tree,
                                 s_t_hyperprior = s_t_hyperprior)
} else {
  fit <- bartBMA::bartBMA(x.train = X, y.train = y, num_rounds = num_rounds,
                          gridpoint = gridpoint, spike_tree = spike_tree,
                          s_t_hyperprior = s_t_hyperprior)
}
f17 <- function(v) formatC(v, digits = 17, format = "g")
realized <- data.frame(key = c("version", "lambda", "sigma", "bic"),
  value = c(as.character(utils::packageVersion("bartBMA")), f17(fit$lambda), f17(fit$sigma),
            paste(f17(fit$bic), collapse = ",")))
utils::write.table(realized, file.path(dir, "realized.tsv"), sep = "\t", row.names = FALSE,
                   col.names = FALSE, quote = FALSE)
rows <- list()
for (m in seq_along(fit$sumoftrees)) {
  trees <- fit$sumoftrees[[m]]
  for (t in seq_along(trees)) {
    tab <- trees[[t]]
    for (r in seq_len(nrow(tab))) {
      rows[[length(rows) + 1]] <- c(m, t, r, tab[r, 1], tab[r, 2], tab[r, 3], f17(tab[r, 4]),
                                    tab[r, 5], f17(tab[r, 6]))
    }
  }
}
out <- do.call(rbind, rows)
colnames(out) <- c("model", "tree", "node", "left", "right", "var", "split", "status", "mean")
utils::write.table(out, file.path(dir, "trees.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
if (file.exists(file.path(dir, "Xtest.tsv"))) {
  Xt <- read_m("Xtest.tsv")
  pi <- bartBMA::pred_ints_exact(fit, l_quant = 0.025, u_quant = 0.975, newdata = Xt,
                                 root_alg_precision = precision)
  ints <- t(pi$PI)
  utils::write.table(data.frame(lower = f17(ints[, 1]), median = f17(ints[, 2]),
                                upper = f17(ints[, 3])),
                     file.path(dir, "pi.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
}
if (file.exists(file.path(dir, "z.tsv"))) {
  # The design is [z, X_c]: the treatment in column 1.
  z <- as.numeric(read_m("z.tsv"))
  Xc <- X[, -1, drop = FALSE]
  r <- bartBMA::ITEs_CATT_bartBMA_exact_par(fit, l_quant = 0.025, u_quant = 0.975,
                                            root_alg_precision = precision,
                                            training_data = Xc, zvec = z)
  ints <- t(r[[1]])
  utils::write.table(data.frame(estimate = f17(as.numeric(r[[2]])), lower = f17(ints[, 1]),
                                median = f17(ints[, 2]), upper = f17(ints[, 3])),
                     file.path(dir, "ite.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
  avg <- function(e, i) c(f17(as.numeric(e)), f17(as.numeric(i)))
  cate <- rbind(c("all", avg(r[[3]], r[[4]])), c("treated", avg(r[[5]], r[[6]])),
                c("control", avg(r[[7]], r[[8]])))
  colnames(cate) <- c("rows", "estimate", "lower", "median", "upper")
  utils::write.table(cate, file.path(dir, "cate.tsv"), sep = "\t", row.names = FALSE,
                     quote = FALSE)
}
