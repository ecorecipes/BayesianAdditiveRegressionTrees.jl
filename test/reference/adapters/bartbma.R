#!/usr/bin/env Rscript
# Black-box runs of bartBMA 1.0 for the M9 predictive comparison
# (test/reference/bartbma-comparison-manifest.json). Public interface only;
# the engine is run, not read; defaults as in lab/wiki/specs/bartbma.md.
#
#   Rscript bartbma.R <workload directory>
#
# Reads X.tsv, y.tsv, Xtest.tsv (header rows) and settings.tsv; writes
# preds.tsv (test predictions and the 0.025, 0.5 and 0.975 quantiles of
# pred_ints_exact) and realized.tsv (version, number of models, their BICs).

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
suppressPackageStartupMessages(library(bartBMA))
read_m <- function(name) as.matrix(utils::read.table(file.path(dir, name), header = TRUE, sep = "\t"))
X <- read_m("X.tsv"); y <- as.numeric(read_m("y.tsv")); Xt <- read_m("Xtest.tsv")
settings <- utils::read.table(file.path(dir, "settings.tsv"), header = FALSE, sep = "\t",
                              stringsAsFactors = FALSE)
setting <- function(key) settings[[2]][settings[[1]] == key]
gridpoint <- as.integer(identical(setting("rules"), "grid"))
fit <- bartBMA::bartBMA(x.train = X, y.train = y, x.test = Xt, gridpoint = gridpoint,
                        num_rounds = as.integer(setting("ntrees")))
# pred_ints_exact returns a list whose PI is 3 x ntest (observed).
ints <- t(bartBMA::pred_ints_exact(fit, l_quant = 0.025, u_quant = 0.975, newdata = Xt)$PI)
out <- data.frame(pred = as.numeric(fit$test.preds), lower = ints[, 1], median = ints[, 2],
                  upper = ints[, 3])
utils::write.table(out, file.path(dir, "preds.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
realized <- data.frame(key = c("version", "nmodels", "bic"),
  value = c(as.character(utils::packageVersion("bartBMA")), length(fit$bic),
            paste(format(fit$bic, digits = 17), collapse = ",")))
utils::write.table(realized, file.path(dir, "realized.tsv"), sep = "\t", row.names = FALSE,
                   col.names = FALSE, quote = FALSE)
