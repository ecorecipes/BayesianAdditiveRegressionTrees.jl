#!/usr/bin/env Rscript
# Black-box fits of survival::survreg (survival 3.8.6, R 4.6.0) for the
# survival-regression fixture of backlog gap 31
# (test/fixtures/survreg-survival-3.8.6/, written by
# test/reference/make_survreg_fixture.jl). Public interface only.
#
#   Rscript survreg_fixture.R <directory>
#
# The directory holds cases.tsv (case id, distribution, number of covariates,
# data file) and one data file per case (columns: time, status, x1, ...).
# The script writes results.tsv: case id, then the coefficients, the scale,
# the log-likelihood and the standard errors (coefficients, then log scale
# when it is estimated), each with 17 significant digits, and the number of
# iterations survreg reports.

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
suppressPackageStartupMessages(library(survival))
cases <- utils::read.table(file.path(dir, "cases.tsv"), header = TRUE, sep = "\t",
                           stringsAsFactors = FALSE)
fmt <- function(x) paste(sprintf("%.17g", x), collapse = ",")
out <- character(0)
for (i in seq_len(nrow(cases))) {
  d <- utils::read.table(file.path(dir, cases$file[i]), header = TRUE, sep = "\t")
  p <- cases$p[i]
  rhs <- if (p == 0) "1" else paste0("x", seq_len(p), collapse = " + ")
  formula <- stats::as.formula(paste("Surv(time, status) ~", rhs))
  fit <- survreg(formula, data = d, dist = cases$distribution[i],
                 control = survreg.control(rel.tolerance = 1e-15, maxiter = 500))
  out <- c(out, paste(cases$id[i], fmt(coef(fit)), fmt(fit$scale), fmt(fit$loglik[2]),
                      fmt(sqrt(diag(vcov(fit)))), fit$iter, sep = "\t"))
}
writeLines(c(paste("id", "coef", "scale", "loglik", "stderror", "iter", sep = "\t"), out),
           file.path(dir, "results.tsv"))
cat("R", R.version$major, ".", R.version$minor, " survival ",
    as.character(utils::packageVersion("survival")), "\n", sep = "")
