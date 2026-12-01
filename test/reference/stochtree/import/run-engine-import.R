# Backlog gap 30: fixtures for reading a model saved by StochTree 0.4.5.
#
#   Rscript --vanilla run-engine-import.R <output directory>
#
# For every case: fit a small model with StochTree's public bart() or bcf(),
# save it with saveBARTModelToJsonFile / saveBCFModelToJsonFile, reload it
# from that file with createBARTModelFromJsonFile / createBCFModelFromJsonFile,
# and write what the reloaded model's predict() returns on new rows. Every
# number is written with 17 significant digits ("%.17g"), which round-trips
# a double. Driven by generate-import-fixtures.sh.
#
# Files per case <name>: <name>.model.json (the saved model, as StochTree
# wrote it), <name>.inputs.csv (the new rows: X, then the treatment, the
# propensity or the basis columns where the case has them; one header line),
# and <name>.<term>.<scale>.csv (the posterior draws, rows by samples, no
# header).

suppressPackageStartupMessages(library(stochtree))
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1)
out <- args[[1]]
dir.create(out, showWarnings = FALSE, recursive = TRUE)

write_numbers <- function(m, path) {
  m <- as.matrix(m)
  lines <- apply(m, 1, function(r) paste(sprintf("%.17g", r), collapse = ","))
  writeLines(lines, path)
}

write_inputs <- function(cols, path) {
  m <- do.call(cbind, cols)
  lines <- c(paste(names(cols), collapse = ","),
    apply(m, 1, function(r) paste(sprintf("%.17g", r), collapse = ",")))
  writeLines(lines, path)
}

save_predictions <- function(name, pred, terms) {
  for (term in names(terms)) {
    write_numbers(pred[[terms[[term]]]], file.path(out, paste0(name, ".", term)))
  }
}

n <- 60
n_test <- 25
p <- 4
make_x <- function(n) {
  X <- matrix(runif(n * p), n, p)
  X[, 4] <- round(X[, 4], 1)    # ties at split values
  X
}

# ---- 1. Gaussian BART, two chains after grow-from-root sweeps ---------------
set.seed(301)
X <- make_x(n)
y <- 2 * X[, 1] + sin(3 * X[, 2]) + rnorm(n, sd = 0.2)
X_test <- make_x(n_test)
X_test[1:5, 4] <- X[1:5, 4]
m <- bart(X, y, num_gfr = 3, num_burnin = 5, num_mcmc = 6,
  general_params = list(random_seed = 11, num_chains = 2),
  mean_forest_params = list(num_trees = 6))
saveBARTModelToJsonFile(m, file.path(out, "bart_gaussian.model.json"))
r <- createBARTModelFromJsonFile(file.path(out, "bart_gaussian.model.json"))
write_inputs(list(x1 = X_test[, 1], x2 = X_test[, 2], x3 = X_test[, 3], x4 = X_test[, 4]),
  file.path(out, "bart_gaussian.inputs.csv"))
pred <- predict(r, X_test, type = "posterior", terms = "all")
write_numbers(pred$y_hat, file.path(out, "bart_gaussian.y_hat.linear.csv"))
write_numbers(pred$mean_forest_predictions, file.path(out, "bart_gaussian.mean_forest.linear.csv"))

# ---- 2. Probit BART ----------------------------------------------------------
set.seed(302)
X <- make_x(n)
z <- as.numeric(X[, 1] + rnorm(n, sd = 0.3) > 0.5)
X_test <- make_x(n_test)
m <- bart(X, z, num_gfr = 0, num_burnin = 10, num_mcmc = 8,
  general_params = list(random_seed = 12,
    outcome_model = OutcomeModel(outcome = "binary", link = "probit")),
  mean_forest_params = list(num_trees = 5))
saveBARTModelToJsonFile(m, file.path(out, "bart_probit.model.json"))
r <- createBARTModelFromJsonFile(file.path(out, "bart_probit.model.json"))
write_inputs(list(x1 = X_test[, 1], x2 = X_test[, 2], x3 = X_test[, 3], x4 = X_test[, 4]),
  file.path(out, "bart_probit.inputs.csv"))
pred <- predict(r, X_test, type = "posterior", terms = "y_hat", scale = "linear")
write_numbers(pred, file.path(out, "bart_probit.y_hat.linear.csv"))
pred <- predict(r, X_test, type = "posterior", terms = "y_hat", scale = "probability")
write_numbers(pred, file.path(out, "bart_probit.y_hat.probability.csv"))

# ---- 3. Mean and variance forests (heteroskedastic) --------------------------
set.seed(303)
X <- make_x(n)
y <- X[, 1] + rnorm(n, sd = 0.1 + X[, 2])
X_test <- make_x(n_test)
m <- bart(X, y, num_gfr = 2, num_burnin = 5, num_mcmc = 6,
  general_params = list(random_seed = 13, sample_sigma2_global = FALSE),
  mean_forest_params = list(num_trees = 5),
  variance_forest_params = list(num_trees = 4))
saveBARTModelToJsonFile(m, file.path(out, "bart_variance.model.json"))
r <- createBARTModelFromJsonFile(file.path(out, "bart_variance.model.json"))
write_inputs(list(x1 = X_test[, 1], x2 = X_test[, 2], x3 = X_test[, 3], x4 = X_test[, 4]),
  file.path(out, "bart_variance.inputs.csv"))
pred <- predict(r, X_test, type = "posterior", terms = "all")
write_numbers(pred$y_hat, file.path(out, "bart_variance.y_hat.linear.csv"))
write_numbers(pred$variance_forest_predictions,
  file.path(out, "bart_variance.variance_forest.linear.csv"))

# ---- 4. Leaf regression on one and on two basis columns ----------------------
for (k in 1:2) {
  set.seed(303 + k)
  X <- make_x(n)
  W <- matrix(runif(n * k), n, k)
  y <- X[, 1] * W[, 1] + (if (k == 2) 2 * W[, 2] else 0) + rnorm(n, sd = 0.1)
  X_test <- make_x(n_test)
  W_test <- matrix(runif(n_test * k), n_test, k)
  m <- bart(X, y, leaf_basis_train = W, num_gfr = 2, num_burnin = 4, num_mcmc = 5,
    general_params = list(random_seed = 13 + k),
    mean_forest_params = list(num_trees = 4, sample_sigma2_leaf = FALSE))
  name <- paste0("bart_basis", k)
  saveBARTModelToJsonFile(m, file.path(out, paste0(name, ".model.json")))
  r <- createBARTModelFromJsonFile(file.path(out, paste0(name, ".model.json")))
  cols <- list(x1 = X_test[, 1], x2 = X_test[, 2], x3 = X_test[, 3], x4 = X_test[, 4])
  for (j in 1:k) cols[[paste0("w", j)]] <- W_test[, j]
  write_inputs(cols, file.path(out, paste0(name, ".inputs.csv")))
  pred <- predict(r, X_test, leaf_basis = W_test, type = "posterior", terms = "y_hat")
  write_numbers(pred, file.path(out, paste0(name, ".y_hat.linear.csv")))
}

# ---- 5. BCF, binary treatment, adaptive coding, given propensity ------------
set.seed(306)
X <- make_x(n)
pi_x <- 0.2 + 0.6 * X[, 1]
Z <- rbinom(n, 1, pi_x)
y <- X[, 2] + (1 + X[, 3]) * Z + rnorm(n, sd = 0.2)
X_test <- make_x(n_test)
pi_test <- 0.2 + 0.6 * X_test[, 1]
Z_test <- rbinom(n_test, 1, pi_test)
m <- bcf(X, Z, y, propensity_train = pi_x, num_gfr = 2, num_burnin = 5, num_mcmc = 6,
  general_params = list(random_seed = 16, adaptive_coding = TRUE),
  prognostic_forest_params = list(num_trees = 5),
  treatment_effect_forest_params = list(num_trees = 3))
saveBCFModelToJsonFile(m, file.path(out, "bcf_binary.model.json"))
r <- createBCFModelFromJsonFile(file.path(out, "bcf_binary.model.json"))
write_inputs(list(x1 = X_test[, 1], x2 = X_test[, 2], x3 = X_test[, 3], x4 = X_test[, 4],
  z = Z_test, propensity = pi_test), file.path(out, "bcf_binary.inputs.csv"))
pred <- predict(r, X_test, Z_test, propensity = pi_test, type = "posterior", terms = "all")
write_numbers(pred$y_hat, file.path(out, "bcf_binary.y_hat.linear.csv"))
write_numbers(pred$prognostic_function, file.path(out, "bcf_binary.prognostic_function.linear.csv"))
write_numbers(pred$cate, file.path(out, "bcf_binary.cate.linear.csv"))

# ---- 6. BCF, continuous treatment, internal propensity model, propensity in
#         both forests, variance forest ------------------------------------------
set.seed(307)
X <- make_x(n)
Z <- X[, 1] + rnorm(n, sd = 0.3)
y <- X[, 2] + 0.5 * X[, 3] * Z + rnorm(n, sd = 0.2 + 0.3 * X[, 4])
X_test <- make_x(n_test)
Z_test <- X_test[, 1] + rnorm(n_test, sd = 0.3)
m <- bcf(X, Z, y, num_gfr = 2, num_burnin = 5, num_mcmc = 6,
  general_params = list(random_seed = 17, propensity_covariate = "both",
    sample_sigma2_global = FALSE),
  prognostic_forest_params = list(num_trees = 4),
  treatment_effect_forest_params = list(num_trees = 3),
  variance_forest_params = list(num_trees = 3))
saveBCFModelToJsonFile(m, file.path(out, "bcf_continuous.model.json"))
r <- createBCFModelFromJsonFile(file.path(out, "bcf_continuous.model.json"))
write_inputs(list(x1 = X_test[, 1], x2 = X_test[, 2], x3 = X_test[, 3], x4 = X_test[, 4],
  z = Z_test), file.path(out, "bcf_continuous.inputs.csv"))
pred <- predict(r, X_test, Z_test, type = "posterior", terms = "all")
write_numbers(pred$y_hat, file.path(out, "bcf_continuous.y_hat.linear.csv"))
write_numbers(pred$prognostic_function, file.path(out, "bcf_continuous.prognostic_function.linear.csv"))
write_numbers(pred$cate, file.path(out, "bcf_continuous.cate.linear.csv"))
write_numbers(pred$variance_forest_predictions,
  file.path(out, "bcf_continuous.variance_forest.linear.csv"))

writeLines(c(
  paste0("stochtree_version=", as.character(packageVersion("stochtree"))),
  paste0("r_version=", R.version.string)
), file.path(out, "engine.txt"))
