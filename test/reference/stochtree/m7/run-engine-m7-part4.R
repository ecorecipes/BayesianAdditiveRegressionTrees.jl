# Run StochTree 0.4.5 on one case of the M7 (part 4) fixtures through its
# public functions and write what it returned.
#
#   Rscript run-engine-m7-part4.R <case directory> <output directory> <R library with stochtree>
#
# The case directory holds, written by make-m7-part4-cases.jl:
#   case.txt     key=value lines (function = bcf or cloglog, n, p, seed and the options)
#   X.f64le      n * p doubles, column-major
#   y.f64le      n doubles (integer labels for cloglog)
#   z.f64le      n doubles, the treatment (bcf)
#   pi.f64le     n doubles, the supplied propensity (bcf, unless propensity_covariate = none)
#
# Outputs (raw little-endian doubles):
#   bcf:     scalars.f64le (outcome_mean, outcome_scale, initial sigma2,
#            initial leaf scales of the two forests, b_leaf of the two forests),
#            sigma2_global, sigma2_leaf_mu, sigma2_leaf_tau (one per sweep,
#            empty if not sampled), mu_hat_train, tau_hat_train, y_hat_train
#            (n per sweep), mu_forests.json, tau_forests.json
#   cloglog: y_hat_train (n per sweep, the forest's linear predictor),
#            cutpoints (K - 1 per sweep: the cutpoint draws, also for a binary
#            outcome, read from the model's own sample array), mean_forests.json
#   engine.txt   package and R versions
#
# One thread and one chain; every sweep is kept (keep_gfr = TRUE, no burn-in).

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("usage: Rscript run-engine-m7-part4.R <case directory> <output directory> <R library>")
}
case_dir <- args[[1]]
out_dir <- args[[2]]
lib <- args[[3]]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

lines <- readLines(file.path(case_dir, "case.txt"))
lines <- lines[nzchar(lines) & !startsWith(lines, "#")]
kv <- strsplit(lines, "=", fixed = TRUE)
config <- setNames(vapply(kv, function(x) x[[2]], ""), vapply(kv, function(x) x[[1]], ""))
num <- function(key) as.numeric(config[[key]])
int <- function(key) as.integer(config[[key]])
flag <- function(key) config[[key]] == "true"
read_matrix <- function(name, rows, cols) {
  x <- readBin(file.path(case_dir, name), "double", n = rows * cols, size = 8, endian = "little")
  stopifnot(length(x) == rows * cols)
  matrix(x, nrow = rows, ncol = cols)
}
put <- function(name, x) {
  writeBin(as.double(x), file.path(out_dir, name), size = 8, endian = "little")
}

n <- int("n")
p <- int("p")
X <- read_matrix("X.f64le", n, p)
y <- as.vector(read_matrix("y.f64le", n, 1))

Sys.setenv(OMP_NUM_THREADS = "1")
library(stochtree, lib.loc = lib)
stopifnot(as.character(packageVersion("stochtree", lib.loc = lib)) == "0.4.5")

if (config[["function"]] == "bcf") {
  z <- as.vector(read_matrix("z.f64le", n, 1))
  propensity <- NULL
  if (config[["propensity_covariate"]] != "none") {
    propensity <- as.vector(read_matrix("pi.f64le", n, 1))
  }
  general <- list(
    random_seed = int("seed"),
    standardize = flag("standardize"),
    sample_sigma2_global = flag("sample_sigma2_global"),
    propensity_covariate = config[["propensity_covariate"]],
    adaptive_coding = flag("adaptive_coding"),
    num_threads = 1,
    num_chains = 1,
    keep_every = 1,
    keep_gfr = TRUE
  )
  mu <- list(
    num_trees = int("num_trees_mu"), alpha = num("alpha_mu"), beta = num("beta_mu"),
    min_samples_leaf = int("min_samples_leaf_mu"), max_depth = int("max_depth_mu"),
    sample_sigma2_leaf = flag("sample_sigma2_leaf_mu")
  )
  tau <- list(
    num_trees = int("num_trees_tau"), alpha = num("alpha_tau"), beta = num("beta_tau"),
    min_samples_leaf = int("min_samples_leaf_tau"), max_depth = int("max_depth_tau"),
    sample_sigma2_leaf = flag("sample_sigma2_leaf_tau"),
    sample_intercept = flag("sample_intercept")
  )
  model <- suppressWarnings(bcf(
    X_train = X, Z_train = z, y_train = y, propensity_train = propensity,
    num_gfr = int("num_gfr"), num_burnin = 0, num_mcmc = int("num_mcmc"),
    general_params = general, prognostic_forest_params = mu,
    treatment_effect_forest_params = tau
  ))
  params <- model$model_params
  or_nan <- function(x) if (is.null(x)) NaN else as.double(x)[[1]]
  put("scalars.f64le", c(
    or_nan(params$outcome_mean), or_nan(params$outcome_scale), or_nan(params$initial_sigma2),
    or_nan(params$initial_sigma2_leaf_mu), or_nan(params$initial_sigma2_leaf_tau),
    or_nan(params$b_leaf_mu), or_nan(params$b_leaf_tau)
  ))
  put("sigma2_global.f64le", if (is.null(model$sigma2_global_samples)) numeric(0) else model$sigma2_global_samples)
  put("sigma2_leaf_mu.f64le", if (is.null(model$sigma2_leaf_mu_samples)) numeric(0) else model$sigma2_leaf_mu_samples)
  put("sigma2_leaf_tau.f64le", if (is.null(model$sigma2_leaf_tau_samples)) numeric(0) else model$sigma2_leaf_tau_samples)
  put("mu_hat_train.f64le", model$mu_hat_train)
  put("tau_hat_train.f64le", model$tau_hat_train)
  put("y_hat_train.f64le", model$y_hat_train)
  invisible(model$forests_mu$save_json(file.path(out_dir, "mu_forests.json")))
  invisible(model$forests_tau$save_json(file.path(out_dir, "tau_forests.json")))
} else if (config[["function"]] == "cloglog") {
  general <- list(
    random_seed = int("seed"),
    sample_sigma2_global = FALSE,
    num_threads = 1,
    num_chains = 1,
    keep_every = 1,
    keep_gfr = TRUE,
    outcome_model = OutcomeModel(outcome = config[["outcome"]], link = "cloglog")
  )
  mean_forest <- list(
    num_trees = int("num_trees"), alpha = num("alpha"), beta = num("beta"),
    min_samples_leaf = int("min_samples_leaf"), max_depth = int("max_depth"),
    sample_sigma2_leaf = FALSE
  )
  model <- suppressWarnings(bart(
    X_train = X, y_train = y,
    num_gfr = int("num_gfr"), num_burnin = 0, num_mcmc = int("num_mcmc"),
    general_params = general, mean_forest_params = mean_forest
  ))
  put("y_hat_train.f64le", model$y_hat_train)
  # bart() returns the cutpoint draws for an ordinal outcome only; for a binary
  # outcome the single cutpoint is drawn and then fixed at zero, so the array
  # would hold zeros.
  if (!is.null(model$cloglog_cutpoint_samples)) {
    put("cutpoints.f64le", model$cloglog_cutpoint_samples)
  } else {
    put("cutpoints.f64le", numeric(0))
  }
  invisible(model$mean_forests$save_json(file.path(out_dir, "mean_forests.json")))
} else {
  stop("unknown function ", config[["function"]])
}
writeLines(c(
  paste0("stochtree=", as.character(packageVersion("stochtree", lib.loc = lib))),
  paste0("r=", R.version.string),
  paste0("platform=", R.version$platform)
), file.path(out_dir, "engine.txt"))
