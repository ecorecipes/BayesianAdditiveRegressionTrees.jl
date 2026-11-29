# Run StochTree 0.4.5 on one case of the M7 (part 3) model fixtures through
# its public functions and write what it returned.
#
#   Rscript run-engine-m7-models.R <case directory> <output directory> <R library with stochtree>
#
# The case directory holds, written by make-m7-models-cases.jl:
#   case.txt           key=value lines (function, n, p, num_trees, num_gfr,
#                      num_mcmc, seed and the options below)
#   X.f64le            n * p doubles, column-major
#   y.f64le            n doubles
#   rfx_group.f64le    n doubles holding integer group labels (random effects)
#   rfx_basis.f64le    n * rfx_k doubles, column-major (random effects)
#
# Outputs (raw little-endian doubles unless noted):
#   scalars.f64le        outcome_mean, outcome_scale, sigma2_init, sigma2_leaf_init
#                        (first entry), a_leaf, b_leaf
#   sigma2_global.f64le  one per sweep (empty if not sampled), original scale
#   sigma2_leaf.f64le    one per sweep (empty if not sampled)
#   y_hat_train.f64le    n per sweep, original scale (random effects included)
#   mean_forests.json    the engine's own JSON of the kept mean forests
#   rfx_beta.f64le, rfx_xi.f64le   k * G per sweep (component fastest)
#   rfx_alpha.f64le, rfx_sigma.f64le   k per sweep
#   variance_forests.json, sigma2_x_hat_train.f64le   the kept variance forests
#                        and the conditional variances (n per sweep)
#   engine.txt           package and R versions
#
# One thread and one chain; every sweep is kept (keep_gfr = TRUE, no burn-in).

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("usage: Rscript run-engine-m7-models.R <case directory> <output directory> <R library>")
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
has <- function(key) key %in% names(config)
read_matrix <- function(name, rows, cols) {
  x <- readBin(file.path(case_dir, name), "double", n = rows * cols, size = 8, endian = "little")
  stopifnot(length(x) == rows * cols)
  matrix(x, nrow = rows, ncol = cols)
}

n <- int("n")
p <- int("p")
X <- read_matrix("X.f64le", n, p)
y <- as.vector(read_matrix("y.f64le", n, 1))
rfx_group <- NULL
rfx_basis <- NULL
if (has("rfx_k") && int("rfx_k") > 0) {
  rfx_group <- as.integer(read_matrix("rfx_group.f64le", n, 1))
  rfx_basis <- read_matrix("rfx_basis.f64le", n, int("rfx_k"))
}

Sys.setenv(OMP_NUM_THREADS = "1")
library(stochtree, lib.loc = lib)
stopifnot(as.character(packageVersion("stochtree", lib.loc = lib)) == "0.4.5")

general <- list(
  random_seed = int("seed"),
  standardize = flag("standardize"),
  sample_sigma2_global = flag("sample_sigma2_global"),
  num_threads = 1,
  num_chains = 1,
  keep_every = 1,
  keep_gfr = TRUE
)
mean_forest <- list(
  num_trees = int("num_trees"),
  alpha = num("alpha"),
  beta = num("beta"),
  min_samples_leaf = int("min_samples_leaf"),
  max_depth = int("max_depth"),
  sample_sigma2_leaf = flag("sample_sigma2_leaf")
)

variance_forest <- list(num_trees = 0)
if (has("num_trees_variance")) {
  variance_forest <- list(
    num_trees = int("num_trees_variance"),
    alpha = num("alpha_variance"),
    beta = num("beta_variance"),
    min_samples_leaf = int("min_samples_leaf_variance"),
    max_depth = int("max_depth_variance")
  )
}

model <- suppressWarnings(bart(
  X_train = X, y_train = y,
  rfx_group_ids_train = rfx_group, rfx_basis_train = rfx_basis,
  num_gfr = int("num_gfr"), num_burnin = 0, num_mcmc = int("num_mcmc"),
  general_params = general, mean_forest_params = mean_forest,
  variance_forest_params = variance_forest
))

put <- function(name, x) {
  writeBin(as.double(x), file.path(out_dir, name), size = 8, endian = "little")
}
params <- model$model_params
or_nan <- function(x) if (is.null(x)) NaN else as.double(x)[[1]]
put("scalars.f64le", c(
  or_nan(params$outcome_mean), or_nan(params$outcome_scale), or_nan(params$sigma2_init),
  or_nan(params$sigma2_leaf_init), or_nan(params$a_leaf), or_nan(params$b_leaf)
))
put("sigma2_global.f64le", if (is.null(model$sigma2_global_samples)) numeric(0) else model$sigma2_global_samples)
put("sigma2_leaf.f64le", if (is.null(model$sigma2_leaf_samples)) numeric(0) else model$sigma2_leaf_samples)
put("y_hat_train.f64le", model$y_hat_train)
if (!is.null(model$mean_forests)) {
  invisible(model$mean_forests$save_json(file.path(out_dir, "mean_forests.json")))
}
if (!is.null(model$variance_forests)) {
  invisible(model$variance_forests$save_json(file.path(out_dir, "variance_forests.json")))
  put("sigma2_x_hat_train.f64le", model$sigma2_x_hat_train)
}
if (!is.null(rfx_group)) {
  samples <- model$rfx_samples$extract_parameter_samples()
  put("rfx_beta.f64le", samples$beta_samples)
  put("rfx_xi.f64le", samples$xi_samples)
  put("rfx_alpha.f64le", samples$alpha_samples)
  put("rfx_sigma.f64le", samples$sigma_samples)
}
writeLines(c(
  paste0("stochtree=", as.character(packageVersion("stochtree", lib.loc = lib))),
  paste0("r=", R.version.string),
  paste0("platform=", R.version$platform)
), file.path(out_dir, "engine.txt"))
