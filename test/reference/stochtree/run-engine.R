# Run StochTree 0.4.5 Gaussian BART by pure MCMC on one case and write what
# the engine returned as raw little-endian doubles.
#
#   Rscript run-engine.R <case directory> <output directory> <R library with stochtree>
#
# The case directory holds, written by make-cases.jl:
#   case.txt     key=value lines (n, p, num_trees, num_mcmc, seed, ...)
#   X.f64le      n * p doubles, column-major
#   y.f64le      n doubles
#
# The engine is called through its public function `bart()` and nothing else.
# With the instrumented build (build-instrumented.sh) and the environment
# variable STOCHTREE_PARITY_LOG set, the engine also writes its event stream;
# this script does not read it. The same script runs the unpatched engine, so
# that the two outputs can be compared byte for byte.
#
# Outputs (in the output directory):
#   scalars.f64le             outcome_mean, outcome_scale, sigma2_init,
#                             sigma2_leaf_init, a_global, b_global, a_leaf, b_leaf
#   sigma2_global.f64le       num_gfr + num_mcmc doubles, original scale (as returned;
#                             num_gfr is 0 unless the case sets it, and then the
#                             grow-from-root sweeps are kept and come first)
#   sigma2_leaf.f64le         num_mcmc doubles (as returned)
#   y_hat_train.f64le         n * num_mcmc doubles, column-major, original scale
#   engine.txt                package version and R version

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("usage: Rscript run-engine.R <case directory> <output directory> <R library>")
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
# Optional keys of the grow-from-root cases (milestone M7). Without them the
# call is the pure-MCMC one the M4 fixtures were made with.
optional_int <- function(key, default) if (key %in% names(config)) int(key) else default
num_gfr <- optional_int("num_gfr", 0L)

n <- int("n")
p <- int("p")
X <- matrix(readBin(file.path(case_dir, "X.f64le"), "double", n = n * p, size = 8, endian = "little"),
            nrow = n, ncol = p)
y <- readBin(file.path(case_dir, "y.f64le"), "double", n = n, size = 8, endian = "little")
stopifnot(length(X) == n * p, length(y) == n)

# One thread, so that no sum is split across workers.
Sys.setenv(OMP_NUM_THREADS = "1")

library(stochtree, lib.loc = lib)
stopifnot(as.character(packageVersion("stochtree", lib.loc = lib)) == "0.4.5")

general <- list(
  random_seed = int("seed"),
  standardize = flag("standardize"),
  sample_sigma2_global = flag("sample_sigma2_global"),
  sigma2_global_shape = num("sigma2_global_shape"),
  sigma2_global_scale = num("sigma2_global_scale"),
  num_threads = 1,
  num_chains = 1,
  keep_every = 1
)
if (num_gfr > 0) {
  general$keep_gfr <- TRUE
  general$cutpoint_grid_size <- optional_int("cutpoint_grid_size", 100L)
}
mean_forest <- list(
  num_trees = int("num_trees"),
  alpha = num("alpha"),
  beta = num("beta"),
  min_samples_leaf = int("min_samples_leaf"),
  max_depth = int("max_depth"),
  sample_sigma2_leaf = flag("sample_sigma2_leaf"),
  sigma2_leaf_shape = num("sigma2_leaf_shape")
)

model <- bart(
  X_train = X, y_train = y,
  num_gfr = num_gfr, num_burnin = 0, num_mcmc = int("num_mcmc"),
  general_params = general, mean_forest_params = mean_forest
)

put <- function(name, x) {
  writeBin(as.double(x), file.path(out_dir, name), size = 8, endian = "little")
}
params <- model$model_params
or_nan <- function(x) if (is.null(x)) NaN else as.double(x)[[1]]
put("scalars.f64le", c(
  or_nan(params$outcome_mean), or_nan(params$outcome_scale), or_nan(params$sigma2_init),
  or_nan(params$sigma2_leaf_init), or_nan(params$a_global), or_nan(params$b_global),
  or_nan(params$a_leaf), or_nan(params$b_leaf)
))
put("sigma2_global.f64le", if (is.null(model$sigma2_global_samples)) numeric(0) else model$sigma2_global_samples)
put("sigma2_leaf.f64le", if (is.null(model$sigma2_leaf_samples)) numeric(0) else model$sigma2_leaf_samples)
put("y_hat_train.f64le", model$y_hat_train)
writeLines(c(
  paste0("stochtree=", as.character(packageVersion("stochtree", lib.loc = lib))),
  paste0("r=", R.version.string),
  paste0("platform=", R.version$platform)
), file.path(out_dir, "engine.txt"))
