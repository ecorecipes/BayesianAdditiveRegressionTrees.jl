# Shared code of the black-box adapters for the classic R engines
# (dbarts.R, bart-r.R, bayestree.R in this directory).
#
# An adapter takes a prepared workload directory written by
# test/reference/oracle_runner.jl and writes one record in the benchmark
# kit's output schema
# (test/fixtures/bart-review/benchmark-kit/reference-output.schema.json).
#
# Clean-room note. The engines are called through their documented R
# interface only; nothing here opens, patches or prints engine source. The
# settings each adapter passes are those listed in the approved
# specifications (design notes specs/), sections "Observable behaviour for
# black-box matching".
#
# No package beyond base R and the engine is used: the reference environment
# installs the engines and their dependencies only. Hence the small JSON
# writer below and the flat `settings.tsv`.
#
# Workload directory:
#   settings.tsv    key <TAB> value, every setting as text
#   X_train.tsv     canonical TSV with a header row, one column per feature
#   y_train.tsv     one column
#   X_probe.tsv     the frozen probe rows, same columns as X_train.tsv
#   cutpoints.tsv   feature <TAB> index <TAB> value, ascending within a feature
#   dataset.json    the dataset manifest, copied into the record unchanged
#
# The record's `engine`, `model`, `transition`, `hardware`, `run_controls`,
# `matching`, `draws` and `timings` are written by the adapter from what it
# checked and ran. A request the adapter cannot honour ends in a structured
# status before the engine is called, never in substituted defaults.

SCHEMA_VERSION <- "1.0.0"
IG_PARAMETERIZATION <- "IG density proportional to v^(-shape-1) exp(-scale/v); v is variance"

# ------------------------------------------------------------------ JSON ---

jnull <- structure(list(), class = "jnull")
jarr <- function(x) structure(list(x = x), class = "jarr")
jint <- function(x) structure(list(x = x), class = "jint")
jraw <- function(text) structure(list(text = text), class = "jraw")

json_string <- function(x) {
  if (length(x) == 0L) return(character(0))
  x <- enc2utf8(as.character(x))
  x <- gsub("\\", "\\\\", x, fixed = TRUE)
  x <- gsub("\"", "\\\"", x, fixed = TRUE)
  x <- gsub("\n", "\\n", x, fixed = TRUE)
  x <- gsub("\r", "\\r", x, fixed = TRUE)
  x <- gsub("\t", "\\t", x, fixed = TRUE)
  paste0("\"", x, "\"")
}

json_number <- function(x) {
  if (any(!is.finite(x))) stop("non-finite number reached the JSON writer")
  # Seventeen significant digits round-trip every double.
  sprintf("%.17g", x)
}

json_atomic <- function(x) {
  if (is.character(x)) json_string(x)
  else if (is.logical(x)) ifelse(x, "true", "false")
  else if (is.integer(x)) sprintf("%d", x)
  else json_number(as.numeric(x))
}

# A numeric array of two or three dimensions as nested JSON arrays, first
# index outermost.
json_nested <- function(a, integer = FALSE) {
  fmt <- function(v) if (integer) sprintf("%.0f", v) else json_number(v)
  d <- dim(a)
  if (length(d) == 2L) {
    rows <- vapply(seq_len(d[1]), function(i)
      paste0("[", paste(fmt(a[i, ]), collapse = ","), "]"), "")
    return(paste0("[", paste(rows, collapse = ","), "]"))
  }
  if (length(d) == 3L) {
    outer <- vapply(seq_len(d[1]), function(i) {
      inner <- vapply(seq_len(d[2]), function(j)
        paste0("[", paste(fmt(a[i, j, ]), collapse = ","), "]"), "")
      paste0("[", paste(inner, collapse = ","), "]")
    }, "")
    return(paste0("[", paste(outer, collapse = ","), "]"))
  }
  stop("json_nested takes a matrix or a three-dimensional array")
}

to_json <- function(x) {
  if (inherits(x, "jnull") || is.null(x)) return("null")
  if (inherits(x, "jraw")) return(x$text)
  if (inherits(x, "jint")) return(sprintf("%.0f", x$x))
  if (inherits(x, "jarr")) {
    v <- x$x
    if (is.list(v)) return(paste0("[", paste(vapply(v, to_json, ""), collapse = ","), "]"))
    return(paste0("[", paste(json_atomic(v), collapse = ","), "]"))
  }
  if (is.list(x)) {
    keys <- names(x)
    if (is.null(keys)) {
      return(paste0("[", paste(vapply(x, to_json, ""), collapse = ","), "]"))
    }
    parts <- vapply(seq_along(x), function(i)
      paste0(json_string(keys[i]), ":", to_json(x[[i]])), "")
    return(paste0("{", paste(parts, collapse = ","), "}"))
  }
  if (length(x) != 1L) stop("a bare vector must have length one; wrap arrays in jarr()")
  json_atomic(x)
}

# -------------------------------------------------------------- utilities ---

now_utc <- function() format(Sys.time(), "%Y-%m-%dT%H:%M:%OS3Z", tz = "UTC")

sha256_file <- function(path) unname(tools::sha256sum(path))

sha256_text <- function(text) {
  tmp <- tempfile()
  on.exit(unlink(tmp))
  con <- file(tmp, "wb")
  writeBin(charToRaw(enc2utf8(text)), con)
  close(con)
  sha256_file(tmp)
}

measurement <- function(value, unit, method, reason = NULL) {
  if (is.null(value)) {
    list(value = jnull, unit = unit, method = method, unavailable_reason = reason)
  } else {
    list(value = value, unit = unit, method = method, unavailable_reason = jnull)
  }
}

close_to <- function(a, b, rtol) abs(a - b) <= rtol * max(abs(a), abs(b), 1e-300)

# A condition that carries the record status to report.
adapter_stop <- function(status, code, message, phase, details = character(0)) {
  stop(structure(class = c("adapter_condition", "error", "condition"),
                 list(message = message, call = NULL, status = status, code = code,
                      phase = phase, details = details)))
}

# --------------------------------------------------------------- workload ---

read_settings <- function(dir) {
  path <- file.path(dir, "settings.tsv")
  if (!file.exists(path)) {
    adapter_stop("input_error", "missing_file", "settings.tsv not found", "ingestion", path)
  }
  tab <- utils::read.delim(path, header = FALSE, sep = "\t", quote = "",
                           colClasses = "character", stringsAsFactors = FALSE,
                           col.names = c("key", "value"), encoding = "UTF-8")
  if (anyDuplicated(tab$key)) {
    adapter_stop("input_error", "duplicate_setting", "settings.tsv repeats a key", "ingestion",
                 tab$key[duplicated(tab$key)])
  }
  stats::setNames(as.list(tab$value), tab$key)
}

setting <- function(s, key) {
  if (is.null(s[[key]])) {
    adapter_stop("input_error", "missing_setting", paste0("setting '", key, "' is missing"),
                 "ingestion", key)
  }
  s[[key]]
}
setting_num <- function(s, key) {
  value <- suppressWarnings(as.numeric(setting(s, key)))
  if (!is.finite(value)) {
    adapter_stop("input_error", "bad_setting", paste0("setting '", key, "' is not a finite number"),
                 "ingestion", c(key, s[[key]]))
  }
  value
}
setting_int <- function(s, key) {
  value <- setting_num(s, key)
  if (value != round(value)) {
    adapter_stop("input_error", "bad_setting", paste0("setting '", key, "' is not an integer"),
                 "ingestion", c(key, s[[key]]))
  }
  as.integer(value)
}
setting_list <- function(s, key) {
  value <- setting(s, key)
  if (identical(value, "")) character(0) else strsplit(value, ",", fixed = TRUE)[[1]]
}

read_matrix <- function(dir, name, hash) {
  path <- file.path(dir, name)
  if (!file.exists(path)) {
    adapter_stop("input_error", "missing_file", paste(name, "not found"), "ingestion", path)
  }
  if (!identical(sha256_file(path), hash)) {
    adapter_stop("input_error", "hash_mismatch",
                 paste(name, "does not have the SHA-256 the workload declares"), "ingestion",
                 c(name, hash, sha256_file(path)))
  }
  tab <- utils::read.table(path, header = TRUE, sep = "\t", quote = "", colClasses = "numeric",
                           check.names = FALSE, comment.char = "")
  m <- as.matrix(tab)
  storage.mode(m) <- "double"
  if (any(!is.finite(m))) {
    adapter_stop("input_error", "non_finite", paste(name, "holds a non-finite value"), "ingestion")
  }
  m
}

read_cutpoints <- function(dir, hash, p) {
  path <- file.path(dir, "cutpoints.tsv")
  if (!identical(sha256_file(path), hash)) {
    adapter_stop("input_error", "hash_mismatch",
                 "cutpoints.tsv does not have the SHA-256 the workload declares", "ingestion",
                 c(hash, sha256_file(path)))
  }
  tab <- utils::read.table(path, header = TRUE, sep = "\t", quote = "",
                           colClasses = c("integer", "integer", "numeric"), comment.char = "")
  cuts <- lapply(seq_len(p), function(j) {
    rows <- tab[tab$feature == j, , drop = FALSE]
    rows$value[order(rows$index)]
  })
  for (j in seq_len(p)) {
    v <- cuts[[j]]
    if (length(v) > 1L && any(diff(v) <= 0)) {
      adapter_stop("input_error", "cutpoint_order",
                   paste("cutpoints of feature", j, "are not strictly ascending"), "ingestion")
    }
  }
  cuts
}

read_workload <- function(dir) {
  s <- read_settings(dir)
  X <- read_matrix(dir, "X_train.tsv", setting(s, "x_train_sha256"))
  y <- drop(read_matrix(dir, "y_train.tsv", setting(s, "y_train_sha256")))
  probes <- read_matrix(dir, "X_probe.tsv", setting(s, "x_probe_sha256"))
  n <- setting_int(s, "n_train")
  p <- setting_int(s, "p")
  if (nrow(X) != n || ncol(X) != p || length(y) != n || ncol(probes) != p ||
      nrow(probes) != setting_int(s, "n_probe")) {
    adapter_stop("input_error", "dimension_mismatch",
                 "the matrices do not have the declared dimensions", "ingestion",
                 c(paste(dim(X), collapse = "x"), length(y), paste(dim(probes), collapse = "x")))
  }
  if (!identical(colnames(X), setting_list(s, "feature_names")) ||
      !identical(colnames(probes), colnames(X))) {
    adapter_stop("input_error", "feature_order",
                 "the feature columns are not the declared names in the declared order",
                 "ingestion")
  }
  cuts <- read_cutpoints(dir, setting(s, "cutpoints_sha256"), p)
  dataset_path <- file.path(dir, "dataset.json")
  if (!file.exists(dataset_path)) {
    adapter_stop("input_error", "missing_file", "dataset.json not found", "ingestion")
  }
  dataset <- paste(readLines(dataset_path, warn = FALSE, encoding = "UTF-8"), collapse = "")
  chains <- setting_int(s, "chains")
  seeds <- setting_list(s, "chain_seeds")
  if (length(seeds) != chains || any(!grepl("^[0-9]+$", seeds)) ||
      any(as.numeric(seeds) > .Machine$integer.max)) {
    adapter_stop("input_error", "chain_seeds",
                 "chain_seeds must hold one decimal seed below 2^31 per chain", "ingestion", seeds)
  }
  list(settings = s, X = X, y = y, probes = probes, cuts = cuts, dataset = dataset,
       n = n, p = p, chains = chains, seeds = seeds,
       m = setting_int(s, "m"), alpha = setting_num(s, "alpha"), beta = setting_num(s, "beta"),
       k = setting_num(s, "k"), nu = setting_num(s, "nu"), q = setting_num(s, "calibration_q"),
       sigest = setting_num(s, "sigest_original"),
       offset = setting_num(s, "response_offset"), scale = setting_num(s, "response_scale"),
       tau2 = setting_num(s, "leaf_variance_transformed"),
       lambda = setting_num(s, "lambda_transformed"),
       burn = setting_int(s, "burnin_sweeps"), nsave = setting_int(s, "saved_draws_per_chain"),
       thin = setting_int(s, "thin_sweeps"),
       regime = setting(s, "regime"), kernel = setting(s, "kernel"),
       quantities = setting_list(s, "requested_quantities"))
}

# ------------------------------------------------- checks every engine makes ---

# Settings that must hold one particular value for every classic engine.
check_common <- function(w, supported_quantities) {
  s <- w$settings
  fixed <- c(likelihood = "gaussian_identity", leaf_model = "constant", weights = "none",
             sparsity = "off", missing_predictors = "reject", categorical_predictors = "reject",
             max_depth = "null", variable_weights = "equal",
             cutpoint_mass = "uniform_eligible_cuts",
             labelled_rule_multiplicity = "retain_labelled_rules",
             routing = "hard_le_left_gt_right", storage_policy = "fixed_probes")
  for (key in names(fixed)) {
    if (!identical(setting(s, key), fixed[[key]])) {
      adapter_stop("unsupported_configuration", "unsupported_setting",
                   paste0("this adapter supports only ", key, " = ", fixed[[key]]),
                   "validation", c(key, s[[key]]))
    }
  }
  unknown <- setdiff(w$quantities, supported_quantities)
  if (length(unknown)) {
    adapter_stop("unsupported_configuration", "unsupported_quantity",
                 "a requested quantity is not implemented by this adapter", "validation", unknown)
  }
  if (!(w$regime %in% c("exact_target_equivalence", "exact_predictive"))) {
    adapter_stop("unsupported_configuration", "unsupported_regime",
                 "this adapter runs exact MCMC regimes only", "validation", w$regime)
  }
  if (w$burn < 0 || w$nsave < 1 || w$thin < 1 || w$m < 1) {
    adapter_stop("input_error", "bad_schedule", "invalid run lengths", "validation")
  }
  if (length(unique(w$y)) < 2L) {
    adapter_stop("unsupported_configuration", "constant_response",
                 "a constant response is outside the matched comparison", "validation")
  }
  if (all(w$y %in% c(0, 1))) {
    adapter_stop("unsupported_configuration", "binary_response",
                 "a response with only the values 0 and 1 is fitted as probit by the engine",
                 "validation")
  }
  constant <- which(apply(w$X, 2, function(col) length(unique(col)) < 2L))
  if (length(constant)) {
    adapter_stop("unsupported_configuration", "constant_predictor",
                 "remove constant predictor columns before the call", "validation",
                 colnames(w$X)[constant])
  }
  invisible(TRUE)
}

# The engines that rescale the response themselves use the training range.
# The requested numeric transform, leaf variance and noise prior must be the
# ones the engine will realize from `k`, `sigest`, `sigdf` and `sigquant`.
check_range_calibration <- function(w) {
  lo <- min(w$y); hi <- max(w$y)
  if (!close_to(w$offset, (lo + hi) / 2, 1e-12) || !close_to(w$scale, hi - lo, 1e-12)) {
    adapter_stop("model_mismatch", "response_transform",
                 "the engine maps the training range to [-0.5, 0.5]; the request states another transform",
                 "validation", c(sprintf("%.17g", w$offset), sprintf("%.17g", w$scale)))
  }
  tau2 <- 0.25 / (w$k^2 * w$m)
  if (!close_to(w$tau2, tau2, 1e-12)) {
    adapter_stop("model_mismatch", "leaf_variance",
                 "the requested leaf variance is not 0.25 / (k^2 m), which is what the engine realizes from k",
                 "validation", c(sprintf("%.17g", w$tau2), sprintf("%.17g", tau2)))
  }
  lambda <- (w$sigest / (hi - lo))^2 * stats::qchisq(1 - w$q, w$nu) / w$nu
  if (!close_to(w$lambda, lambda, 1e-9)) {
    adapter_stop("model_mismatch", "noise_prior",
                 "the requested lambda is not the engine's calibration from sigest, sigdf and sigquant",
                 "validation", c(sprintf("%.17g", w$lambda), sprintf("%.17g", lambda)))
  }
  invisible(lambda)
}

# The supplied grid must be the adjacent midpoints of the sorted distinct
# training values, for an engine that can build only that grid.
check_midpoint_grid <- function(w) {
  for (j in seq_len(w$p)) {
    u <- sort(unique(w$X[, j]))
    mid <- (u[-1] + u[-length(u)]) / 2
    if (length(mid) != length(w$cuts[[j]]) ||
        any(abs(mid - w$cuts[[j]]) > 1e-12 * pmax(abs(mid), 1))) {
      adapter_stop("unsupported_configuration", "cutpoint_grid",
                   "the engine takes no explicit cutpoints; only the grid of all adjacent midpoints can be matched",
                   "validation", colnames(w$X)[j])
    }
  }
  invisible(TRUE)
}

# Whether any training or probe value equals a cutpoint of its feature.
value_on_cutpoint <- function(w) {
  for (j in seq_len(w$p)) {
    if (any(w$X[, j] %in% w$cuts[[j]]) || any(w$probes[, j] %in% w$cuts[[j]])) return(TRUE)
  }
  FALSE
}

check_profile <- function(w, expected) {
  s <- w$settings
  for (key in names(expected)) {
    if (!identical(setting(s, key), expected[[key]])) {
      adapter_stop("model_mismatch", "target_profile",
                   paste0("the engine's target has ", key, " = ", expected[[key]],
                          "; the request states ", s[[key]]),
                   "validation", c(key, s[[key]], expected[[key]]))
    }
  }
  invisible(TRUE)
}

# ------------------------------------------------------------- environment ---

shell_line <- function(command, args) {
  out <- tryCatch(suppressWarnings(system2(command, args, stdout = TRUE, stderr = FALSE)),
                  error = function(e) character(0))
  if (length(out)) trimws(out[1]) else ""
}

hardware_block <- function() {
  sysname <- Sys.info()[["sysname"]]
  cpu <- ""; ram <- NA_real_
  if (identical(sysname, "Darwin")) {
    cpu <- shell_line("sysctl", c("-n", "machdep.cpu.brand_string"))
    ram <- suppressWarnings(as.numeric(shell_line("sysctl", c("-n", "hw.memsize"))))
  } else if (file.exists("/proc/cpuinfo")) {
    lines <- readLines("/proc/cpuinfo", warn = FALSE)
    hit <- grep("^model name", lines, value = TRUE)
    if (length(hit)) cpu <- trimws(sub("^[^:]*:", "", hit[1]))
    mem <- grep("^MemTotal:", readLines("/proc/meminfo", warn = FALSE), value = TRUE)
    if (length(mem)) ram <- as.numeric(gsub("[^0-9]", "", mem[1])) * 1024
  }
  logical <- parallel::detectCores(logical = TRUE)
  physical <- parallel::detectCores(logical = FALSE)
  if (!is.finite(ram) || is.na(logical) || is.na(physical)) {
    adapter_stop("engine_error", "hardware_probe",
                 "could not read the core count or the memory size of this machine", "startup")
  }
  compiler <- tryCatch(unname(R_compiled_by()[["C"]]), error = function(e) "unknown")
  list(os = paste(sysname, Sys.info()[["release"]], Sys.info()[["machine"]]),
       cpu_model = if (nzchar(cpu)) cpu else "unknown",
       physical_cores = as.integer(physical), logical_cores = as.integer(logical),
       ram_bytes = jint(ram), device_kind = "cpu", devices = jarr(list()),
       processes = 1L, threads_per_chain = 1L, blas_threads = 1L,
       blas_vendor = unname(extSoftVersion()[["BLAS"]]),
       compiler = compiler, precision = "float64",
       concurrency_policy = "one R process; chains run one after another on one thread")
}

unmeasured <- function(unit) measurement(NULL, unit, "none", "not instrumented by this adapter")

resources_block <- function() {
  list(peak_rss = unmeasured("bytes"), allocated_bytes = unmeasured("bytes"),
       allocation_count = unmeasured("count"), peak_device_memory = unmeasured("bytes"))
}

# `cpu`, when given, is user plus system CPU seconds of this R process over
# the phase (proc.time user.self + sys.self; child processes excluded).
timing <- function(phase, wall, boundaries, reason = NULL, cpu = NULL) {
  list(phase = phase,
       wall = measurement(wall, "s", if (is.null(wall)) "none" else "proc.time elapsed", reason),
       cpu = if (is.null(cpu)) {
         measurement(NULL, "s", "none",
                     if (is.null(wall)) reason else "not separated from the wall measurement")
       } else {
         measurement(cpu, "s", "proc.time user.self + sys.self of the R process", NULL)
       },
       boundaries = boundaries, compilation_included = FALSE)
}

# Elapsed and CPU seconds of this R process so far.
clock <- function() {
  t <- proc.time()
  c(wall = t[["elapsed"]], cpu = t[["user.self"]] + t[["sys.self"]])
}

# The per-chain phase times an adapter may return from run_chain as
# `phases = list(burnin = clock difference, sampling_hot = ...)`, summed over
# the chains. NULL when any chain does not report the phase.
sum_phase <- function(chains, phase) {
  parts <- lapply(chains, function(r) if (is.null(r$phases)) NULL else r$phases[[phase]])
  if (length(parts) == 0L || any(vapply(parts, is.null, TRUE))) return(NULL)
  Reduce(`+`, parts)
}

engine_block <- function(info, script, status = "implemented") {
  list(id = info$id, version = info$version, commit = jnull, adapter_status = status,
       adapter_revision = info$adapter_revision, adapter_sha256 = sha256_file(script),
       language = paste("R", getRversion()), license = info$license,
       dependencies = jarr(list(list(name = "R", version = as.character(getRversion())))),
       source_urls = jarr(info$source_urls),
       implemented_capabilities = jarr(info$capabilities))
}

# ------------------------------------------------------------- the record ---

draw_inline <- function(quantity, text, shape, axes, dtype, units) {
  list(quantity = quantity,
       data = list(storage = "inline", values = jraw(text), shape = jarr(as.integer(shape)),
                   axes = jarr(axes), dtype = dtype, units = units))
}

base_record <- function(s, started, info, script) {
  get <- function(key, default) if (is.null(s[[key]])) default else s[[key]]
  list(schema_version = SCHEMA_VERSION,
       run_id = get("run_id", "unidentified"), workload_id = get("workload_id", "unidentified"),
       regime = get("regime", "exact_target_equivalence"),
       seed_label = get("seed_label", "0"), status = "ok",
       started_at = started, finished_at = now_utc(), errors = jarr(list()),
       engine = engine_block(info, script))
}

failure_record <- function(s, started, info, script, condition, timings = list()) {
  record <- base_record(s, started, info, script)
  record$status <- condition$status
  record$errors <- jarr(list(list(code = condition$code, message = conditionMessage(condition),
                                  phase = condition$phase,
                                  details = jarr(as.character(condition$details)))))
  c(record, list(timings = jarr(timings), subtimings = jarr(list()), draws = jarr(list()),
                 diagnostics = jarr(list()), metrics = jarr(list()),
                 proposal_counts = jarr(list()), artifacts = jarr(list()),
                 warnings = jarr(character(0))))
}

# The model block. `profile` holds the engine-specific descriptions.
model_block <- function(w, profile) {
  s <- w$settings
  list(model_id = setting(s, "model_id"), likelihood = "gaussian_identity",
       routing = "hard_le_left_gt_right",
       response_transform = list(kind = "affine", offset = w$offset, scale = w$scale,
                                 fit_on = "training_only",
                                 constant_response_policy = "constant responses rejected by the adapter"),
       offset = 0, m = w$m,
       tree_prior = list(alpha = w$alpha, beta = w$beta, root_depth = 0L,
                         forced_terminal_policy = profile$forced_terminal_policy),
       leaf_prior = list(kind = "normal_zero_mean", variance = w$tau2, k = w$k,
                         calibration_description = profile$leaf_calibration),
       noise_prior = list(kind = "inverse_gamma", shape = w$nu / 2, scale = w$nu * w$lambda / 2,
                          fixed_variance = jnull,
                          calibration_sigest_transformed = w$sigest / w$scale,
                          calibration_q = w$q, parameterization = IG_PARAMETERIZATION),
       support = list(min_leaf_n = setting_int(s, "min_leaf_n"), max_depth = jnull,
                      constraint_policy = profile$constraint_policy,
                      empty_leaf_policy = profile$empty_leaf_policy,
                      additional_constraints = jarr(profile$additional_constraints)),
       cutpoints = list(construction = profile$cutpoint_construction, fit_on = "training_only",
                        frozen_grid = list(path = "cutpoints.tsv", format = "tsv",
                                           sha256 = setting(s, "cutpoints_sha256"),
                                           shape = jarr(c(sum(lengths(w$cuts)), 3L)),
                                           axes = jarr(c("cutpoint", "column")),
                                           dtype = "float64", units = "predictor units"),
                        ordered_feature_names_sha256 = setting(s, "features_sha256"),
                        tie_policy = profile$tie_policy,
                        boundary_policy = "cutpoints are fixed before sampling and not recomputed for probe rows"),
       rule_prior = list(variable_mass = profile$variable_mass,
                         variable_weights = jarr(rep(1, w$p)),
                         cutpoint_mass = "uniform_eligible_cuts",
                         labelled_rule_multiplicity = "every grid cutpoint is a separate labelled rule",
                         blocked_rule_normalization = profile$blocked_rule_normalization,
                         profile_evidence = jarr(profile$evidence)),
       weights_semantics = "none", sparsity = "off",
       categorical_semantics = "numeric matrix only", missing_semantics = "no missing values",
       leaf_model = "constant",
       model_fingerprint_sha256 = setting(s, "model_fingerprint_sha256"))
}

transition_block <- function(w, kernel) {
  description <- list(algorithm = "local_mh_gibbs",
       proposal_weights = list(grow = kernel$weights[["grow"]], prune = kernel$weights[["prune"]],
                               change = kernel$weights[["change"]], swap = kernel$weights[["swap"]]),
       unavailable_moves = kernel$unavailable_moves,
       grow_node_selection = "uniform over leaves that have a grid-available variable",
       prune_node_selection = "uniform over internal nodes whose two children are leaves",
       rule_proposal = kernel$rule_proposal,
       proposal_evidence = jarr(kernel$evidence),
       tree_update_order = "fixed order, one structure proposal per tree per iteration",
       leaf_update = "every leaf value drawn from its Gaussian conditional after the structure proposal",
       variance_update = "inverse-gamma draw after all trees, every iteration",
       initialization = kernel$initialization, adaptation = "none",
       algorithm_controls = jraw("{}"),
       burnin_sweeps = w$burn, saved_draws_per_chain = w$nsave, thin_sweeps = w$thin,
       save_schedule = "burn-in, then thin * saved iterations, saving every thin-th")
  canonical <- paste0(kernel$engine_tag, "|", to_json(description), "|chains=", w$chains,
                      "|seeds=", paste(w$seeds, collapse = ","))
  c(description, list(transition_fingerprint_sha256 = sha256_text(canonical)))
}

# Run one engine adapter. `impl` supplies:
#   info       engine identity and capabilities
#   validate   function(w): structured stop for unsupported requests; returns
#              a list(profile, kernel, matching, warnings)
#   run_chain  function(w, seed, plan): list(sigma, probe, varcount, loglik)
adapter_main <- function(impl, script) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) == 1L && identical(args[1], "--capabilities")) {
    cat(to_json(list(engine = engine_block(impl$info(), script))), "\n", sep = "")
    return(invisible(0L))
  }
  if (length(args) != 2L) {
    stop("usage: Rscript ", basename(script), " <workload directory> <output.json>   |   --capabilities")
  }
  dir <- args[1]
  out <- args[2]
  started <- now_utc()
  t_start <- proc.time()[["elapsed"]]
  # proc.time's elapsed time counts from the start of the R process, so this
  # is R's startup, the sourcing of this file and the loading of the engine
  # package, which the adapter script does before calling adapter_main.
  startup <- clock()
  settings <- tryCatch(read_settings(dir), error = function(e) list())
  info <- NULL
  timings <- list(timing("process_startup", startup[["wall"]],
    "from the start of the R process to the entry of adapter_main: R startup, sourcing common.R and loading the engine package",
    cpu = startup[["cpu"]]))
  record <- tryCatch({
    info <- impl$info()
    hardware <- hardware_block()
    t0 <- clock()
    w <- read_workload(dir)
    t1 <- clock() - t0
    timings[[length(timings) + 1L]] <- timing("ingestion", t1[["wall"]],
      "reading and hashing the workload files", cpu = t1[["cpu"]])
    plan <- impl$validate(w)
    limit <- setting_int(w$settings, "time_limit_s")

    t0 <- proc.time()[["elapsed"]]
    engine_t0 <- clock()
    setTimeLimit(elapsed = limit, transient = TRUE)
    chains <- tryCatch(
      lapply(seq_len(w$chains), function(chain) {
        set.seed(as.integer(w$seeds[chain]))
        impl$run_chain(w, as.integer(w$seeds[chain]), plan)
      }),
      error = function(e) {
        if (inherits(e, "adapter_condition")) stop(e)
        if (grepl("time limit", conditionMessage(e), fixed = TRUE)) {
          adapter_stop("timeout", "time_limit", "the engine call exceeded the time limit",
                       "sampling_hot", as.character(limit))
        }
        adapter_stop("engine_error", "engine_call", conditionMessage(e), "sampling_hot")
      })
    setTimeLimit(elapsed = Inf)
    engine_wall <- proc.time()[["elapsed"]] - t0
    engine_clock <- clock() - engine_t0

    npr <- nrow(w$probes)
    sigma2 <- matrix(NA_real_, w$chains, w$nsave)
    probe <- array(NA_real_, c(w$chains, w$nsave, npr))
    varcount <- array(NA_real_, c(w$chains, w$nsave, w$p))
    loglik <- matrix(NA_real_, w$chains, w$nsave)
    for (chain in seq_len(w$chains)) {
      r <- chains[[chain]]
      if (length(r$sigma) != w$nsave || !identical(dim(r$probe), c(w$nsave, npr)) ||
          !identical(dim(r$varcount), c(w$nsave, w$p)) || length(r$loglik) != w$nsave) {
        adapter_stop("engine_error", "draw_shape",
                     "the engine returned a number of draws other than the one requested",
                     "sampling_hot", c(length(r$sigma), dim(r$probe), dim(r$varcount)))
      }
      sigma2[chain, ] <- r$sigma^2
      probe[chain, , ] <- r$probe
      varcount[chain, , ] <- r$varcount
      loglik[chain, ] <- r$loglik
    }
    if (any(!is.finite(sigma2)) || any(sigma2 <= 0) || any(!is.finite(probe)) ||
        any(!is.finite(varcount)) || any(varcount < 0) || any(!is.finite(loglik))) {
      adapter_stop("numerical_error", "non_finite_draw",
                   "the engine returned a non-finite draw or a non-positive variance",
                   "sampling_hot")
    }

    draws <- list()
    add <- function(d) draws[[length(draws) + 1L]] <<- d
    if ("sigma2" %in% w$quantities) {
      add(draw_inline("sigma2", json_nested(sigma2), dim(sigma2), c("chain", "draw"),
                      "float64", "original response units squared"))
    }
    if ("mean_function_probe" %in% w$quantities) {
      add(draw_inline("mean_function_probe", json_nested(probe), dim(probe),
                      c("chain", "draw", "observation"), "float64", "original response units"))
    }
    if ("variable_counts" %in% w$quantities) {
      add(draw_inline("variable_counts", json_nested(varcount, integer = TRUE), dim(varcount),
                      c("chain", "draw", "feature"), "int64",
                      "internal nodes splitting on the feature, summed over the trees"))
    }
    if ("tree_size" %in% w$quantities) {
      # Internal nodes summed over the trees are the sum of the variable
      # counts; a tree with i internal nodes has i + 1 leaves.
      size <- apply(varcount, c(1, 2), sum) / w$m + 1
      add(draw_inline("tree_size", json_nested(size), dim(size), c("chain", "draw"),
                      "float64", "leaves per tree, mean over the trees of the ensemble"))
    }
    if ("log_likelihood" %in% w$quantities) {
      add(draw_inline("log_likelihood", json_nested(loglik), dim(loglik), c("chain", "draw"),
                      "float64", "nats, Gaussian log likelihood of the training response in original units"))
    }

    # Burn-in and sampling are reported separately only when the adapter's
    # run_chain timed them as separate engine calls (see sum_phase).
    burnin <- sum_phase(chains, "burnin")
    sampling <- sum_phase(chains, "sampling_hot")
    if (is.null(burnin) || is.null(sampling)) {
      timings[[length(timings) + 1L]] <- timing("burnin", NULL,
        "not reported: the engine runs burn-in and sampling in one call",
        "not separable through the public interface")
      timings[[length(timings) + 1L]] <- timing("sampling_hot", NULL,
        "not reported: the engine runs burn-in and sampling in one call",
        "not separable through the public interface")
    } else {
      timings[[length(timings) + 1L]] <- timing("burnin", burnin[["wall"]],
        paste("burn-in engine calls of all chains, summed; chains run one after another;",
              "engine construction and setup excluded"), cpu = burnin[["cpu"]])
      timings[[length(timings) + 1L]] <- timing("sampling_hot", sampling[["wall"]],
        paste("retained-draw engine calls of all chains, summed, including the engine's",
              "own storage of draws and its prediction at the probe rows (not separable)"),
        cpu = sampling[["cpu"]])
    }
    t0 <- proc.time()[["elapsed"]]
    record <- base_record(w$settings, started, info, script)
    body <- list(
      dataset = jraw(w$dataset),
      model = model_block(w, plan$profile),
      transition = transition_block(w, plan$kernel),
      hardware = hardware,
      run_controls = list(chains = w$chains, chain_seeds = jarr(w$seeds),
        rng_algorithm = paste0("R set.seed before each chain; kinds ",
                               paste(RNGkind(), collapse = "/"), plan$rng_note),
        cold_hot = setting(w$settings, "cold_hot"),
        cache_policy = "fresh R process per record; operating-system caches uncontrolled",
        actual_saved_draws_per_chain = jarr(rep(w$nsave, w$chains)),
        storage_policy = "fixed_probes",
        probe_row_ids = jarr(setting_list(w$settings, "probe_row_ids")),
        time_limit_s = limit),
      timings = jraw("\"__TIMINGS__\""), subtimings = jarr(list()),
      resources = resources_block(),
      draws = jarr(draws), diagnostics = jarr(list()),
      metrics = jarr(list(list(name = "engine_call_wall_s", value = engine_wall, units = "s",
        quantity = "initialization, burn-in, sampling and probe prediction of all chains together",
        interval_level = jnull, method = "proc.time elapsed around the engine calls",
        reason = jnull),
        list(name = "engine_call_cpu_s", value = engine_clock[["cpu"]], units = "s",
        quantity = "initialization, burn-in, sampling and probe prediction of all chains together",
        interval_level = jnull, method = "proc.time user.self + sys.self around the engine calls",
        reason = jnull))),
      proposal_counts = jarr(list()), artifacts = jarr(list()),
      matching = list(target_match = plan$matching$target_match,
        transition_match = plan$matching$transition_match,
        checked_fields = jarr(plan$matching$checked_fields),
        unresolved_fields = jarr(plan$matching$unresolved_fields),
        reference_run_ids = jarr(character(0))),
      warnings = jarr(c(plan$warnings,
        "proposal attempts and acceptances are not exposed by the engine's public interface",
        "diagnostics are computed by the Julia runner from these draws, not by the adapter")))
    record <- c(record, body)
    timings[[length(timings) + 1L]] <- timing("serialization",
      proc.time()[["elapsed"]] - t0, "assembling the record, excluding the file write")
    timings[[length(timings) + 1L]] <- timing("total", proc.time()[["elapsed"]] - t_start,
      "from the start of the adapter to the assembled record; R startup excluded (see process_startup)")
    record$finished_at <- now_utc()
    text <- to_json(record)
    sub("\"__TIMINGS__\"", to_json(jarr(timings)), text, fixed = TRUE)
  }, error = function(e) {
    setTimeLimit(elapsed = Inf)
    if (!inherits(e, "adapter_condition")) {
      e <- structure(class = c("adapter_condition", "error", "condition"),
                     list(message = conditionMessage(e), call = NULL, status = "engine_error",
                          code = "unexpected_error", phase = "adapter", details = character(0)))
    }
    if (is.null(info)) {
      info <- list(id = "unknown", version = "unknown", adapter_revision = jnull,
                   license = "unknown", source_urls = character(0), capabilities = character(0))
    }
    to_json(failure_record(settings, started, info, script, e, timings))
  })
  con <- file(out, "wb")
  writeBin(charToRaw(enc2utf8(record)), con)
  close(con)
  invisible(0L)
}

# The Gaussian log likelihood of the training response for every draw, in
# original units: `fits` is draws by n, `sigma` has one value per draw.
gaussian_loglik <- function(y, fits, sigma) {
  n <- length(y)
  rss <- rowSums((fits - matrix(y, nrow(fits), n, byrow = TRUE))^2)
  -n / 2 * log(2 * pi) - n * log(sigma) - rss / (2 * sigma^2)
}

# A draws-by-k matrix from what an engine returned, which is a vector when
# k is one. A different number of values is left for the shape check.
draws_by <- function(x, ndraws, k) {
  if (length(x) != ndraws * k) return(x)
  matrix(as.numeric(x), nrow = ndraws, ncol = k)
}

# The path of the running script, for its hash.
script_path <- function() {
  arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  normalizePath(sub("^--file=", "", arg[1]))
}
