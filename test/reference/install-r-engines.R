#!/usr/bin/env Rscript
# Versioned installs of the R reference engines for the BART reference
# environment. Called by setup.sh, which sets the environment below.
#
# Each engine is installed from the exact source archive named below. The
# archive's SHA-256, its DESCRIPTION (Package, Version) and the version R
# reports after installation are all checked; any mismatch stops the build.
# The engines are run as black-box oracles. This script reads only each
# archive's DESCRIPTION file and never opens engine source.
#
# Usage:
#   Rscript install-r-engines.R --group <core|softbart|flexbart|bartmachine|bartbma|xbart>
#                               [--soft] [--download-only]
#
#   --soft           record a failed engine in engines.d/ and exit 0, so an
#                    optional engine cannot block the environment
#   --download-only  download, hash and check DESCRIPTION; install nothing
#
# Environment:
#   REFERENCE_DIR        output root (required): holds r-lib/, downloads/,
#                        engines.d/ and logs/. Packages are installed into
#                        REFERENCE_DIR/r-lib and nowhere else; the script
#                        stops unless that is R's first library.
#   R_SNAPSHOT_BIN       dated package-manager URL used for dependencies
#   R_SNAPSHOT_SRC       dated package-manager URL used for source-only deps
#   REFERENCE_STRICT_FP  "1": fail if a compile line lacks -ffp-contract=off
#   XBART_COMMIT         40-hex commit of JingyuHe/XBART (group xbart)
#   XBART_SHA256         optional expected SHA-256 of that commit archive
#
# An engine already installed in r-lib from the same archive is kept, so a
# restored cache is not rebuilt. See README.md for what has been run.

FP_FLAG <- "-ffp-contract=off"

cran_urls <- function(pkg, version) {
  file <- sprintf("%s_%s.tar.gz", pkg, version)
  c(sprintf("https://cran.r-project.org/src/contrib/%s", file),
    sprintf("https://cran.r-project.org/src/contrib/Archive/%s/%s", pkg, file))
}

# SHA-256 values are those of the CRAN archives downloaded for the licence
# audit on 2026-11-27 (design note engines/licence-audit). The dated
# package-manager snapshot serves repacked source archives with different
# hashes, so engine archives always come from CRAN itself.
engines <- list(
  list(id = "bart-r", group = "core", package = "BART", version = "2.9.10",
       sha256 = "a70b64ef465e9fa6f267e1269ca9be14d39642f4c55361d57141a7d37f371e84"),
  list(id = "dbarts", group = "core", package = "dbarts", version = "0.9-34",
       sha256 = "b0edcbde48836547000d507c51dbcd595d217f1fe3844838b32f40f738865e34"),
  list(id = "bayestree", group = "core", package = "BayesTree", version = "0.3-1.5",
       sha256 = "1d635ae283ae4ae4a8767ed3fc96765e35543e7d5cf03aea40ecd8240f2a005b"),
  # M9: optional (WITH_SOFTBART in setup.sh); version and hash also in pins.env.
  list(id = "softbart", group = "softbart", package = "SoftBart", version = "1.0.3",
       sha256 = "77e4b7a7bfce94e33104bfbf87854242698638615656096eaff0bfe42ac9c798"),
  list(id = "bcf", group = "core", package = "bcf", version = "2.0.2",
       sha256 = "44ba07cbb4a7216de3958c1736987b3160a113edea4efcd71f620f77603ae228"),
  # Optional group (M9): installed by setup.sh with WITH_FLEXBART=1, soft by
  # default. FLEXBART_VERSION and FLEXBART_SHA256 in pins.env repeat these.
  list(id = "flexbart", group = "flexbart", package = "flexBART", version = "2.0.6",
       sha256 = "525cb0f20a00d6746db25001cf7ca9ff0ed2f8b7f5fe0eb541895e6a88cb19f9"),
  list(id = "stochtree-r", group = "core", package = "stochtree", version = "0.4.5",
       sha256 = "9a6ad562fdf72e3dd69d1b173a8841db8610b9ddbc22166b31658cff4779e864"),
  # bartMachineJARs is not an engine; it carries the JARs bartMachine loads.
  list(id = "bartmachine-jars", group = "bartmachine", package = "bartMachineJARs",
       version = "1.2.2", source_deps = "rJava",
       sha256 = "c3cfe1092552e7ff9cd7653806e09c07e62a3d927e0dc3439cf07e64f778ae88"),
  list(id = "bartmachine", group = "bartmachine", package = "bartMachine",
       version = "1.4.2", source_deps = "rJava",
       sha256 = "f24d892c9784e1bb2d1d9966a16cdd23419bc2522d7c42fb20c72c96d1209ba4"),
  # Archived on CRAN; only the Archive URL answers.
  list(id = "bartbma", group = "bartbma", package = "bartBMA", version = "1.0",
       sha256 = "af61cf086ee3c902959f46e47548d6dd9f304898154d7ec2f5ee3f3a54995e97"),
  # No release exists. The commit comes from XBART_COMMIT, pinned in
  # pins.env. Version 1.1 is what DESCRIPTION declared at the commit examined
  # by the licence audit.
  list(id = "xbart-r", group = "xbart", package = "XBART", version = "1.1",
       github = "JingyuHe/XBART", sha256 = NA_character_)
)

# ---------------------------------------------------------------- helpers ---

json_string <- function(x) {
  x <- enc2utf8(x)
  x <- gsub("\\", "\\\\", x, fixed = TRUE)
  x <- gsub("\"", "\\\"", x, fixed = TRUE)
  x <- gsub("\n", "\\n", x, fixed = TRUE)
  x <- gsub("\r", "\\r", x, fixed = TRUE)
  x <- gsub("\t", "\\t", x, fixed = TRUE)
  x <- gsub("[[:cntrl:]]", " ", x)
  paste0("\"", x, "\"")
}

to_json <- function(x) {
  if (is.null(x)) return("null")
  if (is.list(x)) {
    if (is.null(names(x))) {
      return(paste0("[", paste(vapply(x, to_json, ""), collapse = ", "), "]"))
    }
    fields <- paste0(json_string(names(x)), ": ", vapply(x, to_json, ""))
    return(paste0("{", paste(fields, collapse = ", "), "}"))
  }
  if (length(x) != 1L) return(to_json(as.list(unname(x))))
  if (is.na(x)) return("null")
  if (is.logical(x)) return(if (x) "true" else "false")
  if (is.numeric(x)) return(format(x, scientific = FALSE, trim = TRUE))
  json_string(as.character(x))
}

sha256_file <- function(path) {
  if (exists("sha256sum", envir = asNamespace("tools"), inherits = FALSE)) {
    return(unname(tools::sha256sum(path)))
  }
  out <- system2("sha256sum", shQuote(path), stdout = TRUE)
  sub(" .*$", "", out[[1L]])
}

fetch <- function(urls, dest) {
  for (url in urls) {
    ok <- tryCatch(
      utils::download.file(url, dest, mode = "wb", quiet = TRUE) == 0L,
      error = function(e) FALSE, warning = function(w) FALSE)
    if (isTRUE(ok) && file.exists(dest) && file.size(dest) > 0) return(url)
    unlink(dest)
  }
  stop("no URL answered: ", paste(urls, collapse = " , "))
}

read_description <- function(tarball) {
  top <- sub("/.*$", "", utils::untar(tarball, list = TRUE)[[1L]])
  tmp <- tempfile("desc-")
  dir.create(tmp)
  on.exit(unlink(tmp, recursive = TRUE))
  member <- paste0(top, "/DESCRIPTION")
  utils::untar(tarball, files = member, exdir = tmp)
  as.list(read.dcf(file.path(tmp, member))[1L, ])
}

dependency_names <- function(desc) {
  fields <- unlist(desc[intersect(c("Depends", "Imports", "LinkingTo"), names(desc))])
  if (!length(fields)) return(character())
  deps <- trimws(unlist(strsplit(fields, ",")))
  deps <- trimws(sub("\\(.*$", "", deps))
  base <- rownames(utils::installed.packages(priority = "base"))
  setdiff(unique(deps[nzchar(deps)]), c("R", base))
}

is_installed <- function(pkgs) {
  vapply(pkgs, function(p) nzchar(system.file(package = p)), logical(1))
}

installed_version <- function(pkg) {
  if (!is_installed(pkg)) return(NA_character_)
  as.character(utils::packageDescription(pkg, fields = "Version"))
}

compile_line_audit <- function(log_lines) {
  is_compile <- grepl("^\\s*(ccache\\s+)?(gcc|g\\+\\+|gfortran|cc|c\\+\\+|clang|clang\\+\\+)(-[0-9]+)?\\s", log_lines) &
    grepl("\\s-c\\s", log_lines)
  lines <- log_lines[is_compile]
  list(
    compile_lines = length(lines),
    compile_lines_missing_flag = sum(!grepl(FP_FLAG, lines, fixed = TRUE)),
    # Flags that could enable fused multiply-add or reordering despite the
    # contraction setting. Counted from the build log, not from source.
    compile_lines_with_risky_flags = sum(grepl(
      "-march=|-mfma|-mavx2|-mavx512|-ffast-math|-Ofast|-funsafe-math", lines))
  )
}

# ------------------------------------------------------------------- main ---

args <- commandArgs(trailingOnly = TRUE)
arg_value <- function(flag) {
  i <- match(flag, args)
  if (is.na(i) || i == length(args)) NA_character_ else args[[i + 1L]]
}
group <- arg_value("--group")
soft <- "--soft" %in% args
download_only <- "--download-only" %in% args
known_groups <- unique(vapply(engines, function(e) e$group, ""))
if (is.na(group) || !group %in% known_groups) {
  stop("--group must be one of: ", paste(known_groups, collapse = ", "))
}

ref_dir <- Sys.getenv("REFERENCE_DIR", "")
if (!nzchar(ref_dir)) stop("REFERENCE_DIR must be set; run this through setup.sh")
dir.create(ref_dir, recursive = TRUE, showWarnings = FALSE)
ref_dir <- normalizePath(ref_dir)
snapshot_bin <- Sys.getenv("R_SNAPSHOT_BIN", "")
snapshot_src <- Sys.getenv("R_SNAPSHOT_SRC", "")
strict_fp <- identical(Sys.getenv("REFERENCE_STRICT_FP", "0"), "1")
dir_downloads <- file.path(ref_dir, "downloads")
dir_records <- file.path(ref_dir, "engines.d")
dir_logs <- file.path(ref_dir, "logs")
dir_lib <- file.path(ref_dir, "r-lib")
for (d in c(dir_downloads, dir_records, dir_logs)) {
  dir.create(d, recursive = TRUE, showWarnings = FALSE)
}

options(timeout = 900, warn = 1,
        Ncpus = max(1L, parallel::detectCores(logical = FALSE), na.rm = TRUE))
if (!download_only) {
  if (!nzchar(snapshot_bin) || !nzchar(snapshot_src)) {
    stop("R_SNAPSHOT_BIN and R_SNAPSHOT_SRC must both be set")
  }
  # Nothing may land in a system or user library, and no engine may be built
  # against a dependency from one. setup.sh points R_LIBS_USER and R_LIBS_SITE
  # at r-lib, which leaves that directory and R's own base library.
  dir.create(dir_lib, recursive = TRUE, showWarnings = FALSE)
  lib_paths <- normalizePath(.libPaths())
  allowed <- normalizePath(c(dir_lib, .Library))
  if (!identical(lib_paths[[1L]], allowed[[1L]]) || length(setdiff(lib_paths, allowed))) {
    stop("R's libraries must be ", dir_lib, " and the base library only, got: ",
         paste(lib_paths, collapse = " , "),
         ". Run this through setup.sh, which sets R_LIBS_USER and R_LIBS_SITE.")
  }
  options(repos = c(CRAN = snapshot_bin),
          HTTPUserAgent = sprintf("R/%s R (%s)", getRversion(),
                                  paste(getRversion(), R.version$platform,
                                        R.version$arch, R.version$os)))
  r_bin <- file.path(R.home("bin"), "R")
  configured <- vapply(c("CFLAGS", "CXXFLAGS", "CXX17FLAGS", "FFLAGS"), function(v) {
    paste(suppressWarnings(system2(r_bin, c("CMD", "config", v), stdout = TRUE)),
          collapse = " ")
  }, "")
  lacking <- names(configured)[!grepl(FP_FLAG, configured, fixed = TRUE)]
  if (length(lacking)) {
    msg <- paste0("R CMD config lacks ", FP_FLAG, " for: ",
                  paste(lacking, collapse = ", "))
    if (strict_fp) stop(msg) else warning(msg, immediate. = TRUE)
  }
}

install_engine <- function(e) {
  record <- list(
    id = e$id, package = e$package, language = "R",
    requested_version = e$version, installed_version = NA_character_,
    status = "failed", url = NA_character_, archive = NA_character_,
    sha256 = NA_character_, sha256_expected = e$sha256,
    sha256_verified = FALSE, licence_declared = NA_character_,
    built_from_source = TRUE, fp_contract_off = NA,
    compile_lines = NA_integer_, compile_lines_missing_flag = NA_integer_,
    compile_lines_with_risky_flags = NA_integer_,
    log = NA_character_, error = NA_character_
  )
  finish <- function(record) {
    writeLines(to_json(record), file.path(dir_records, paste0(e$id, ".json")))
    record
  }
  tryCatch({
    if (!is.null(e$github)) {
      commit <- Sys.getenv("XBART_COMMIT", "")
      if (!grepl("^[0-9a-f]{40}$", commit)) {
        stop("XBART_COMMIT must be a full 40-hex commit, got '", commit, "'")
      }
      urls <- sprintf("https://github.com/%s/archive/%s.tar.gz", e$github, commit)
      archive <- sprintf("%s-%s.tar.gz", e$package, commit)
      expected <- Sys.getenv("XBART_SHA256", "")
      e$sha256 <- if (nzchar(expected)) expected else NA_character_
      record$sha256_expected <- e$sha256
      record$commit <- commit
    } else {
      urls <- cran_urls(e$package, e$version)
      archive <- sprintf("%s_%s.tar.gz", e$package, e$version)
    }
    tarball <- file.path(dir_downloads, archive)
    record$url <- fetch(urls, tarball)
    record$archive <- archive
    record$sha256 <- sha256_file(tarball)
    if (!is.na(e$sha256)) {
      if (!identical(record$sha256, e$sha256)) {
        stop(sprintf("SHA-256 mismatch for %s: expected %s, got %s",
                     archive, e$sha256, record$sha256))
      }
      record$sha256_verified <- TRUE
    }
    desc <- read_description(tarball)
    record$licence_declared <- desc$License
    if (!identical(desc$Package, e$package) || !identical(desc$Version, e$version)) {
      stop(sprintf("archive declares %s %s, expected %s %s",
                   desc$Package, desc$Version, e$package, e$version))
    }
    if (download_only) {
      record$status <- "downloaded"
      return(finish(record))
    }

    # Keep an engine that is already installed from this exact archive (a
    # restored cache). The stamp is written only after a successful install,
    # next to the record that describes that install.
    stamp_file <- file.path(dir_records, paste0(e$id, ".stamp"))
    record_file <- file.path(dir_records, paste0(e$id, ".json"))
    stamp <- paste(record$sha256, e$version)
    if (file.exists(stamp_file) && file.exists(record_file) &&
        identical(readLines(stamp_file, warn = FALSE), stamp) &&
        identical(installed_version(e$package), e$version)) {
      message(e$id, ": already installed from this archive; kept")
      return(list(id = e$id, status = "installed", requested_version = e$version,
                  installed_version = e$version, sha256 = record$sha256,
                  error = NA_character_))
    }
    unlink(stamp_file)

    for (dep in setdiff(e$source_deps, names(which(is_installed(e$source_deps))))) {
      utils::install.packages(dep, lib = dir_lib, repos = snapshot_src, type = "source")
    }
    deps <- dependency_names(desc)
    missing <- deps[!is_installed(deps)]
    if (length(missing)) utils::install.packages(missing, lib = dir_lib)
    still <- deps[!is_installed(deps)]
    if (length(still)) stop("dependencies not installed: ", paste(still, collapse = ", "))

    log_file <- file.path(dir_logs, paste0(e$id, ".install.log"))
    record$log <- log_file
    status <- system2(r_bin, c("CMD", "INSTALL", "--no-docs", "-l", shQuote(dir_lib),
                               shQuote(tarball)),
                      stdout = log_file, stderr = log_file)
    if (!identical(status, 0L)) stop("R CMD INSTALL failed; see ", log_file)

    record$installed_version <- installed_version(e$package)
    if (!identical(record$installed_version, e$version)) {
      stop(sprintf("installed %s is version %s, expected %s",
                   e$package, record$installed_version, e$version))
    }
    audit <- compile_line_audit(readLines(log_file, warn = FALSE))
    record[names(audit)] <- audit
    record$fp_contract_off <- if (audit$compile_lines == 0L) NA else
      audit$compile_lines_missing_flag == 0L
    if (strict_fp && isFALSE(record$fp_contract_off)) {
      stop(sprintf("%d compile line(s) lack %s",
                   audit$compile_lines_missing_flag, FP_FLAG))
    }
    record$status <- "installed"
    writeLines(stamp, stamp_file)
    finish(record)
  }, error = function(err) {
    record$error <- conditionMessage(err)
    record$status <- "failed"
    finish(record)
  })
}

selected <- Filter(function(e) identical(e$group, group), engines)
records <- lapply(selected, install_engine)
for (r in records) {
  cat(sprintf("%-18s %-12s requested %-10s installed %-10s sha256 %s\n",
              r$id, r$status, r$requested_version,
              ifelse(is.na(r$installed_version), "-", r$installed_version),
              ifelse(is.na(r$sha256), "-", r$sha256)))
  if (!is.na(r$error)) cat("    error: ", r$error, "\n", sep = "")
}
failed <- vapply(records, function(r) identical(r$status, "failed"), logical(1))
if (any(failed)) {
  msg <- paste0("engine(s) failed in group '", group, "': ",
                paste(vapply(records[failed], function(r) r$id, ""), collapse = ", "))
  if (soft) {
    message("SOFT FAILURE (recorded, setup continues): ", msg)
  } else {
    message("FAILURE: ", msg)
    quit(status = 1L, save = "no")
  }
}
