#!/usr/bin/env Rscript
# Black-box runs for the checks of
# test/reference/bartmachine-addendum1-manifest.json (backlog gaps 13 and
# 14): R's shapiro.test, and bartMachine 1.4.2's mean imputation and
# interaction constraints. Public interface only; the engines are run, not
# read.
#
#   Rscript bartmachine_addendum.R <directory>
#
# settings.tsv (key, value) names the task:
#
#   shapiro      samples.txt holds one sample per line (space-separated);
#                writes shapiro.tsv: n, W, p-value (17 significant digits).
#   mean         X.tsv (header, NA = missing) and y.tsv; a fit with
#                replace_missing_data_with_x_j_bar = TRUE; writes fill.tsv:
#                row, column, value of the engine's model matrix at every
#                missing entry of X.
#   constraints  X.tsv, y.tsv and `constraints` ("1,2;3,4"); a fit with
#                interaction_constraints; writes edges.tsv: draw, tree,
#                path id, parent column, child column (1-based model-matrix
#                columns) of every internal parent -> internal child pair of
#                the trees at the draws listed in `draws`, and paths.tsv:
#                draw, tree, the split columns of each root-to-leaf path.

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
settings <- utils::read.table(file.path(dir, "settings.tsv"), header = FALSE, sep = "\t",
                              stringsAsFactors = FALSE, colClasses = "character")
setting <- function(key) settings[[2]][settings[[1]] == key]
num <- function(key) as.numeric(setting(key))
task <- setting("task")

if (task == "shapiro") {
  lines <- readLines(file.path(dir, "samples.txt"))
  out <- character(0)
  for (l in lines) {
    x <- as.numeric(strsplit(l, " ")[[1]])
    t <- stats::shapiro.test(x)
    out <- c(out, paste(length(x), sprintf("%.17g", t$statistic), sprintf("%.17g", t$p.value),
                        sep = "\t"))
  }
  writeLines(out, file.path(dir, "shapiro.tsv"))
  writeLines(paste("R", as.character(getRversion()), sep = "\t"), file.path(dir, "realized.tsv"))
  quit(save = "no")
}

options(java.parameters = c("-Xmx2g", "--add-modules=jdk.incubator.vector"))
suppressPackageStartupMessages(library(bartMachine))
set_bart_machine_num_cores(1)
read_frame <- function(name) utils::read.table(file.path(dir, name), header = TRUE, sep = "\t",
                                               na.strings = "NA")
X <- read_frame("X.tsv")
y <- read_frame("y.tsv")[[1]]
seed <- as.integer(num("seed"))
realized <- c(paste("version", as.character(utils::packageVersion("bartMachine")), sep = "\t"))

if (task == "mean") {
  set.seed(seed)
  bm <- bartMachine(X = X, y = y, num_trees = 5, num_burn_in = 10,
    num_iterations_after_burn_in = 10, replace_missing_data_with_x_j_bar = TRUE, seed = seed,
    verbose = FALSE)
  M <- bm$model_matrix_training_data
  out <- c("row\tcolumn\tvalue")
  for (j in seq_len(ncol(X))) for (i in which(is.na(X[[j]]))) {
    out <- c(out, paste(i, j, sprintf("%.17g", M[i, colnames(X)[j]]), sep = "\t"))
  }
  writeLines(out, file.path(dir, "fill.tsv"))
} else if (task == "constraints") {
  groups <- lapply(strsplit(strsplit(setting("constraints"), ";")[[1]], ","), as.numeric)
  draws <- as.integer(strsplit(setting("draws"), ",")[[1]])
  set.seed(seed)
  bm <- bartMachine(X = X, y = y, num_trees = as.integer(num("ntrees")),
    num_burn_in = as.integer(num("burn")),
    num_iterations_after_burn_in = as.integer(num("nsave")),
    interaction_constraints = groups, seed = seed, verbose = FALSE)
  edges <- c("draw\ttree\tparent\tchild")
  paths <- c("draw\ttree\tcolumns")
  walk <- function(node, d, t, above) {
    if (isTRUE(node$isLeaf)) {
      paths <<- c(paths, paste(d, t, paste(above, collapse = ","), sep = "\t"))
      return(invisible(NULL))
    }
    j <- node$splitAttributeM + 1
    for (child in list(node$left, node$right)) {
      if (!isTRUE(child$isLeaf)) {
        edges <<- c(edges, paste(d, t, j, child$splitAttributeM + 1, sep = "\t"))
      }
      walk(child, d, t, c(above, j))
    }
  }
  for (d in draws) {
    trees <- extract_raw_node_data(bm, g = d)
    for (t in seq_along(trees)) walk(trees[[t]], d, t, integer(0))
  }
  writeLines(edges, file.path(dir, "edges.tsv"))
  writeLines(paths, file.path(dir, "paths.tsv"))
}
writeLines(realized, file.path(dir, "realized.tsv"))
