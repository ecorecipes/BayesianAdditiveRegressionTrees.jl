#!/usr/bin/env Rscript
# Black-box run of BART 2.9.10's rs.pbart for the gap-31 equivalence screen
# (test/reference/rs-pbart-manifest.json). Public interface only; the engine
# is run, not read. Behaviour relied on is that of the approved specification
# lab/wiki/specs/bart-r-rs-pbart-srstepwise.md and is checked here:
#
# - the shard assignment is stratrs(y, C) right after the generator is set to
#   L'Ecuyer-CMRG and seeded with `seed` (observation 1). It is reproduced and
#   checked against the engine's outputs: shard 1's first-chain probabilities
#   (prob.train) equal pnorm of the first chain block of yhat.shard at the
#   rows of shard 1, and with keeptrainfits = TRUE block h of the pooled
#   training draws equals yhat.shard at the rows of shard h;
# - the pooled draws are stacked shard by shard and chain by chain (the same
#   check), and the cutpoint grid is written out for the harness to compare.
#
#   Rscript bart_r_rs_pbart.R <workload directory>
#
# Reads settings.tsv, X.tsv, y.tsv, probes.tsv; writes draws.tsv (shard,
# chain, draw, one column per probe probability, splits), shards.txt (the
# shard of each training row), grid.txt (one line of cutpoints per column)
# and realized.tsv.

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
suppressPackageStartupMessages(library(BART))

read_matrix <- function(name) as.matrix(utils::read.table(file.path(dir, name), header = FALSE))
settings <- utils::read.table(file.path(dir, "settings.tsv"), header = FALSE, sep = "\t",
                              stringsAsFactors = FALSE)
num <- function(key) as.numeric(settings[[2]][settings[[1]] == key])

X <- read_matrix("X.tsv")
y <- as.numeric(read_matrix("y.tsv"))
probes <- read_matrix("probes.tsv")
R <- as.integer(num("chains")); burn <- as.integer(num("burn"))
thin <- as.integer(num("thin")); D <- as.integer(num("nsave"))
C <- as.integer(num("shards")); seed <- as.integer(num("seed"))
stopifnot(parallel::detectCores() >= R)

quiet <- function(expr) { utils::capture.output(value <- expr); value }
fit <- quiet(BART::rs.pbart(x.train = X, y.train = y, x.test = probes, C = C,
  k = num("k"), power = num("beta"), base = num("alpha"), ntree = as.integer(num("ntrees")),
  numcut = 100L, ndpost = R * D, nskip = burn, keepevery = thin, keeptrainfits = TRUE,
  mc.cores = R, seed = seed, printevery = 1000000L))

# The assignment, reproduced under the same seeding.
set.seed(seed, kind = "L'Ecuyer-CMRG")
shards <- BART::stratrs(y, C)
n <- length(y)
s1 <- which(shards == 1)
check_prob <- max(abs(stats::pnorm(fit$yhat.shard[seq_len(D), s1]) - fit$prob.train))
pooled <- fit$yhat.train$yhat.train
check_blocks <- 0
for (h in seq_len(C)) {
  rows <- (h - 1) * R * D + seq_len(R * D)
  sh <- which(shards == h)
  check_blocks <- max(check_blocks, abs(pooled[rows, sh] - fit$yhat.shard[, sh]))
}
if (!(check_prob < 1e-12 && check_blocks < 1e-12))
  stop("the reproduced shard assignment does not match the engine's outputs (",
       check_prob, ", ", check_blocks, ")")
stopifnot(nrow(fit$yhat.test$prob.test) == C * R * D, nrow(fit$varcount) == C * R * D)

values <- fit$yhat.test$prob.test
splits <- rowSums(as.matrix(fit$varcount))
index <- expand.grid(draw = seq_len(D), chain = seq_len(R), shard = seq_len(C))
out <- cbind(index$shard, index$chain, index$draw, values, splits)
colnames(out) <- c("shard", "chain", "draw", sprintf("p_%d", seq_len(ncol(values))), "splits")
utils::write.table(out, file.path(dir, "draws.tsv"), sep = "\t", row.names = FALSE,
                   quote = FALSE)
writeLines(as.character(shards), file.path(dir, "shards.txt"))
writeLines(vapply(fit$treedraws$cutpoints, function(v) paste(sprintf("%.17g", v),
  collapse = ","), ""), file.path(dir, "grid.txt"))
realized <- list(offset = fit$binaryOffset, ndraws = nrow(values), check_prob = check_prob,
  check_blocks = check_blocks, rng_kind = RNGkind()[1])
text <- vapply(realized, function(v)
  if (is.double(v)) sprintf("%.17g", v) else as.character(v), "")
utils::write.table(data.frame(key = names(realized), value = text),
                   file.path(dir, "realized.tsv"), sep = "\t", row.names = FALSE,
                   col.names = FALSE, quote = FALSE)
