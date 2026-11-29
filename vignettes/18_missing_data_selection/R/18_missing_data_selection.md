# Missing data, variable selection and interactions with bartMachine
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting with and without
  indicators](#fitting-with-and-without-indicators)
- [Inclusion proportions](#inclusion-proportions)
- [Permutation variable selection](#permutation-variable-selection)
- [Interactions](#interactions)

## Overview

This is the R companion of the vignette “Missing data, variable
selection and interactions”. It fits the vignette’s CSV files with
bartMachine 1.4.2, with missing data incorporated in attributes and with
missingness indicators, and runs its permutation variable selection and
interaction investigator.

bartMachine’s sampler is not the Julia package’s: its grow and prune
acceptance ratios and its treatment of missing values in eligibility
differ, and it draws some random variates from finite libraries. The
numbers are not expected to agree with the Julia vignette, and no
equivalence is claimed here; the declared comparison is in the
repository’s parity report.

## Setup

bartMachine needs Java 21 or later. The project-local library that
`test/reference/setup.sh` installs is used when it exists, with the JDK
it found; the Java code needs the incubator vector module.

``` r
lib <- normalizePath("../../../test/reference/.env/r-lib", mustWork = FALSE)
if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
jh <- normalizePath("../../../test/reference/.env/java_home", mustWork = FALSE)
if (file.exists(jh) && !nzchar(Sys.getenv("JAVA_HOME"))) Sys.setenv(JAVA_HOME = readLines(jh)[1])
options(java.parameters = c("-Xmx4g", "--add-modules=jdk.incubator.vector"))
suppressPackageStartupMessages(library(bartMachine))
as.character(packageVersion("bartMachine"))
```

    [1] "1.4.2"

## Data

``` r
df <- read.csv("../data.csv")
test <- read.csv("../data_test.csv")
names_x <- paste0("x", 1:8)
X <- df[, names_x]; y <- df$y
Xtest <- test[, names_x]
colSums(is.na(X))
```

     x1  x2  x3  x4  x5  x6  x7  x8 
     60   0   0 122   0   0   0   0 

## Fitting with and without indicators

``` r
plain <- bartMachine(X, y, use_missing_data = TRUE, seed = 18, verbose = FALSE)
withm <- bartMachine(X, y, use_missing_data = TRUE,
                     use_missing_data_dummies_as_covars = TRUE, seed = 18, verbose = FALSE)
rmse <- function(a, b) sqrt(mean((a - b)^2))
miss4 <- is.na(test$x4)
for (fit in list(plain, withm)) {
  p <- predict(fit, Xtest)
  cat(sprintf("RMSE %.3f   (x4 missing: %.3f, x4 present: %.3f)\n", rmse(p, test$f),
              rmse(p[miss4], test$f[miss4]), rmse(p[!miss4], test$f[!miss4])))
}
```

    RMSE 2.239   (x4 missing: 3.408, x4 present: 1.575)
    RMSE 2.183   (x4 missing: 3.205, x4 present: 1.628)

## Inclusion proportions

``` r
props <- get_var_props_over_chain(withm)
round(props, 3)
```

       x1    x2    x3    x4    x5    x6    x7    x8  M_x1  M_x4 
    0.162 0.140 0.118 0.112 0.095 0.065 0.072 0.064 0.084 0.089 

## Permutation variable selection

As in the Julia vignette, 5 replicates and 50 permutations.

``` r
sel <- var_selection_by_permute(withm, num_reps_for_avg = 5, num_permute_samples = 50,
                                plot = FALSE)
```

``` r
list(local = sel$important_vars_local_names,
     global_max = sel$important_vars_global_max_names,
     global_se = sel$important_vars_global_se_names)
```

    $local
    [1] "x2" "x1" "x3" "x4"

    $global_max
    [1] "x2" "x1" "x3"

    $global_se
    [1] "x2" "x1" "x3"

## Interactions

bartMachine’s reported averages for a pair of distinct columns are half
the mean count per refit (the Julia package reports the count itself);
the ranking is the same.

``` r
inter <- interaction_investigator(withm, plot = FALSE)
```

``` r
long <- inter$interaction_counts_avg_and_sd_long
head(long[long$var1 != long$var2, ], 6)
```

       var1 var2 avg_interaction   se_interaction
    2    x1   x2          1824.7 879.258603091895
    21   x3   x4             457 242.675915574661
    14   x2   x5           347.7  189.12806360888
    18   x2 M_x1           269.4 183.668929205665
    12   x2   x3           262.7 127.056601560092
    22   x3   x5             228 108.893015794811
