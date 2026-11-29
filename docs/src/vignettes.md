# Vignettes

Worked analyses, each a Quarto document in the repository's `vignettes/`
directory with the CSV data it reads and a companion that runs a comparable
analysis on the same data with a reference engine. The renders linked below
are the checked-in GitHub-flavoured Markdown. A companion is not a
validation: the engines' default models differ, and no vignette claims that
two engines sample the same posterior (matched comparisons are in the
repository's parity reports).

| No. | Vignette | Companion |
| :---- | :---- | :---- |
| 01 | [Introduction: regression on Friedman data](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/01_introduction/01_introduction.md) | [dbarts](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/01_introduction/R/01_introduction.md) |
| 02 | [Priors and calibration](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/02_priors_and_calibration/02_priors_and_calibration.md) | [BART](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/02_priors_and_calibration/R/02_priors_and_calibration.md) |
| 03 | [Convergence and diagnostics](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/03_convergence_and_diagnostics/03_convergence_and_diagnostics.md) | [BART, coda](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/03_convergence_and_diagnostics/R/03_convergence_and_diagnostics.md) |
| 04 | [Classification: probit, logit and several classes](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/04_classification/04_classification.md) | [BART](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/04_classification/R/04_classification.md) |
| 06 | [Categorical predictors and missing data](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/06_categorical_and_missing/06_categorical_and_missing.md) | [dbarts](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/06_categorical_and_missing/R/06_categorical_and_missing.md) |
| 07 | [Migrating from R and Python](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/07_migrating/07_migrating.md) | [dbarts, BART, StochTree](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/07_migrating/R/07_migrating.md) |
| 08 | [Grow-from-root warm starts](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/08_grow_from_root/08_grow_from_root.md) | [StochTree](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/08_grow_from_root/R/08_grow_from_root.md) |
| 09 | [Leaf regression on a basis](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/09_leaf_regression/09_leaf_regression.md) | [StochTree](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/09_leaf_regression/R/09_leaf_regression.md) |
| 10 | [Causal inference with Bayesian causal forests](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/10_causal_forests/10_causal_forests.md) | [StochTree](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/10_causal_forests/R/10_causal_forests.md) |
| 11 | [Random effects](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/11_random_effects/11_random_effects.md) | [StochTree](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/11_random_effects/R/11_random_effects.md) |
| 12 | [Survival analysis: discrete time, competing risks and accelerated failure time](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/12_survival/12_survival.md) | [BART](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/12_survival/R/12_survival.md) |
| 13 | [Soft BART: smooth trees with learned bandwidths](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/13_soft_trees/13_soft_trees.md) | [SoftBart](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/13_soft_trees/R/13_soft_trees.md) |
| 14 | [BART inside a Turing model](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/14_bart_in_turing/14_bart_in_turing.md) | [PyMC-BART (Python)](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/14_bart_in_turing/python/14_bart_in_turing.md) |
| 17 | [Heteroskedastic regression](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/17_heteroskedastic/17_heteroskedastic.md) | [StochTree](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/17_heteroskedastic/R/17_heteroskedastic.md) |
| 18 | [Ordinal and binary outcomes with the complementary log-log link](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/18_cloglog/18_cloglog.md) | [StochTree](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/18_cloglog/R/18_cloglog.md) |
| 19 | [Categorical subsets, networks and varying coefficients](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/19_categorical_subsets/19_categorical_subsets.md) | [flexBART](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/19_categorical_subsets/R/19_categorical_subsets.md) |
| 20 | [Missing data, variable selection and interactions](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/20_missing_data_selection/20_missing_data_selection.md) | [bartMachine](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/20_missing_data_selection/R/20_missing_data_selection.md) |
| 21 | [BART-BMA: model averaging of sums of trees (approximate)](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/21_bart_bma/21_bart_bma.md) | [bartBMA](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/21_bart_bma/R/21_bart_bma.md) |
| 22 | [Multivariate and mixed outcomes](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/22_multivariate/22_multivariate.md) | [bartz](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/vignettes/22_multivariate/python/22_multivariate.md) (Python) |

Numbers 05 (variable selection with the sparse prior), 15 (GPU sampling)
and 16 (performance and memory) are planned and not yet written.
