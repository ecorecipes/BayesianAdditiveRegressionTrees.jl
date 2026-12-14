# Vignettes

Each numbered directory contains a Quarto vignette (`.qmd`) for
BayesianAdditiveRegressionTrees.jl, the CSV data it reads, and an `R/`
subdirectory with a companion vignette that runs a comparable analysis on the
**same** CSV files with a reference R package.

GFM renders (`.md` plus `*_files/` figures) are checked in so the vignettes
can be browsed on GitHub; re-render them after changing a `.qmd` or the
package. HTML and PDF renders are local-only build artifacts.

| No. | Vignette | Companion |
| :---- | :---- | :---- |
| 01 | [Introduction: regression on Friedman data](01_introduction/01_introduction.md) | [dbarts](01_introduction/R/01_introduction.md) |
| 02 | [Priors and calibration](02_priors_and_calibration/02_priors_and_calibration.md) | [BART](02_priors_and_calibration/R/02_priors_and_calibration.md) |
| 03 | [Convergence and diagnostics](03_convergence_and_diagnostics/03_convergence_and_diagnostics.md) | [BART, coda](03_convergence_and_diagnostics/R/03_convergence_and_diagnostics.md) |
| 04 | [Classification: probit, logit and several classes](04_classification/04_classification.md) | [BART](04_classification/R/04_classification.md) |
| 05 | [Variable selection with the sparse prior](05_sparse_prior/05_sparse_prior.md) | [BART](05_sparse_prior/R/05_sparse_prior.md) |
| 06 | [Categorical predictors and missing data](06_categorical_and_missing/06_categorical_and_missing.md) | [dbarts](06_categorical_and_missing/R/06_categorical_and_missing.md) |
| 07 | [Migrating from R and Python](07_migrating/07_migrating.md) | [dbarts, BART, StochTree](07_migrating/R/07_migrating.md) |
| 08 | [Grow-from-root warm starts](08_grow_from_root/08_grow_from_root.md) | [StochTree](08_grow_from_root/R/08_grow_from_root.md) |
| 09 | [Leaf regression on a basis](09_leaf_regression/09_leaf_regression.md) | [StochTree](09_leaf_regression/R/09_leaf_regression.md) |
| 10 | [Causal inference with Bayesian causal forests](10_causal_forests/10_causal_forests.md) | [StochTree](10_causal_forests/R/10_causal_forests.md) |
| 11 | [Random effects](11_random_effects/11_random_effects.md) | [StochTree](11_random_effects/R/11_random_effects.md) |
| 12 | [Survival analysis: discrete time, competing risks and accelerated failure time](12_survival/12_survival.md) | [BART](12_survival/R/12_survival.md) |
| 13 | [Soft BART: smooth trees with learned bandwidths](13_soft_trees/13_soft_trees.md) | [SoftBart](13_soft_trees/R/13_soft_trees.md) |
| 14 | [BART inside a Turing model](14_bart_in_turing/14_bart_in_turing.md) | [PyMC-BART (Python)](14_bart_in_turing/python/14_bart_in_turing.md) |
| 15 | [GPU sampling with the fixed-depth model](15_gpu_sampling/15_gpu_sampling.md) | [bartz](15_gpu_sampling/python/15_gpu_sampling.md) (Python) |
| 16 | [Performance and memory](16_performance_and_memory/16_performance_and_memory.md) | none |
| 17 | [Heteroskedastic regression](17_heteroskedastic/17_heteroskedastic.md) | [StochTree](17_heteroskedastic/R/17_heteroskedastic.md) |
| 18 | [Ordinal and binary outcomes with the complementary log-log link](18_cloglog/18_cloglog.md) | [StochTree](18_cloglog/R/18_cloglog.md) |
| 19 | [Categorical subsets, networks and varying coefficients](19_categorical_subsets/19_categorical_subsets.md) | [flexBART](19_categorical_subsets/R/19_categorical_subsets.md) |
| 20 | [Missing data, variable selection and interactions](20_missing_data_selection/20_missing_data_selection.md) | [bartMachine](20_missing_data_selection/R/20_missing_data_selection.md) |
| 21 | [BART-BMA: model averaging of sums of trees (approximate)](21_bart_bma/21_bart_bma.md) | [bartBMA](21_bart_bma/R/21_bart_bma.md) |
| 22 | [Multivariate and mixed outcomes](22_multivariate/22_multivariate.md) | [bartz](22_multivariate/python/22_multivariate.md) (Python) |

The planned list is kept with the project's design notes. A vignette is added
when its feature exists.

A companion is not a validation. The engines' default models differ (for
example in their cutpoint grids), so the two renders are not expected to
agree number for number, and no vignette claims that they sample the same
posterior. Matched comparisons belong to the parity and equivalence work of
roadmap milestone M4.

## Rendering

From this directory (requires [Quarto](https://quarto.org) and an instantiated
Julia environment). The package needs Julia 1.13 or later; Quarto runs the
`julia` it finds on the path unless `QUARTO_JULIA` names another one.

```bash
julia +1.13 --project=. -e 'using Pkg; Pkg.instantiate()'
julia +1.13 --project=. -e 'using BayesianAdditiveRegressionTrees, CSV, DataFrames, Plots, MCMCChains, MCMCDiagnosticTools, StatsModels'   # warm the cache; see below
export QUARTO_JULIA="$(julia +1.13 -e 'print(joinpath(Sys.BINDIR, "julia"))')"
quarto render 01_introduction/01_introduction.qmd --to gfm
```

Warm the precompilation cache before rendering. Quarto captures whatever the
first cell prints, so a `using` that triggers a rebuild writes Julia's
`Precompiling packages...` progress into the checked-in `.md`. It only bites
the first vignette rendered after the package changes, which makes it easy to
miss.

The R companions are rendered the same way from each `R/` subdirectory and
require R with `knitr`, `rmarkdown` and the reference package. dbarts and
coda come from the R library; BART and StochTree are taken from the
project-local library that `test/reference/setup.sh` installs
(`test/reference/.env/r-lib`), which the companions add to the search path
when it exists:

```bash
cd 01_introduction/R && quarto render 01_introduction.qmd --to gfm
```

The checked-in renders were made with Julia 1.13.4, R 4.6.0, dbarts 0.9-34,
BART 2.9.10, StochTree 0.4.5, coda 0.19-4.1 and Quarto 1.9.38 on aarch64
macOS. Vignettes 02, 03, 06 and 07 and their companions were rendered on
2026-11-28 while milestone M5 was in progress, and vignettes 04 and 12 and
their companions on 2026-11-29 during the M8 follow-up, and vignettes 10 and 18 and their companions on
2026-11-28 for milestone M7, part 4. Vignette 19 and its
companion (flexBART 2.0.6) were rendered on 2026-11-29 during M9. Vignettes 09, 13,
19, 20, 21 and 22 (Julia side only) were re-rendered on 2026-11-28 in M10 for the
renamed functions; only names and timings changed. A fit is reproducible from its seed on
one machine; on another platform or library version the draws, and therefore
the printed numbers, can differ.

## Data

Every dataset is simulated by `generate_data.jl` from the data-generating
process stated in its vignette, with a fixed seed, so the data cannot drift
from the narrative. The CSV files are checked in and never edited by hand.

```bash
julia +1.13 --project=. generate_data.jl
```

Currently that covers `01_introduction/data.csv` and `data_test.csv`,
`02_priors_and_calibration/data.csv`, `03_convergence_and_diagnostics/data.csv`,
`06_categorical_and_missing/data.csv` and `data_test.csv` (missing values are
empty fields), and `07_migrating/data.csv`.
Vignette 04 reads `04_classification/binary.csv`, `binary_test.csv`,
`classes.csv` and `classes_test.csv`, and vignette 12 reads
`12_survival/data.csv` and `crisk.csv`, from the same script.
Vignette 19 reads `19_categorical_subsets/data.csv` (missing values are empty
fields) and `network.csv`, from the same script. Vignette 13 reads `13_soft_trees/data.csv` and `data_test.csv` (rendered on
2026-11-29 with SoftBart 1.0.3 from the project-local library).
Vignette 14 reads `14_bart_in_turing/data.csv` (300 training rows) and
`14_bart_in_turing/data_test.csv` (200 test rows), from the same script.

Vignette 22 reads `22_multivariate/data.csv` and `data_test.csv` from the same
script; it and its Python companion (bartz 0.14.0 with jax 0.12.1, from the
pinned sdist and `test/reference/requirements-bartz.txt`, plus Jupyter, with
`QUARTO_PYTHON` naming that environment's Python) were rendered on 2026-11-29.

A fixed seed pins the random stream of one Julia version. If a future Julia
release changes the stream of `Xoshiro`, regenerating would change the CSV
files; the fix then is to re-render the affected vignette, not to edit its
prose by hand.

Vignette 05 reads `05_sparse_prior/data.csv` and `data_test.csv`, vignette 15
reads `15_gpu_sampling/data.csv`, and vignette 16 reads
`16_performance_and_memory/data.csv`, from the same script (predictors
written rounded to four decimals). Vignettes 05, 15 and 16 and the companions
of 05 (BART 2.9.10) and 15 (bartz 0.14.0 with jax 0.12.1 on the CPU, from the
pinned sdist and `test/reference/requirements-bartz.txt`, plus Jupyter) were
rendered on 2026-11-29 on an Apple M3 Pro shared with other work; their
timings are single measurements and print the load average.

Vignette 15 has its own Julia environment, `15_gpu_sampling/Project.toml`
(Metal.jl and KernelAbstractions.jl), because Metal.jl cannot be resolved
together with the shared environment's packages. Instantiate and warm it
separately; its front matter starts Julia with `--project=.`:

```bash
julia +1.13 --project=15_gpu_sampling -e 'using Pkg; Pkg.instantiate(); using BayesianAdditiveRegressionTrees, CSV, DataFrames, KernelAbstractions, Metal, Plots'
quarto render 15_gpu_sampling/15_gpu_sampling.qmd --to gfm
```

Without a working Metal device (any machine but an Apple-silicon Mac) its GPU
cells print that they were skipped. Vignette 16 has no companion.

Vignette 14's companion is in Python (`python/`): it needs a Python with
PyMC-BART at the versions of `test/reference/requirements-pymc-bart.txt` and
Jupyter (`nbclient`, `nbformat`, `ipykernel`), named by `QUARTO_PYTHON`:

```bash
(cd 14_bart_in_turing/python && QUARTO_PYTHON=/path/to/python quarto render 14_bart_in_turing.qmd --to gfm)
```
