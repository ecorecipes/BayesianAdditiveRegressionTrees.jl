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

The planned list is in `lab/wiki/plan/package-style.md`. A vignette is added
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
julia +1.13 --project=. -e 'using BayesianAdditiveRegressionTrees, CSV, DataFrames, Plots'   # warm the cache; see below
export QUARTO_JULIA="$(julia +1.13 -e 'print(joinpath(Sys.BINDIR, "julia"))')"
quarto render 01_introduction/01_introduction.qmd --to gfm
```

Warm the precompilation cache before rendering. Quarto captures whatever the
first cell prints, so a `using` that triggers a rebuild writes Julia's
`Precompiling packages...` progress into the checked-in `.md`. It only bites
the first vignette rendered after the package changes, which makes it easy to
miss.

The R companions are rendered the same way from each `R/` subdirectory and
require R with `knitr`, `rmarkdown` and the reference package:

```bash
cd 01_introduction/R && quarto render 01_introduction.qmd --to gfm
```

The checked-in renders were made with Julia 1.13.4, R 4.6.0, dbarts 0.9-34
and Quarto 1.9.38 on aarch64 macOS. A fit is reproducible from its seed on
one machine; on another platform or library version the draws, and therefore
the printed numbers, can differ.

## Data

Every dataset is simulated by `generate_data.jl` from the data-generating
process stated in its vignette, with a fixed seed, so the data cannot drift
from the narrative. The CSV files are checked in and never edited by hand.

```bash
julia +1.13 --project=. generate_data.jl
```

Currently that covers `01_introduction/data.csv` and
`01_introduction/data_test.csv`.

A fixed seed pins the random stream of one Julia version. If a future Julia
release changes the stream of `Xoshiro`, regenerating would change the CSV
files; the fix then is to re-render the affected vignette, not to edit its
prose by hand.
