# Comparison with Other Engines

This page says what has been established about this package's sampler in
relation to three classic BART implementations for R: dbarts 0.9-34, BART
2.9.10 (its function `wbart`) and BayesTree 0.3-1.5. It reports comparisons
that were run and recorded; it makes no claim beyond them, and none about
speed.

## Different defaults are different models

The model [`bart`](@ref) fits by default is the package's own
([The BART Model](model.md)). Its tree prior gives mass only to rules that
leave training rows on both sides of a split, and a node with no such rule
is a leaf with prior probability one. The classic engines count the rules of
a node from the cutpoint grid alone, whatever the training rows, and reject
or discount trees afterwards. That is a different prior, so the posteriors
differ, and comparing default runs of two engines says little about either.

A comparison is meaningful only between *matched* models: the same data, the
same cutpoints, the same numeric prior scales and the same tree prior. The
first three are matched through the engines' public arguments. The fourth
needs the package to state the other engine's tree prior, which it can
through three options of [`TreePrior`](@ref), accepted by [`bart`](@ref) and
[`BARTSampler`](@ref):

| To state the target that the specification of | pass |
| :---- | :---- |
| dbarts 0.9-34 describes | `constraint_policy = :globally_conditioned_prior` |
| BART 2.9.10 `wbart` describes | `constraint_policy = :globally_conditioned_prior`, `variable_mass = :uniform_all_variables`, `min_leaf_n = 5` |
| BayesTree 0.3-1.5 describes | `constraint_policy = :globally_conditioned_prior`, `small_node_n = 5`, `small_node_split_factor = 0.001` |

Each changes the posterior and the model fingerprint. They are there for
comparisons; they are not recommended settings, and the defaults are not
changed by them. "The target the specification describes" is meant
literally: for two of the three engines the engine itself was found not to
sample that target, as described below.

```jldoctest comparison
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> y = sin.(3 .* vec(X));

julia> default = bart(X, y; ntrees = 5, nburn = 20, nsave = 20, seed = 1);

julia> matched = bart(X, y; ntrees = 5, nburn = 20, nsave = 20, seed = 1,
           constraint_policy = :globally_conditioned_prior);

julia> matched.model.constraint_policy, matched.model.forced_terminal_policy
(:globally_conditioned_prior, :no_grid_rule_or_max_depth)

julia> matched.model_fingerprint == default.model_fingerprint
false
```

## How a comparison is judged

Two correct samplers of one posterior do not produce the same draws, so
draws are never compared one by one. Posterior means of declared functionals
are compared: the noise variance, the regression function at fixed probe
points, the mean number of leaves per tree, and the number of splits on each
predictor. For a functional with estimates `a` and `b` and Monte Carlo
standard errors `mcse_a` and `mcse_b`, the screen is

```math
|a - b| \le 4 \sqrt{\mathrm{mcse}_a^2 + \mathrm{mcse}_b^2} + \text{margin},
```

with a practical margin fixed in advance. A comparison whose combined
standard error exceeds a quarter of the margin is inconclusive, whatever the
difference, and one whose chains have not converged (rank-normalized split
R-hat above 1.01, or bulk or tail effective sample size below 400) is not
judged at all. The workloads, functionals, margins, chains, run lengths and
seeds are written down before the runs, in
`test/reference/equivalence-manifest.json`. Passing is a screen, not a proof
of equivalence.

On two problems small enough to enumerate every tree, the exact posterior is
computed independently of any sampler, and each engine and the package are
compared with it directly.

## What was found

Everything here was run on one development machine (macOS on arm64, R
4.6.0, the engines built from their pinned CRAN archives) on 27 November
2026. It has not yet been repeated on the project's reference platform, and
the numbers below are that run's.

### The package against the exact posterior

On both enumerable problems, under each of the three policies above, the
package's sampler reproduces the exact posterior of every declared
functional. With 80,000 retained draws per run the largest difference was
0.15 of its allowed bound; the standard errors were between 0.0012 and
0.0032. (Under its default prior the sampler is checked against exact
posteriors of other small problems in the ordinary test suite.)

### dbarts 0.9-34, restricted to grow and prune moves

dbarts can be told to propose grow and prune moves only (its other moves
keep a total probability of `1e-12`; exactly zero is refused). Run that way,
it reproduces the exact posterior of both enumerable problems as well:
largest difference 0.16 of its bound. On the second problem its target and
the package's default prior genuinely differ (for instance 0.204 against
0.229 expected splits on one predictor), and dbarts and the package under
`constraint_policy = :globally_conditioned_prior` both land on the dbarts
value.

On the Friedman data (200 rows, ten predictors, 200 trees, 16 chains of
2,000 retained draws on each side) all 23 declared functionals pass: the
largest difference was 0.18 of its bound, every rank-normalized split R-hat
was at most 1.005 and every effective sample size above 10,000. For example
the mean number of leaves per tree was 2.4806 in the package and 2.4817 in
dbarts, with a combined standard error of 0.0005. Three shorter runs before
that one were inconclusive: nothing failed in them, but they missed a
convergence or precision requirement on one or two functionals, and they
are not counted as passes.

### dbarts with its default moves, and BayesTree

With its default mixture of moves (which adds change and swap moves) dbarts
passes on the one-predictor problem and **fails** on the two-predictor one:
the expected number of splits on one predictor is 0.296 where the exact
value is 0.204, and the regression function at one probe is 1.203 where the
exact value is 1.384, with standard errors near 0.002 and 0.003. BayesTree,
whose moves are the same and cannot be changed, gives the same numbers. The
change and swap moves of these two engines therefore do not leave the
stated posterior unchanged on that problem. On the Friedman data no
functional of BayesTree's run exceeded its margin against the package under
BayesTree's stated target, but one was too imprecise to judge, so that
comparison is inconclusive.

Since this comparison was run, [`bart`](@ref) has gained change and swap
moves of its own, through `change_weight` and `swap_weight` (both zero by
default, so the default kernel is still grow and prune). The test suite checks
their kernel by detailed balance on every tree of small enumerated supports,
under the default prior and the globally conditioned one, and checks that a
chain using all four moves visits trees with their exact posterior
frequencies. The two-predictor problem above has not been rerun through
`bart` with these moves, and the package's moves have not been compared with
dbarts' or BayesTree's.

### BART 2.9.10, `wbart`

`wbart` has grow and prune moves only, and its specification derives a
target for it. Its draws do not follow that target: on both enumerable
problems and on the Friedman data it has fewer splits (about 5 % fewer
leaves per tree on Friedman), and the comparison **fails**. Tabulating the
tree structures it visits on a one-tree problem shows that trees with three
or more leaves appear about half as often, relative to smaller trees, as the
stated target gives. The cause is not established. The package under
`variable_mass = :uniform_all_variables` and `min_leaf_n = 5` samples the
stated target exactly; that is not the same as sampling what `wbart`
samples, and no equivalence with `wbart` is claimed.

### The default prior against the dbarts target

On the Friedman data the package's default prior and the dbarts target give
the same regression function and noise variance to within the margins, and
a slightly different ensemble: 2.515 leaves per tree under the default prior
against 2.482 under the dbarts target (standard error 0.0007), and about 0.5
to 0.9 more splits on each predictor out of 25 to 38.

### Why the three engines differ

A later review of the engines (28 November 2026) found the reasons, stated
as mathematics. `wbart` accepts every grow from a tree with a single split
with half the probability its stated target needs; this answers "the cause
is not established" above. dbarts and BayesTree accept a change of a split's
variable without the proposal ratio that move needs; their swap moves are
correct. With their default moves, therefore, these engines do not sample a
posterior of any stated prior, except dbarts and BayesTree on a single
predictor.

To test this, the engines' actual structure kernels were rebuilt in the test
suite, on the two enumerable problems with one tree and the noise variance
held nearly fixed (`sigdf = 1e7`), and their exact stationary distributions
computed. Each engine agrees with the stationary distribution of its own
kernel within the predeclared margins (largest difference 0.23 of its bound
in 8 runs), and still differs from the stated target where predicted (for
instance 0.312 against 0.212 expected splits on one predictor for dbarts'
default moves). This explains the mismatches; it does not make these
engines references for a stated model. dbarts restricted to grow and prune
moves remains the one engine matched to a stated target.

### Summary

| Engine | Kernel | Exact problems | Friedman, 200 rows | Standing |
| :---- | :---- | :---- | :---- | :---- |
| dbarts 0.9-34 | grow and prune only | pass, both | pass (after three inconclusive shorter runs) | matched target |
| dbarts 0.9-34 | default mixture | pass one, fail one | not run | no stated target; matches its own kernel |
| BayesTree 0.3-1.5 | fixed mixture | pass one, fail one | inconclusive, no failure | no stated target; matches its own kernel |
| BART 2.9.10 `wbart` | grow and prune | fail, both | fail | not the stated target; matches its own kernel |

The full tables, with every difference, standard error, margin and
diagnostic, are in the run summaries under `test/reference/results/` in
the repository.

### The sparse prior's `augment`

[`DirichletSplitPrior`](@ref) with `augment = true` updates the split
probabilities by the data augmentation of Linero (2018, supplement,
Algorithm 1): at each update, the failed split attempts at every internal
node are drawn afresh given the current probabilities, and then discarded.
It targets the same posterior as the default update. R BART 2.9.10's
`augment = TRUE` does something else: at every grow proposal it adds a
fixed, truncated count to each predictor that has no cutpoint left at the
node, and it keeps these counts for the rest of the run. It does this even
with `sparse = FALSE`. That is not a valid update of the split
probabilities. The package records it as a divergence and does not
reproduce it (decisions 0019 and 0020). R BART's default
(`augment = FALSE`) uses the conjugate update with the actual split counts.
This agrees with the paper only when every predictor has a cutpoint at
every internal node. The package's default update is exact in every case.
No comparison run has been made, and none is claimed.

## Reproducing

The engines are installed into a project-local directory by
`test/reference/setup.sh`; the adapters that run them and the scripts are
under `test/reference/`. With the engines present, `Pkg.test()` runs the
short plans, and

```bash
julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
julia +1.13 -t 8 --project=test/reference/runner test/reference/run_equivalence.jl
```

runs the full ones. The screen computes its convergence diagnostics with
MCMCDiagnosticTools.jl in the test environment; the package reports the same
statistics for `sigma` through its MCMCDiagnosticTools extension
([Diagnostics](diagnostics.md)).
