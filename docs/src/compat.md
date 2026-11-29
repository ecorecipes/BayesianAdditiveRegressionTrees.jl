# Compatibility Mode

!!! warning "Experimental"
    Everything on this page is in the unexported submodule
    `BayesianAdditiveRegressionTrees.Compat`. Its interface may change in any
    release, and it is planned to leave the package by version 1.0. It exists
    to check that code ported from another BART engine computes the same
    thing as that engine. It is not a way to fit a model: use
    [`bart`](@ref) for that.

## What it is

A *reference profile* reproduces the transition of one release of one other
engine: its model conventions, the order of its updates, the order in which
it consumes random numbers, and the order of its floating-point operations.
Run with the engine's own random variates, a profile can be compared with
the engine bit for bit. That is a deterministic test of a port, and it finds
errors that a statistical comparison would need millions of draws to see.

A profile is faithful to its engine, defects included. Each profile carries
a *divergence register* that lists where its engine is odd or wrong, what
the profile reproduces, and what this package's own sampler does instead.
Parity shows that a port is faithful; it does not show that the engine is
right.

One profile exists: `Compat.StochTree(v"0.4.5")`, the Gaussian BART of
[StochTree](https://github.com/StochasticTree/stochtree) 0.4.5 with constant
leaves and numeric predictors, by MCMC and, since milestone M7, by
grow-from-root sweeps followed by MCMC from the last of them (`num_gfr` of
`Compat.sample`), and, also since M7, leaf regression on a basis of one or
two columns (`basis` of `Compat.sample`; see
[Leaf Regression on a Basis](leaf_regression.md)), and additive random
effects with one or two basis columns (`rfx` of `Compat.sample`; see
[Random Effects](random_effects.md)), and a learned variance forest by MCMC
(`variance` of `Compat.sample`; see
[Heteroskedastic Regression](heteroskedastic.md)), and Bayesian causal
forests (`Compat.sample_bcf`; see [Bayesian Causal Forests](causal_forests.md))
and complementary log-log outcomes (`Compat.sample_cloglog`; see
[Complementary Log-Log Outcomes](cloglog.md)). It does not cover
categorical predictors, predictor subsampling or more than one chain. It is not wired into [`bart`](@ref); it is run with
`Compat.sample`.

## What was checked

The profile is tested against golden fixtures written by an instrumented
build of the engine and stored in the repository, so the tests need no
engine. On the machine that generated the stored fixtures (macOS, arm64):

- every arithmetic kernel returns the engine's bits;
- every single transition, from the engine's saved state and with the
  engine's variates, gives the engine's decision and the engine's next
  state, bit for bit;
- a whole run that replays the engine's variates is identical to the
  engine's in every float, for 200 sweeps;
- a whole run from the engine's seed alone, with the generator and its
  transforms reimplemented, is identical to the engine's in every float when
  `log` and `pow` come from the system's C library, including a run with all
  of the engine's defaults (200 trees). With Julia's own `log` the decisions
  are identical and the floats drift by a few tens of units in the last
  place.

The grow-from-root sampler has its own fixture set, from a second
instrumented build: the candidate cutpoints of every node examined, single
grow-from-root tree updates (every node decision and the next state
identical, bit for bit, with the engine's function values replayed and with
both computed ones), and whole runs of grow-from-root then MCMC sweeps, from
the engine's variates and from its seed, identical in every float with the
system's C library on three cases including the engine's default schedule
of five grow-from-root sweeps. The register lists five behaviours of the
engine found on the way, among them that `bart()` drops the
`cutpoint_grid_size` and `num_features_subsample` it is given, and that a
thinned bin which meets a tie never closes.

Leaf regression on a basis has a third fixture set, made from the unpatched
engine's public output (no instrumented build): the two-column kernels
(log marginal likelihood, posterior mean and covariance, normal draw)
evaluated by the engine's own expressions with the Eigen it vendors, equal
bit for bit; and five whole runs from the seed, with one and with two basis
columns, by MCMC and by grow-from-root then MCMC, in which every forest the
engine kept (every split and every coefficient), every fitted value and
every variance is identical, with the system's and with Julia's `log`.

Those fixtures are development evidence. The record is the set a CI
workflow generates on the project's pinned reference platform, a Linux
x86-64 runner. The project wiki (`lab/wiki/parity/`) says which of the two
has been run and gives the numbers.

## Running the profile

```jldoctest compat
julia> using BayesianAdditiveRegressionTrees

julia> const C = BayesianAdditiveRegressionTrees.Compat;

julia> X = reshape(collect(0.0:0.125:4.875), 20, 2); y = X[:, 1] .- X[:, 2] ./ 2;

julia> profile = C.StochTree(v"0.4.5");

julia> chain = C.sample(profile, X, y; num_mcmc = 5, source = C.StochTreeGenerator(7),
           config = C.StochTreeConfig(num_trees = 4));

julia> size(chain.y_hat)
(20, 5)

julia> length(C.divergences(profile)) >= 10
true
```

The `source` decides what the run is:

| Source | The run |
| :---- | :---- |
| `StochTreeGenerator(seed)` | The engine's own run for `random_seed = seed`: its generator (`std::mt19937`) and its transforms are reimplemented |
| `TapeSource(...)` | A replay of recorded variates; any mismatch in kind or count is an error |
| `RNGSource(rng)` | An ordinary Markov chain with the engine's transition, driven by a Julia generator |

The profile's `math` keyword chooses where `log` and `pow` come from:
`JuliaMath()` (the default, the same on every system), `SystemLibm()` (the
C library of the running system, which is what an engine built there calls)
or a `ReplayMath` that returns recorded values and checks the arguments.

## Variate sources

```@docs
BayesianAdditiveRegressionTrees.Compat
BayesianAdditiveRegressionTrees.Compat.VariateSource
BayesianAdditiveRegressionTrees.Compat.draw_uniform
BayesianAdditiveRegressionTrees.Compat.draw_standard_normal
BayesianAdditiveRegressionTrees.Compat.draw_gamma
BayesianAdditiveRegressionTrees.Compat.begin_block!
BayesianAdditiveRegressionTrees.Compat.consumed
BayesianAdditiveRegressionTrees.Compat.finish!
BayesianAdditiveRegressionTrees.Compat.RNGSource
BayesianAdditiveRegressionTrees.Compat.TapeSource
BayesianAdditiveRegressionTrees.Compat.TapeError
BayesianAdditiveRegressionTrees.Compat.RecordingSource
BayesianAdditiveRegressionTrees.Compat.MT19937
BayesianAdditiveRegressionTrees.Compat.next_u32!
```

## Strict arithmetic

```@docs
BayesianAdditiveRegressionTrees.Compat.MathProvider
BayesianAdditiveRegressionTrees.Compat.JuliaMath
BayesianAdditiveRegressionTrees.Compat.SystemLibm
BayesianAdditiveRegressionTrees.Compat.system_libm_name
BayesianAdditiveRegressionTrees.Compat.system_libm_available
BayesianAdditiveRegressionTrees.Compat.ReplayMath
BayesianAdditiveRegressionTrees.Compat.ReplayMismatch
BayesianAdditiveRegressionTrees.Compat.strict_log
BayesianAdditiveRegressionTrees.Compat.strict_pow
BayesianAdditiveRegressionTrees.Compat.strict_exp
BayesianAdditiveRegressionTrees.Compat.strict_sum
BayesianAdditiveRegressionTrees.Compat.strict_sum_squares
```

## Profiles

```@docs
BayesianAdditiveRegressionTrees.Compat.AbstractProfile
BayesianAdditiveRegressionTrees.Compat.profile_id
BayesianAdditiveRegressionTrees.Compat.engine_version
BayesianAdditiveRegressionTrees.Compat.math_provider
BayesianAdditiveRegressionTrees.Compat.Divergence
BayesianAdditiveRegressionTrees.Compat.divergences
```

## The StochTree 0.4.5 profile

```@autodocs
Modules = [BayesianAdditiveRegressionTrees.Compat]
Pages = ["stochtree/profile.jl", "stochtree/transforms.jl", "stochtree/structures.jl", "stochtree/kernels.jl", "stochtree/leaf_models.jl", "stochtree/moves.jl", "stochtree/sampler.jl", "stochtree/gfr.jl", "stochtree/gfr_sweep.jl", "stochtree/random_effects.jl", "stochtree/variance_forest.jl"]
```
