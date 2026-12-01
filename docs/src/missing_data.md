# Missing Data, Variable Selection and Interactions

These are the missing-data and variable-selection features of bartMachine
(Kapelner and Bleich 2015, 2016; Bleich, Kapelner, George and Jensen 2014),
reimplemented from their published description (bartMachine is GPL; the
package is MIT and no bartMachine code was used).

## Missingness incorporated in attributes

[`bart_mia`](@ref) keeps missing predictor values in the data. Every
splitting rule carries a direction: a present value goes left when
``x_j \le c``, a missing value goes to the side the direction names. The
direction has a prior of one half each way and is updated with the rule, so
the trees learn where missing values belong, and a row with a missing value
is routed through every tree of every draw at prediction, which averages
over the uncertainty about its route.

With `missing_indicators = true`, a 0/1 column `M_<name>` is added for every
predictor with a missing training value. A rule on an indicator separates
the missing rows from the present ones, so the model can use missingness
itself as a predictor (informative missingness).

```jldoctest mia
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(0.0:0.05:2.95); y = sin.(2 .* x);

julia> X = Matrix{Union{Missing,Float64}}(reshape(x, :, 1)); X[1:6:end] .= missing;

julia> fit = bart_mia(X, y; ntrees = 20, nburn = 100, nsave = 100, seed = 4,
                      missing_indicators = true)
MIAFit(gaussian, 100 draws x 1 chains, 20 trees, 2 model columns including 1 missingness indicators)

julia> f = predict(fit, [0.8; 2.4; missing;;]);

julia> f[1] > 0.5 && f[2] < 0
true
```

The split values available at a node are the distinct present values of a
predictor among the node's training rows, except the largest, so there is
no cutpoint grid; a predictor is eligible at a node when it has two distinct
present values there. The tree prior is the package's local prior with
forced terminal nodes, and the grow, prune and change moves have the
Metropolis-Hastings ratios of that prior, so the chain is reversible with
respect to the stated posterior. The tests check every move ratio against an
independent enumeration on small supports with missing values, and the chain
against exact posteriors (Gaussian with one and two trees, and probit)
(`test/test_mia.jl`).

Where bartMachine 1.4.2 differs (its grow and prune ratios, its eligibility
rule, its finite libraries of random variates), and how far its predictions
and split counts are from the package's on declared workloads, is recorded in
the repository's parity report (`lab/wiki/parity/bartmachine.md`).

With KernelAbstractions loaded, `predict` and `fitted` take a `device`, as
for [fixed-depth fits](fixed_depth.md): the rules are compared as integer
ranks computed on the host, so every row takes the host's path on the
device, and the sums over trees run as a kernel. In Float64 (for example on
`KernelAbstractions.CPU()`) the result equals the host's bit for bit; Apple
GPUs through Metal.jl need `float_type = Float32`, whose draws equal the
host's Float32 computation bit for bit and differ from Float64 by at most the
rounding bound stated in the docstring:

```julia
using KernelAbstractions, Metal

predict(fit, Xnew; device = MetalBackend(), float_type = Float32)
```

```@docs
bart_mia
MIAFit
predict(::MIAFit, ::Any)
fitted(::MIAFit)
sigma(::MIAFit)
acceptance_rates(::MIAFit)
```

## Inclusion proportions and interactions

```jldoctest mia
julia> props = variable_inclusion(fit);

julia> props.names
2-element Vector{String}:
 "x1"
 "M_x1"

julia> sum(props.pooled_proportion) ≈ 1
true
```

```@docs
variable_inclusion(::MIAFit)
interaction_counts
```

## Permutation variable selection

[`permutation_selection`](@ref) compares the inclusion proportion of each
column, averaged over refits on the data, with its distribution over refits
on permuted responses, and reports the columns selected by the local,
global max and global SE thresholds of Bleich et al. (2014). The refits are
independent, seeded from one seed, and run on threads. The thresholds are
recomputed from the returned null matrix in the tests.

```@docs
permutation_selection
PermutationSelection
```

## Interaction detection

[`interaction_detection`](@ref) counts, over refits with few trees, how often
a rule on one column has a rule on another below it in the same tree.

```@docs
interaction_detection
```
