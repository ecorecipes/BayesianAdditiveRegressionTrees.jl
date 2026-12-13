# The fitting interface of the categorical-subset model (milestone M9):
# `bart_flex`, its fit object and prediction. See src/flex/sampler.jl for the
# sampler and src/flex/rules.jl for the rule prior.

"""
    FlexFit

The result of [`bart_flex`](@ref): posterior draws of a Gaussian, probit or
logit model whose trees split unordered categorical predictors by subsets of
their levels, optionally with network-structured or nested rule priors,
varying coefficients, a variance ensemble and the sparse Dirichlet prior on
the splitting variables.

# Fields

- `names`, `kinds`, `levels`: the predictors in input order, `:numeric` or
  `:categorical`, and the levels of each categorical predictor (a dedicated
  missing level, when created, is the last one and is labelled `"missing"`).
- `outcome`: `:gaussian`, `:probit` or `:logit`.
- `ensembles`: the predictor names each mean ensemble may split on;
  ensemble 1 is the intercept, ensemble `r + 1` the coefficient of modifier
  `r`. `variance_ensemble`: the predictor names of the variance ensemble of
  a heteroskedastic fit (empty otherwise); it is ensemble `R + 1` in the
  per-ensemble fields below.
- `modifier_names`: the names of the modifiers (empty without `Z`).
- `nesting`: the detected nested pairs `(fine, coarse)` by predictor name.
- `ntrees`, `alpha`, `beta`, `leaf_sd`, `leaf_mean`: per ensemble (the
  variance ensemble last), on the internal scale (standardised response and
  modifiers; the latent scale of a binary fit).
- `nu`, `lambda`, `sigest`: the noise prior of a homoskedastic Gaussian fit
  on the internal scale and the estimate it was calibrated from, in response
  units (`NaN` for the other models).
- `sigma`: `nsave × nchains` draws of the noise standard deviation in
  response units (`NaN` for binary and heteroskedastic fits, which have none).
- `varcounts`: `nsave × nchains × p × R'` rule counts per predictor and
  ensemble (`R'` counts the variance ensemble).
- `sparse`, `sparse_a`, `sparse_b`: whether the sparse Dirichlet prior is on,
  and its `Beta(sparse_a, sparse_b)` prior on `eta / (1 + eta)`.
- `split_probabilities`: with the sparse prior, the `nsave × nchains × p ×
  R'` draws of each ensemble's `theta` (zero off the ensemble's predictors);
  `concentration`: the `nsave × nchains × R'` draws of `eta` (both empty
  without the sparse prior).
- `fitted_mean`: the posterior mean of the regression function (of
  `P(y = 1)` for a binary fit) at the training rows; `sigma_fitted_mean`: of
  a heteroskedastic fit, the posterior mean of `sigma(x)` at the training
  rows in response units (empty otherwise).
- `probe_draws`, `probe_coefficients`, `probe_sigma`: with `probes`, the
  `nsave × nchains × q` draws of the regression function (of the
  probability for a binary fit), the `nsave × nchains × q × R` draws of the
  coefficient functions (latent scale for a binary fit), and for a
  heteroskedastic fit the `nsave × nchains × q` draws of `sigma(x)`, at the
  probe rows, in response units (empty otherwise).
- `acceptance`: proposed and accepted grow and prune moves, all ensembles.
- `seed`: the realized seed; `nburn`, `nthin`.

Use `predict(fit, X; Z)`, `fitted(fit)` (the posterior mean at the training
rows, `fitted_mean`), [`varying_coefficients`](@ref), `sigma(fit)` and, for a
heteroskedastic fit, [`conditional_variance`](@ref
conditional_variance(::FlexFit, ::Any)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = (g = repeat(["a", "b", "c", "d"], 10),);

julia> y = [g in ("a", "b") ? 1.0 : -1.0 for g in X.g] .+ 0.1 .* sin.(1:40);

julia> fit = bart_flex(X, y; ntrees = 5, nburn = 50, nsave = 50, seed = 1);

julia> fit.levels[1], size(fit.sigma)
(["a", "b", "c", "d"], (50, 1))
```
"""
struct FlexFit
    names::Vector{String}
    kinds::Vector{Symbol}
    levels::Vector{Vector{String}}
    ensembles::Vector{Vector{String}}
    modifier_names::Vector{String}
    nesting::Vector{Tuple{String, String}}
    ntrees::Vector{Int}
    alpha::Vector{Float64}
    beta::Vector{Float64}
    leaf_sd::Vector{Float64}
    leaf_mean::Vector{Float64}
    nu::Float64
    lambda::Float64
    sigest::Float64
    sigma::Matrix{Float64}
    varcounts::Array{Int, 4}
    fitted_mean::Vector{Float64}
    probe_draws::Array{Float64, 3}
    probe_coefficients::Array{Float64, 4}
    acceptance::NamedTuple{
        (:grow_proposed, :grow_accepted, :prune_proposed, :prune_accepted),
        NTuple{4, Int},
    }
    seed::UInt64
    nburn::Int
    nthin::Int
    # Internal: the layout, the rule priors, the scaling and the trees.
    layout::_FlexLayout
    priors::Vector{_FlexRulePrior}
    ymean::Float64
    ysd::Float64
    zmean::Vector{Float64}
    zsd::Vector{Float64}
    trees::Matrix{Vector{Vector{_FlexTree}}}
    # Added in fit format 9 (backlog gap 5).
    outcome::Symbol
    variance_ensemble::Vector{String}
    sparse::Bool
    sparse_a::Float64
    sparse_b::Float64
    split_probabilities::Array{Float64, 4}
    concentration::Array{Float64, 3}
    sigma_fitted_mean::Vector{Float64}
    probe_sigma::Array{Float64, 3}
end

_flex_heteroskedastic(fit::FlexFit) = !isempty(fit.variance_ensemble)

function Base.show(io::IO, fit::FlexFit)
    nsave, nchains = size(fit.sigma)
    return print(
        io, "FlexFit(", fit.outcome, _flex_heteroskedastic(fit) ? ", heteroskedastic" : "",
        ", ", length(fit.names), " predictors, ", length(fit.ensembles),
        " ensemble(s), ", nsave, " draws × ", nchains, " chain(s))"
    )
end

function _flex_per_ensemble(name::AbstractString, value, R::Int)
    if value isa AbstractVector
        length(value) == R || throw(
            ArgumentError(
                "$name must be a scalar or have one " *
                    "entry per ensemble ($R), got length $(length(value))"
            )
        )
        return collect(value)
    end
    return fill(value, R)
end

function _flex_modifiers(Z, n::Int)
    Z === nothing && return String[], Vector{Float64}[]
    if Z isa AbstractVector
        Z = reshape(Z, :, 1)
    end
    names, columns = _flex_columns(Z, "Z")
    out = Vector{Float64}[]
    for (name, column) in zip(names, columns)
        length(column) == n || throw(
            ArgumentError(
                "modifier $name has $(length(column)) " *
                    "rows, but X has $n"
            )
        )
        push!(
            out, [
                _flex_numeric_value("Z column " * name, x, i) for (i, x) in
                    enumerate(column)
            ]
        )
    end
    return [Z isa AbstractMatrix ? "z$k" : names[k] for k in eachindex(names)], out
end

_flex_sd(x) = (m = sum(x) / length(x); sqrt(sum(abs2, x .- m) / (length(x) - 1)))

# The design of the least-squares noise estimate: numeric predictors (codes
# of ordered columns), indicators of all but the first level of each
# categorical predictor, and the modifiers.
function _flex_sigest_design(
        layout::_FlexLayout, X, codes::Matrix{Int32},
        modifiers::Vector{Vector{Float64}}
    )
    names, columns = _flex_columns(X, "X")
    n = size(codes, 1)
    cols = Vector{Float64}[]
    for j in eachindex(layout.names)
        if layout.kind[j] === :numeric
            column = columns[findfirst(==(layout.names[j]), names)]
            push!(
                cols, [
                    _flex_ordered_or_numeric(
                        layout.names[j], layout.ordered_levels[j], x,
                        i
                    ) for (i, x) in enumerate(column)
                ]
            )
        else
            for k in 1:(_flex_nlevels(layout, j) - 1)
                push!(cols, Float64[codes[i, j] == k for i in 1:n])
            end
        end
    end
    append!(cols, modifiers)
    return isempty(cols) ? zeros(n, 0) : reduce(hcat, cols)
end

"""
    bart_flex(X, y; Z = nothing, ensembles = nothing, categorical = nothing,
              ordered = nothing, missing_level = false, adjacency = nothing,
              graph_cut = :uniform_edge, nest_variables = false, nest_option = 3,
              nest_levels = false, outcome = GaussianOutcome(),
              variance_ensemble = nothing, sparse = false, sparse_a = 0.5,
              sparse_b = 1.0, ntrees = 50, alpha = 0.95, beta = 2.0,
              leaf_sd = nothing, leaf_mean = nothing, nu = nothing,
              calibration_q = nothing, sigest = nothing, cutpoints = nothing,
              standardize_modifiers = true, nburn = 1000, nsave = 1000, nthin = 1,
              nchains = 1, keep_trees = true, probes = nothing, probes_Z = nothing,
              seed = nothing, rng = nothing) -> FlexFit

Fit a sum-of-trees model in which an unordered categorical predictor is split
by a **subset of its levels** rather than by one-hot indicators, following
Deshpande (2025): at a node, the levels of the predictor that reach it are
divided into two non-empty groups, uniformly at random under the prior, or by
a cut of a graph on the levels (network predictors), or with the nesting of
one categorical predictor in another taken into account. With modifiers `Z`
the model has varying coefficients,

```math
g(E[y \\mid x, z]) = \\beta_0(x) + \\sum_{r=1}^{R} \\beta_r(x)\\, z_r,
```

each `β_r` a sum of `ntrees` trees (Deshpande, Bai, Balocchi, Starling and
Weiss's VCBART), with `g` the identity and `y = β_0(x) + Σ β_r(x) z_r + ε`,
`ε ~ N(0, σ²)`, for the Gaussian model, or `g = Φ⁻¹` (`outcome =
ProbitOutcome()`) or the logit (`outcome = LogitOutcome()`) for a 0/1
response. With `variance_ensemble` the Gaussian model is heteroskedastic,
`ε ~ N(0, σ²(x))` with `log σ²(x)` a further sum of trees (flexBART's
`sigma(...)` term).

`X` is a Tables.jl table (or a real matrix, whose columns are numeric and
named `x1`, `x2`, ...). Real columns are numeric unless named in
`categorical`; strings, symbols, `Bool` and categorical arrays are unordered
categorical; a column in `ordered` (pairs `name => levels`) is numeric with
its levels as the codes. Numeric predictors are split at cutpoints of a
frozen grid (`cutpoints`, as for [`BARTData`](@ref)): `x <= c` goes left.

# Prior and model

- `alpha`, `beta`: a node at depth `d` is internal with probability
  `alpha (1 + d)^(-beta)` when it has a rule, and terminal otherwise.
- The splitting variable is uniform over the eligible predictors that have
  a rule at the node (with `sparse`, see below). A numeric cutpoint is
  uniform over the grid cutpoints inside the interval the node's ancestors
  leave. A categorical predictor needs at least two available levels; its
  left set is a uniform ordered proper split of them (`2^|A| - 2` choices).
- `adjacency`: pairs `name => A`, `A` a symmetric 0/1 matrix over the levels
  in the order of `fit.levels` (or `name => (levels, A)`). Such a predictor
  is split by a cut of the graph induced on the available levels: a
  disconnected graph sends each component left or right with probability
  1/2 (both sides non-empty); a connected one draws a uniform spanning tree
  (Wilson's algorithm) and deletes one edge, uniformly
  (`graph_cut = :uniform_edge`) or with probability proportional to the
  size of the smaller side (`:balanced_edge`); either side goes left with
  probability 1/2. `graph_cut = :fiedler` instead splits a connected graph
  by the sign of its Fiedler vector (an eigenvector of the second smallest
  eigenvalue of the Laplacian `D - A`): negative entries left, the rest
  right; `:spanning_tree_fiedler` draws a uniform spanning tree and splits
  it by its own Fiedler vector. The package's convention, where flexBART's
  is not established: the Fiedler vector is drawn uniformly on the unit
  sphere of the eigenspace of the second smallest eigenvalue (a random sign
  when that eigenvalue is simple), so the law of the cut does not depend on
  the eigen-solver; entries of absolute value at most `1e-9` (of a unit
  vector) count as zero and go right.
- `nest_variables`, `nest_option`, `nest_levels`: use detected nesting of
  categorical predictors (each level of one occurs with exactly one level of
  another with fewer levels). `nest_variables` restricts the variable
  choice by `nest_option` 0 to 3 as in flexBART's `nest_v_option`;
  `nest_levels` restricts a nested predictor's available levels to those
  consistent with the rules on its relatives above the node. Requesting
  either when no nesting is detected is an error.
- `missing_level = true` gives missing values of a categorical predictor a
  level of their own, the last; otherwise a missing value is an error.
  Missing numeric predictors are not supported.
- `sparse = true`: Linero's sparse Dirichlet prior on each ensemble's
  splitting variables, as in flexBART (where it is the default):
  `θ_r ~ Dirichlet(η_r, …, η_r)` over the `p_r` predictors of ensemble `r`
  and `η_r / (1 + η_r) ~ Beta(sparse_a, sparse_b)`, `η_r` the concentration
  of each coordinate (Linero's `ρ = p_r`). The variable of a rule has
  probability `θ_j / W`, `W` the total of `θ` over the predictors with a
  rule at the node. Each ensemble, the variance ensemble included, has its
  own `θ_r` and `η_r`, starting from `θ_r` uniform and `η_r = 1 / p_r`.
  The sparse prior cannot be combined with `nest_variables` (flexBART's
  nested variable rule ignores it); asking for both is an error.
- Leaves: `N(leaf_mean, leaf_sd^2)` on the internal scale, where a Gaussian
  response is standardised by its mean and standard deviation and, with
  `standardize_modifiers`, each modifier likewise; a binary response is
  modelled on the latent scale. `leaf_sd` and `leaf_mean` default to
  flexBART's values: Gaussian, `range(y~) / (4 sqrt(ntrees))` without
  modifiers and `0.5 / sqrt(ntrees_r)` for every ensemble with them, mean 0;
  binary, `1 / sqrt(ntrees)` without modifiers and `0.5 / sqrt(ntrees_r)`
  with them, mean `F⁻¹(ȳ) / ntrees_1` for the intercept ensemble (`F` the
  link's distribution function, `ȳ` the share of ones) and 0 for the others;
  the variance ensemble `(log 2 / 2) / sqrt(ntrees_v)` and mean
  `log(1/2) / (2 ntrees_v)`. A binary response with only one label needs an
  explicit `leaf_mean`.
- Noise (homoskedastic Gaussian only): `sigma^2 ~ InvGamma(nu/2,
  nu lambda/2)` on the internal scale, `nu = 3` by default and `lambda`
  calibrated so that `P(sigma < sigest) = calibration_q` (default 0.9); the
  default `sigest` is [`noise_scale_estimate`](@ref) of the response on the
  numeric predictors, the indicators of the categorical levels and the
  modifiers. A binary or heteroskedastic model has no such prior, and
  passing `nu`, `calibration_q` or `sigest` to one is an error.
- `outcome`: `GaussianOutcome()`, `ProbitOutcome()` or `LogitOutcome()`; the
  response of a binary model holds exactly 0 or 1. The shift of a binary
  model is in `leaf_mean`, so `ProbitOutcome(; offset)` and
  `LogitOutcome(; offset, tau_numerator)` with other than their defaults
  are refused.
- `variance_ensemble`: the predictor names (or `:all`) whose trees model
  `log σ²(x)` of a Gaussian response, on the internal scale; it has no
  modifier.
- `Z`: a real vector, matrix or table of modifiers, one ensemble each.
  `ensembles`: one collection of predictor names per mean ensemble
  (intercept first) that its trees may split on; by default every predictor.
- `ntrees`, `alpha`, `beta`, `leaf_sd`, `leaf_mean`: a scalar or one value
  per ensemble, the variance ensemble last.

# Draws kept

The saved trees (all ensembles, every saved iteration) are what `predict`,
[`varying_coefficients`](@ref) and [`conditional_variance`](@ref
conditional_variance(::FlexFit, ::Any)) use. With `keep_trees = false` they
are not kept, and only `sigma`, `varcounts`, the sparse prior's draws,
`fitted_mean`, `sigma_fitted_mean` and the draws at `probes` (a table of
rows, with modifiers `probes_Z` when the model has them) are available, which
bounds the memory of long runs.

# Sampler

Each iteration updates every tree of every ensemble in turn (a grow or
prune Metropolis-Hastings step with the leaves integrated out, then the
leaves from their normal conditional), then `sigma^2` from its
inverse-gamma conditional. A probit model first draws Albert and Chib's
truncated-normal latents; a logit model first draws Pólya-Gamma latents
(Polson, Scott and Windle 2013), which makes the tree updates the weighted
Gaussian ones. A heteroskedastic model updates its mean trees with
precisions `1 / σ²(x_i)`, then each variance tree by a joint
structure-and-leaf Metropolis-Hastings step whose leaf proposals are Laplace
approximations of the leaf conditionals, then each variance leaf by an
independence step with that proposal. With `sparse`, `θ_r` and then `η_r`
are updated by independence Metropolis-Hastings steps (proposals
`Dirichlet(η_r + c)`, `c` the rule counts, and the prior of `η_r`): once per
iteration after `sigma` for one Gaussian ensemble, after each ensemble's
trees with several or with a binary outcome, after every tree in a
heteroskedastic model, as flexBART places them. Every step leaves the
posterior of the stated model invariant; flexBART's logit and variance
updates do not (they are approximate), and the package does not copy them.
`seed` determines every chain (chain `c` uses a generator derived from the
seed and `c`); without `seed` or `rng` a seed is drawn and recorded in
`fit.seed`. Chains run on threads when Julia has more than one.
Observation weights are not supported: `weights` or `weight_convention`
other than `nothing` raises a `NotImplementedError` naming the keyword.

This is the package's own model: its prior differs from flexBART 2.0.6's in
the points listed in the parity report (a cutpoint grid, no reset of
exhausted level sets, each network applied to its own predictor, the sparse
prior off by default and normalised over the predictors with a rule; the
several-ensemble heteroskedastic engine loses the term restriction of its
sparse prior and gives slope ensembles the variance ensemble's defaults,
which the package does not copy).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = (g = repeat(["a", "b", "c"], 20),);

julia> z = collect(range(-1, 1; length = 60));

julia> y = [g == "a" ? 2.0 : 0.0 for g in X.g] .* z .+ 0.05 .* cos.(1:60);

julia> fit = bart_flex(X, y; Z = z, ntrees = 10, nburn = 100, nsave = 100, seed = 2);

julia> beta = varying_coefficients(fit, (g = ["a", "b"],));

julia> size(beta)
(100, 2, 2)

julia> labels = [g == "a" ? 1 : 0 for g in X.g];

julia> probit = bart_flex(X, labels; outcome = ProbitOutcome(), sparse = true, ntrees = 10,
                          nburn = 50, nsave = 50, seed = 3);

julia> p = predict(probit, (g = ["a", "b"],)); p[1] > p[2]
true

julia> size(probit.split_probabilities), size(probit.concentration)
((50, 1, 1, 1), (50, 1, 1))
```
"""
function bart_flex(
        X, y::AbstractVector; Z = nothing, ensembles = nothing,
        categorical = nothing, ordered = nothing, missing_level::Bool = false,
        adjacency = nothing, graph_cut::Symbol = :uniform_edge, nest_variables::Bool = false,
        nest_option::Integer = 3, nest_levels::Bool = false,
        outcome = GaussianOutcome(), variance_ensemble = nothing,
        sparse::Bool = false, sparse_a::Real = 0.5, sparse_b::Real = 1.0, ntrees = 50,
        alpha = 0.95, beta = 2.0, leaf_sd = nothing, leaf_mean = nothing, nu = nothing,
        calibration_q = nothing, sigest = nothing, cutpoints = nothing,
        standardize_modifiers::Bool = true, nburn = 1000, nsave = 1000, nthin = 1,
        nchains = 1, keep_trees::Bool = true, probes = nothing, probes_Z = nothing,
        seed = nothing, rng = nothing, weights = nothing, weight_convention = nothing
    )
    _refuse_observation_weights(
        "bart_flex", weights, weight_convention; planned = true,
        reason = "the weighted kernel of the subset rules is not implemented"
    )
    model = _flex_outcome_model(outcome)
    hetero = variance_ensemble !== nothing
    hetero && model !== :gaussian && throw(
        ArgumentError(
            "variance_ensemble needs a " *
                "Gaussian outcome, got outcome = $(repr(outcome))"
        )
    )
    homoskedastic_gaussian = model === :gaussian && !hetero
    if !homoskedastic_gaussian
        for (name, value) in (("nu", nu), ("calibration_q", calibration_q), ("sigest", sigest))
            value === nothing || throw(
                ArgumentError(
                    "$name applies to the homoskedastic " *
                        "Gaussian model only (it calibrates the prior of a single noise variance); " *
                        "got $name = $(repr(value)) with " * (
                        hetero ? "variance_ensemble" :
                            "outcome = $(repr(outcome))"
                    )
                )
            )
        end
    end
    sparse && nest_variables && throw(
        ArgumentError(
            "sparse = true cannot be combined " *
                "with nest_variables = true: under the nested variable rule the variable is " *
                "uniform over a nesting-dependent set and the sparse prior has no effect " *
                "(flexBART ignores it there); set one of them to false"
        )
    )
    a_u = _check_positive("sparse_a", sparse_a)
    b_u = _check_positive("sparse_b", sparse_b)
    warmup = _check_integer("nburn", nburn; min = 0)
    draws = _check_integer("nsave", nsave; min = 1)
    step = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    names, columns = _flex_columns(X, "X")
    n = length(y)
    n >= 2 || throw(ArgumentError("y must have at least two observations, got $n"))
    for (name, column) in zip(names, columns)
        length(column) == n || throw(
            ArgumentError(
                "column $name of X has " *
                    "$(length(column)) rows, but y has $n"
            )
        )
    end
    layout = _flex_layout(
        names, columns, _name_list("categorical", categorical),
        _ordered_spec(ordered), missing_level, cutpoints, adjacency
    )
    codes = _flex_encode(layout, X, "X")
    if nest_variables || nest_levels
        append!(layout.nesting, _flex_detect_nesting(layout, codes))
        isempty(layout.nesting) && throw(
            ArgumentError(
                "nest_variables or nest_levels " *
                    "was requested, but no categorical predictor is nested in another in the " *
                    "training rows"
            )
        )
    end
    labels = Bool[]
    if model === :gaussian
        yv = _materialize_vector(Float64, "y", y)
        ymean = sum(yv) / n
        ysd = _flex_sd(yv)
        ysd > 0 || throw(ArgumentError("y is constant (every value is $(yv[1]))"))
        ytil = (yv .- ymean) ./ ysd
    else
        labels = _flex_binary_labels(y, model)
        yv = Float64.(labels)
        ymean, ysd = 0.0, 1.0
        ytil = zeros(n)
    end

    modifier_names, modifiers = _flex_modifiers(Z, n)
    R = 1 + length(modifiers)
    Rtot = R + hetero
    zmean = zeros(R)
    zsd = ones(R)
    zs = Vector{Vector{Float64}}(undef, R)
    zs[1] = ones(n)
    for r in 2:R
        m = modifiers[r - 1]
        if standardize_modifiers
            zmean[r] = sum(m) / n
            zsd[r] = _flex_sd(m)
            zsd[r] > 0 || throw(ArgumentError("modifier $(modifier_names[r - 1]) is constant"))
        end
        zs[r] = (m .- zmean[r]) ./ zsd[r]
    end

    predictor_index(name) = begin
        key = name isa Symbol ? String(name) : name
        j = findfirst(==(key), names)
        j === nothing && throw(
            ArgumentError(
                "ensembles names $(repr(name)), which " *
                    "is not a column of X"
            )
        )
        j
    end
    sets = if ensembles === nothing
        [collect(1:length(names)) for _ in 1:R]
    else
        length(ensembles) == R || throw(
            ArgumentError(
                "ensembles must have one entry per " *
                    "ensemble ($R: the intercept and $(R - 1) modifier(s)), got $(length(ensembles))"
            )
        )
        map(set -> map(predictor_index, collect(set)), ensembles)
    end
    if hetero
        vset = if variance_ensemble === :all
            collect(1:length(names))
        elseif variance_ensemble isa Union{AbstractVector, Tuple, AbstractSet}
            isempty(variance_ensemble) && throw(
                ArgumentError(
                    "variance_ensemble must name " *
                        "at least one predictor"
                )
            )
            map(predictor_index, collect(variance_ensemble))
        else
            throw(
                ArgumentError(
                    "variance_ensemble must be a collection of predictor names " *
                        "or :all, got $(repr(variance_ensemble))"
                )
            )
        end
        push!(sets, vset)
    end
    for set in sets
        allunique(set) || throw(
            ArgumentError(
                "an ensemble names a predictor twice: " *
                    "$(names[set])"
            )
        )
    end
    M = [_check_integer("ntrees", m; min = 1) for m in _flex_per_ensemble("ntrees", ntrees, Rtot)]
    alphas = Float64.(_flex_per_ensemble("alpha", alpha, Rtot))
    betas = Float64.(_flex_per_ensemble("beta", beta, Rtot))
    mus = if leaf_mean === nothing
        out = zeros(Rtot)
        if model !== :gaussian
            share = count(labels) / n
            0 < share < 1 || throw(
                ArgumentError(
                    "the default leaf_mean of a binary model " *
                        "is F^-1(mean(y)) / ntrees, which needs both labels in y; got " *
                        "$(count(labels)) ones out of $n; supply leaf_mean"
                )
            )
            q = model === :probit ? _normal_quantile(share) : _logistic_quantile(share)
            out[1] = q / M[1]
        end
        hetero && (out[Rtot] = log(0.5) / (2 * M[Rtot]))
        out
    else
        [_check_finite("leaf_mean", m) for m in _flex_per_ensemble("leaf_mean", leaf_mean, Rtot)]
    end
    taus = if leaf_sd === nothing
        out = if R == 1
            [
                model === :gaussian ? (maximum(ytil) - minimum(ytil)) / (4 * sqrt(M[1])) :
                    1 / sqrt(M[1]),
            ]
        else
            [0.5 / sqrt(M[r]) for r in 1:R]
        end
        hetero && push!(out, (log(2) / 2) / sqrt(M[Rtot]))
        out
    else
        [_check_positive("leaf_sd", s) for s in _flex_per_ensemble("leaf_sd", leaf_sd, Rtot)]
    end
    priors = [
        _FlexRulePrior(
            layout, sets[r]; alpha = alphas[r], beta = betas[r],
            graph_cut = graph_cut, nest_v = nest_variables, nest_option = nest_option,
            nest_c = nest_levels
        ) for r in 1:Rtot
    ]

    nu_value, lambda, sigest_value = NaN, NaN, NaN
    if homoskedastic_gaussian
        nu_value = nu === nothing ? 3.0 : _check_positive("nu", nu)
        sigest_value = if sigest === nothing
            noise_scale_estimate(_flex_sigest_design(layout, X, codes, modifiers), yv).sigest
        else
            _check_positive("sigest", sigest)
        end
        lambda = calibrate_lambda(
            sigest_value / ysd, nu_value,
            calibration_q === nothing ? 0.9 : calibration_q
        )
    end
    realized_seed = _resolve_seed(seed, rng)
    probe_codes, probe_z = if probes === nothing
        probes_Z === nothing || throw(ArgumentError("probes_Z needs probes"))
        zeros(Int32, 0, length(names)), Vector{Float64}[]
    else
        c = _flex_encode(layout, probes, "probes")
        _, pz = _flex_modifiers(probes_Z, size(c, 1))
        length(pz) == R - 1 || throw(
            ArgumentError(
                "the model has $(R - 1) modifier(s); " *
                    "probes_Z has $(length(pz))"
            )
        )
        c, pz
    end
    nprobe = size(probe_codes, 1)

    nsave_total = draws
    p = length(names)
    trees = Matrix{Vector{Vector{_FlexTree}}}(
        undef, keep_trees ? nsave_total : 0,
        keep_trees ? chains : 0
    )
    probe_draws = zeros(nsave_total, chains, nprobe)
    probe_coefficients = zeros(nsave_total, chains, nprobe, R)
    probe_sigma = hetero ? zeros(nsave_total, chains, nprobe) : zeros(0, 0, 0)
    sig = fill(NaN, nsave_total, chains)
    varcounts = zeros(Int, nsave_total, chains, p, Rtot)
    theta_draws = sparse ? zeros(nsave_total, chains, p, Rtot) : zeros(0, 0, 0, 0)
    eta_draws = sparse ? zeros(nsave_total, chains, Rtot) : zeros(0, 0, 0)
    fitted_sums = zeros(n, chains)
    sigma_sums = zeros(hetero ? n : 0, chains)
    counts = zeros(Int, 4, chains)
    link = model === :probit ? _normal_cdf : model === :logit ? _logistic_cdf : identity
    function run_chain(chain)
        local local_rng = _chain_rng(realized_seed, chain)
        local states = [sparse ? _FlexSparse(sets[r], p, a_u, b_u) : nothing for r in 1:Rtot]
        local ens = [
            _flex_ensemble(
                priors[r], zs[r], M[r], taus[r], mus[r];
                sparse = states[r]
            ) for r in 1:R
        ]
        local variance = hetero ? _FlexVariance(
                _flex_ensemble(
                    priors[Rtot], ones(n), M[Rtot],
                    taus[Rtot], mus[Rtot]; sparse = states[Rtot]
                ), n
            ) : nothing
        local sampler = _FlexSampler(
            local_rng, codes, ytil, ens,
            homoskedastic_gaussian ? (sigest_value / ysd)^2 : 1.0,
            homoskedastic_gaussian ? nu_value : 3.0, homoskedastic_gaussian ? lambda : 1.0;
            fixed_sigma = !homoskedastic_gaussian, model = model, labels = labels,
            variance = variance
        )
        local all_ens = hetero ? vcat(sampler.ensembles, [variance.ens]) : sampler.ensembles
        for _ in 1:warmup
            _flex_iterate!(sampler)
        end
        for d in 1:nsave_total
            for _ in 1:step
                _flex_iterate!(sampler)
            end
            keep_trees && (trees[d, chain] = [[copy(tree) for tree in e.trees] for e in all_ens])
            if nprobe > 0
                # `local`: names of bart_flex's own scope (beta is a keyword)
                # would otherwise be shared by the chains' tasks.
                local raw = zeros(R)
                for q in 1:nprobe
                    for r in 1:R
                        local e = sampler.ensembles[r]
                        raw[r] = 0.0
                        for tree in e.trees
                            raw[r] += tree.value[_flex_leaf(tree, probe_codes, q, e.prior.numeric)]
                        end
                    end
                    local fq, bq = _flex_original_scale(
                        raw, ymean, ysd, zmean, zsd,
                        [probe_z[r][q] for r in 1:(R - 1)]
                    )
                    probe_draws[d, chain, q] = link(fq)
                    for r in 1:R
                        probe_coefficients[d, chain, q, r] = bq[r]
                    end
                    if hetero
                        local lq = 0.0
                        for tree in variance.ens.trees
                            lq += tree.value[
                                _flex_leaf(
                                    tree, probe_codes, q,
                                    variance.ens.prior.numeric
                                ),
                            ]
                        end
                        probe_sigma[d, chain, q] = ysd * exp(lq / 2)
                    end
                end
            end
            homoskedastic_gaussian && (sig[d, chain] = sqrt(sampler.sigma2) * ysd)
            for (r, e) in enumerate(all_ens), tree in e.trees, id in eachindex(tree.used)
                (tree.used[id] && !_flex_isleaf(tree, id)) || continue
                varcounts[d, chain, tree.var[id], r] += 1
            end
            if sparse
                for r in 1:Rtot
                    local st = states[r]
                    for j in 1:p
                        theta_draws[d, chain, j, r] = exp(st.log_theta[j])
                    end
                    eta_draws[d, chain, r] = st.eta
                end
            end
            # A Gaussian fit averages on the internal scale (back-transformed
            # below); a binary fit averages the probability.
            for i in 1:n
                value = sampler.y[i] - sampler.residual[i]
                fitted_sums[i, chain] += model === :gaussian ? value : link(value)
            end
            if hetero
                for i in 1:n
                    sigma_sums[i, chain] += ysd * exp(variance.lambda[i] / 2)
                end
            end
        end
        counts[:, chain] .= sampler.counts
        if hetero
            counts[:, chain] .+= view(variance.counts, 1:4)
        end
        return nothing
    end
    if chains == 1 || Threads.nthreads() == 1
        foreach(run_chain, 1:chains)
    else
        tasks = [Threads.@spawn run_chain(c) for c in 1:chains]
        foreach(wait, tasks)
    end
    fitted_mean = model === :gaussian ?
        ymean .+ ysd .* vec(sum(fitted_sums; dims = 2)) ./ (nsave_total * chains) :
        vec(sum(fitted_sums; dims = 2)) ./ (nsave_total * chains)
    sigma_fitted_mean = vec(sum(sigma_sums; dims = 2)) ./ (nsave_total * chains)
    total = vec(sum(counts; dims = 2))
    return FlexFit(
        names, copy(layout.kind), [copy(l) for l in layout.levels],
        [names[s] for s in sets[1:R]], modifier_names,
        [(names[f], names[c]) for (f, c, _) in layout.nesting], M, alphas, betas, taus, mus,
        nu_value, lambda, sigest_value, sig, varcounts, fitted_mean, probe_draws,
        probe_coefficients,
        (
            grow_proposed = total[1], grow_accepted = total[2], prune_proposed = total[3],
            prune_accepted = total[4],
        ), realized_seed, warmup, step, layout, priors, ymean,
        ysd, zmean, zsd, trees, model, hetero ? names[sets[Rtot]] : String[], sparse,
        Float64(a_u), Float64(b_u), theta_draws, eta_draws, sigma_fitted_mean, probe_sigma
    )
end

# The model of an outcome object; the shift of a binary model is in the leaf
# prior, so an offset (or LogitOutcome's tau_numerator) is refused.
_flex_outcome_model(::GaussianOutcome) = :gaussian
function _flex_outcome_model(outcome::ProbitOutcome)
    outcome.offset === nothing || throw(
        ArgumentError(
            "bart_flex puts the shift of a " *
                "binary model in the leaf prior (leaf_mean), so ProbitOutcome(; offset) is not " *
                "used; got offset = $(outcome.offset)"
        )
    )
    return :probit
end
function _flex_outcome_model(outcome::LogitOutcome)
    outcome.offset === nothing || throw(
        ArgumentError(
            "bart_flex puts the shift of a " *
                "binary model in the leaf prior (leaf_mean), so LogitOutcome(; offset) is not " *
                "used; got offset = $(outcome.offset)"
        )
    )
    outcome.tau_numerator == 6.0 || throw(
        ArgumentError(
            "bart_flex sets the leaf scale of " *
                "a binary model by leaf_sd, so LogitOutcome(; tau_numerator) is not used; got " *
                "tau_numerator = $(outcome.tau_numerator)"
        )
    )
    return :logit
end
_flex_outcome_model(outcome) = throw(
    ArgumentError(
        "bart_flex takes outcome = " *
            "GaussianOutcome(), ProbitOutcome() or LogitOutcome(), got $(repr(outcome))"
    )
)

function _flex_binary_labels(y::AbstractVector, model::Symbol)
    labels = Vector{Bool}(undef, length(y))
    for (i, value) in enumerate(y)
        ok = value isa Real && !ismissing(value) && (value == 0 || value == 1)
        ok || throw(
            ArgumentError(
                "a $model response must hold exactly 0 or 1, got " *
                    "$(repr(value)) at $i"
            )
        )
        labels[i] = value == 1
    end
    return labels
end

# The regression function and the coefficients in response units from the
# internal-scale ensemble values `raw` (intercept first) and the modifiers.
function _flex_original_scale(
        raw::Vector{Float64}, ymean, ysd, zmean, zsd,
        z::Vector{Float64}
    )
    R = length(raw)
    beta = zeros(R)
    intercept = raw[1]
    f = raw[1]
    for r in 2:R
        intercept -= zmean[r] / zsd[r] * raw[r]
        beta[r] = ysd * raw[r] / zsd[r]
        f += raw[r] * (z[r - 1] - zmean[r]) / zsd[r]
    end
    beta[1] = ymean + ysd * intercept
    return ymean + ysd * f, beta
end

function _flex_check_trees(fit)
    isempty(fit.trees) && throw(
        ArgumentError(
            "the fit was made with keep_trees = false; " *
                "use fit.probe_draws and fit.probe_coefficients"
        )
    )
    return nothing
end

# Internal-scale coefficient draws at coded rows: ndraws × n × R, chains
# stacked (chain 1's draws first).
function _flex_raw_coefficients(fit::FlexFit, codes::Matrix{Int32})
    nsave, nchains = size(fit.trees)
    n = size(codes, 1)
    R = length(fit.ensembles)
    out = zeros(nsave * nchains, n, R)
    for c in 1:nchains, d in 1:nsave
        row = (c - 1) * nsave + d
        for r in 1:R, tree in fit.trees[d, c][r]
            numeric = fit.priors[r].numeric
            for i in 1:n
                out[row, i, r] += tree.value[_flex_leaf(tree, codes, i, numeric)]
            end
        end
    end
    return out
end

"""
    varying_coefficients(fit::FlexFit, X) -> Array{Float64,3}

Posterior draws of the coefficient functions of a [`bart_flex`](@ref) fit at
the rows of `X`, in the original units: an `ndraws × n × R` array whose
`[:, :, 1]` is the intercept `β_0(x)` and `[:, :, r + 1]` the coefficient of
modifier `r`. Draws are ordered by chain (`nsave` draws of chain 1 first).
With standardised modifiers the intercept is `ȳ + s_y (β~_0 - Σ_r z̄_r β~_r /
s_r)` and a slope `s_y β~_r / s_r`, so that
`β_0(x) + Σ_r β_r(x) z_r` is the regression function. `X` must have the
fit's predictor columns; categorical levels not seen in training are an
error, and a missing categorical value needs the fit's missing level.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = (g = repeat(["a", "b"], 20),);

julia> z = collect(range(0, 1; length = 40));

julia> fit = bart_flex(X, 3 .* z .+ 0.01 .* sin.(1:40); Z = z, ntrees = 5, nburn = 20,
                       nsave = 10, seed = 3);

julia> size(varying_coefficients(fit, X))
(10, 40, 2)
```
"""
function varying_coefficients(fit::FlexFit, X)
    _flex_check_trees(fit)
    codes = _flex_encode(fit.layout, X, "X")
    raw = _flex_raw_coefficients(fit, codes)
    R = length(fit.ensembles)
    out = similar(raw)
    for d in axes(raw, 1), i in axes(raw, 2)
        intercept = raw[d, i, 1]
        for r in 2:R
            intercept -= fit.zmean[r] / fit.zsd[r] * raw[d, i, r]
            out[d, i, r] = fit.ysd * raw[d, i, r] / fit.zsd[r]
        end
        out[d, i, 1] = fit.ymean + fit.ysd * intercept
    end
    return out
end

"""
    predict(fit::FlexFit, X; Z = nothing, draws = false)

The regression function of a [`bart_flex`](@ref) fit at the rows of `X` (and
of the modifiers `Z`, required when the fit has them), in the units of the
response, or `P(y = 1)` for a probit or logit fit (with one or several
ensembles): the posterior mean, a vector with one element per row, or with
`draws = true` the draws, an array of size `(nsave, nchains, nrows)`, as for
every other fit type. For a heteroskedastic fit it is the mean function; its
variance function is [`conditional_variance`](@ref
conditional_variance(::FlexFit, ::Any)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = (g = repeat(["a", "b"], 20),);

julia> fit = bart_flex(X, [g == "a" ? 1.0 : 2.0 for g in X.g] .+ 0.01 .* sin.(1:40);
                       ntrees = 5, nburn = 50, nsave = 20, seed = 4);

julia> size(predict(fit, (g = ["a", "b", "b"],))), size(predict(fit, (g = ["a"],); draws = true))
((3,), (20, 1, 1))
```
"""
function predict(fit::FlexFit, X; Z = nothing, draws::Bool = false)
    _flex_check_trees(fit)
    codes = _flex_encode(fit.layout, X, "X")
    n = size(codes, 1)
    R = length(fit.ensembles)
    _, modifiers = _flex_modifiers(Z, n)
    length(modifiers) == R - 1 || throw(
        ArgumentError(
            "the fit has $(R - 1) modifier(s); " *
                "Z has $(length(modifiers))"
        )
    )
    raw = _flex_raw_coefficients(fit, codes)
    out = zeros(size(raw, 1), n)
    for d in axes(raw, 1), i in 1:n
        value = raw[d, i, 1]
        for r in 2:R
            value += raw[d, i, r] * (modifiers[r - 1][i] - fit.zmean[r]) / fit.zsd[r]
        end
        out[d, i] = fit.ymean + fit.ysd * value
    end
    if fit.outcome !== :gaussian
        link = fit.outcome === :probit ? _normal_cdf : _logistic_cdf
        map!(link, out, out)
    end
    nsave, nchains = size(fit.sigma)
    draws && return reshape(out, nsave, nchains, n)
    return vec(sum(out; dims = 1)) ./ size(out, 1)
end

"""
    conditional_variance(fit::FlexFit, X) -> Matrix{Float64}

The draws of the conditional variance `σ²(x)` of a heteroskedastic
[`bart_flex`](@ref) fit (one made with `variance_ensemble`) at the rows of
`X`, in squared response units: an `nrows × (nsave nchains)` matrix, chains
stacked (the `nsave` draws of chain 1 first), as for the other fit types
with this verb. The variance ensemble has no modifiers, so no `Z` is
needed. Asking a homoskedastic or binary fit is an error.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(range(0, 1; length = 200));

julia> X = (x = x, g = repeat(["a", "b"], 100));

julia> y = sin.(6 .* x) .+ (0.2 .+ 0.8 .* x) .* cos.(37 .* (1:200));

julia> fit = bart_flex(X, y; variance_ensemble = ["x"], ntrees = 20, nburn = 200,
                       nsave = 200, seed = 1);

julia> v = conditional_variance(fit, (x = [0.05, 0.95], g = ["a", "a"]));

julia> size(v), sum(v[1, :]) < sum(v[2, :])
((2, 200), true)
```
"""
function conditional_variance(fit::FlexFit, X)
    _flex_heteroskedastic(fit) || throw(
        ArgumentError(
            "conditional_variance needs a " *
                "heteroskedastic bart_flex fit (made with variance_ensemble); this fit has a " *
                (
                fit.outcome === :gaussian ? "single noise variance, sigma(fit)" :
                    "$(fit.outcome) outcome"
            )
        )
    )
    _flex_check_trees(fit)
    codes = _flex_encode(fit.layout, X, "X")
    n = size(codes, 1)
    nsave, nchains = size(fit.trees)
    r = length(fit.ensembles) + 1
    numeric = fit.priors[r].numeric
    out = zeros(n, nsave * nchains)
    for c in 1:nchains, d in 1:nsave
        column = (c - 1) * nsave + d
        for tree in fit.trees[d, c][r], i in 1:n
            out[i, column] += tree.value[_flex_leaf(tree, codes, i, numeric)]
        end
    end
    scale = fit.ysd^2
    for k in eachindex(out)
        out[k] = scale * exp(out[k])
    end
    return out
end

function sigma(fit::FlexFit)
    (fit.outcome === :gaussian && !_flex_heteroskedastic(fit)) || throw(
        ArgumentError(
            "a " * (_flex_heteroskedastic(fit) ? "heteroskedastic" : "$(fit.outcome)") *
                " bart_flex fit has no single noise scale" * (
                _flex_heteroskedastic(fit) ?
                    "; use conditional_variance(fit, X) or fit.sigma_fitted_mean" :
                    " (its latent variance is one)"
            )
        )
    )
    return copy(fit.sigma)
end
# M10: the verb every other fit type with a training mean has.
fitted(fit::FlexFit) = copy(fit.fitted_mean)

# ─── Prior tree draws and the co-clustering kernel ─────────────────────────
# design note specs/flexbart, "Outputs" (rflexBART): independent trees from
# the tree prior and, for the training rows, the number of leaves, the
# singleton and empty leaves, the leaf sizes, the rule counts and the n x n
# proportion of draws in which two rows share a leaf. Leaf values play no
# part in these and are not drawn.

# The leaves of a tree in left-first depth-first order.
function _flex_leaves_dfs(t::_FlexTree)
    out = Int32[]
    stack = Int32[1]
    while !isempty(stack)
        node = pop!(stack)
        if _flex_isleaf(t, node)
            push!(out, node)
        else
            push!(stack, t.right[node], t.left[node])
        end
    end
    return out
end

function _flex_prior_draws(
        rng::AbstractRNG, prior::_FlexRulePrior,
        codes::AbstractMatrix{Int32}, ndraws::Int
    )
    n = size(codes, 1)
    p = _flex_p(prior.layout)
    nleaves = zeros(Int, ndraws)
    nsingleton = zeros(Int, ndraws)
    nempty = zeros(Int, ndraws)
    leaf_sizes = Vector{Vector{Int}}(undef, ndraws)
    varcounts = zeros(Int, ndraws, p)
    together = zeros(Int, n, n)
    leafof = zeros(Int32, n)
    for d in 1:ndraws
        tree = _flex_draw_prior_tree(rng, prior)
        order = _flex_leaves_dfs(tree)
        position = Dict(node => k for (k, node) in enumerate(order))
        members = [Int[] for _ in order]
        for i in 1:n
            leafof[i] = _flex_leaf(tree, codes, i, prior.numeric)
            push!(members[position[leafof[i]]], i)
        end
        sizes = length.(members)
        nleaves[d] = length(order)
        nsingleton[d] = count(==(1), sizes)
        nempty[d] = count(==(0), sizes)
        leaf_sizes[d] = sizes
        for id in eachindex(tree.used)
            (tree.used[id] && !_flex_isleaf(tree, id)) || continue
            varcounts[d, tree.var[id]] += 1
        end
        for rows in members, j in rows, i in rows
            together[i, j] += 1
        end
    end
    return (
        nleaves = nleaves, nsingleton = nsingleton, nempty = nempty,
        leaf_sizes = leaf_sizes, varcounts = varcounts, coclustering = together ./ ndraws,
    )
end

"""
    flex_prior_draws(X; ndraws = 1000, categorical = nothing, ordered = nothing,
                     missing_level = false, adjacency = nothing,
                     graph_cut = :uniform_edge, nest_variables = false,
                     nest_option = 3, nest_levels = false, alpha = 0.95,
                     beta = 2.0, cutpoints = nothing, seed = nothing,
                     rng = nothing) -> NamedTuple

Draw `ndraws` independent trees from the tree prior of [`bart_flex`](@ref)
on the predictors `X` (the same predictor and prior keywords, with their
meaning there) and describe how each partitions the rows of `X`, as
flexBART's `rflexBART` does for prior elicitation. No response is needed and
no leaf value is drawn. The result has the fields

- `nleaves`, `nsingleton`, `nempty`: for each draw, the number of leaves,
  of leaves holding exactly one row of `X` and of leaves holding none;
- `leaf_sizes`: for each draw, the number of rows in each leaf, the leaves
  in left-first depth-first order (so `sum(leaf_sizes[d]) == nrows`);
- `varcounts`: `ndraws × p`, the number of rules on each predictor (in the
  column order of `X`);
- `coclustering`: `nrows × nrows`, the proportion of draws in which rows
  `i` and `j` fall in the same leaf (ones on the diagonal);
- `predictors`, `seed`: the predictor names and the realized seed.

`seed` (or `rng`) determines the draws; without either a seed is drawn and
returned. The variable choice and the rules are the package's rule prior,
not flexBART's (the differences are listed under [`bart_flex`](@ref)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = (g = repeat(["a", "b", "c"], 4), x = collect(1.0:12));

julia> draws = flex_prior_draws(X; ndraws = 500, seed = 1);

julia> length(draws.nleaves), size(draws.coclustering)
(500, (12, 12))

julia> all(sum.(draws.leaf_sizes) .== 12), all(draws.coclustering[i, i] == 1 for i in 1:12)
(true, true)
```
"""
function flex_prior_draws(
        X; ndraws = 1000, categorical = nothing, ordered = nothing,
        missing_level::Bool = false, adjacency = nothing, graph_cut::Symbol = :uniform_edge,
        nest_variables::Bool = false, nest_option::Integer = 3, nest_levels::Bool = false,
        alpha = 0.95, beta = 2.0, cutpoints = nothing, seed = nothing, rng = nothing
    )
    count_draws = _check_integer("ndraws", ndraws; min = 1)
    names, columns = _flex_columns(X, "X")
    isempty(columns) && throw(ArgumentError("X must have at least one column"))
    n = length(columns[1])
    for (name, column) in zip(names, columns)
        length(column) == n || throw(
            ArgumentError(
                "column $name of X has " *
                    "$(length(column)) rows, but column $(names[1]) has $n"
            )
        )
    end
    n >= 1 || throw(ArgumentError("X must have at least one row"))
    layout = _flex_layout(
        names, columns, _name_list("categorical", categorical),
        _ordered_spec(ordered), missing_level, cutpoints, adjacency
    )
    codes = _flex_encode(layout, X, "X")
    if nest_variables || nest_levels
        append!(layout.nesting, _flex_detect_nesting(layout, codes))
        isempty(layout.nesting) && throw(
            ArgumentError(
                "nest_variables or nest_levels " *
                    "was requested, but no categorical predictor is nested in another in the rows " *
                    "of X"
            )
        )
    end
    prior = _FlexRulePrior(
        layout, collect(1:length(names)); alpha = alpha, beta = beta,
        graph_cut = graph_cut, nest_v = nest_variables, nest_option = nest_option,
        nest_c = nest_levels
    )
    realized_seed = _resolve_seed(seed, rng)
    out = _flex_prior_draws(_chain_rng(realized_seed, 1), prior, codes, count_draws)
    return (; out..., predictors = names, seed = realized_seed)
end
