# The fitting interface of the categorical-subset model (milestone M9):
# `bart_flex`, its fit object and prediction. See src/flex/sampler.jl for the
# sampler and src/flex/rules.jl for the rule prior.

"""
    FlexFit

The result of [`bart_flex`](@ref): posterior draws of a Gaussian model whose
trees split unordered categorical predictors by subsets of their levels,
optionally with network-structured or nested rule priors and varying
coefficients.

# Fields

- `names`, `kinds`, `levels`: the predictors in input order, `:numeric` or
  `:categorical`, and the levels of each categorical predictor (a dedicated
  missing level, when created, is the last one and is labelled `"missing"`).
- `ensembles`: the predictor names each ensemble may split on; ensemble 1
  is the intercept, ensemble `r + 1` the coefficient of modifier `r`.
- `modifier_names`: the names of the modifiers (empty without `Z`).
- `nesting`: the detected nested pairs `(fine, coarse)` by predictor name.
- `ntrees`, `alpha`, `beta`, `leaf_sd`, `leaf_mean`: per ensemble, on the
  internal scale (standardised response and modifiers).
- `nu`, `lambda`, `sigest`: the noise prior on the internal scale and the
  estimate it was calibrated from, in response units.
- `sigma`: `nsave × nchains` draws of the noise standard deviation in
  response units.
- `varcounts`: `nsave × nchains × p × R` rule counts per predictor and
  ensemble.
- `fitted_mean`: the posterior mean of the regression function at the
  training rows.
- `probe_draws`, `probe_coefficients`: with `probes`, the `nsave × nchains ×
  q` draws of the regression function and the `nsave × nchains × q × R`
  draws of the coefficient functions at the probe rows, in response units
  (empty otherwise).
- `acceptance`: proposed and accepted grow and prune moves.
- `seed`: the realized seed; `nburn`, `nthin`.

Use `predict(fit, X; Z)`, `fitted(fit)` (the posterior mean at the training
rows, `fitted_mean`), [`varying_coefficients`](@ref) and `sigma(fit)`.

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
    nesting::Vector{Tuple{String,String}}
    ntrees::Vector{Int}
    alpha::Vector{Float64}
    beta::Vector{Float64}
    leaf_sd::Vector{Float64}
    leaf_mean::Vector{Float64}
    nu::Float64
    lambda::Float64
    sigest::Float64
    sigma::Matrix{Float64}
    varcounts::Array{Int,4}
    fitted_mean::Vector{Float64}
    probe_draws::Array{Float64,3}
    probe_coefficients::Array{Float64,4}
    acceptance::NamedTuple{(:grow_proposed, :grow_accepted, :prune_proposed, :prune_accepted),
        NTuple{4,Int}}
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
end

function Base.show(io::IO, fit::FlexFit)
    nsave, nchains = size(fit.sigma)
    print(io, "FlexFit(", length(fit.names), " predictors, ", length(fit.ensembles),
        " ensemble(s), ", nsave, " draws × ", nchains, " chain(s))")
end

function _flex_per_ensemble(name::AbstractString, value, R::Int)
    if value isa AbstractVector
        length(value) == R || throw(ArgumentError("$name must be a scalar or have one " *
            "entry per ensemble ($R), got length $(length(value))"))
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
        length(column) == n || throw(ArgumentError("modifier $name has $(length(column)) " *
            "rows, but X has $n"))
        push!(out, [_flex_numeric_value("Z column " * name, x, i) for (i, x) in
                    enumerate(column)])
    end
    return [Z isa AbstractMatrix ? "z$k" : names[k] for k in eachindex(names)], out
end

_flex_sd(x) = (m = sum(x) / length(x); sqrt(sum(abs2, x .- m) / (length(x) - 1)))

# The design of the least-squares noise estimate: numeric predictors (codes
# of ordered columns), indicators of all but the first level of each
# categorical predictor, and the modifiers.
function _flex_sigest_design(layout::_FlexLayout, X, codes::Matrix{Int32},
    modifiers::Vector{Vector{Float64}})
    names, columns = _flex_columns(X, "X")
    n = size(codes, 1)
    cols = Vector{Float64}[]
    for j in eachindex(layout.names)
        if layout.kind[j] === :numeric
            column = columns[findfirst(==(layout.names[j]), names)]
            push!(cols, [_flex_ordered_or_numeric(layout.names[j], layout.ordered_levels[j], x,
                i) for (i, x) in enumerate(column)])
        else
            for k in 1:_flex_nlevels(layout, j)-1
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
              nest_levels = false, ntrees = 50, alpha = 0.95, beta = 2.0,
              leaf_sd = nothing, leaf_mean = 0.0, nu = 3.0, calibration_q = 0.9,
              sigest = nothing, cutpoints = nothing, standardize_modifiers = true,
              nburn = 1000, nsave = 1000, nthin = 1, nchains = 1,
              keep_trees = true, probes = nothing, probes_Z = nothing,
              seed = nothing, rng = nothing) -> FlexFit

Fit a Gaussian sum-of-trees model in which an unordered categorical
predictor is split by a **subset of its levels** rather than by one-hot
indicators, following Deshpande (2025): at a node, the levels of the
predictor that reach it are divided into two non-empty groups, uniformly at
random under the prior, or by a cut of a graph on the levels (network
predictors), or with the nesting of one categorical predictor in another
taken into account. With modifiers `Z` the model has varying coefficients,

```math
y = \\beta_0(x) + \\sum_{r=1}^{R} \\beta_r(x)\\, z_r + \\varepsilon,
\\qquad \\varepsilon \\sim N(0, \\sigma^2),
```

each `β_r` a sum of `ntrees` trees (Deshpande, Bai, Balocchi, Starling and
Weiss's VCBART).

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
  a rule at the node. A numeric cutpoint is uniform over the grid
  cutpoints inside the interval the node's ancestors leave. A categorical
  predictor needs at least two available levels; its left set is a uniform
  ordered proper split of them (`2^|A| - 2` choices).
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
- Leaves: `N(leaf_mean, leaf_sd^2)` on the internal scale, where the
  response is standardised by its mean and standard deviation and, with
  `standardize_modifiers`, each modifier likewise. Default `leaf_sd`:
  `range(y~) / (4 sqrt(ntrees))` without modifiers, `0.5 / sqrt(ntrees_r)`
  for every ensemble with them.
- Noise: `sigma^2 ~ InvGamma(nu/2, nu lambda/2)` on the internal scale,
  `lambda` calibrated so that `P(sigma < sigest) = calibration_q`; the
  default `sigest` is [`noise_scale_estimate`](@ref) of the response on the
  numeric predictors, the indicators of the categorical levels and the
  modifiers.
- `Z`: a real vector, matrix or table of modifiers, one ensemble each.
  `ensembles`: one collection of predictor names per ensemble (intercept
  first) that its trees may split on; by default every predictor.
- `ntrees`, `alpha`, `beta`, `leaf_sd`, `leaf_mean`: a scalar or one value
  per ensemble.

# Draws kept

The saved trees (all ensembles, every saved iteration) are what `predict`
and [`varying_coefficients`](@ref) use. With `keep_trees = false` they are
not kept, and only `sigma`, `varcounts`, `fitted_mean` and the draws at
`probes` (a table of rows, with modifiers `probes_Z` when the model has
them) are available, which bounds the memory of long runs.

# Sampler

Each iteration updates every tree of every ensemble in turn (a grow or
prune Metropolis-Hastings step with the leaves integrated out, then the
leaves from their normal conditional), then `sigma^2` from its
inverse-gamma conditional. The kernel leaves the posterior invariant. `seed`
determines every chain (chain `c` uses a generator derived from the seed
and `c`); without `seed` or `rng` a seed is drawn and recorded in
`fit.seed`. Chains run on threads when Julia has more than one.
Observation weights are not supported: `weights` or `weight_convention`
other than `nothing` raises a `NotImplementedError` naming the keyword.

This is the package's own model: its prior differs from flexBART 2.0.6's in
the points listed in the parity report (no sparse prior, a cutpoint grid,
no reset of exhausted level sets, each network applied to its own
predictor).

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
```
"""
function bart_flex(X, y::AbstractVector; Z = nothing, ensembles = nothing,
    categorical = nothing, ordered = nothing, missing_level::Bool = false,
    adjacency = nothing, graph_cut::Symbol = :uniform_edge, nest_variables::Bool = false,
    nest_option::Integer = 3, nest_levels::Bool = false, ntrees = 50, alpha = 0.95,
    beta = 2.0, leaf_sd = nothing, leaf_mean = 0.0, nu::Real = 3.0,
    calibration_q::Real = 0.9, sigest = nothing, cutpoints = nothing,
    standardize_modifiers::Bool = true, nburn = 1000, nsave = 1000, nthin = 1,
    nchains = 1, keep_trees::Bool = true, probes = nothing, probes_Z = nothing,
    seed = nothing, rng = nothing, weights = nothing, weight_convention = nothing)
    _refuse_observation_weights("bart_flex", weights, weight_convention; planned = true,
        reason = "the weighted kernel of the subset rules is not implemented")
    warmup = _check_integer("nburn", nburn; min = 0)
    draws = _check_integer("nsave", nsave; min = 1)
    step = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    names, columns = _flex_columns(X, "X")
    n = length(y)
    n >= 2 || throw(ArgumentError("y must have at least two observations, got $n"))
    for (name, column) in zip(names, columns)
        length(column) == n || throw(ArgumentError("column $name of X has " *
            "$(length(column)) rows, but y has $n"))
    end
    layout = _flex_layout(names, columns, _name_list("categorical", categorical),
        _ordered_spec(ordered), missing_level, cutpoints, adjacency)
    codes = _flex_encode(layout, X, "X")
    if nest_variables || nest_levels
        append!(layout.nesting, _flex_detect_nesting(layout, codes))
        isempty(layout.nesting) && throw(ArgumentError("nest_variables or nest_levels " *
            "was requested, but no categorical predictor is nested in another in the " *
            "training rows"))
    end
    yv = _materialize_vector(Float64, "y", y)
    ymean = sum(yv) / n
    ysd = _flex_sd(yv)
    ysd > 0 || throw(ArgumentError("y is constant (every value is $(yv[1]))"))
    ytil = (yv .- ymean) ./ ysd

    modifier_names, modifiers = _flex_modifiers(Z, n)
    R = 1 + length(modifiers)
    zmean = zeros(R)
    zsd = ones(R)
    zs = Vector{Vector{Float64}}(undef, R)
    zs[1] = ones(n)
    for r in 2:R
        m = modifiers[r-1]
        if standardize_modifiers
            zmean[r] = sum(m) / n
            zsd[r] = _flex_sd(m)
            zsd[r] > 0 || throw(ArgumentError("modifier $(modifier_names[r-1]) is constant"))
        end
        zs[r] = (m .- zmean[r]) ./ zsd[r]
    end

    sets = if ensembles === nothing
        [collect(1:length(names)) for _ in 1:R]
    else
        length(ensembles) == R || throw(ArgumentError("ensembles must have one entry per " *
            "ensemble ($R: the intercept and $(R - 1) modifier(s)), got $(length(ensembles))"))
        map(ensembles) do set
            map(collect(set)) do name
                key = name isa Symbol ? String(name) : name
                j = findfirst(==(key), names)
                j === nothing && throw(ArgumentError("ensembles names $(repr(name)), which " *
                    "is not a column of X"))
                j
            end
        end
    end
    M = [_check_integer("ntrees", m; min = 1) for m in _flex_per_ensemble("ntrees", ntrees, R)]
    alphas = Float64.(_flex_per_ensemble("alpha", alpha, R))
    betas = Float64.(_flex_per_ensemble("beta", beta, R))
    mus = [_check_finite("leaf_mean", m) for m in _flex_per_ensemble("leaf_mean", leaf_mean, R)]
    taus = if leaf_sd === nothing
        R == 1 ? [(maximum(ytil) - minimum(ytil)) / (4 * sqrt(M[1]))] :
        [0.5 / sqrt(M[r]) for r in 1:R]
    else
        [_check_positive("leaf_sd", s) for s in _flex_per_ensemble("leaf_sd", leaf_sd, R)]
    end
    priors = [_FlexRulePrior(layout, sets[r]; alpha = alphas[r], beta = betas[r],
        graph_cut = graph_cut, nest_v = nest_variables, nest_option = nest_option,
        nest_c = nest_levels) for r in 1:R]

    nu_value = _check_positive("nu", nu)
    sigest_value = if sigest === nothing
        noise_scale_estimate(_flex_sigest_design(layout, X, codes, modifiers), yv).sigest
    else
        _check_positive("sigest", sigest)
    end
    lambda = calibrate_lambda(sigest_value / ysd, nu_value, calibration_q)
    realized_seed = _resolve_seed(seed, rng)
    probe_codes, probe_z = if probes === nothing
        probes_Z === nothing || throw(ArgumentError("probes_Z needs probes"))
        zeros(Int32, 0, length(names)), Vector{Float64}[]
    else
        c = _flex_encode(layout, probes, "probes")
        _, pz = _flex_modifiers(probes_Z, size(c, 1))
        length(pz) == R - 1 || throw(ArgumentError("the model has $(R - 1) modifier(s); " *
            "probes_Z has $(length(pz))"))
        c, pz
    end
    nprobe = size(probe_codes, 1)

    nsave_total = draws
    trees = Matrix{Vector{Vector{_FlexTree}}}(undef, keep_trees ? nsave_total : 0,
        keep_trees ? chains : 0)
    probe_draws = zeros(nsave_total, chains, nprobe)
    probe_coefficients = zeros(nsave_total, chains, nprobe, R)
    sig = Matrix{Float64}(undef, nsave_total, chains)
    p = length(names)
    varcounts = zeros(Int, nsave_total, chains, p, R)
    fitted_sums = zeros(n, chains)
    counts = zeros(Int, 4, chains)
    function run_chain(chain)
        local local_rng = _chain_rng(realized_seed, chain)
        local ens = [_flex_ensemble(priors[r], zs[r], M[r], taus[r], mus[r]) for r in 1:R]
        local sampler = _FlexSampler(local_rng, codes, ytil, ens, (sigest_value / ysd)^2,
            nu_value, lambda)
        for _ in 1:warmup
            _flex_iterate!(sampler)
        end
        for d in 1:nsave_total
            for _ in 1:step
                _flex_iterate!(sampler)
            end
            keep_trees &&
                (trees[d, chain] = [[copy(tree) for tree in e.trees] for e in sampler.ensembles])
            if nprobe > 0
                # `local`: names of bart_flex's own scope (beta is a keyword)
                # would otherwise be shared by the chains' tasks.
                local raw = zeros(R)
                for q in 1:nprobe
                    for (r, e) in enumerate(sampler.ensembles)
                        raw[r] = 0.0
                        for tree in e.trees
                            raw[r] += tree.value[_flex_leaf(tree, probe_codes, q, e.prior.numeric)]
                        end
                    end
                    local fq, bq = _flex_original_scale(raw, ymean, ysd, zmean, zsd,
                        [probe_z[r][q] for r in 1:R-1])
                    probe_draws[d, chain, q] = fq
                    for r in 1:R
                        probe_coefficients[d, chain, q, r] = bq[r]
                    end
                end
            end
            sig[d, chain] = sqrt(sampler.sigma2) * ysd
            for (r, e) in enumerate(sampler.ensembles), tree in e.trees, id in eachindex(tree.used)
                (tree.used[id] && !_flex_isleaf(tree, id)) || continue
                varcounts[d, chain, tree.var[id], r] += 1
            end
            for i in 1:n
                fitted_sums[i, chain] += ytil[i] - sampler.residual[i]
            end
        end
        counts[:, chain] .= sampler.counts
        return nothing
    end
    if chains == 1 || Threads.nthreads() == 1
        foreach(run_chain, 1:chains)
    else
        tasks = [Threads.@spawn run_chain(c) for c in 1:chains]
        foreach(wait, tasks)
    end
    fitted_mean = ymean .+ ysd .* vec(sum(fitted_sums; dims = 2)) ./ (nsave_total * chains)
    total = vec(sum(counts; dims = 2))
    return FlexFit(names, copy(layout.kind), [copy(l) for l in layout.levels],
        [names[s] for s in sets], modifier_names,
        [(names[f], names[c]) for (f, c, _) in layout.nesting], M, alphas, betas, taus, mus,
        nu_value, lambda, sigest_value, sig, varcounts, fitted_mean, probe_draws,
        probe_coefficients,
        (grow_proposed = total[1], grow_accepted = total[2], prune_proposed = total[3],
            prune_accepted = total[4]), realized_seed, warmup, step, layout, priors, ymean,
        ysd, zmean, zsd, trees)
end

# The regression function and the coefficients in response units from the
# internal-scale ensemble values `raw` (intercept first) and the modifiers.
function _flex_original_scale(raw::Vector{Float64}, ymean, ysd, zmean, zsd,
    z::Vector{Float64})
    R = length(raw)
    beta = zeros(R)
    intercept = raw[1]
    f = raw[1]
    for r in 2:R
        intercept -= zmean[r] / zsd[r] * raw[r]
        beta[r] = ysd * raw[r] / zsd[r]
        f += raw[r] * (z[r-1] - zmean[r]) / zsd[r]
    end
    beta[1] = ymean + ysd * intercept
    return ymean + ysd * f, beta
end

function _flex_check_trees(fit)
    isempty(fit.trees) && throw(ArgumentError("the fit was made with keep_trees = false; " *
        "use fit.probe_draws and fit.probe_coefficients"))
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
response: the posterior mean, a vector with one element per row, or with
`draws = true` the draws, an array of size `(nsave, nchains, nrows)`, as for
every other fit type.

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
    length(modifiers) == R - 1 || throw(ArgumentError("the fit has $(R - 1) modifier(s); " *
        "Z has $(length(modifiers))"))
    raw = _flex_raw_coefficients(fit, codes)
    out = zeros(size(raw, 1), n)
    for d in axes(raw, 1), i in 1:n
        value = raw[d, i, 1]
        for r in 2:R
            value += raw[d, i, r] * (modifiers[r-1][i] - fit.zmean[r]) / fit.zsd[r]
        end
        out[d, i] = fit.ymean + fit.ysd * value
    end
    nsave, nchains = size(fit.sigma)
    draws && return reshape(out, nsave, nchains, n)
    return vec(sum(out; dims = 1)) ./ size(out, 1)
end

sigma(fit::FlexFit) = copy(fit.sigma)
# M10: the verb every other fit type with a training mean has.
fitted(fit::FlexFit) = copy(fit.fitted_mean)

# ─── Prior tree draws and the co-clustering kernel ─────────────────────────
# lab/wiki/specs/flexbart.md, "Outputs" (rflexBART): independent trees from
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

function _flex_prior_draws(rng::AbstractRNG, prior::_FlexRulePrior,
    codes::AbstractMatrix{Int32}, ndraws::Int)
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
    return (nleaves = nleaves, nsingleton = nsingleton, nempty = nempty,
        leaf_sizes = leaf_sizes, varcounts = varcounts, coclustering = together ./ ndraws)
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
function flex_prior_draws(X; ndraws = 1000, categorical = nothing, ordered = nothing,
    missing_level::Bool = false, adjacency = nothing, graph_cut::Symbol = :uniform_edge,
    nest_variables::Bool = false, nest_option::Integer = 3, nest_levels::Bool = false,
    alpha = 0.95, beta = 2.0, cutpoints = nothing, seed = nothing, rng = nothing)
    count_draws = _check_integer("ndraws", ndraws; min = 1)
    names, columns = _flex_columns(X, "X")
    isempty(columns) && throw(ArgumentError("X must have at least one column"))
    n = length(columns[1])
    for (name, column) in zip(names, columns)
        length(column) == n || throw(ArgumentError("column $name of X has " *
            "$(length(column)) rows, but column $(names[1]) has $n"))
    end
    n >= 1 || throw(ArgumentError("X must have at least one row"))
    layout = _flex_layout(names, columns, _name_list("categorical", categorical),
        _ordered_spec(ordered), missing_level, cutpoints, adjacency)
    codes = _flex_encode(layout, X, "X")
    if nest_variables || nest_levels
        append!(layout.nesting, _flex_detect_nesting(layout, codes))
        isempty(layout.nesting) && throw(ArgumentError("nest_variables or nest_levels " *
            "was requested, but no categorical predictor is nested in another in the rows " *
            "of X"))
    end
    prior = _FlexRulePrior(layout, collect(1:length(names)); alpha = alpha, beta = beta,
        graph_cut = graph_cut, nest_v = nest_variables, nest_option = nest_option,
        nest_c = nest_levels)
    realized_seed = _resolve_seed(seed, rng)
    out = _flex_prior_draws(_chain_rng(realized_seed, 1), prior, codes, count_draws)
    return (; out..., predictors = names, seed = realized_seed)
end
