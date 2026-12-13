# Categorical outcomes (milestone M8), built from independent binary fits.
#
# Written from design note specs/bart-r-multinomial (R BART 2.9.10 `mbart`
# and `mbart2`, approved) and the binary page it rests on. Two constructions:
#
# - :sequential (the conditional-probability model of `mbart`). For the
#   sorted categories c_1 < ... < c_K and j = 1, ..., K-1, let
#   S_j = {i : y_i >= c_j}; then 1{y_i = c_j} | i in S_j ~ Bernoulli(p_ij),
#   p_ij = F(o_j + f_j(x_i)), with independent BART priors on the f_j, and
#   pi_i1 = p_i1, pi_ij = p_ij prod_{l<j} (1 - p_il), pi_iK = prod_{l<K}(1 - p_il).
#   The multinomial likelihood prod_i pi_{i, y_i} factorizes into the K - 1
#   binary likelihoods on the nested sets S_j and the priors are independent,
#   so the posterior is the product of the K - 1 binary posteriors, and
#   independent binary fits sample it exactly.
# - :one_vs_rest (`mbart2`). For each j = 1, ..., K a binary fit of
#   1{y_i = c_j} on all rows, combined draw by draw by the softmax of the
#   values o_j + f_j(x). This is the product of K uncoupled one-against-rest
#   binary posteriors, not the posterior of the softmax (multinomial logit)
#   model the paper states; the specification records the difference and
#   the package says so in its documentation.
#
# Where the package departs from R BART on purpose: categories are matched
# by value (R compares each label with the integer index of its category,
# which misassigns labels other than 1..K); and the binary samplers are the
# package's exact ones (probit by Albert and Chib, logit by Polya-Gamma
# augmentation), not R BART's kernels.

"""
    MultinomialFit

The result of [`bart_multinomial`](@ref): one binary [`BARTFit`](@ref) per
category model, combined into class probabilities by `predict` and
[`class_probabilities`](@ref).

# Fields

- `construction`: `:sequential` or `:one_vs_rest`.
- `link`: `:probit` or `:logit`, the link of every binary model.
- `categories`: the sorted distinct training labels `c_1 < ... < c_K`.
- `fits`: the binary fits, `K - 1` (sequential) or `K` (one against the
  rest); `fits[j]` is the model of category `c_j`.
- `rows`: for each model the training rows it was fitted on (all rows for
  one against the rest, `y_i >= c_j` for sequential).
- `seed`: the realized seed; model `j` is run with a seed derived from
  `(seed, j)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:2.95), 60, 1);

julia> y = [x < 1 ? 1 : x < 2 ? 2 : 3 for x in vec(X)];

julia> fit = bart_multinomial(X, y; ntrees = 10, nburn = 50, nsave = 50, seed = 1);

julia> fit.construction, fit.categories, length(fit.fits)
(:sequential, [1, 2, 3], 2)
```
"""
struct MultinomialFit{F <: BARTFit}
    construction::Symbol
    link::Symbol
    categories::Vector
    fits::Vector{F}
    rows::Vector{Vector{Int}}
    seed::UInt64
end

const _MULTINOMIAL_CONSTRUCTIONS = (:sequential, :one_vs_rest)
const _BINARY_LINKS = (:probit, :logit)

function _check_link(link)
    link in _BINARY_LINKS || throw(
        ArgumentError(
            "link must be one of $(_list_options(_BINARY_LINKS)), got $(repr(link))"
        )
    )
    return link
end

# The binary outcome of one component model.
_binary_outcome(link::Symbol, offset, tau_numerator) =
    link === :probit ?
    (
        tau_numerator === nothing ? ProbitOutcome(; offset = offset) :
        throw(
            ArgumentError(
                "tau_numerator belongs to the logit link; the probit leaf scale " *
                "is 3 / (k sqrt(ntrees)), got tau_numerator = $(repr(tau_numerator))"
            )
        )
    ) :
    LogitOutcome(; offset = offset, tau_numerator = something(tau_numerator, 6.0))

# The seed of component model `j` of a run with seed `seed`: a SplitMix64
# mix of both, so the components have unrelated streams (sampler.jl).
_component_seed(seed::UInt64, j::Integer) = _splitmix64(_splitmix64(seed) ⊻ UInt64(j))

"""
    bart_multinomial(X, y; construction = :sequential, link = :probit, offsets = nothing,
                     tau_numerator = nothing, cutpoints = nothing, seed = nothing,
                     rng = nothing, kwargs...) -> MultinomialFit

Fit a categorical response `y` (any `K >= 2` distinct, sortable labels) by
independent binary BART models and return a [`MultinomialFit`](@ref).

- `construction = :sequential`: the conditional-probability model of R BART's
  `mbart`. For the sorted categories `c_1 < ... < c_K` and `j < K`, a binary
  model of `y = c_j` among the rows with `y >= c_j`, `p_j = F(o_j + f_j(x))`;
  the class probabilities are `π_1 = p_1`, `π_j = p_j ∏_{l<j}(1 - p_l)` and
  `π_K = ∏_{l<K}(1 - p_l)`. The multinomial likelihood factorizes into these
  binary likelihoods, so the independent fits sample the posterior of this
  model exactly.
- `construction = :one_vs_rest`: R BART's `mbart2`. One binary model of
  `y = c_j` on all rows for each of the `K` categories, combined draw by draw
  by the softmax `π_j = exp(o_j + f_j) / Σ_l exp(o_l + f_l)`. This samples
  the product of `K` independent one-against-rest posteriors, **not** the
  posterior of the softmax (multinomial logit) model; with `link = :probit`
  the softmax is applied to probit-scale values, as R BART does.

`link` is `:probit` ([`ProbitOutcome`](@ref)) or `:logit`
([`LogitOutcome`](@ref), with `tau_numerator`, default 6). `offsets` is
`nothing` (each model's offset is `F⁻¹` of its proportion of ones) or one
number per model. The cutpoint grid is computed once from all training rows
(`cutpoints` as for [`BARTData`](@ref)) and used by every model. The other
keywords (`ntrees`, `k`, `nburn`, `nsave`, `nthin`, `nchains`, the tree
prior, `retain`) are passed to [`bart`](@ref) for every model; `retain` must
keep `:trees`. `seed` (or `rng`) determines every model's chains; component
`j` uses a seed derived from `(seed, j)`.

Labels are matched by value: unlike R BART, they need not be `1, ..., K`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:2.95), 60, 1);

julia> y = [x < 1 ? "a" : x < 2 ? "b" : "c" for x in vec(X)];

julia> fit = bart_multinomial(X, y; link = :logit, ntrees = 10, nburn = 50, nsave = 50,
           seed = 2);

julia> probability = predict(fit, [0.5; 2.5;;]);

julia> size(probability), all(sum(probability; dims = 2) .≈ 1)
((2, 3), true)
```
"""
function bart_multinomial(
        X::AbstractMatrix, y::AbstractVector; construction = :sequential,
        link = :probit, offsets = nothing, tau_numerator = nothing, cutpoints = nothing,
        seed = nothing, rng = nothing, retain = :trees, float_type = Float64, kwargs...
    )
    _refuse_dart_omega(kwargs, "bart_multinomial")
    for key in keys(kwargs)
        key in (:outcome, :weights, :weight_convention, :sigest, :response_transform) &&
            throw(
            ArgumentError(
                "$key is not an option of bart_multinomial, got $key = " *
                    "$(repr(kwargs[key]))"
            )
        )
    end
    construction in _MULTINOMIAL_CONSTRUCTIONS || throw(
        ArgumentError(
            "construction must be one of $(_list_options(_MULTINOMIAL_CONSTRUCTIONS)), got " *
                "$(repr(construction))"
        )
    )
    _check_link(link)
    n = length(y)
    size(X, 1) == n || throw(
        ArgumentError(
            "X must have one row per label ($n), got $(size(X, 1)) rows"
        )
    )
    any(ismissing, y) && throw(ArgumentError("y must not contain missing labels"))
    categories = sort!(unique(y))
    K = length(categories)
    K >= 2 || throw(
        ArgumentError(
            "a categorical response needs at least two distinct labels, got $(repr(categories))"
        )
    )
    nmodels = construction === :sequential ? K - 1 : K
    offsets === nothing || length(offsets) == nmodels || throw(
        ArgumentError(
            "offsets must have one entry per model ($nmodels for construction = " *
                "$(repr(construction)) and $K categories), got $(length(offsets))"
        )
    )
    retained = _check_retain(retain, get(kwargs, :probes, nothing))
    :trees in retained || throw(
        ArgumentError(
            "retain must keep :trees, which the class probabilities need, got $(repr(retain))"
        )
    )
    # One grid from all training rows, used by every model.
    grid = BARTData(X, zeros(n); float_type = float_type, cutpoints = cutpoints).cutpoints
    realized_seed = _resolve_seed(seed, rng)
    index = Dict(c => j for (j, c) in enumerate(categories))
    code = [index[value] for value in y]
    fits = BARTFit[]
    rows = Vector{Int}[]
    for j in 1:nmodels
        members = construction === :sequential ? findall(>=(j), code) : collect(1:n)
        labels = [Int(code[i] == j) for i in members]
        offset = offsets === nothing ? nothing : Float64(offsets[j])
        outcome = _binary_outcome(link, offset, tau_numerator)
        fit = bart(
            X[members, :], labels; outcome = outcome, cutpoints = grid,
            float_type = float_type, seed = _component_seed(realized_seed, j),
            retain = retain, kwargs...
        )
        push!(fits, fit)
        push!(rows, members)
    end
    return MultinomialFit(
        construction, link, categories, [f for f in fits], rows,
        realized_seed
    )
end

bart_multinomial(X, y; kwargs...) = throw(
    ArgumentError(
        "X must be an AbstractMatrix (rows are observations) and y an AbstractVector of " *
            "labels, got $(typeof(X)) and $(typeof(y))"
    )
)

function Base.show(io::IO, fit::MultinomialFit)
    print(
        io, "MultinomialFit(", fit.construction, ", ", fit.link, ", ",
        length(fit.categories), " categories, ", length(fit.fits), " binary models)"
    )
    return nothing
end

# The draws of the class probabilities, nsave × nchains × nrows × K.
function _multinomial_draws(fit::MultinomialFit, Xnew)
    latents = [predict_latent(f, Xnew; draws = true) for f in fit.fits]
    nsave, nchains, nrows = size(latents[1])
    K = length(fit.categories)
    out = Array{Float64, 4}(undef, nsave, nchains, nrows, K)
    if fit.construction === :sequential
        cdf = fit.link === :probit ? _normal_cdf : _logistic_cdf
        for i in 1:nrows, c in 1:nchains, d in 1:nsave
            remaining = 1.0
            for j in 1:(K - 1)
                p = cdf(Float64(latents[j][d, c, i]))
                out[d, c, i, j] = remaining * p
                remaining *= 1 - p
            end
            out[d, c, i, K] = remaining
        end
    else
        for i in 1:nrows, c in 1:nchains, d in 1:nsave
            top = maximum(Float64(latents[j][d, c, i]) for j in 1:K)
            total = 0.0
            for j in 1:K
                e = exp(Float64(latents[j][d, c, i]) - top)
                out[d, c, i, j] = e
                total += e
            end
            for j in 1:K
                out[d, c, i, j] /= total
            end
        end
    end
    return out
end

"""
    predict(fit::MultinomialFit, Xnew; draws = false)

The class probabilities at the rows of `Xnew`: the posterior mean, an
`nrows × K` matrix whose column `j` is category `fit.categories[j]`, or with
`draws = true` the `nsave × nchains × nrows × K` draws. Draw `d` of chain `c`
combines draw `d` of chain `c` of every binary model.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:2.95), 60, 1);

julia> y = [x < 1 ? 1 : x < 2 ? 2 : 3 for x in vec(X)];

julia> fit = bart_multinomial(X, y; construction = :one_vs_rest, ntrees = 10, nburn = 50,
           nsave = 40, seed = 3);

julia> size(predict(fit, X[1:5, :]; draws = true))
(40, 1, 5, 3)
```
"""
function predict(fit::MultinomialFit, Xnew; draws::Bool = false)
    out = _multinomial_draws(fit, Xnew)
    draws && return out
    nsave, nchains, nrows, K = size(out)
    return [sum(view(out, :, :, i, j)) / (nsave * nchains) for i in 1:nrows, j in 1:K]
end

"""
    class_probabilities(fit::MultinomialFit, Xnew; level = 0.95) -> (; probability, lower, upper)

For a categorical fit, the posterior mean and equal-tailed `level` credible
interval of each class probability at each row of `Xnew`, as `nrows × K`
matrices (column `j` is `fit.categories[j]`), pooled over chains.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:2.95), 60, 1);

julia> y = [x < 1 ? 1 : x < 2 ? 2 : 3 for x in vec(X)];

julia> fit = bart_multinomial(X, y; ntrees = 10, nburn = 50, nsave = 50, seed = 4);

julia> s = class_probabilities(fit, [0.5; 2.5;;]);

julia> all(s.lower .<= s.probability .<= s.upper)
true
```
"""
function class_probabilities(fit::MultinomialFit, Xnew; level = 0.95)
    probability = _check_level(level)
    out = _multinomial_draws(fit, Xnew)
    _, _, nrows, K = size(out)
    mean = zeros(nrows, K)
    lower = zeros(nrows, K)
    upper = zeros(nrows, K)
    tail = (1 - probability) / 2
    for i in 1:nrows, j in 1:K
        column = sort!(vec(out[:, :, i, j]))
        mean[i, j] = sum(column) / length(column)
        lower[i, j] = _sorted_quantile(column, tail)
        upper[i, j] = _sorted_quantile(column, 1 - tail)
    end
    return (probability = mean, lower = lower, upper = upper)
end
