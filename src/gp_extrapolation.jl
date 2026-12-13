# Local Gaussian-process extrapolation of a BART fit (backlog gap 22).
#
# Written for this package from Wang, He and Hahn (2024), "Local Gaussian
# process extrapolation for BART models with applications to causal
# inference", J. Comput. Graph. Statist. 33(2), 724-735 (arXiv:2204.10963),
# sections 2.2 (equation 4, the partial residual), 3.1, 3.2 (equations 10 to
# 12) and 3.3 (Algorithms 1 and 2); equation numbers of the arXiv version. XBART's source was not consulted. Provenance
# and every reading of the paper: design note provenance/xbart-gfr-options.
#
# The method is a predictive rule, not a posterior: for each retained draw
# and each tree l, a new row x falls in a leaf b with training rows R_b. If x
# lies inside the hypercube of R_b (the range of the training rows on every
# predictor) the tree contributes its leaf value mu_b, as in `predict`.
# Otherwise x is exterior, and the tree's contribution for the exterior rows
# of the leaf is drawn jointly from the Gaussian process conditional
#
#     (r_te, r_tr) ~ N(mu_b 1, [K_te,te  K_te,tr; K_tr,te  K_tr,tr + sigma^2 / L I]),
#
# given r_tr, the partial residuals y* - sum_{h != l} g_h of the training rows
# of the leaf (the draw's other trees), with the squared-exponential kernel
#
#     k(x, x') = tau exp(-theta sum_{v in A} (x_v - x'_v)^2 / (2 delta_v^2)),
#
# delta_v the range of predictor v over R_b, and A the active variables: the
# predictors split on along the path to the leaf on which some exterior row
# of the leaf lies outside the range. Defaults are the paper's (theta = 0.1,
# tau = Var(y*) / L, at most 100 training rows of a leaf, drawn uniformly
# without replacement when there are more). Everything is on the
# transformed scale of the fit, then mapped back.
#
# The quantile hypercube (backlog gap 22 item 5, decision 0021 item 4;
# design note specs/xbart-gp-hypercube, approved with the symmetric ranks):
# section 3.3 of the paper defines the hypercube "by the 95% quantile of the
# training data". With `hypercube = :quantile` the box of a leaf of N
# training rows is, on every predictor separately, the interval between the
# order statistics of ranks t + 1 and N - t, t = floor((1 - level) N / 2)
# (level 0.95: t = floor(N / 40)), the same number of rows trimmed from each
# end. `delta_v` is the width of the box, or the range of the leaf's training
# values when the width is zero. The training rows of the process are still
# all the leaf's rows (the paper restricts them only for XBCF-GP). The range
# box is the case t = 0 and stays the default.
#
# XBCF-GP (`cate_gp`; section 4.2 of the paper, design note specs/xbcf-gp,
# approved with the maintainer's choices): the same predictive rule for the
# treatment forest of a `bcf` fit with a binary treatment. The box of a leaf
# is the overlap box B_O = B_T ∩ B_C, the intersection of the quantile boxes
# of its treated and of its control training rows (the same symmetric ranks
# per arm); the process is fitted to the leaf's training rows inside B_O only,
# to their partial residuals divided by the coding b_{z_i} of their arm,
#
#     R_i = (y*_i - mu(x_i)) / b_{z_i} - tau_0 - sum_{h != l} tau~_h(x_i),
#
# whose noise variance is sigma_{z_i}^2 / b_{z_i}^2, apportioned to the
# L = L_mu + L_tau trees: sigma_{z_i}^2 / (L b_{z_i}^2) on the diagonal. A row
# with b_{z_i} = 0 (a control row without adaptive coding) carries no
# information on tau~ and is left out (the limit of infinite noise). A leaf
# without overlap (an arm absent, or the boxes disjoint on some predictor) is
# wholly non-overlap: every new row of the leaf is drawn from the prior of
# the process, centred at the leaf value, with every predictor on the leaf's
# path active. The default scale is the paper's section 4.3, tau =
# sigma-hat^2 / L_tau, sigma-hat^2 the posterior mean noise variance.

using LinearAlgebra: Symmetric, cholesky, eigen, issuccess

"""
    predict_gp(fit::BARTFit, Xtrain, Xnew; theta = 0.1, tau = nothing,
               max_leaf_train = 100, hypercube = :range, hypercube_level = nothing,
               draws = false, rng = Random.default_rng())

Predictions of a Gaussian [`bart`](@ref) fit at the rows of `Xnew` with the
local Gaussian-process extrapolation of Wang, He and Hahn (2024, section 3):
in every retained draw and every tree, a new row that falls outside the
range of the training rows of its leaf (on any predictor) takes, instead of
the leaf value, a draw from a Gaussian process fitted to the partial
residuals of that leaf's training rows, with mean the leaf value, the
squared-exponential kernel `tau * exp(-theta * sum((x_v - x'_v)^2 / (2 delta_v^2)))`
over the leaf's active variables (the predictors split on along its path on
which a new row of the leaf lies outside the range; `delta_v` is the range of
`v` in the leaf) and noise variance `sigma^2 / L` (`L` trees). Rows inside
every leaf's range are predicted exactly as by `predict`.

This is the paper's predictive rule for extrapolation, not a posterior
predictive of the BART model: it uses the training data again at prediction,
and its intervals are what the paper calls extrapolation intervals.

`Xtrain` must be the training predictors of the fit, in their order. The fit
stores only their grid codes, and `Xtrain` is checked against those: values
that fall in the same grid cells as the training values cannot be told from
them, so passing anything but the training matrix is the caller's error. `theta` is the kernel's
smoothness; `tau` its scale on the transformed response scale, by default
the sample variance of the transformed training response divided by the
number of trees. A leaf with more than `max_leaf_train` training rows uses
that many, drawn uniformly without replacement. The Gaussian-process draws
(and subsamples) use `rng`; rows that are interior in every tree use none.

`hypercube` chooses the box that decides which rows are exterior. `:range`
(the default) is the range of the leaf's training rows on every predictor
(the paper's section 3.1). `:quantile` is the paper's "95% quantile"
hypercube (section 3.3): on every predictor separately, the interval between
the order statistics of ranks `t + 1` and `N - t` of the leaf's `N` training
values, `t = floor((1 - level) N / 2)`, `level = hypercube_level` (default
`0.95`, so `t = floor(N / 40)` and a leaf of fewer than 40 rows keeps its
range); a row on the boundary is interior. `delta_v` is then the width of
the box (the range when the width is zero), and the process is still fitted
to all the leaf's training rows. `hypercube_level` applies only with
`:quantile`.

Returns the posterior mean over the draws in the units of the response or,
with `draws = true`, the draws, `(nsave, nchains, nrows)`.

Only a Gaussian fit made with `retain` including `:trees`, without
observation weights or offsets and with numeric predictors (no categorical
encoding or missing values) is supported; anything else raises
`NotImplementedError` or `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1); y = 2 .* vec(X);

julia> fit = bart(X, y; ntrees = 10, nburn = 50, nsave = 20, seed = 1);

julia> predict_gp(fit, X, X[1:3, :]) ≈ predict(fit, X[1:3, :])   # interior rows
true

julia> size(predict_gp(fit, X, [2.5;;]; draws = true, rng = Xoshiro(1)))
(20, 1, 1)

julia> q = predict_gp(fit, X, [1.0; 2.5;;]; hypercube = :quantile, rng = Xoshiro(1));

julia> q[1] ≈ predict(fit, [1.0;;])[1]   # inside the 95% box of every leaf
true
```
"""
function predict_gp(
        fit::BARTFit, Xtrain::AbstractMatrix, Xnew::AbstractMatrix;
        theta = 0.1, tau = nothing, max_leaf_train = 100, hypercube = :range,
        hypercube_level = nothing, draws::Bool = false, rng::AbstractRNG = default_rng()
    )
    fit.model isa GaussianModelConfig || throw(
        NotImplementedError(
            "predict_gp",
            "a $(_link_name_of(fit.model)) fit", "a Gaussian fit"
        )
    )
    fit.weights === nothing || throw(
        NotImplementedError(
            "predict_gp",
            "a fit with observation weights", "a fit without weights"
        )
    )
    fit.offset === nothing || throw(
        NotImplementedError(
            "predict_gp",
            "a fit with per-row offsets", "a fit without offsets"
        )
    )
    _is_plain(fit.data.preprocessing) || throw(
        NotImplementedError(
            "predict_gp",
            "a fit whose predictors were encoded (categorical columns or missing values)",
            "a fit on a numeric matrix"
        )
    )
    :trees in fit.retain || throw(
        ArgumentError(
            "predict_gp needs the retained trees: refit with retain including :trees"
        )
    )
    theta_value = _check_positive("theta", theta)
    leaf_cap = _check_integer("max_leaf_train", max_leaf_train; min = 1)
    level = _gp_level(hypercube, hypercube_level, :range)
    data = fit.data
    n, p = size(data.bins)
    Xtr = _gp_matrix("Xtrain", Xtrain, p)
    size(Xtr, 1) == n || throw(
        ArgumentError(
            "Xtrain must be the $n training rows of the fit, got $(size(Xtr, 1)) rows"
        )
    )
    bin_predictors(data, Xtr) == data.bins || throw(
        ArgumentError(
            "Xtrain is not the training data of the fit: its grid codes differ"
        )
    )
    Xte = _gp_matrix("Xnew", Xnew, p)
    test_bins = bin_predictors(data, Xte)
    ystar = Float64.(data.y)
    ntrees = fit.model.ntrees
    tau_value = if tau === nothing
        n >= 2 || throw(ArgumentError("the default tau needs at least two training rows"))
        m = sum(ystar) / n
        sum(abs2, ystar .- m) / (n - 1) / ntrees
    else
        _check_positive("tau", tau)
    end
    transform = data.transform
    scale = Float64(transform.scale)
    nsave, nchains = fit.transition.nsave, fit.transition.nchains
    m = size(Xte, 1)
    out = Array{Float64, 3}(undef, nsave, nchains, m)
    fit_tr = zeros(n)
    own = zeros(n)
    pred = zeros(m)
    for c in 1:nchains, d in 1:nsave
        trees = retained_trees(fit; draw = d, chain = c)
        noise = (Float64(fit.sigma[d, c]) / scale)^2 / ntrees
        fill!(fit_tr, 0.0)
        for tree in trees, i in 1:n
            fit_tr[i] += Float64(tree.value[leaf_node(tree, data.bins, i)])
        end
        fill!(pred, 0.0)
        for tree in trees
            _gp_tree!(
                pred, rng, tree, data.bins, test_bins, Xtr, Xte, ystar, fit_tr, own,
                tau_value, theta_value, noise, leaf_cap, level
            )
        end
        for i in 1:m
            out[d, c, i] = Float64(mean_to_original(transform, pred[i]))
        end
    end
    draws && return out
    return vec(sum(out; dims = (1, 2))) ./ (nsave * nchains)
end

# The level of the box as an exact fraction: 1 for the range, `level` for
# the quantile box (default 0.95). A decimal level is read as the simplest
# fraction within rounding of it (0.95 as 19/20), so the ranks are exact.
function _gp_level(hypercube, level, default::Symbol)
    box = _check_choice("hypercube", hypercube, (:range, :quantile))
    if box === :range
        level === nothing || throw(
            ArgumentError(
                "hypercube_level applies only with hypercube = :quantile, got hypercube_level = " *
                    "$(repr(level)) with hypercube = :range"
            )
        )
        return 1 // 1
    end
    value = level === nothing ? 0.95 : level
    (value isa Real && !(value isa Bool) && isfinite(value) && 0 < value < 1) ||
        throw(ArgumentError("hypercube_level must be a number in (0, 1), got $(repr(level))"))
    return value isa Rational ? Rational{Int}(value) : rationalize(Int, Float64(value))
end

# The ranks (t + 1, N - t) of the box of N values at `level`,
# t = floor((1 - level) N / 2) computed exactly; (1, N) for level 1.
function _gp_box_ranks(N::Integer, level::Rational{Int})
    t = fld((denominator(level) - numerator(level)) * Int(N), 2 * denominator(level))
    return (t + 1, Int(N) - t)
end

# The box of predictor `v` over the rows `rows` of `X` at `level`: the order
# statistics of the box's ranks, and the range of the rows. With level 1 the
# box is the range, found without sorting.
function _gp_box(
        X::Matrix{Float64}, rows::AbstractVector{Int}, v::Int,
        level::Rational{Int}
    )
    lo = minimum(X[i, v] for i in rows)
    hi = maximum(X[i, v] for i in rows)
    level == 1 && return (lo, hi, lo, hi)
    sorted = sort!([X[i, v] for i in rows])
    a, b = _gp_box_ranks(length(sorted), level)
    return (sorted[a], sorted[b], lo, hi)
end

_link_name_of(model) = model isa ProbitModelConfig ? "probit" :
    model isa LogitModelConfig ? "logit" : string(nameof(typeof(model)))

function _gp_matrix(name::AbstractString, X::AbstractMatrix, p::Int)
    size(X, 2) == p || throw(
        ArgumentError(
            "$name must have the $p predictor columns of the fit, got $(size(X, 2))"
        )
    )
    out = Matrix{Float64}(undef, size(X))
    for j in axes(X, 2), i in axes(X, 1)
        x = X[i, j]
        (x isa Real && !(x isa Bool) && isfinite(x)) || throw(
            ArgumentError(
                "$name must hold finite real numbers, got $(repr(x)) at ($i, $j)"
            )
        )
        out[i, j] = Float64(x)
    end
    return out
end

# Add one tree's contribution to `pred` for every new row: its leaf value for
# a row inside the range of its leaf's training rows, a joint Gaussian-process
# draw for the exterior rows of each leaf. Leaves are visited in increasing
# node id, and within a leaf the rows in increasing order, so the variates
# are taken from `rng` in a fixed order.
function _gp_tree!(
        pred::Vector{Float64}, rng::AbstractRNG, tree::Tree, train_bins, test_bins,
        Xtr::Matrix{Float64}, Xte::Matrix{Float64}, ystar::Vector{Float64},
        fit_tr::Vector{Float64}, own::Vector{Float64}, tau::Float64, theta::Float64,
        noise::Float64, leaf_cap::Int, level::Rational{Int} = 1 // 1
    )
    n, p = size(Xtr)
    train_leaf = [leaf_node(tree, train_bins, i) for i in 1:n]
    test_leaf = [leaf_node(tree, test_bins, i) for i in axes(Xte, 1)]
    for leaf in sort!(unique(test_leaf))
        mu = Float64(tree.value[leaf])
        rows_te = findall(==(leaf), test_leaf)
        rows_tr = findall(==(leaf), train_leaf)
        if isempty(rows_tr)
            # No training row to define a range or a process: the leaf value.
            for i in rows_te
                pred[i] += mu
            end
            continue
        end
        box = [_gp_box(Xtr, rows_tr, v, level) for v in 1:p]
        lo = [b[1] for b in box]
        hi = [b[2] for b in box]
        exterior = Int[]
        for i in rows_te
            outside = any(Xte[i, v] < lo[v] || Xte[i, v] > hi[v] for v in 1:p)
            outside ? push!(exterior, i) : (pred[i] += mu)
        end
        isempty(exterior) && continue
        path = _gp_path_variables(tree, leaf)
        active = [
            v for v in path
                if any(Xte[i, v] < lo[v] || Xte[i, v] > hi[v] for i in exterior)
        ]
        # The width of the box, or the range of the leaf when it is zero
        # (the same for the range box).
        delta = [hi[v] - lo[v] > 0 ? hi[v] - lo[v] : box[v][4] - box[v][3] for v in active]
        sample = length(rows_tr) > leaf_cap ? _gp_subsample(rng, rows_tr, leaf_cap) : rows_tr
        # Partial residuals of the leaf's training rows: y* minus the other
        # trees' fit.
        r = [ystar[i] - (fit_tr[i] - mu) for i in sample]
        mean, cov = _gp_conditional(
            view(Xtr, sample, :), r, view(Xte, exterior, :), mu,
            active, delta, tau, theta, noise
        )
        F = eigen(Symmetric(cov))
        z = randn(rng, length(exterior))
        root = F.vectors * (sqrt.(max.(F.values, 0.0)) .* z)
        for (k, i) in enumerate(exterior)
            pred[i] += mean[k] + root[k]
        end
    end
    return pred
end

# The predictors split on along the path from the root to `leaf`, each once,
# in increasing order.
function _gp_path_variables(tree::Tree, leaf::Integer)
    variables = Int[]
    node = Int(leaf)
    while node != ROOT_NODE
        node = Int(tree.parent[node])
        push!(variables, Int(tree.variable[node]))
    end
    return sort!(unique!(variables))
end

# `k` of the rows `rows`, uniformly without replacement (a partial
# Fisher-Yates shuffle), returned in increasing order.
function _gp_subsample(rng::AbstractRNG, rows::Vector{Int}, k::Int)
    pool = copy(rows)
    for j in 1:k
        swap = rand(rng, j:length(pool))
        pool[j], pool[swap] = pool[swap], pool[j]
    end
    return sort!(pool[1:k])
end

# The kernel of equation 11 between two rows over the active variables; a
# variable whose range in the leaf is zero separates every pair of distinct
# values completely (the limit of the kernel as the range shrinks).
function _gp_kernel(
        a::AbstractVector, b::AbstractVector, active::Vector{Int},
        delta::Vector{Float64}, tau::Float64, theta::Float64
    )
    total = 0.0
    for (k, v) in enumerate(active)
        diff = a[v] - b[v]
        if delta[k] > 0
            total += diff * diff / (2 * delta[k]^2)
        elseif diff != 0
            return 0.0
        end
    end
    return tau * exp(-theta * total)
end

# Equation 12: the mean and covariance of the exterior rows' residuals given
# the training residuals `r` of the leaf, prior mean `mu`; `noise` is the
# variance added to the training block, one value or one per training row.
function _gp_conditional(
        Xtr::AbstractMatrix, r::Vector{Float64}, Xte::AbstractMatrix,
        mu::Float64, active::Vector{Int}, delta::Vector{Float64}, tau::Float64, theta::Float64,
        noise::Union{Float64, Vector{Float64}}
    )
    ntr, nte = size(Xtr, 1), size(Xte, 1)
    Ktt = [
        _gp_kernel(view(Xtr, i, :), view(Xtr, j, :), active, delta, tau, theta)
            for i in 1:ntr, j in 1:ntr
    ]
    for i in 1:ntr
        Ktt[i, i] += noise isa Float64 ? noise : noise[i]
    end
    Kst = [
        _gp_kernel(view(Xte, i, :), view(Xtr, j, :), active, delta, tau, theta)
            for i in 1:nte, j in 1:ntr
    ]
    Kss = [
        _gp_kernel(view(Xte, i, :), view(Xte, j, :), active, delta, tau, theta)
            for i in 1:nte, j in 1:nte
    ]
    F = cholesky(Symmetric(Ktt); check = false)
    issuccess(F) || throw(
        NumericalStateError(
            "the training covariance of a leaf is not positive definite in predict_gp"
        )
    )
    mean = mu .+ Kst * (F \ (r .- mu))
    cov = Kss .- Kst * (F \ Matrix(Kst'))
    return mean, (cov .+ cov') ./ 2
end

"""
    cate_gp(fit::BCFFit, Xtrain, Xnew; propensity_train = nothing, propensity = nothing,
            theta = 0.1, tau = nothing, max_leaf_train = 100, hypercube = :quantile,
            hypercube_level = nothing, rng = Random.default_rng()) -> Matrix{Float64}

Draws of the conditional average treatment effect at the rows of `Xnew` with
the treatment forest extrapolated by local Gaussian processes, XBCF-GP (Wang,
He and Hahn 2024, section 4.2): the extrapolated counterpart of
[`cate`](@ref), `nrows × ndraws`, one column per draw (chain by chain), in
units of the response per unit of treatment.

In every draw and every treatment tree, a leaf's **overlap box** is the
intersection of the boxes of its treated and of its control training rows,
each the quantile box of [`predict_gp`](@ref) (`hypercube = :quantile`, the
default: on every predictor the order statistics of ranks `t + 1` and
`n - t` of the arm's `n` values, `t = floor((1 - level) n / 2)`,
`level = hypercube_level`, default `0.95`; `hypercube = :range` uses each
arm's range). A new row inside the overlap box takes the leaf value, as in
`cate`. The rows outside it (on any predictor) take a joint draw from a
Gaussian process with mean the leaf value, fitted to the leaf's training
rows inside the overlap box (at most `max_leaf_train`, drawn uniformly
without replacement), with the kernel
`tau * exp(-theta * sum((x_v - x'_v)^2 / (2 delta_v^2)))` of `predict_gp`
over the predictors on the leaf's path on which some such row lies outside
the box (`delta_v` the width of the box, or the leaf's range when the width
is zero). Its data are the partial residuals of the tree divided by the
coding of their arm, `(y* - mu(x)) / b_z - tau_0 - (the other treatment
trees)`, with noise variance `sigma_z² / (L b_z²)`, `L` the number of trees
of both forests (`b_0 = 0`, `b_1 = 1` without adaptive coding, when the
control rows carry no information and are left out). A leaf with **no
overlap** (an arm absent from it, or the two boxes disjoint on some
predictor) is wholly outside the overlap region: every new row of the leaf
is drawn from the prior of the process, centred at the leaf value, with
every predictor on the leaf's path active (with none, one common draw for
the leaf). The draws use `rng`.

The defaults are the paper's: `theta = 0.1` and `tau = sigma²/L_tau` on the
transformed scale, `sigma²` the posterior mean noise variance and `L_tau`
the number of treatment trees (a fit with `arm_variances` has two noise
variances, and `tau` must then be given). With adaptive coding `tau` is in
units of `tau~`, which, like `b_0` and `b_1`, is identified only up to scale
(see [`bcf`](@ref)): the draws of `cate_gp` depend on that scale, which the
sampler explores. Fit the model with `min_arm_n`
(XBCF-GP's `Nmin`, see [`bcf`](@ref)) so that the treatment trees keep both
arms in every leaf.

This is the paper's predictive rule for extrapolation, not a posterior of
the BCF model. `Xtrain` must be the training covariates of the treatment
forest (the fit's `x_moderate`, or `X`), checked against the grid codes the
fit stores, and `Xnew` the same covariates for the new rows; with the
propensity in the treatment forest (`include_pi = :moderate` or `:both`)
`propensity_train` and `propensity` are their propensities.

Only a Gaussian fit with one binary (0/1) treatment vector, without
observation weights, random effects or a variance forest, on numeric
covariates, is supported; anything else raises `NotImplementedError` or
`ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1); z = Float64.(vec(X) .> 0.3);

julia> z[1:3:30] .= 1.0; z[71:3:100] .= 0.0;   # treated mostly on the right

julia> y = vec(X) .+ (1 .+ vec(X)) .* z;

julia> fit = bcf(X, z, y; propensity = nothing, ntrees_mu = 10, ntrees_tau = 5,
           nsave = 20, nburn = 20, seed = 1, min_arm_n = 5);

julia> draws = cate_gp(fit, X, [0.5; 1.4;;]; rng = Xoshiro(1));

julia> size(draws), all(isfinite, draws)
((2, 20), true)

julia> draws == cate_gp(fit, X, [0.5; 1.4;;]; rng = Xoshiro(1))
true
```
"""
function cate_gp(
        fit::BCFFit, Xtrain::AbstractMatrix, Xnew::AbstractMatrix;
        propensity_train = nothing, propensity = nothing, theta = 0.1, tau = nothing,
        max_leaf_train = 100, hypercube = :quantile, hypercube_level = nothing,
        rng::AbstractRNG = default_rng()
    )
    fit.outcome === :gaussian || throw(
        NotImplementedError(
            "cate_gp",
            "a $(fit.outcome) bcf fit", "a Gaussian bcf fit"
        )
    )
    fit.treatment_columns == 0 || throw(
        NotImplementedError(
            "cate_gp",
            "a fit with a treatment matrix", "one binary treatment vector"
        )
    )
    z = fit.treatment
    bad = findfirst(t -> !(t == 0.0 || t == 1.0), z)
    bad === nothing || throw(
        NotImplementedError(
            "cate_gp",
            "a fit with a non-binary treatment (Z[$bad] = $(z[bad]))",
            "a binary (0/1) treatment, whose arms define the overlap"
        )
    )
    isempty(fit.weights) || throw(
        NotImplementedError(
            "cate_gp",
            "a fit with observation weights", "a fit without weights"
        )
    )
    fit.rfx_effects === nothing || throw(
        NotImplementedError(
            "cate_gp",
            "a fit with random effects", "a fit without groups"
        )
    )
    fit.variance_trees === nothing || throw(
        NotImplementedError(
            "cate_gp",
            "a fit with a variance forest", "a fit with ntrees_variance = 0"
        )
    )
    for data in (fit.mu_data, fit.tau_data)
        _is_plain(data.preprocessing) || throw(
            NotImplementedError(
                "cate_gp",
                "a fit whose covariates were encoded (categorical columns or missing values)",
                "a fit on numeric matrices"
            )
        )
    end
    theta_value = _check_positive("theta", theta)
    leaf_cap = _check_integer("max_leaf_train", max_leaf_train; min = 1)
    level = _gp_level(hypercube, hypercube_level, :quantile)
    n, p = size(fit.tau_data.bins)
    _bcf_check_propensity(
        fit.propensity_in_tau, propensity_train,
        "the treatment forest of this fit (propensity_train)"
    )
    _bcf_check_propensity(
        fit.propensity_in_tau, propensity,
        "the treatment forest of this fit"
    )
    with_pi(X, pi, name) = fit.propensity_in_tau ?
        hcat(Matrix{Float64}(X), _bcf_vector(name, pi, size(X, 1))) : X
    Xtr = _gp_matrix("Xtrain", with_pi(Xtrain, propensity_train, "propensity_train"), p)
    size(Xtr, 1) == n || throw(
        ArgumentError(
            "Xtrain must be the $n training rows of the fit, got $(size(Xtr, 1)) rows"
        )
    )
    bin_predictors(fit.tau_data, Xtr) == fit.tau_data.bins || throw(
        ArgumentError(
            "Xtrain is not the training data of the treatment forest: its grid codes differ"
        )
    )
    Xte = _gp_matrix("Xnew", with_pi(Xnew, propensity, "propensity"), p)
    test_bins = bin_predictors(fit.tau_data, Xte)
    scale = _bcf_scale(fit)
    ntau = length(first(fit.tau_trees))
    L = length(first(fit.mu_trees)) + ntau
    tau_value = if tau === nothing
        fit.arm_variances && throw(
            ArgumentError(
                "a fit with arm_variances has a noise " *
                    "variance per arm, and the default tau = sigma^2 / L_tau names one: give tau"
            )
        )
        sum(abs2, fit.sigma ./ scale) / length(fit.sigma) / ntau
    else
        _check_positive("tau", tau)
    end
    treated = Bool[t == 1.0 for t in z]
    ystar = Float64.(fit.mu_data.y)
    total = length(fit.mu_trees)
    m = size(Xte, 1)
    out = Matrix{Float64}(undef, m, total)
    mu_fit = zeros(n)
    forest = zeros(n)
    resid = zeros(n)
    noise = zeros(n)
    pred = zeros(m)
    for d in 1:total
        b0, b1 = _bcf_coding(fit, d)
        tau0 = _bcf_tau0(fit, d)
        s0 = (fit.sigma[d] / scale)^2
        s1 = fit.arm_variances ? (fit.sigma1[d] / scale)^2 : s0
        fill!(forest, 0.0)
        for i in 1:n
            mu_fit[i] = _bcf_mu(fit, d, fit.mu_data.bins, i)
        end
        for (tree, beta) in zip(fit.tau_trees[d], fit.tau_coefficients[d]), i in 1:n
            forest[i] += beta[leaf_node(tree, fit.tau_data.bins, i)]
        end
        fill!(pred, 0.0)
        for (tree, beta) in zip(fit.tau_trees[d], fit.tau_coefficients[d])
            # The partial residuals of this tree on the scale of its leaves and
            # their noise variances.
            for i in 1:n
                b = treated[i] ? b1 : b0
                if b == 0
                    resid[i] = 0.0
                    noise[i] = Inf
                else
                    own = beta[leaf_node(tree, fit.tau_data.bins, i)]
                    resid[i] = (ystar[i] - mu_fit[i]) / b - tau0 - (forest[i] - own)
                    noise[i] = (treated[i] ? s1 : s0) / (L * b * b)
                end
            end
            _gp_overlap_tree!(
                pred, rng, tree, beta, fit.tau_data.bins, test_bins, Xtr, Xte,
                treated, resid, noise, tau_value, theta_value, leaf_cap, level
            )
        end
        for i in 1:m
            out[i, d] = scale * ((b1 - b0) * (tau0 + pred[i]))
        end
    end
    return out
end

# The overlap box of a leaf (`cate_gp`): per predictor, the larger of the
# two arms' lower ends and the smaller of their upper ends; `nothing` when
# an arm has no row in the leaf or the boxes are disjoint on some predictor.
function _gp_overlap_box(
        X::Matrix{Float64}, rows_treated::Vector{Int},
        rows_control::Vector{Int}, level::Rational{Int}
    )
    (isempty(rows_treated) || isempty(rows_control)) && return nothing
    p = size(X, 2)
    lo = Vector{Float64}(undef, p)
    hi = Vector{Float64}(undef, p)
    for v in 1:p
        t = _gp_box(X, rows_treated, v, level)
        c = _gp_box(X, rows_control, v, level)
        lo[v] = max(t[1], c[1])
        hi[v] = min(t[2], c[2])
        lo[v] > hi[v] && return nothing
    end
    return (lo, hi)
end

# The plan for the new rows of one leaf of one treatment tree (`cate_gp`):
# the rows extrapolated, the active predictors, their length scales and the
# training rows of the process (before any subsample); `nothing` when every
# row takes the leaf value.
function _gp_overlap_leaf(
        tree::Tree, leaf::Integer, Xtr::Matrix{Float64},
        Xte::Matrix{Float64}, rows_tr::Vector{Int}, rows_te::Vector{Int},
        treated::Vector{Bool}, noise::Vector{Float64}, level::Rational{Int}
    )
    p = size(Xtr, 2)
    range_of(v) = maximum(Xtr[i, v] for i in rows_tr) - minimum(Xtr[i, v] for i in rows_tr)
    box = _gp_overlap_box(
        Xtr, filter(i -> treated[i], rows_tr),
        filter(i -> !treated[i], rows_tr), level
    )
    path = _gp_path_variables(tree, leaf)
    if box === nothing
        # No overlap: the whole leaf is outside the overlap region; every
        # predictor on its path is active and nothing is conditioned on.
        return (
            exterior = copy(rows_te), active = path,
            delta = Float64[range_of(v) for v in path], train = Int[],
        )
    end
    lo, hi = box
    outside(x, v) = x < lo[v] || x > hi[v]
    exterior = [i for i in rows_te if any(v -> outside(Xte[i, v], v), 1:p)]
    isempty(exterior) && return nothing
    active = [v for v in path if any(i -> outside(Xte[i, v], v), exterior)]
    delta = Float64[hi[v] - lo[v] > 0 ? hi[v] - lo[v] : range_of(v) for v in active]
    train = [
        i for i in rows_tr
            if isfinite(noise[i]) && !any(v -> outside(Xtr[i, v], v), 1:p)
    ]
    return (; exterior, active, delta, train)
end

# Add one treatment tree's contribution (`beta` the coefficient of every
# node) to `pred` for every new row; leaves in increasing node id and rows in
# increasing order, so the variates are taken from `rng` in a fixed order.
function _gp_overlap_tree!(
        pred::Vector{Float64}, rng::AbstractRNG, tree::Tree,
        beta::Vector{Float64}, train_bins, test_bins, Xtr::Matrix{Float64},
        Xte::Matrix{Float64}, treated::Vector{Bool}, resid::Vector{Float64},
        noise::Vector{Float64}, tau::Float64, theta::Float64, leaf_cap::Int,
        level::Rational{Int}
    )
    n = size(Xtr, 1)
    train_leaf = [leaf_node(tree, train_bins, i) for i in 1:n]
    test_leaf = [leaf_node(tree, test_bins, i) for i in axes(Xte, 1)]
    for leaf in sort!(unique(test_leaf))
        mu = beta[leaf]
        rows_te = findall(==(leaf), test_leaf)
        rows_tr = findall(==(leaf), train_leaf)
        plan = isempty(rows_tr) ? nothing :
            _gp_overlap_leaf(tree, leaf, Xtr, Xte, rows_tr, rows_te, treated, noise, level)
        if plan === nothing
            for i in rows_te
                pred[i] += mu
            end
            continue
        end
        exterior = plan.exterior
        for i in rows_te
            i in exterior || (pred[i] += mu)
        end
        train = length(plan.train) > leaf_cap ? _gp_subsample(rng, plan.train, leaf_cap) :
            plan.train
        mean, cov = _gp_overlap_conditional(
            Xtr, Xte, train, exterior, resid, noise, mu,
            plan.active, plan.delta, tau, theta
        )
        F = eigen(Symmetric(cov))
        zdraw = randn(rng, length(exterior))
        root = F.vectors * (sqrt.(max.(F.values, 0.0)) .* zdraw)
        for (k, i) in enumerate(exterior)
            pred[i] += mean[k] + root[k]
        end
    end
    return pred
end

# The conditional of the exterior rows given the training rows `train` of
# the process: equation 12 with one noise variance per row, or the prior
# (mean `mu`) when there are none.
function _gp_overlap_conditional(
        Xtr::Matrix{Float64}, Xte::Matrix{Float64},
        train::Vector{Int}, exterior::Vector{Int}, resid::Vector{Float64},
        noise::Vector{Float64}, mu::Float64, active::Vector{Int}, delta::Vector{Float64},
        tau::Float64, theta::Float64
    )
    if isempty(train)
        Kss = [
            _gp_kernel(view(Xte, i, :), view(Xte, j, :), active, delta, tau, theta)
                for i in exterior, j in exterior
        ]
        return fill(mu, length(exterior)), Kss
    end
    return _gp_conditional(
        view(Xtr, train, :), resid[train], view(Xte, exterior, :), mu,
        active, delta, tau, theta, noise[train]
    )
end
