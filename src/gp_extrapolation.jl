# Local Gaussian-process extrapolation of a BART fit (backlog gap 22).
#
# Written for this package from Wang, He and Hahn (2024), "Local Gaussian
# process extrapolation for BART models with applications to causal
# inference", J. Comput. Graph. Statist. 33(2), 724-735 (arXiv:2204.10963),
# sections 2.2 (equation 4, the partial residual), 3.1, 3.2 (equations 10 to
# 12) and 3.3 (Algorithms 1 and 2); equation numbers of the arXiv version. XBART's source was not consulted. Provenance
# and every reading of the paper: lab/wiki/provenance/xbart-gfr-options.md.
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

using LinearAlgebra: Symmetric, cholesky, eigen, issuccess

"""
    predict_gp(fit::BARTFit, Xtrain, Xnew; theta = 0.1, tau = nothing,
               max_leaf_train = 100, draws = false, rng = Random.default_rng())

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
```
"""
function predict_gp(fit::BARTFit, Xtrain::AbstractMatrix, Xnew::AbstractMatrix;
    theta = 0.1, tau = nothing, max_leaf_train = 100, draws::Bool = false,
    rng::AbstractRNG = default_rng())
    fit.model isa GaussianModelConfig || throw(NotImplementedError("predict_gp",
        "a $(_link_name_of(fit.model)) fit", "a Gaussian fit"))
    fit.weights === nothing || throw(NotImplementedError("predict_gp",
        "a fit with observation weights", "a fit without weights"))
    fit.offset === nothing || throw(NotImplementedError("predict_gp",
        "a fit with per-row offsets", "a fit without offsets"))
    _is_plain(fit.data.preprocessing) || throw(NotImplementedError("predict_gp",
        "a fit whose predictors were encoded (categorical columns or missing values)",
        "a fit on a numeric matrix"))
    :trees in fit.retain || throw(ArgumentError(
        "predict_gp needs the retained trees: refit with retain including :trees"))
    theta_value = _check_positive("theta", theta)
    leaf_cap = _check_integer("max_leaf_train", max_leaf_train; min = 1)
    data = fit.data
    n, p = size(data.bins)
    Xtr = _gp_matrix("Xtrain", Xtrain, p)
    size(Xtr, 1) == n || throw(ArgumentError(
        "Xtrain must be the $n training rows of the fit, got $(size(Xtr, 1)) rows"))
    bin_predictors(data, Xtr) == data.bins || throw(ArgumentError(
        "Xtrain is not the training data of the fit: its grid codes differ"))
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
    out = Array{Float64,3}(undef, nsave, nchains, m)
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
            _gp_tree!(pred, rng, tree, data.bins, test_bins, Xtr, Xte, ystar, fit_tr, own,
                tau_value, theta_value, noise, leaf_cap)
        end
        for i in 1:m
            out[d, c, i] = Float64(mean_to_original(transform, pred[i]))
        end
    end
    draws && return out
    return vec(sum(out; dims = (1, 2))) ./ (nsave * nchains)
end

_link_name_of(model) = model isa ProbitModelConfig ? "probit" :
                       model isa LogitModelConfig ? "logit" : string(nameof(typeof(model)))

function _gp_matrix(name::AbstractString, X::AbstractMatrix, p::Int)
    size(X, 2) == p || throw(ArgumentError(
        "$name must have the $p predictor columns of the fit, got $(size(X, 2))"))
    out = Matrix{Float64}(undef, size(X))
    for j in axes(X, 2), i in axes(X, 1)
        x = X[i, j]
        (x isa Real && !(x isa Bool) && isfinite(x)) || throw(ArgumentError(
            "$name must hold finite real numbers, got $(repr(x)) at ($i, $j)"))
        out[i, j] = Float64(x)
    end
    return out
end

# Add one tree's contribution to `pred` for every new row: its leaf value for
# a row inside the range of its leaf's training rows, a joint Gaussian-process
# draw for the exterior rows of each leaf. Leaves are visited in increasing
# node id, and within a leaf the rows in increasing order, so the variates
# are taken from `rng` in a fixed order.
function _gp_tree!(pred::Vector{Float64}, rng::AbstractRNG, tree::Tree, train_bins, test_bins,
    Xtr::Matrix{Float64}, Xte::Matrix{Float64}, ystar::Vector{Float64},
    fit_tr::Vector{Float64}, own::Vector{Float64}, tau::Float64, theta::Float64,
    noise::Float64, leaf_cap::Int)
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
        lo = [minimum(Xtr[i, v] for i in rows_tr) for v in 1:p]
        hi = [maximum(Xtr[i, v] for i in rows_tr) for v in 1:p]
        exterior = Int[]
        for i in rows_te
            outside = any(Xte[i, v] < lo[v] || Xte[i, v] > hi[v] for v in 1:p)
            outside ? push!(exterior, i) : (pred[i] += mu)
        end
        isempty(exterior) && continue
        path = _gp_path_variables(tree, leaf)
        active = [v for v in path
                  if any(Xte[i, v] < lo[v] || Xte[i, v] > hi[v] for i in exterior)]
        delta = [hi[v] - lo[v] for v in active]
        sample = length(rows_tr) > leaf_cap ? _gp_subsample(rng, rows_tr, leaf_cap) : rows_tr
        # Partial residuals of the leaf's training rows: y* minus the other
        # trees' fit.
        r = [ystar[i] - (fit_tr[i] - mu) for i in sample]
        mean, cov = _gp_conditional(view(Xtr, sample, :), r, view(Xte, exterior, :), mu,
            active, delta, tau, theta, noise)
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
function _gp_kernel(a::AbstractVector, b::AbstractVector, active::Vector{Int},
    delta::Vector{Float64}, tau::Float64, theta::Float64)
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
# the training residuals `r` of the leaf, prior mean `mu`.
function _gp_conditional(Xtr::AbstractMatrix, r::Vector{Float64}, Xte::AbstractMatrix,
    mu::Float64, active::Vector{Int}, delta::Vector{Float64}, tau::Float64, theta::Float64,
    noise::Float64)
    ntr, nte = size(Xtr, 1), size(Xte, 1)
    Ktt = [_gp_kernel(view(Xtr, i, :), view(Xtr, j, :), active, delta, tau, theta)
           for i in 1:ntr, j in 1:ntr]
    for i in 1:ntr
        Ktt[i, i] += noise
    end
    Kst = [_gp_kernel(view(Xte, i, :), view(Xtr, j, :), active, delta, tau, theta)
           for i in 1:nte, j in 1:ntr]
    Kss = [_gp_kernel(view(Xte, i, :), view(Xte, j, :), active, delta, tau, theta)
           for i in 1:nte, j in 1:nte]
    F = cholesky(Symmetric(Ktt); check = false)
    issuccess(F) || throw(NumericalStateError(
        "the training covariance of a leaf is not positive definite in predict_gp"))
    mean = mu .+ Kst * (F \ (r .- mu))
    cov = Kss .- Kst * (F \ Matrix(Kst'))
    return mean, (cov .+ cov') ./ 2
end
