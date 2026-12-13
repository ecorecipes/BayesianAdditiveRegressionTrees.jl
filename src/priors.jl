# Prior calibration for the Gaussian model: the leaf scale, the scale `lambda`
# of the noise-variance prior, the consistency check deferred from M0 and the
# constructor of a fully realized `GaussianModelConfig`.
#
# Written from the review's AGENTS.md, section "Model,
# transformation and prior calibration". All quantities are on the
# transformed response scale unless a name says otherwise.

"""
    leaf_scale(k, ntrees) -> Float64

Return the prior standard deviation of one leaf value on the transformed
response scale, `τ = 0.5 / (k * sqrt(ntrees))`. Each leaf has the prior
`μ ~ N(0, τ²)`, so at a fixed point the sum of `ntrees` leaves has prior
standard deviation `0.5 / k`: with `k = 2`, about 95% of the prior mass of the
mean function lies inside the transformed training range `[-0.5, 0.5]`.

The value is a standard deviation, not a variance; the leaf variance is
`leaf_scale(k, ntrees)^2 = 0.25 / (k^2 * ntrees)`. `k` must be positive and
`ntrees` an integer of at least 1.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> leaf_scale(2.0, 100)
0.025

julia> leaf_scale(2.0, 0)
ERROR: ArgumentError: ntrees must be an integer >= 1, got 0
[...]
```
"""
function leaf_scale(k, ntrees)
    k_checked = _check_positive("k", k)
    ntrees_checked = _check_integer("ntrees", ntrees; min = 1)
    tau = 0.5 / (k_checked * sqrt(ntrees_checked))
    # Same guard as `GaussianModelConfig`: an underflowing scale is a
    # degenerate prior, not the model that was asked for.
    (isfinite(tau) && tau * tau > 0) || throw(
        ArgumentError(
            "k and ntrees must give a positive finite leaf variance 0.25 / (k^2 * ntrees), " *
                "got k = $(repr(k)), ntrees = $(repr(ntrees))"
        )
    )
    return tau
end

# ─── Chi-squared distribution ───────────────────────────────────────────────
# A chi-squared variable with `nu` degrees of freedom is Gamma(shape = nu/2,
# scale = 2), so its distribution function is the regularized lower incomplete
# gamma function P(nu/2, x/2). SpecialFunctions.jl supplies P (`gamma_inc`)
# and its inverse (`gamma_inc_inv`) as separate routines, which is what makes
# the check in `_chisq_quantile` meaningful.

# (lower, upper) tail probabilities of a chi-squared variable at `x`.
_chisq_tails(nu::Float64, x::Float64) = gamma_inc(nu / 2, x / 2)

# The `p`-quantile, with `upper = 1 - p` passed separately so that neither
# tail loses precision. AGENTS.md asks for the direction of the quantile to be
# validated by an independent distribution-function check: the forward
# function must return the probabilities the inverse was asked for.
function _chisq_quantile(nu::Float64, p::Float64, upper::Float64)
    x = 2 * gamma_inc_inv(nu / 2, p, upper)
    (isfinite(x) && x > 0) || return x  # the caller reports the inputs
    lower_back, upper_back = _chisq_tails(nu, x)
    # Measured error of the inverse is below 1e-14 relative to the smaller
    # tail (test/test_priors.jl); 1e-9 separates rounding from a wrong tail,
    # which would be off by |p - upper|, or from a failed iteration.
    tolerance = 1.0e-9 * min(p, upper)
    (abs(lower_back - p) <= tolerance || abs(upper_back - upper) <= tolerance) || error(
        "chi-squared quantile failed its distribution-function check: nu = $nu, " *
            "p = $p, quantile = $x, P(X <= quantile) = $lower_back"
    )
    return x
end

"""
    calibrate_lambda(sigest_transformed, nu, calibration_q) -> Float64

Return the scale `λ` of the noise-variance prior
`v ~ InverseGamma(ν/2, νλ/2)` (density proportional to
`v^(-ν/2 - 1) * exp(-νλ / (2v))`) for which the prior probability that the
noise standard deviation `sqrt(v)` is below `sigest_transformed` equals
`calibration_q`:

```math
\\lambda = \\frac{\\mathrm{sigest}^2}{\\nu}\\, F^{-1}_{\\chi^2_\\nu}(1 - q).
```

The quantile is taken at `1 - q`, not at `q`: under the prior `νλ / v` is
chi-squared with `ν` degrees of freedom, and a small `v` is a large `νλ / v`.
`sigest_transformed` is on the transformed response scale; divide an estimate
in original units by the response scale first
([`sigma_to_transformed`](@ref)). All three arguments must be positive and
`calibration_q` strictly inside `(0, 1)`. Hyperparameters for which the
quantile underflows to zero raise an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> lambda = calibrate_lambda(0.25, 3.0, 0.9);

julia> round(lambda; sigdigits = 6)
0.0121745

julia> calibrate_lambda(0.25, 3.0, 1.0)
ERROR: ArgumentError: calibration_q must satisfy 0 < calibration_q < 1, got 1.0
[...]
```
"""
function calibrate_lambda(sigest_transformed, nu, calibration_q)
    sigest = _check_positive("sigest_transformed", sigest_transformed)
    nu_checked = _check_positive("nu", nu)
    q = _check_open_unit("calibration_q", calibration_q)
    quantile = _chisq_quantile(nu_checked, 1 - q, q)
    lambda = sigest * sigest * quantile / nu_checked
    (isfinite(lambda) && lambda > 0) || throw(
        ArgumentError(
            "sigest_transformed, nu and calibration_q must give a positive finite lambda, got " *
                "lambda = $lambda from sigest_transformed = $(repr(sigest_transformed)), " *
                "nu = $(repr(nu)), calibration_q = $(repr(calibration_q))"
        )
    )
    return lambda
end

"""
    check_calibration(config::GaussianModelConfig; rtol = 1e-10) -> GaussianModelConfig

Verify that `config.lambda` is the value [`calibrate_lambda`](@ref) gives for
`config.sigest_transformed`, `config.nu` and `config.calibration_q`, to
relative tolerance `rtol`, and return `config`. An inconsistent configuration
raises an `ArgumentError` that states the stored and the expected value.

[`GaussianModelConfig`](@ref) stores `lambda` as supplied, so a configuration
built by hand can describe a noise prior that its own calibration inputs do
not produce. A configuration built by [`gaussian_model_config`](@ref) always
passes.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> config = GaussianModelConfig(; response_offset = 0.0, response_scale = 1.0,
           sigest_transformed = 0.25, lambda = calibrate_lambda(0.25, 3.0, 0.9),
           cutpoints_sha256 = "0"^64, features_sha256 = "f"^64);

julia> check_calibration(config) === config
true

julia> inconsistent = GaussianModelConfig(; response_offset = 0.0, response_scale = 1.0,
           sigest_transformed = 0.25, lambda = 0.5,
           cutpoints_sha256 = "0"^64, features_sha256 = "f"^64);

julia> check_calibration(inconsistent)
ERROR: ArgumentError: lambda = 0.5 is not consistent with sigest_transformed = 0.25, nu = 3.0, calibration_q = 0.9, which give lambda = 0.012174466128232983 (rtol = 1.0e-10)
[...]
```
"""
function check_calibration(config::GaussianModelConfig; rtol = 1.0e-10)
    rtol_checked = _check_nonnegative("rtol", rtol)
    expected = calibrate_lambda(config.sigest_transformed, config.nu, config.calibration_q)
    abs(config.lambda - expected) <= rtol_checked * max(abs(config.lambda), abs(expected)) ||
        throw(
        ArgumentError(
            "lambda = $(config.lambda) is not consistent with sigest_transformed = " *
                "$(config.sigest_transformed), nu = $(config.nu), calibration_q = " *
                "$(config.calibration_q), which give lambda = $expected (rtol = $rtol_checked)"
        )
    )
    return config
end

# Keywords of `GaussianModelConfig` that `gaussian_model_config` realizes
# itself; a caller who passes one is asking for an inconsistent record.
const _REALIZED_CONFIG_KEYWORDS = (
    :response_offset, :response_scale, :response_transform,
    :lambda, :cutpoints, :cutpoints_sha256, :features_sha256, :missing_predictors,
    :categorical_predictors,
)

"""
    gaussian_model_config(data::BARTData; sigest = nothing, sigest_transformed = nothing,
                          ntrees = 200, k = 2.0, nu = 3.0, calibration_q = 0.9,
                          kwargs...) -> GaussianModelConfig

Build the fully realized [`GaussianModelConfig`](@ref) of a model on `data`:
the response transform and the cutpoint and feature digests are taken from
`data`, and `lambda` is computed by [`calibrate_lambda`](@ref), so the result
passes [`check_calibration`](@ref).

The noise scale used for calibration must be supplied, as exactly one of
`sigest` (in the original units of the response; it is divided by the
response scale) or `sigest_transformed`. No estimate is derived from the
data. `split_prior` (default [`UniformSplitPrior`](@ref)) is realized for
the number of predictors of `data`. Further keywords (`alpha`, `beta`,
`min_leaf_n`, `max_depth`, `model_id`, `weights`, `weights_sha256`) are
passed to `GaussianModelConfig`.

When `data` carries a caller-supplied response transform, the default `k`
would silently assume a response range of one unit, so `k` must then be
passed explicitly.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> config = gaussian_model_config(data; sigest = 1.0);

julia> config.response_offset, config.response_scale, config.sigest_transformed
(3.0, 4.0, 0.25)

julia> config.lambda == calibrate_lambda(0.25, 3.0, 0.9)
true

julia> config.cutpoints_sha256 == data.cutpoints_sha256
true
```
"""
function gaussian_model_config(
        data::BARTData;
        sigest = nothing, sigest_transformed = nothing,
        ntrees = 200, k = nothing, nu = 3.0, calibration_q = 0.9,
        split_prior = UniformSplitPrior(), kwargs...
    )
    _refuse_dart_omega(kwargs, "gaussian_model_config")
    for key in keys(kwargs)
        key in _REALIZED_CONFIG_KEYWORDS && throw(
            ArgumentError(
                "$key is realized from the data and the calibration and cannot be passed to " *
                    "gaussian_model_config, got $key = $(repr(kwargs[key]))"
            )
        )
    end
    transform = data.transform
    scale = Float64(transform.scale)
    sigest_star = if sigest === nothing && sigest_transformed === nothing
        throw(
            ArgumentError(
                "a positive noise scale must be supplied as sigest (original units) or " *
                    "sigest_transformed, got neither"
            )
        )
    elseif sigest !== nothing && sigest_transformed !== nothing
        throw(
            ArgumentError(
                "supply exactly one of sigest and sigest_transformed, got sigest = " *
                    "$(repr(sigest)) and sigest_transformed = $(repr(sigest_transformed))"
            )
        )
    elseif sigest !== nothing
        # AGENTS.md: a supplied `sigest` in original units is divided by s_y.
        _check_positive("sigest", sigest) / scale
    else
        _check_positive("sigest_transformed", sigest_transformed)
    end
    (isfinite(sigest_star) && sigest_star > 0) || throw(
        ArgumentError(
            "sigest divided by the response scale $scale must be positive and finite, got " *
                "$sigest_star from sigest = $(repr(sigest))"
        )
    )
    k_checked = if k === nothing
        # AGENTS.md: an explicit affine transform is allowed only with
        # explicitly corresponding priors.
        transform.kind === :supplied_affine && throw(
            ArgumentError(
                "k must be passed explicitly when the response transform is supplied by the " *
                    "caller, because the default assumes a transformed response range of one unit; " *
                    "got k = nothing with $(transform)"
            )
        )
        2.0
    else
        k
    end
    # Validates `k` and `ntrees` together before anything else is built.
    leaf_scale(k_checked, ntrees)
    lambda = calibrate_lambda(sigest_star, nu, calibration_q)
    return GaussianModelConfig(;
        response_offset = Float64(transform.offset),
        response_scale = scale,
        response_transform = transform.kind,
        sigest_transformed = sigest_star,
        lambda = lambda,
        cutpoints = data.cutpoint_source,
        cutpoints_sha256 = data.cutpoints_sha256,
        features_sha256 = data.features_sha256,
        missing_predictors = _missing_predictors_option(data.preprocessing),
        categorical_predictors = _categorical_predictors_option(data.preprocessing),
        ntrees = ntrees, k = k_checked, nu = nu, calibration_q = calibration_q,
        split_prior = _realize_split_prior(split_prior, size(data.bins, 2)), kwargs...
    )
end

# ─── Tree prior ─────────────────────────────────────────────────────────────

# XBCF-GP's arm-count rule (Wang, He and Hahn 2024, section 4.2; backlog gap
# 22 item 5, design note specs/xbcf-gp): a rule of a treatment tree is legal
# only if each child keeps at least `min_n` training rows of each arm.
# `treated[i]` is the arm of training row `i`. Counted on the children the
# rule realises (rows of equal predictor code go the same way), so ties
# cannot break it.
struct _ArmRule
    treated::Vector{Bool}
    min_n::Int
    function _ArmRule(treated::Vector{Bool}, min_n::Integer)
        min_n >= 1 || throw(ArgumentError("min_arm_n must be at least 1, got $min_n"))
        return new(treated, Int(min_n))
    end
end

# Written from the review's AGENTS.md, section "Tree prior, rule
# measure and legal support". The type and the nominal split probability are
# here; the quantities that need a tree and data (`p_u`, the rule mass, the
# full log prior and prior simulation) are in treeprior.jl.

"""
    TreePrior(; alpha = 0.95, beta = 2.0, max_depth = nothing, min_leaf_n = 1,
              variable_weights = nothing)
    TreePrior(config::GaussianModelConfig)
    TreePrior(config::ProbitModelConfig)

The prior of one tree given the training design: the local legal-rule prior
with forced terminal nodes.

A node `u` at depth `d` (the root has depth 0) has a set of legal rules: the
labelled `(variable, cutpoint)` pairs that leave at least `min_leaf_n`
training observations of `u` in each child, where the variable has positive
weight and `d < max_depth`. If the set is empty the node is forced terminal
and contributes a factor of one. Otherwise it splits with probability
`alpha / (1 + d)^beta` ([`split_probability`](@ref)), and its rule has mass

```math
\\pi_u(v, c) = \\frac{w_v}{\\sum_{h \\in V_u} w_h} \\, \\frac{1}{K_{uv}},
```

with `V_u` the variables that have a legal rule at `u` and `K_uv` the number
of legal cutpoints of `v`: a variable is chosen first, then one of its
cutpoints. Cutpoints are counted as labelled rules, so two cutpoints (or two
variables) that split the training rows of `u` identically are still
different rules. See [`logprior`](@ref) for the product over a whole tree.

# Arguments

- `alpha`, `beta`: `0 < alpha < 1`, `beta >= 0`.
- `max_depth`: `nothing` for no limit, or an integer `D >= 0`; nodes at depth
  `D` are forced terminal, and `D = 0` allows the root only.
- `min_leaf_n`: at least 1. Empty leaves are a different support policy and
  are not implemented.
- `variable_weights`: `nothing` for equal weights, or one finite nonnegative
  weight per predictor. A variable of weight zero has no rule anywhere.

The limits are part of the prior support, not speed settings. The second
method takes every field except the weights from a
[`GaussianModelConfig`](@ref), with equal weights.

# Alternative policies

The prior above is the default, `constraint_policy = :local_legal_rule_prior`.
Three further keywords state the tree priors that the classic reference
engines target, so that a matched comparison can be made. They change the
posterior target; none is a speed setting.

- `constraint_policy = :globally_conditioned_prior`. Eligibility is decided by
  the cutpoint grid and the ancestors of the node alone. The eligible
  cutpoints of variable `v` at node `u` are those of its grid that lie
  strictly between the cutpoints used on `v` by the ancestors of `u` (above
  the cut of an ancestor whose right subtree holds `u`, below the cut of one
  whose left subtree holds it), whatever the training rows; `V_u` and `K_uv`
  are counted from that set, a node is forced terminal only when the set is
  empty for every variable or the node sits at `max_depth`, and the product
  over the nodes is formed as before. That product is then multiplied by the
  indicator that every leaf holds at least `min_leaf_n` training rows (the
  root-only tree always passes). The result is the grid-normalized prior
  conditioned on that event, known up to its normalizing constant:
  [`logprior`](@ref) returns the logarithm of the unnormalized mass, and
  [`draw_tree`](@ref) is not implemented for it.
- `variable_mass = :uniform_all_variables`, with the policy above only. The
  variable mass of a rule is `w_v / Σ w_h` with the sum over every variable
  that has at least one cutpoint in its grid, at every node, in place of the
  sum over `V_u`. Where some variable has no eligible cutpoint left at a node
  the rule masses of that node sum to less than one.
- `small_node_n = s` and `small_node_split_factor = c`, with the policy above
  only: a node holding fewer than `s` training rows splits with probability
  `c * alpha / (1 + d)^beta`, `0 < c < 1`. The defaults `0` and `1.0` switch
  this off.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> prior = TreePrior(; alpha = 0.8, max_depth = 1);

julia> prior.alpha, prior.beta, prior.max_depth, prior.min_leaf_n
(0.8, 2.0, 1, 1)

julia> TreePrior(; alpha = 1.0)
ERROR: ArgumentError: alpha must satisfy 0 < alpha < 1, got 1.0
[...]
```
"""
struct TreePrior
    alpha::Float64
    beta::Float64
    max_depth::Union{Nothing, Int}
    min_leaf_n::Int
    variable_weights::Union{Nothing, Vector{Float64}}
    constraint_policy::Symbol
    variable_mass::Symbol
    small_node_n::Int
    small_node_split_factor::Float64
    # `constraint_policy === :globally_conditioned_prior` and
    # `variable_mass === :uniform_all_variables`, read in the hot loops.
    grid::Bool
    all_variables::Bool
    # The logarithms of the variable weights (-Inf for a weight of zero), or
    # `nothing` for equal weights. Every computation with unequal weights
    # reads these, so that weights spanning more than the range of a float
    # (the Dirichlet split prior, splitpriors.jl) neither underflow to zero
    # nor change which variables are eligible. Under a Dirichlet split prior
    # the vector is the sampler's current state and changes between sweeps.
    log_weights::Union{Nothing, Vector{Float64}}
    # XBCF-GP's arm-count rule (backlog gap 22 item 5, `bcf(...; min_arm_n)`):
    # the treatment arm of every training row and the number of rows of each
    # arm a child must keep, or `nothing`. Set only by `_with_arm_rule` on the
    # treatment forest of `bcf`; never part of a saved fit.
    arm_rule::Union{Nothing, _ArmRule}

    global function _tree_prior_unchecked(
            prior::TreePrior, variable_weights,
            log_weights::Union{Nothing, Vector{Float64}}
        )
        return new(
            prior.alpha, prior.beta, prior.max_depth, prior.min_leaf_n,
            variable_weights, prior.constraint_policy, prior.variable_mass,
            prior.small_node_n, prior.small_node_split_factor, prior.grid,
            prior.all_variables, log_weights, prior.arm_rule
        )
    end

    # The prior with the arm-count rule `rule` (or without one, `nothing`).
    global function _with_arm_rule(prior::TreePrior, rule::Union{Nothing, _ArmRule})
        rule === nothing || !prior.grid || throw(
            NotImplementedError(
                "the arm-count rule",
                "with constraint_policy = :globally_conditioned_prior",
                "the default local legal-rule prior"
            )
        )
        return new(
            prior.alpha, prior.beta, prior.max_depth, prior.min_leaf_n,
            prior.variable_weights, prior.constraint_policy, prior.variable_mass,
            prior.small_node_n, prior.small_node_split_factor, prior.grid,
            prior.all_variables, prior.log_weights, rule
        )
    end

    function TreePrior(;
            alpha = 0.95, beta = 2.0, max_depth = nothing, min_leaf_n = 1,
            variable_weights = nothing, constraint_policy = :local_legal_rule_prior,
            variable_mass = :uniform_eligible_variables, small_node_n = 0,
            small_node_split_factor = 1.0
        )
        constraint_checked = _model_option(:constraint_policy, constraint_policy)
        mass_checked = _model_option(:variable_mass, variable_mass)
        grid = constraint_checked === :globally_conditioned_prior
        small_n, small_factor = _check_tree_policies(
            constraint_checked,
            grid ? :no_grid_rule_or_max_depth : :no_legal_rule_or_max_depth, mass_checked,
            small_node_n, small_node_split_factor
        )
        min_leaf_checked = _check_integer("min_leaf_n", min_leaf_n; min = 0)
        # Same rule as `GaussianModelConfig`: the contract disallows empty
        # training leaves (AGENTS.md, "MVP contract").
        min_leaf_checked >= 1 ||
            throw(NotImplementedError("min_leaf_n", repr(min_leaf_n), "integers >= 1"))
        max_depth_checked =
            max_depth === nothing ? nothing : _check_integer("max_depth", max_depth; min = 0)
        weights = if variable_weights === nothing
            nothing
        else
            variable_weights isa AbstractVector || throw(
                ArgumentError(
                    "variable_weights must be nothing or a vector of nonnegative numbers, got " *
                        "$(repr(variable_weights)) of type $(typeof(variable_weights))"
                )
            )
            Float64[
                _check_nonnegative("variable_weights[$j]", w)
                    for (j, w) in enumerate(variable_weights)
            ]
        end
        log_weights = weights === nothing ? nothing : Float64[log(w) for w in weights]
        return new(
            _check_open_unit("alpha", alpha), _check_nonnegative("beta", beta),
            max_depth_checked, min_leaf_checked, weights, constraint_checked, mass_checked,
            small_n, small_factor, grid, mass_checked === :uniform_all_variables, log_weights,
            nothing
        )
    end
end

TreePrior(config::AbstractModelConfig) = TreePrior(;
    alpha = config.alpha,
    beta = config.beta, max_depth = config.max_depth, min_leaf_n = config.min_leaf_n,
    constraint_policy = config.constraint_policy, variable_mass = config.variable_mass,
    small_node_n = config.small_node_n,
    small_node_split_factor = config.small_node_split_factor
)

function Base.show(io::IO, prior::TreePrior)
    print(
        io, "TreePrior(alpha = ", prior.alpha, ", beta = ", prior.beta, ", max_depth = ",
        prior.max_depth, ", min_leaf_n = ", prior.min_leaf_n, ", variable_weights = ",
        prior.variable_weights !== nothing ? prior.variable_weights :
            prior.log_weights === nothing ? "nothing" : "the state of a Dirichlet split prior"
    )
    # The alternative policies are printed only when one is in force.
    if prior.grid
        print(
            io, ", constraint_policy = :", prior.constraint_policy, ", variable_mass = :",
            prior.variable_mass
        )
        prior.small_node_n > 0 && print(
            io, ", small_node_n = ", prior.small_node_n,
            ", small_node_split_factor = ", prior.small_node_split_factor
        )
    end
    prior.arm_rule === nothing || print(io, ", min_arm_n = ", prior.arm_rule.min_n)
    print(io, ")")
    return nothing
end

# The split probability of a node that has an eligible rule: the nominal value
# of its depth, times the small-node factor when that policy is in force and
# the node holds fewer than `small_node_n` training rows.
@inline function _node_split(prior::TreePrior, depth::Integer, count::Integer)
    nominal = split_probability(prior, depth)
    return count < prior.small_node_n ? prior.small_node_split_factor * nominal : nominal
end

# Whether `variable` has positive weight, the condition for it to have any
# rule.
@inline function _has_weight(prior::TreePrior, variable::Integer)
    lw = prior.log_weights
    return lw === nothing || lw[variable] > -Inf
end

# The logarithm of the weight of `variable`.
@inline function _log_weight(prior::TreePrior, variable::Integer)
    lw = prior.log_weights
    return lw === nothing ? 0.0 : lw[variable]
end

# AGENTS.md, "MVP contract": a finite `max_depth = D` means nodes at depth `D`
# are forced terminal.
@inline function _depth_permits(prior::TreePrior, depth::Integer)
    max_depth = prior.max_depth
    return max_depth === nothing || depth < max_depth
end

function _check_prior_weights(prior::TreePrior, p::Integer)
    weights = prior.log_weights
    (weights === nothing || length(weights) == p) || throw(
        ArgumentError(
            "variable_weights must have one weight per predictor ($p), got " *
                "$(length(weights)) weights"
        )
    )
    return nothing
end

"""
    split_probability(prior::TreePrior, depth) -> Float64

Return the nominal probability `alpha / (1 + depth)^beta` that a node at
`depth` splits, the root having depth 0. This is the probability for a node
that has a legal rule. A node with no legal rule, or at the maximum depth,
is forced terminal and splits with probability zero whatever this function
returns; [`node_split_probability`](@ref) accounts for that.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> prior = TreePrior(; alpha = 0.95, beta = 2.0);

julia> split_probability(prior, 0), split_probability(prior, 1)
(0.95, 0.2375)

julia> split_probability(prior, -1)
ERROR: ArgumentError: depth must be a nonnegative integer, got -1
[...]
```
"""
@inline function split_probability(prior::TreePrior, depth::Integer)
    depth >= 0 || _throw_depth(depth)
    return prior.alpha / (1.0 + depth)^prior.beta
end

@noinline _throw_depth(depth) = throw(
    ArgumentError(
        "depth must be a nonnegative integer, got $(repr(depth))"
    )
)
