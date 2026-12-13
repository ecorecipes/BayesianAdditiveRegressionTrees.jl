# Split-variable priors: the weights with which the variable of a rule is
# chosen at a node. Uniform and fixed weights are deterministic; the
# Dirichlet sparse prior of Linero (2018, "Bayesian regression trees for
# high-dimensional prediction and variable selection", JASA 113, 626-636)
# makes the weights a parameter with a Dirichlet prior and a prior on its
# concentration, updated by the sampler.
#
# The derivation, including the exact treatment of nodes at which some
# variables have no legal rule, is in design note specs/dirichlet-split-prior.
# In short: under the package's tree prior the rule mass of variable `v` at
# node `u` is `w_v / W_u(w)` with `W_u` the total weight of the variables
# that have a legal rule at `u`. The tree prior is normalized for every `w`,
# so the conditional of the group probabilities `s` given the trees is
#
#     p(s | T, alpha) ∝ Dir(s; alpha/G) prod_u w_{v_u}(s) / W_u(s)
#                     ∝ Dir(s; alpha/G + c) prod_u 1 / W_u(s),
#
# with `c_g` the number of splits on the variables of group `g` and
# `w_v = s_{g(v)} / n_{g(v)}`. It is sampled exactly by an independence
# Metropolis-Hastings step with proposal `Dir(alpha/G + c)` and acceptance
# ratio `prod_u W_u(s) / W_u(s')`, which is one when every variable has a
# legal rule at every internal node. The concentration has the prior
# `alpha / (alpha + rho) ~ Beta(a, b)` and is updated by slice sampling
# (Neal 2003, "Slice sampling", Annals of Statistics 31, section 4, the
# shrinkage procedure on a bounded interval).

"""
    AbstractSplitPrior

The supertype of the split-variable priors: [`UniformSplitPrior`](@ref),
[`FixedSplitPrior`](@ref) and [`DirichletSplitPrior`](@ref). A split prior
sets the weight `w_v` with which variable `v` is chosen for a rule at a
node; the weight is normalized over the variables that have a legal rule
there ([`TreePrior`](@ref)), and the cutpoint is then chosen uniformly among
the variable's legal cutpoints.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> DirichletSplitPrior() isa AbstractSplitPrior
true
```
"""
abstract type AbstractSplitPrior end

"""
    UniformSplitPrior()

Equal weight for every variable: the variable of a rule is uniform over the
variables that have a legal rule at the node. The package's default.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> UniformSplitPrior()
UniformSplitPrior()
```
"""
struct UniformSplitPrior <: AbstractSplitPrior end

"""
    FixedSplitPrior(weights)

Fixed, known weights, one per predictor, finite and nonnegative with at
least one positive. A variable of weight zero has no rule anywhere. Only the
ratios matter.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> FixedSplitPrior([1.0, 2.0, 0.0]).weights
3-element Vector{Float64}:
 1.0
 2.0
 0.0

julia> FixedSplitPrior([0.0, 0.0])
ERROR: ArgumentError: weights must have at least one positive entry, got [0.0, 0.0]
[...]
```
"""
struct FixedSplitPrior <: AbstractSplitPrior
    weights::Vector{Float64}

    function FixedSplitPrior(weights)
        weights isa AbstractVector || throw(
            ArgumentError(
                "weights must be a vector of nonnegative numbers, got $(typeof(weights))"
            )
        )
        w = Float64[_check_nonnegative("weights[$j]", x) for (j, x) in enumerate(weights)]
        any(>(0), w) || throw(
            ArgumentError(
                "weights must have at least one positive entry, got $(repr(w))"
            )
        )
        return new(w)
    end
end

Base.:(==)(a::FixedSplitPrior, b::FixedSplitPrior) = a.weights == b.weights

"""
    DirichletSplitPrior(; a = 0.5, b = 1.0, rho = nothing, concentration = nothing,
                        groups = nothing, augment = false)

The Dirichlet sparse split prior of Linero (2018). Predictors are organized
in `G` groups (by default each predictor is its own group); the group
probabilities have the prior `s ~ Dirichlet(α/G, …, α/G)`, and a predictor of
group `g`, which has `n_g` predictors, has weight `s_g / n_g`: the dummy
columns of one categorical variable share one group's mass equally. The
concentration has the prior `α / (α + rho) ~ Beta(a, b)`, with `rho = G` by
default; a small `α` concentrates the mass on few groups.

The sampler updates `s` from its exact conditional given the trees after
every sweep (an independence Metropolis-Hastings step whose proposal is the
conjugate Dirichlet update; it accepts with probability one unless some
internal node has variables without a legal rule, where the rule-mass
normalization over the eligible variables enters), and then `α` by slice
sampling. With `concentration = α0` the concentration is fixed at `α0` and
not updated (`a`, `b` and `rho` are then not used).

- `groups`: `nothing`, or a vector with one group index per predictor,
  using every index of `1:G` (for example `predictor_groups(data)`).
- `augment = false`: how `s` is updated, not what it targets. With `true`,
  each update of `s` is the data augmentation of Linero (2018, supplement,
  Algorithm 1) in place of the Metropolis-Hastings step: at every internal
  node `u` of the ensemble it draws the number of failed split attempts, a
  geometric count with success probability `P_u`, the total weight of the
  predictors with a legal rule at `u`, assigns each failed attempt to a
  predictor without one with probability proportional to its weight, and
  draws `s` from the Dirichlet conditional given the actual splits plus
  these counts. The counts are drawn afresh at every update and then
  discarded. Both updates leave the same exact conditional of `s` invariant,
  so the model fingerprint does not change; the run's transition
  configuration records the choice (`sparse_augment`). This is not R BART's
  `augment = TRUE`, which adds fixed, truncated counts at every grow
  proposal and keeps them for the rest of the run; that is not a valid
  update of `s`, and the package does not reproduce it. Not an option of
  the fixed-depth model ([`FixedDepthSampler`](@ref)), whose update is
  always a data augmentation.

R BART's DART also accepts `omega`, which has no effect there; the package
does not take it, and passing `omega` here or to a model that takes this
prior raises an `ArgumentError` that says so.

Supported with the default tree prior, and with
`constraint_policy = :globally_conditioned_prior` only when `min_leaf_n = 0`
(the fixed-depth model, [`FixedDepthSampler`](@ref), where it is updated by
bartz's exact data augmentation). Otherwise the globally conditioned prior of
a tree is normalized by the probability that every leaf holds `min_leaf_n`
rows, a constant that depends on the weights and that the package cannot
compute, so no exact update exists, and the combination raises
`NotImplementedError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> prior = DirichletSplitPrior(; groups = [1, 1, 2]);

julia> prior.a, prior.b, prior.groups, prior.augment
(0.5, 1.0, [1, 1, 2], false)

julia> DirichletSplitPrior(; augment = true).augment
true

julia> DirichletSplitPrior(; groups = [1, 3])
ERROR: ArgumentError: groups must use every index of 1:G with G the largest index, got [1, 3]
[...]
```
"""
struct DirichletSplitPrior <: AbstractSplitPrior
    a::Float64
    b::Float64
    rho::Union{Nothing, Float64}
    concentration::Union{Nothing, Float64}
    groups::Union{Nothing, Vector{Int}}
    # Backlog gap 24: update s by Linero's data augmentation (supplement,
    # Algorithm 1) instead of the independence Metropolis-Hastings step.
    augment::Bool

    function DirichletSplitPrior(;
            a = 0.5, b = 1.0, rho = nothing, concentration = nothing,
            groups = nothing, augment = false, kwargs...
        )
        _refuse_dart_omega(kwargs, "DirichletSplitPrior")
        for key in keys(kwargs)
            throw(
                ArgumentError(
                    "unsupported keyword $key = $(repr(kwargs[key])) for " *
                        "DirichletSplitPrior; its keywords are a, b, rho, concentration, groups " *
                        "and augment"
                )
            )
        end
        augment isa Bool || throw(
            ArgumentError(
                "augment must be true or false, got $(repr(augment))"
            )
        )
        group_checked = groups === nothing ? nothing : _check_groups(groups)
        return new(
            _check_positive("a", a), _check_positive("b", b),
            rho === nothing ? nothing : _check_positive("rho", rho),
            concentration === nothing ? nothing : _check_positive("concentration", concentration),
            group_checked, augment
        )
    end
end

# R BART's DART (`sparse = TRUE`) takes `omega`, which has no effect there
# (decision 0019, item 5): the package does not
# take it, and says why wherever the sparse prior can be configured.
function _refuse_dart_omega(kwargs, caller::AbstractString)
    haskey(kwargs, :omega) || return nothing
    throw(
        ArgumentError(
            "omega = $(repr(kwargs[:omega])) is not an option of $caller: " *
                "R BART 2.9.x accepts omega for its DART sparse prior but it has no effect " *
                "there, so the package does not take it (decision 0019); the sparse prior is " *
                "DirichletSplitPrior(; a, b, rho, concentration, groups, augment), passed as " *
                "split_prior"
        )
    )
end

Base.:(==)(a::DirichletSplitPrior, b::DirichletSplitPrior) =
    a.a == b.a && a.b == b.b && a.rho == b.rho && a.concentration == b.concentration &&
    a.groups == b.groups && a.augment == b.augment

function _check_groups(groups)
    (
        groups isa AbstractVector && !isempty(groups) &&
            all(g -> g isa Integer && !(g isa Bool) && g >= 1, groups)
    ) || throw(
        ArgumentError(
            "groups must be a nonempty vector of positive integers, got $(repr(groups))"
        )
    )
    g = Int[x for x in groups]
    Set(g) == Set(1:maximum(g)) || throw(
        ArgumentError(
            "groups must use every index of 1:G with G the largest index, got $(repr(g))"
        )
    )
    return g
end

# The prior with everything that depends on the number of predictors `p`
# filled in: the groups and `rho`.
_realize_split_prior(prior::UniformSplitPrior, p::Int) = prior
function _realize_split_prior(prior::FixedSplitPrior, p::Int)
    length(prior.weights) == p || throw(
        ArgumentError(
            "FixedSplitPrior must have one weight per predictor ($p), got " *
                "$(length(prior.weights))"
        )
    )
    return prior
end
function _realize_split_prior(prior::DirichletSplitPrior, p::Int)
    p >= 1 || throw(ArgumentError("DirichletSplitPrior needs at least one predictor, got 0"))
    groups = prior.groups === nothing ? collect(1:p) : prior.groups
    length(groups) == p || throw(
        ArgumentError(
            "groups must have one entry per predictor ($p), got $(length(groups))"
        )
    )
    G = maximum(groups)
    rho = prior.rho === nothing ? Float64(G) : prior.rho
    return DirichletSplitPrior(;
        a = prior.a, b = prior.b, rho = rho,
        concentration = prior.concentration, groups = groups, augment = prior.augment
    )
end
_realize_split_prior(prior, p::Int) = throw(
    ArgumentError(
        "split_prior must be an AbstractSplitPrior, got $(repr(prior)) of type $(typeof(prior))"
    )
)

# Whether a model's split probabilities are updated by data augmentation
# (recorded in the run's `TransitionConfig`, backlog gap 24).
_sparse_augment(model) = model.split_prior isa DirichletSplitPrior && model.split_prior.augment

_split_prior_kind(::UniformSplitPrior) = :uniform
_split_prior_kind(::FixedSplitPrior) = :fixed
_split_prior_kind(::DirichletSplitPrior) = :dirichlet
