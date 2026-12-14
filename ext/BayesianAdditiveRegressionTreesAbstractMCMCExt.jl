# A sum of trees as a variable of a probabilistic program (milestone M9):
# `bart_prior` as a Distributions.jl multivariate distribution and `PGBART`
# as an AbstractMCMC sampler on a LogDensityModel, which Turing wraps with
# `externalsampler` and composes in `Gibbs` (Turing's external-sampler
# interface: `step`, `getparams`, three-argument `setparams!!`). The
# sampler is the package's particle Gibbs (src/pgbart.jl); the log density
# of the model, as a function of the tree variable, is its likelihood.
#
# The prior has no Lebesgue density. `logpdf` returns 0, the density of the
# prior with respect to itself, so that the model's log density restricted
# to the variable is exactly the likelihood that particle Gibbs weights by.

module BayesianAdditiveRegressionTreesAbstractMCMCExt

using AbstractMCMC: AbstractMCMC
using BayesianAdditiveRegressionTrees
using BayesianAdditiveRegressionTrees: _PGEnsemble, _pg_ensemble, _pg_sampler,
    _pg_prior_draw, _pg_step!, _PPL_TYPES, _PG_LEAF_REFRESH, _PG_LEAF_PROPOSAL,
    _check_integer,
    _copy_state, ROOT_NODE
using Distributions: Distributions, ContinuousMultivariateDistribution
using LogDensityProblems: LogDensityProblems
using Random: AbstractRNG

# The prior. Recent draws are kept (at most `_CACHE` of them, keyed by the
# vector drawn) so that a chain initialized from a prior draw, as Turing
# initializes by default, starts from the trees of that draw.
const _CACHE = 64

struct BARTPriorDistribution{E <: _PGEnsemble} <: ContinuousMultivariateDistribution
    ensemble::E
    draws::Vector{Tuple{Vector{Float64}, Vector{Any}}}
    lock::ReentrantLock
end

BARTPriorDistribution(ensemble::_PGEnsemble) =
    BARTPriorDistribution(ensemble, Tuple{Vector{Float64}, Vector{Any}}[], ReentrantLock())

Base.length(d::BARTPriorDistribution) = size(d.ensemble.data.bins, 1)
Base.eltype(::Type{<:BARTPriorDistribution}) = Float64

function Base.show(io::IO, d::BARTPriorDistribution)
    n, p = size(d.ensemble.data.bins)
    print(
        io, "bart_prior(", n, " rows, ", p, " predictors, ", d.ensemble.ntrees,
        " trees, leaf_sd = ", d.ensemble.leaf_sd, ")"
    )
    return nothing
end

function Distributions._rand!(
        rng::AbstractRNG, d::BARTPriorDistribution,
        x::AbstractVector{<:Real}
    )
    mu, states = _pg_prior_draw(rng, d.ensemble)
    copyto!(x, mu)
    lock(d.lock) do
        push!(d.draws, (mu, Vector{Any}(states)))
        length(d.draws) > _CACHE && popfirst!(d.draws)
    end
    return x
end

# The density with respect to the prior itself.
Distributions._logpdf(d::BARTPriorDistribution, x::AbstractVector{<:Real}) = 0.0
Distributions.insupport(d::BARTPriorDistribution, x::AbstractVector{<:Real}) =
    length(x) == length(d)

# The sampler.
struct PGBARTSampler{D <: BARTPriorDistribution} <: AbstractMCMC.AbstractSampler
    prior::D
    nparticles::Int
    batch::Union{Nothing, Int}
    leaf_refresh::Symbol
    leaf_proposal::Symbol
end

function PGBARTSampler(
        prior; nparticles = 10, batch = nothing,
        leaf_refresh = :elliptical_slice, leaf_proposal = :local_gaussian
    )
    prior isa BARTPriorDistribution || throw(
        ArgumentError(
            "PGBART needs the prior made by bart_prior that the model draws the variable " *
                "from, got $(repr(prior)) of type $(typeof(prior))"
        )
    )
    N = _check_integer("nparticles", nparticles; min = 2)
    m = prior.ensemble.ntrees
    b = batch === nothing ? nothing : _check_integer("batch", batch; min = 1)
    (b === nothing || b <= m) || throw(
        ArgumentError(
            "batch must be at most ntrees = $m, got $(repr(batch))"
        )
    )
    leaf_refresh isa Symbol && leaf_refresh in _PG_LEAF_REFRESH || throw(
        ArgumentError(
            "leaf_refresh must be one of $(join(repr.(_PG_LEAF_REFRESH), ", ")), got " *
                "$(repr(leaf_refresh))"
        )
    )
    leaf_proposal isa Symbol && leaf_proposal in _PG_LEAF_PROPOSAL || throw(
        ArgumentError(
            "leaf_proposal must be one of $(join(repr.(_PG_LEAF_PROPOSAL), ", ")), got " *
                "$(repr(leaf_proposal))"
        )
    )
    return PGBARTSampler(prior, N, b, leaf_refresh, leaf_proposal)
end

function Base.show(io::IO, spl::PGBARTSampler)
    print(
        io, "PGBART(", spl.prior, "; nparticles = ", spl.nparticles, ", batch = ",
        spl.batch === nothing ? spl.prior.ensemble.ntrees : spl.batch,
        ", leaf_refresh = :", spl.leaf_refresh, ", leaf_proposal = :", spl.leaf_proposal,
        ")"
    )
    return nothing
end

AbstractMCMC.requires_unconstrained_space(::PGBARTSampler) = false

mutable struct PGBARTState{S}
    sampler::S
end

_loglik(model::AbstractMCMC.LogDensityModel) =
let density = model.logdensity
    mu -> LogDensityProblems.logdensity(density, mu)
end

# The trees of an initial vector: a cached prior draw, or a constant split
# evenly over single-leaf trees.
function _initial_trees(spl::PGBARTSampler, x)
    d = spl.prior
    ens = d.ensemble
    m = ens.ntrees
    root() = BayesianAdditiveRegressionTrees.TreeState(ens.data, ens.prior)
    if x === nothing
        return nothing
    end
    length(x) == length(d) || throw(
        ArgumentError(
            "the initial parameters have length $(length(x)), the BART variable " *
                "$(length(d)); PGBART must sample exactly the variable drawn from its prior"
        )
    )
    found = lock(d.lock) do
        index = findlast(entry -> entry[1] == x, d.draws)
        index === nothing && return nothing
        entry = d.draws[index]
        deleteat!(d.draws, index)
        return entry[2]
    end
    found === nothing || return [_copy_state(state) for state in found]
    if all(==(x[1]), x)
        value = x[1] / m
        states = [root() for _ in 1:m]
        for state in states
            state.tree.value[ROOT_NODE] = value
        end
        return states
    end
    throw(
        ArgumentError(
            "PGBART can start only from a draw of its prior (Turing's default " *
                "initialization) or from a constant vector, whose trees are known; the initial " *
                "parameters are neither"
        )
    )
end

function _check_dimension(model::AbstractMCMC.LogDensityModel, spl::PGBARTSampler)
    dim = LogDensityProblems.dimension(model.logdensity)
    dim == length(spl.prior) || throw(
        ArgumentError(
            "the log density has dimension $dim and the BART variable $(length(spl.prior)); " *
                "PGBART must sample exactly the variable drawn from its prior (in Gibbs, give " *
                "it that variable alone)"
        )
    )
    return nothing
end

function AbstractMCMC.step(
        rng::AbstractRNG, model::AbstractMCMC.LogDensityModel,
        spl::PGBARTSampler; initial_params = nothing, kwargs...
    )
    _check_dimension(model, spl)
    trees = _initial_trees(spl, initial_params)
    s = _pg_sampler(
        spl.prior.ensemble, _loglik(model); nparticles = spl.nparticles,
        batch = spl.batch, leaf_refresh = spl.leaf_refresh,
        leaf_proposal = spl.leaf_proposal, rng = rng, trees = trees
    )
    return copy(s.mu), PGBARTState(s)
end

function AbstractMCMC.step(
        rng::AbstractRNG, model::AbstractMCMC.LogDensityModel,
        spl::PGBARTSampler, state::PGBARTState; kwargs...
    )
    s = state.sampler
    set_loglikelihood!(s, _loglik(model))
    _pg_step!(s, rng)
    return copy(s.mu), state
end

AbstractMCMC.getparams(state::PGBARTState) = copy(state.sampler.mu)
AbstractMCMC.getstats(state::PGBARTState) = NamedTuple()

# Gibbs re-conditions the model between sweeps: take the new log density.
# The vector itself is this sampler's alone; a different one cannot be
# mapped to trees and is refused.
function AbstractMCMC.setparams!!(
        model::AbstractMCMC.LogDensityModel, state::PGBARTState,
        params
    )
    s = state.sampler
    mu = s.mu
    length(params) == length(mu) || throw(
        ArgumentError(
            "setparams!! received $(length(params)) values for a BART variable of " *
                "length $(length(mu))"
        )
    )
    scale = 1 + maximum(abs, mu; init = 0.0)
    maximum(abs.(params .- mu); init = 0.0) <= 1.0e-10 * scale || throw(
        ArgumentError(
            "the BART variable was changed outside PGBART; only PGBART may update the " *
                "variable drawn from bart_prior, because a vector cannot be mapped to trees"
        )
    )
    set_loglikelihood!(s, _loglik(model))
    return state
end

function __init__()
    _PPL_TYPES[:BARTPriorDistribution] = BARTPriorDistribution
    _PPL_TYPES[:PGBART] = PGBARTSampler
    return nothing
end

end # module
