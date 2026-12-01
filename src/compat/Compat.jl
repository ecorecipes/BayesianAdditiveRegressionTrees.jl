"""
    BayesianAdditiveRegressionTrees.Compat

**Experimental.** Compatibility mode: reference profiles that reproduce the
transition of a named release of another BART engine closely enough to be
checked against it bit for bit. Nothing in this module is exported, its
interface may change in any release. It ships with the package (decision
0017). The manual's compatibility-mode page describes the design.

A profile makes a parity claim, not a modelling recommendation: it
reproduces its engine's conventions and its defects, which its divergence
register lists. Use [`bart`](@ref BayesianAdditiveRegressionTrees.bart) to
fit a model.

The parts:

- **Profiles.** [`AbstractProfile`](@ref); the one profile so far is
  [`StochTree`](@ref)`(v"0.4.5")`, Gaussian BART by MCMC, optionally after
  grow-from-root sweeps, run with [`sample`](@ref). Its register is
  [`divergences`](@ref).
- **Variate sources.** [`VariateSource`](@ref) with
  [`draw_uniform`](@ref), [`draw_standard_normal`](@ref) and
  [`draw_gamma`](@ref): [`RNGSource`](@ref) (a Julia generator),
  [`TapeSource`](@ref) (recorded variates, with a count of those consumed
  and an error on any mismatch), [`RecordingSource`](@ref) and
  [`StochTreeGenerator`](@ref) (the engine's generator and transforms, so
  that a seed reproduces its run).
- **Strict arithmetic.** [`MathProvider`](@ref): [`JuliaMath`](@ref),
  [`SystemLibm`](@ref) and [`ReplayMath`](@ref), behind
  [`strict_log`](@ref), [`strict_pow`](@ref) and [`strict_exp`](@ref); and the sequential
  reductions [`strict_sum`](@ref) and [`strict_sum_squares`](@ref).
"""
module Compat

using Random: AbstractRNG

using ..BayesianAdditiveRegressionTrees: Tree, grow!, prune!, leaves, cherries
using ..BayesianAdditiveRegressionTrees: ROOT_NODE, NO_NODE, _is_leaf, _is_cherry, _rand_gamma
using ..BayesianAdditiveRegressionTrees: loggamma as _loggamma

include("arithmetic.jl")
include("variates.jl")
include("mt19937.jl")
include("profiles.jl")

# `Compat.sample(profile, X, y; ...)` runs a profile's sampler; each profile
# adds its method and documents it.
function sample end

include("stochtree/profile.jl")
include("stochtree/transforms.jl")
include("stochtree/structures.jl")
include("stochtree/kernels.jl")
include("stochtree/leaf_models.jl")
include("stochtree/random_effects.jl")
include("stochtree/variance_forest.jl")
include("stochtree/moves.jl")
include("stochtree/gfr.jl")
include("stochtree/sampler.jl")
include("stochtree/gfr_sweep.jl")
include("stochtree/divergences.jl")
include("stochtree/bcf.jl")
include("stochtree/cloglog.jl")

end # module Compat
