# A small workload run while the package image is generated (milestone M6),
# so that the code of a first fit, prediction and sampler is compiled then
# and stored in the image instead of being compiled at the first call. It
# runs only during precompilation (`jl_generating_output`), on a fixed tiny
# problem with a fixed seed, and changes nothing at load time.
# design note milestones/m6-performance records what it saves.

function _precompile_workload()
    X = Float64[i / 20 + 0.3 * sin(i + j) for i in 1:40, j in 1:3]
    y = Float64[sin(3 * X[i, 1]) + 0.5 * X[i, 2] for i in 1:40]
    fit = bart(X, y; ntrees = 5, nburn = 3, nsave = 3, seed = 1)
    predict(fit, X)
    predict(fit, X; draws = true)
    credible_interval(fit, X)
    sampler = BARTSampler(X, y; ntrees = 5, seed = 1)
    sample!(sampler, 3)
    predict(sampler, X)
    return nothing
end

if ccall(:jl_generating_output, Cint, ()) == 1
    _precompile_workload()
end
