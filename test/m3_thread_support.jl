# Helpers shared by test_sampler_invariants.jl and the subprocesses it starts
# with different thread counts. The file must load in a fresh process that
# has only `BayesianAdditiveRegressionTrees` and `SHA`.

# A digest of everything a fit holds that depends on the random stream.
function m3_fit_digest(fit::BARTFit)
    io = IOBuffer()
    write(io, fit.sigma)
    write(io, fit.fitted_mean)
    fit.fitted_draws === nothing || write(io, fit.fitted_draws)
    fit.probe_draws === nothing || write(io, fit.probe_draws)
    write(io, fit.nleaves)
    write(io, fit.varcounts)
    if fit.forests !== nothing
        for forest in fit.forests
            write(io, forest.variable)
            write(io, forest.cutpoint)
            write(io, forest.value)
        end
    end
    return bytes2hex(sha256(take!(io)))
end

# A fixed problem built without a random number generator, so that it is the
# same in every process.
function m3_thread_problem()
    n = 60
    X = hcat(
        [sin(0.37 * i) for i in 1:n], [mod(i, 7) / 7 for i in 1:n],
        [cos(0.11 * i^2) for i in 1:n]
    )
    y = 2 .* X[:, 1] .- X[:, 2] .^ 2 .+ [0.25 * sin(1.7 * i) for i in 1:n]
    return X, y
end
