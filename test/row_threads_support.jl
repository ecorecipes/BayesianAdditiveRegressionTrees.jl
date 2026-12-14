# Helpers shared by test_row_threads.jl and the subprocesses it starts with
# different thread counts (backlog gap 9, within-chain threading). The file
# must load in a fresh process that has only
# `BayesianAdditiveRegressionTrees` and `SHA`.

# A fixed problem built without a random number generator, so that it is the
# same in every process. With `row_block = 64` most nodes hold several
# blocks.
function row_threads_problem(n = 900)
    X = hcat(
        [sin(0.37 * i) for i in 1:n], [mod(i, 7) / 7 for i in 1:n],
        [cos(0.11 * i^2) for i in 1:n], [mod(i * 13, 29) / 29 for i in 1:n]
    )
    y = 2 .* X[:, 1] .- X[:, 2] .^ 2 .+ X[:, 3] .* X[:, 4] .+
        [0.25 * sin(1.7 * i) for i in 1:n]
    return X, y
end

function row_threads_write_sampler!(io, s)
    write(io, s.residual)
    write(io, [s.sigma2])
    for state in s.trees
        write(io, state.tree.value)
        write(io, state.tree.variable)
        write(io, state.tree.cutpoint)
        write(io, state.indices)
    end
    write(io, collect(values(move_counts(s))))
    return nothing
end

function row_threads_write_fit!(io, fit)
    write(io, fit.sigma)
    write(io, fit.fitted_mean)
    fit.fitted_draws === nothing || write(io, fit.fitted_draws)
    for forest in fit.forests
        write(io, forest.variable)
        write(io, forest.cutpoint)
        write(io, forest.value)
    end
    write(io, fit.transition_fingerprint)
    return nothing
end

# Numbers with a sum of condition number near 1e23: the blocked statistics
# differ from the serial ones here, so the digest covers their reduction
# order too.
function row_threads_cancelling(n)
    big = [(-1.0)^i * 10.0^(mod(i, 19)) * (1 + 0.1 * sin(i)) for i in 1:(n ÷ 2)]
    small = [1.0e-6 * cos(0.3 * i) for i in 1:n]
    r = vcat(big, -big) .+ small
    order = sortperm([sin(1.3 * i) for i in 1:n])
    return r[order]
end

# Everything the option computes, under the given block: samplers of several
# configurations, a two-chain fit, and the blocked statistics of numbers
# whose sum is badly conditioned.
function row_threads_digest(block = 64)
    BART = BayesianAdditiveRegressionTrees
    X, y = row_threads_problem()
    n = length(y)
    io = IOBuffer()
    configs = (
        (;),
        (; weights = [1 + 0.5 * sin(i) for i in 1:n]),
        (; change_weight = 0.2, swap_weight = 0.2),
        (; float_type = Float32),
        (; split_prior = DirichletSplitPrior()),
        (; min_leaf_n = 3),
    )
    for kw in configs
        s = BARTSampler(X, y; ntrees = 8, seed = 11, row_block = block, kw...)
        sample!(s, 40)
        row_threads_write_sampler!(io, s)
    end
    s = BARTSampler(
        X, y .> 0.3; ntrees = 8, seed = 12, outcome = ProbitOutcome(),
        row_block = block
    )
    sample!(s, 30)
    row_threads_write_sampler!(io, s)
    fit = bart(
        X, y; ntrees = 8, nburn = 20, nsave = 15, nchains = 2, seed = 13,
        retain = (:trees, :fitted), row_block = block
    )
    row_threads_write_fit!(io, fit)
    r = row_threads_cancelling(4000)
    src = Int32.(1:4000)
    par = BART._RowParallel{Float64}(4000, 50)
    BART._with_row_pool(par, 4) do
        for (lo, hi) in ((1, 4000), (17, 3333), (100, 160))
            stats = BART._rows_stats(par, r, Float64[], src, lo, hi)
            write(io, [stats.sum, stats.sumsq, stats.mean, stats.m2])
        end
    end
    return bytes2hex(sha256(take!(io)))
end
