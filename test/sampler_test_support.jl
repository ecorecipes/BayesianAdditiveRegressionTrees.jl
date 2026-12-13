# Shared helpers of the M3 sampler tests.

using Random: Xoshiro, randn!
using StableRNGs: StableRNG

# Batch-means estimate and Monte Carlo standard error of each column of
# `batch_means` (one row per batch).
function m3_batch_summary(batch_means::AbstractMatrix)
    nbatches = size(batch_means, 1)
    estimate = vec(sum(batch_means; dims = 1)) ./ nbatches
    mcse = [
        sqrt(sum(abs2, view(batch_means, :, j) .- estimate[j]) / (nbatches - 1) / nbatches)
            for j in axes(batch_means, 2)
    ]
    return estimate, mcse
end

# Sample mean and variance of independent draws with their standard errors;
# the standard error of the variance uses the sample fourth central moment.
function m3_moments(x::AbstractVector{<:Real})
    n = length(x)
    mean = sum(x) / n
    centered = x .- mean
    variance = sum(abs2, centered) / (n - 1)
    fourth = sum(d -> d^4, centered) / n
    return (
        mean = mean, mean_se = sqrt(variance / n), variance = variance,
        variance_se = sqrt(max(fourth - variance^2, 0.0) / n),
    )
end

# Friedman's five-dimensional test function (Friedman 1991, "Multivariate
# adaptive regression splines", Annals of Statistics 19, section 4.3) on
# `p >= 5` uniform predictors, of which only the first five matter.
m3_friedman(x) = 10 * sin(pi * x[1] * x[2]) + 20 * (x[3] - 0.5)^2 + 10 * x[4] + 5 * x[5]

function m3_friedman_data(seed; n = 300, ntest = 500, p = 10, noise_sd = 1.0)
    rng = StableRNG(seed)
    X = rand(rng, n, p)
    Xtest = rand(rng, ntest, p)
    noise = randn(rng, n)
    truth = [m3_friedman(view(X, i, :)) for i in 1:n]
    truth_test = [m3_friedman(view(Xtest, i, :)) for i in 1:ntest]
    return (
        X = X, y = truth .+ noise_sd .* noise, truth = truth, Xtest = Xtest,
        truth_test = truth_test, noise_sd = noise_sd,
    )
end

# The ensemble fit at the training rows on the transformed scale, by a full
# routing of every row through every tree (no partition, no cache).
function m3_full_fit(sampler::BARTSampler{T}) where {T}
    bins = sampler.data.bins
    f = zeros(T, size(bins, 1))
    for state in sampler.trees
        tree = state.tree
        for i in eachindex(f)
            f[i] += tree.value[leaf_node(tree, bins, i)]
        end
    end
    return f
end

# Quantile by linear interpolation between order statistics (type 7),
# written separately from the package's.
function m3_quantile(x::AbstractVector, p::Real)
    sorted = sort(x)
    n = length(sorted)
    h = (n - 1) * p + 1
    lo = clamp(floor(Int, h), 1, n)
    hi = clamp(lo + 1, 1, n)
    return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo])
end
