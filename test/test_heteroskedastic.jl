# The native variance ensemble (milestone M7, part 3): the integrated
# likelihood of a leaf against numerical integration, the leaf draws against
# their inverse-gamma conditional, the exact posterior over the trees of a
# small support (tree_reference.jl, which does not use the package), and the
# behaviour of `bart_heteroskedastic`. Seeds are fixed and were not selected.

const _ht_loggamma = BayesianAdditiveRegressionTrees.loggamma

@testset "heteroskedastic BART (M7)" begin
    BART = BayesianAdditiveRegressionTrees

    function variance_ensemble(
            X, y; ntrees = 1, shape = 3.0, scale = 2.0, cutpoints = nothing,
            max_depth = nothing, min_leaf_n = 1
        )
        data = BARTData(X, y; cutpoints)
        prior = TreePrior(; max_depth, min_leaf_n)
        return BART._VarianceEnsemble(data, prior, ntrees, shape, scale), data, prior
    end

    @testset "integrated likelihood of a leaf" begin
        rng = StableRNG(5)
        for trial in 1:6
            n = 2 + trial
            X = reshape(collect(1.0:n), n, 1)
            a, b = 1.5 + trial / 2, 0.5 + trial / 4
            ve, _, _ = variance_ensemble(X, randn(rng, n); shape = a, scale = b)
            r = randn(rng, n)
            gminus = 0.5 .* randn(rng, n)
            sigma2 = 0.3 + rand(rng)
            ve.s .= r .^ 2 .* exp.(-gminus) ./ sigma2
            got = BART._variance_leaf_log_marginal(ve, 1:n) -
                sum(0.5 * log(2pi * sigma2 * exp(gi)) for gi in gminus)
            # Quadrature over log(theta) of prod N(r; 0, sigma2 e^g theta) IG(theta; a, b).
            grid = range(-25, 25; length = 200_001)
            h = step(grid)
            logf = map(grid) do lt
                theta = exp(lt)
                ll = sum(
                    -0.5 * log(2pi * sigma2 * exp(gminus[i]) * theta) -
                        r[i]^2 / (2 * sigma2 * exp(gminus[i]) * theta) for i in 1:n
                )
                ll + a * log(b) - _ht_loggamma(a) - (a + 1) * lt - b / theta + lt
            end
            top = maximum(logf)
            want = top + log(h * sum(exp.(logf .- top)))
            @test got ≈ want rtol = 1.0e-9
        end
    end

    @testset "leaf draws against the inverse-gamma conditional" begin
        X = reshape(collect(1.0:6.0), 6, 1)
        ve, _, _ = variance_ensemble(X, zeros(6); shape = 3.0, scale = 2.0)
        ve.s .= [0.5, 1.5, 0.2, 2.0, 0.9, 1.1]
        shape, rate = 3.0 + 6 / 2, 2.0 + sum(ve.s) / 2
        rng = StableRNG(6)
        draws = 100_000
        theta = Vector{Float64}(undef, draws)
        for k in 1:draws
            BART._variance_draw_leaves!(rng, ve, 1)
            theta[k] = exp(ve.trees[1].tree.value[1])
        end
        m = rate / (shape - 1)
        v = rate^2 / ((shape - 1)^2 * (shape - 2))
        @test abs(sum(theta) / draws - m) / sqrt(v / draws) < 5
        # E[1/theta] = shape / rate: the gamma side of the draw.
        inv_mean = sum(1 ./ theta) / draws
        @test abs(inv_mean - shape / rate) / sqrt(shape / rate^2 / draws) < 5
    end

    @testset "exact posterior over the trees of a variance ensemble of one tree" begin
        n = 6
        X = reshape(collect(0.0:(n - 1)), n, 1)
        r = [0.1, -0.15, 0.2, 1.4, -1.8, 1.1]       # small then large residuals
        sigma2 = 0.5
        a, b = 2.0, 1.5
        cutpoints = [[0.5, 1.5, 2.5, 3.5, 4.5]]
        ve, data, prior = variance_ensemble(X, r; shape = a, scale = b, cutpoints, max_depth = 2)
        support = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints),
            prior.alpha, prior.beta, prior.max_depth, prior.min_leaf_n, ones(1)
        )
        leaf_ll(rows) = (
            S = sum(r[i]^2 / sigma2 for i in rows; init = 0.0);
            a * log(b) - _ht_loggamma(a) + _ht_loggamma(a + length(rows) / 2) -
                (a + length(rows) / 2) * log(b + S / 2)
        )
        function tree_ll(tree, rows = collect(1:n))
            tree === nothing && return leaf_ll(rows)
            variable, k, left, right = tree
            lrows, rrows = TreeReference.split_rows(support, rows, variable, k)
            return tree_ll(left, lrows) + tree_ll(right, rrows)
        end
        trees = TreeReference.enumerate_trees(support)
        exact = TreeReference.posterior(
            [log(p) for (_, p) in trees],
            [tree_ll(t) for (t, _) in trees]
        ).probabilities
        @test count(>(0.02), exact) >= 4
        index = Dict(TreeReference.key(t) => i for (i, (t, _)) in enumerate(trees))
        rng = StableRNG(7)
        for _ in 1:1_000
            BART._variance_sweep!(rng, ve, r, sigma2)
        end
        batches, len = 40, 5_000
        means = zeros(length(trees), batches)
        for bch in 1:batches, _ in 1:len
            BART._variance_sweep!(rng, ve, r, sigma2)
            means[index[tree_key(ve.trees[1].tree)], bch] += 1 / len
        end
        mean = vec(sum(means; dims = 2)) ./ batches
        se = [
            sqrt(sum(abs2, means[s, :] .- mean[s]) / (batches - 1) / batches)
                for s in eachindex(mean)
        ]
        z = abs.(mean .- exact) ./ max.(se, 1.0e-12)
        @test maximum(z[exact .> 1.0e-3]) < 5
        @test all(mean[exact .<= 1.0e-3] .< 5.0e-3)
        @test maximum(se) < 0.01
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  variance ensemble, exact posterior: worst |z| = ",
            round(maximum(z[exact .> 1.0e-3]); digits = 2)
        )
        # With the variance of every leaf fixed at sigma2 (a homoskedastic
        # likelihood) the posterior would differ: the check can fail.
        homo = TreeReference.posterior(
            [log(p) for (_, p) in trees],
            [sum(-r[i]^2 / (2sigma2) for i in 1:n) for _ in trees]
        ).probabilities
        @test maximum(abs.(mean .- homo) ./ max.(se, 1.0e-12)) > 20

        # Backlog gap 11: the exact sweeps started by ten grow-from-root
        # sweeps of the variance ensemble (and no other burn-in) target the
        # same posterior.
        warm, _, _ = variance_ensemble(X, r; shape = a, scale = b, cutpoints, max_depth = 2)
        rng = StableRNG(8)
        workspace = BART._GFRKernelWorkspace(data, 2)
        for _ in 1:10
            BART._variance_gfr_sweep!(
                rng, warm, r, sigma2, Float64[], workspace, nothing,
                ones(n)
            )
        end
        # Twice the length of the chain above (its standard errors are at the
        # bound of 0.01 at that length).
        len_w = 2 * len
        means = zeros(length(trees), batches)
        for bch in 1:batches, _ in 1:len_w
            BART._variance_sweep!(rng, warm, r, sigma2)
            means[index[tree_key(warm.trees[1].tree)], bch] += 1 / len_w
        end
        mean = vec(sum(means; dims = 2)) ./ batches
        se = [
            sqrt(sum(abs2, means[s, :] .- mean[s]) / (batches - 1) / batches)
                for s in eachindex(mean)
        ]
        z = abs.(mean .- exact) ./ max.(se, 1.0e-12)
        @test maximum(z[exact .> 1.0e-3]) < 5
        @test all(mean[exact .<= 1.0e-3] .< 5.0e-3)
        @test maximum(se) < 0.01
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  variance ensemble after grow-from-root: worst |z| = ",
            round(maximum(z[exact .> 1.0e-3]); digits = 2)
        )
    end

    @testset "bart_heteroskedastic" begin
        X = reshape(collect(0.005:0.01:0.995), 100, 1)
        y = sin.(6 .* vec(X)) .+ (0.05 .+ vec(X)) .* cos.(97 .* (1:100))
        fit = bart_heteroskedastic(
            X, y; ntrees = 20, ntrees_variance = 10, nsave = 300,
            nburn = 300, seed = 11
        )
        v = vec(sum(conditional_variance(fit, [0.1; 0.5; 0.9;;]); dims = 2)) ./ 300
        @test v[1] < v[2] < v[3]
        @test v[3] > 4 * v[1]
        @test maximum(abs, fitted(fit) .- sin.(6 .* vec(X))) < 0.6
        @test predict(fit, X) ≈ fitted(fit)
        Y = posterior_predictive(fit, X; rng = StableRNG(12))
        @test size(Y) == (100, 300)
        # The spread of the predictive draws follows the conditional variance.
        @test sum(abs2, Y[90, :] .- sum(Y[90, :]) / 300) > 4 * sum(abs2, Y[10, :] .- sum(Y[10, :]) / 300)
        again = bart_heteroskedastic(
            X, y; ntrees = 20, ntrees_variance = 10, nsave = 300,
            nburn = 300, seed = 11
        )
        @test conditional_variance(again, X) == conditional_variance(fit, X)
        @test fit.shape ≈ 10 / 2.25 + 0.5 && fit.scale ≈ 10 / 2.25
        @test sprint(show, fit) == "HeteroskedasticFit(300 draws, 20 mean trees, 10 variance trees)"
        unseeded = bart_heteroskedastic(X, y; ntrees = 3, ntrees_variance = 2, nsave = 2, nburn = 0)
        @test unseeded.seed isa UInt64
        # Observation weights are supported since M11 (test_m11_uniform.jl);
        # prior_only is not.
        @test_throws BART.NotImplementedError bart_heteroskedastic(
            X, y; nsave = 1,
            prior_only = true
        )
        @test_throws ArgumentError bart_heteroskedastic(X, y; nsave = 1, weights = ones(99))
        @test_throws BART.NotImplementedError bart_heteroskedastic(
            X, y; nsave = 1,
            outcome = ProbitOutcome()
        )
        @test_throws ArgumentError bart_heteroskedastic(X, y; nsave = 1, ntrees_variance = 0)
        @test_throws ArgumentError bart_heteroskedastic(X, y; nsave = 1, variance_shape = -1)
    end
end
