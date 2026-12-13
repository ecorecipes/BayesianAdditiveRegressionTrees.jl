# The posterior tree deviance (gap 26 of the superset audit, ported from
# BART.jl's `ptd`): exact checks against an independent dense computation.

using LinearAlgebra: Symmetric, cholesky, logdet
using Random
using SpecialFunctions: loggamma

# The deviance of one draw computed directly: the covariance built entry by
# entry from leaf co-membership (`leaf_node` on rebuilt trees), a dense
# Cholesky factor, the package's `logprior` and the inverse-gamma density.
function _dense_tree_deviance(fit, draw, chain)
    data = fit.data
    n = length(data.y)
    model = fit.model
    forest = fit.forests[chain]
    m = forest.ntrees
    trees = [BART._compact_tree(forest, (draw - 1) * m + t) for t in 1:m]
    leaf = [BART.leaf_node(tree, data.bins, i) for i in 1:n, tree in trees]
    tau = 0.25 / (model.k^2 * model.ntrees)
    s2 = (fit.sigma[draw, chain] / data.transform.scale)^2
    w = fit.weights === nothing ? ones(n) :
        (fit.weight_convention === :precision ? fit.weights : 1 ./ fit.weights .^ 2)
    Sigma = [
        (i == j ? s2 / w[i] : 0.0) + tau * count(t -> leaf[i, t] == leaf[j, t], 1:m)
            for i in 1:n, j in 1:n
    ]
    y = Float64.(data.y)
    loglik = -0.5 * (n * log(2pi) + logdet(cholesky(Symmetric(Sigma))) + y' * (Sigma \ y))
    prior = TreePrior(model)
    ltp = sum(logprior(tree, data, prior) for tree in trees)
    a, b = model.nu / 2, model.nu * model.lambda / 2
    lsp = a * log(b) - loggamma(a) - (a + 1) * log(s2) - b / s2
    return -2 * (loglik + ltp + lsp)
end

@testset "tree_deviance" begin
    X = reshape(collect(0.0:0.05:1.95), 40, 1)
    y = sin.(3 .* vec(X))

    @testset "compact trees rebuild exactly" begin
        fit = bart(X, y; ntrees = 4, nburn = 30, nsave = 5, seed = 11)
        forest = fit.forests[1]
        copy_forest = BART._ForestDraws{Float64}(forest.ntrees, 5)
        for index in 1:(5 * forest.ntrees)
            tree = BART._compact_tree(forest, index)
            @test validate_tree(tree)
            BART._push_tree!(copy_forest, tree)
        end
        @test BART._same_forest(forest, copy_forest)
    end

    @testset "Woodbury and dense paths agree with a direct computation" begin
        # n = 40 rows > leaves (Woodbury path).
        fit = bart(X, y; ntrees = 3, nburn = 30, nsave = 6, nchains = 2, seed = 5)
        d = tree_deviance(fit)
        @test size(d) == (6, 2)
        for chain in 1:2, draw in 1:6
            @test isapprox(
                d[draw, chain], _dense_tree_deviance(fit, draw, chain);
                rtol = 1.0e-10
            )
        end
        # n = 4 rows <= leaves of 20 trees (dense path), with weights.
        Xs = reshape([0.0, 1.0, 2.0, 3.0], 4, 1)
        fit_small = bart(
            Xs, [0.1, 0.5, 0.2, 0.9]; ntrees = 20, nburn = 10, nsave = 4,
            seed = 2, sigest = 0.3, weights = [1.0, 2.0, 0.5, 1.5]
        )
        ds = tree_deviance(fit_small)
        for draw in 1:4
            @test isapprox(
                ds[draw, 1], _dense_tree_deviance(fit_small, draw, 1);
                rtol = 1.0e-10
            )
        end
        fit_sd = bart(
            X, y; ntrees = 3, nburn = 10, nsave = 3, seed = 4,
            weights = fill(1.5, 40), weight_convention = :sd_multiplier
        )
        for draw in 1:3
            @test isapprox(
                tree_deviance(fit_sd)[draw, 1], _dense_tree_deviance(fit_sd, draw, 1);
                rtol = 1.0e-10
            )
        end
    end

    @testset "the two likelihood paths agree" begin
        rng = Random.Xoshiro(3)
        n, ntrees = 7, 3
        columns = hcat(rand(rng, 1:2, n), rand(rng, 3:5, n), rand(rng, 6:6, n))
        yv = randn(rng, n)
        prec = rand(rng, n) .+ 0.5
        # 6 columns < 7 rows takes the Woodbury path; a column count of 7
        # (>= rows) takes the dense path on the same memberships.
        woodbury = BART._tree_marginal_loglik(yv, prec, columns, 6, 0.3, 0.2)
        Sigma = [
            (i == j ? 0.3 / prec[i] : 0.0) +
                0.2 * count(t -> columns[i, t] == columns[j, t], 1:ntrees)
                for i in 1:n, j in 1:n
        ]
        direct = -0.5 * (
            n * log(2pi) + logdet(cholesky(Symmetric(Sigma))) +
                yv' * (Sigma \ yv)
        )
        @test woodbury ≈ direct rtol = 1.0e-12
        @test BART._tree_marginal_loglik(yv, prec, columns, 7, 0.3, 0.2) ≈ direct rtol = 1.0e-12
    end

    @testset "refusals" begin
        labels = Int.(vec(X) .> 1)
        probit = bart(
            X, labels; outcome = ProbitOutcome(), ntrees = 3, nburn = 5, nsave = 3,
            seed = 1
        )
        @test_throws BART.NotImplementedError tree_deviance(probit)
        sparse = bart(
            X, y; ntrees = 3, nburn = 5, nsave = 3, seed = 1,
            split_prior = DirichletSplitPrior()
        )
        @test_throws BART.NotImplementedError tree_deviance(sparse)
        summary = bart(X, y; ntrees = 3, nburn = 5, nsave = 3, seed = 1, retain = :summary)
        @test_throws ArgumentError tree_deviance(summary)
    end
end
