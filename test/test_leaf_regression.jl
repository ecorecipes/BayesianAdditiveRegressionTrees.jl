# Leaf regression on a basis, native sampler (milestone M7, src/leafregression.jl).
#
# The authority is the mathematics, computed here without the package:
#
# - the integrated likelihood of a leaf against the log density of the
#   marginal normal N(r; 0, v I + W Sigma0 W') formed densely, and, for a
#   basis of ones, against the constant-leaf kernel of the package;
# - the conditional of a leaf's coefficients, N(P^-1 b, P^-1), against Monte
#   Carlo draws of the sampler's own update;
# - the exact posterior over trees at a fixed noise variance, by enumerating
#   every tree of a small support (tree_reference.jl) with its prior, for one
#   tree and for the joint state of two trees, whose integrated likelihood is
#   the dense normal of the whole response with every coefficient integrated;
#   the sampler's long-run frequencies must match within 5 Monte Carlo
#   standard errors (batch means), each standard error itself bounded.
#
# Seeds are fixed and were not selected.

using LinearAlgebra: Symmetric, cholesky, logdet, I, dot

const LR_BATCHES = 40
const LR_Z = 5.0

# log N(r; 0, C), densely.
function lr_dense_logpdf(r, C)
    F = cholesky(Symmetric(C))
    z = F.L \ r
    return -length(r) / 2 * log(2pi) - logdet(F) / 2 - dot(z, z) / 2
end

# The log marginal likelihood of a tree's leaves under the basis model.
function lr_tree_loglik(support, tree, r, W, Sigma0, v, rows = collect(axes(support.X, 1)))
    if tree === nothing
        Ws = W[rows, :]
        return lr_dense_logpdf(r[rows], v * I + Ws * Sigma0 * Ws')
    end
    variable, k, left, right = tree
    left_rows, right_rows = TreeReference.split_rows(support, rows, variable, k)
    return lr_tree_loglik(support, left, r, W, Sigma0, v, left_rows) +
        lr_tree_loglik(support, right, r, W, Sigma0, v, right_rows)
end

# The design of one tree: row i carries its basis row in the block of its leaf.
function lr_design(support, tree, W)
    n, d = size(W)
    leaves_of = Vector{Int}(undef, n)
    count = Ref(0)
    function walk(t, rows)
        if t === nothing
            count[] += 1
            leaves_of[rows] .= count[]
            return
        end
        variable, k, left, right = t
        l, r = TreeReference.split_rows(support, rows, variable, k)
        walk(left, l)
        return walk(right, r)
    end
    walk(tree, collect(1:n))
    D = zeros(n, d * count[])
    for i in 1:n
        D[i, ((leaves_of[i] - 1) * d + 1):(leaves_of[i] * d)] = W[i, :]
    end
    return D, count[]
end

# Batch means of state indicators from a chain; returns the means and the
# standard errors over batches.
function lr_batch_stats(indicator!, nstates, batches, length_)
    means = zeros(nstates, batches)
    for b in 1:batches, _ in 1:length_
        state = indicator!()
        means[state, b] += 1 / length_
    end
    mean = vec(sum(means; dims = 2)) ./ batches
    se = [sqrt(sum(abs2, means[s, :] .- mean[s]) / (batches - 1) / batches) for s in 1:nstates]
    return mean, se
end

@testset "Leaf regression on a basis (M7)" begin
    BART = BayesianAdditiveRegressionTrees

    @testset "integrated likelihood of a leaf" begin
        rng = StableRNG(11)
        for d in 1:3, trial in 1:5
            n = 7
            X = reshape(collect(1.0:n), n, 1)
            W = randn(rng, n, d)
            A = randn(rng, d, d)
            Sigma0 = A * A' + 0.3I
            s = BasisSampler(
                X, randn(rng, n), W; ntrees = 1, seed = trial,
                leaf_covariance = Sigma0, sample_sigma2 = false, initial_sigma2 = 0.4
            )
            v = s.sigma2
            S0 = s.leaf_covariance              # transformed scale
            r = randn(rng, n)
            s.residual .= r
            rows = [1, 3, 4, 6, 7]
            got = BART._basis_log_marginal(s, rows) - length(rows) / 2 * log(2pi * v) -
                sum(abs2, r[rows]) / (2v)
            want = lr_dense_logpdf(r[rows], v * I + W[rows, :] * S0 * W[rows, :]')
            @test got ≈ want rtol = 1.0e-11
        end
        # A basis of ones is the constant-leaf model with leaf variance tau2.
        X = reshape(collect(1.0:6.0), 6, 1)
        s = BasisSampler(
            X, [0.1, -0.3, 0.7, 0.2, -0.5, 0.9], ones(6); ntrees = 4,
            seed = 1, sample_sigma2 = false, initial_sigma2 = 0.25
        )
        r = [0.4, -0.1, 0.3, -0.8, 0.6, 0.05]
        s.residual .= r
        tau2 = BART._leaf_variance(s.model)
        @test s.leaf_covariance ≈ fill(tau2, 1, 1)
        rows = 1:6
        @test BART._basis_log_marginal(s, rows) - 3 * log(2pi * 0.25) - sum(abs2, r) / 0.5 ≈
            leaf_log_marginal(leaf_sufficient_stats(r, rows), 0.25, tau2) rtol = 1.0e-12
    end

    @testset "conditional of the coefficients" begin
        n, d = 9, 2
        X = reshape(collect(1.0:n), n, 1)
        W = hcat(ones(n), collect(range(-1.0, 1.0; length = n)))
        y = [0.3, -0.2, 0.5, 0.1, 0.4, -0.6, 0.2, 0.8, -0.1]
        Sigma0 = [0.5 0.1; 0.1 0.3]
        s = BasisSampler(
            X, y, W; ntrees = 1, seed = 21, leaf_covariance = Sigma0,
            sample_sigma2 = false, initial_sigma2 = 0.2
        )
        v = s.sigma2
        S0 = s.leaf_covariance
        r = copy(s.residual)                   # the transformed response; the tree is a root
        P = inv(S0) + W' * W ./ v
        V = inv(P)
        m = V * (W' * r ./ v)
        draws = 40_000
        sums = zeros(d)
        squares = zeros(d, d)
        for _ in 1:draws
            BART._basis_draw_leaves!(s, 1)
            beta = s.coefficients[1][:, 1]
            sums .+= beta
            squares .+= (beta .- m) * (beta .- m)'
        end
        mean = sums ./ draws
        cov = squares ./ draws
        for a in 1:d
            se = sqrt(V[a, a] / draws)
            @test abs(mean[a] - m[a]) / se < LR_Z
            # The variance of a sample variance of normals is 2 V^2 / draws.
            @test abs(cov[a, a] - V[a, a]) / (sqrt(2 / draws) * V[a, a]) < LR_Z
        end
        se12 = sqrt((V[1, 1] * V[2, 2] + V[1, 2]^2) / draws)
        @test abs(cov[1, 2] - V[1, 2]) / se12 < LR_Z
    end

    # A one-predictor problem whose posterior spreads over many trees.
    function lr_problem(; n, d, cutpoints, max_depth, v, seed_data)
        rng = StableRNG(seed_data)
        X = reshape(collect(0.0:(n - 1)), n, 1)
        W = d == 1 ? reshape(collect(range(0.5, 1.5; length = n)), n, 1) :
            hcat(ones(n), collect(range(-1.0, 1.0; length = n)))
        y = [0.4 * (i > n / 2 ? 1 : -1) * W[i, end] for i in 1:n] .+ 0.3 .* randn(rng, n)
        kw = (; cutpoints, max_depth, sample_sigma2 = false, initial_sigma2 = v)
        s = BasisSampler(X, y, W; ntrees = 1, seed = 0, kw...)
        support = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(s.data.cutpoints),
            s.prior.alpha, s.prior.beta, s.prior.max_depth, s.prior.min_leaf_n, ones(1)
        )
        return (; X, y, W, kw, support, r = copy(s.data.y), S0 = s.leaf_covariance)
    end

    @testset "exact posterior of one tree, $d basis columns" for d in (1, 2)
        p = lr_problem(;
            n = 6, d, cutpoints = [[0.5, 1.5, 2.5, 3.5, 4.5]], max_depth = 2,
            v = 0.15, seed_data = 30 + d
        )
        trees = TreeReference.enumerate_trees(p.support)
        logp = [log(prior) for (_, prior) in trees]
        ll = [lr_tree_loglik(p.support, tree, p.r, p.W, p.S0, 0.15) for (tree, _) in trees]
        exact = TreeReference.posterior(logp, ll).probabilities
        index = Dict(TreeReference.key(tree) => i for (i, (tree, _)) in enumerate(trees))
        @test sum(exact) ≈ 1
        # The posterior is spread: several trees carry real mass.
        @test count(>(0.02), exact) >= 4
        s = BasisSampler(p.X, p.y, p.W; ntrees = 1, seed = 40 + d, p.kw...)
        sample!(s, 1_000)
        mean, se = lr_batch_stats(length(trees), LR_BATCHES, 5_000) do
            sample!(s, 1)
            index[tree_key(s.trees[1].tree)]
        end
        z = abs.(mean .- exact) ./ max.(se, 1.0e-12)
        @test maximum(z[exact .> 1.0e-3]) < LR_Z
        @test all(mean[exact .<= 1.0e-3] .< 5.0e-3)
        @test maximum(se) < 0.01
        # Backlog gap 11: the exact chain started by ten grow-from-root
        # sweeps (and nothing else) targets the same posterior.
        w = BasisSampler(p.X, p.y, p.W; ntrees = 1, seed = 140 + d, p.kw...)
        grow_from_root!(w, 10)
        @test w.nsweeps == 10
        mean_w, se_w = lr_batch_stats(length(trees), LR_BATCHES, 5_000) do
            sample!(w, 1)
            index[tree_key(w.trees[1].tree)]
        end
        z_w = abs.(mean_w .- exact) ./ max.(se_w, 1.0e-12)
        @test maximum(z_w[exact .> 1.0e-3]) < LR_Z
        @test all(mean_w[exact .<= 1.0e-3] .< 5.0e-3)
        @test maximum(se_w) < 0.01
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  basis, $d columns, exact chain after grow-from-root: worst |z| = ",
            round(maximum(z_w[exact .> 1.0e-3]); digits = 2)
        )
    end

    @testset "exact joint posterior of two trees" begin
        p = lr_problem(;
            n = 6, d = 2, cutpoints = [[1.5, 2.5, 3.5]], max_depth = 1, v = 0.2,
            seed_data = 50
        )
        trees = TreeReference.enumerate_trees(p.support)
        nt = length(trees)
        # Joint log likelihood with every coefficient of both trees integrated.
        logpost = zeros(nt, nt)
        for (i, (t1, p1)) in enumerate(trees), (j, (t2, p2)) in enumerate(trees)
            D1, l1 = lr_design(p.support, t1, p.W)
            D2, l2 = lr_design(p.support, t2, p.W)
            C = 0.2 * I + D1 * kron(Matrix(I, l1, l1), p.S0) * D1' +
                D2 * kron(Matrix(I, l2, l2), p.S0) * D2'
            logpost[i, j] = log(p1) + log(p2) + lr_dense_logpdf(p.r, C)
        end
        exact = exp.(logpost .- maximum(logpost))
        exact ./= sum(exact)
        index = Dict(TreeReference.key(tree) => i for (i, (tree, _)) in enumerate(trees))
        s = BasisSampler(p.X, p.y, p.W; ntrees = 2, seed = 60, p.kw...)
        sample!(s, 1_000)
        mean, se = lr_batch_stats(nt * nt, LR_BATCHES, 5_000) do
            sample!(s, 1)
            (index[tree_key(s.trees[2].tree)] - 1) * nt + index[tree_key(s.trees[1].tree)]
        end
        want = vec(exact)
        z = abs.(mean .- want) ./ max.(se, 1.0e-12)
        @test maximum(z[want .> 1.0e-3]) < LR_Z
        @test all(mean[want .<= 1.0e-3] .< 5.0e-3)
        @test maximum(se) < 0.01
    end

    @testset "fits, predictions and determinism" begin
        X = reshape(collect(0.0:0.025:0.975), 40, 1)
        w = repeat([-1.0, 1.0], 20)
        y = ifelse.(vec(X) .< 0.5, 2.0, -2.0) .* w
        a = bart_basis(X, y, w; ntrees = 8, nsave = 100, nburn = 100, seed = 7)
        b = bart_basis(X, y, w; ntrees = 8, nsave = 100, nburn = 100, seed = 7)
        @test sigma(a) == sigma(b)
        @test a.seed == 7
        beta = basis_coefficients(a, X)
        @test size(beta) == (1, 40, 100)
        slope = vec(sum(beta; dims = 3)) ./ 100
        @test all(slope[vec(X) .< 0.45] .> 1.5)
        @test all(slope[vec(X) .> 0.55] .< -1.5)
        # The posterior mean fit is the offset plus the basis times the mean
        # coefficient.
        @test fitted(a) ≈ a.data.transform.offset .+ w .* slope
        @test predict(a, X, w) ≈ fitted(a)
        @test predict(a, [0.2; 0.8;;], [1.0, 1.0]) ≈ a.data.transform.offset .+ slope[[9, 33]]
        # Unseeded runs record the seed they drew, which reproduces them.
        c = bart_basis(X, y, w; ntrees = 3, nsave = 5, nburn = 5)
        @test c.seed isa UInt64
        @test sigma(bart_basis(X, y, w; ntrees = 3, nsave = 5, nburn = 5, seed = c.seed)) ==
            sigma(c)
        # A sampler's fit and the fit at the same rows agree.
        s = BasisSampler(X, y, hcat(ones(40), w); ntrees = 4, seed = 9)
        sample!(s, 10)
        @test predict(s, X, hcat(ones(40), w)) ≈ fitted(s)
        @test s.nsweeps == 10
        r = s.data.y .- BART._basis_forest_fit(
            (t.tree for t in s.trees), s.coefficients,
            s.data.bins, s.basis
        )
        @test s.residual ≈ r atol = 1.0e-12
        @test sprint(show, s) ==
            "BasisSampler(40 observations, 1 predictors, 2 basis columns, 4 trees, 10 sweeps)"
    end

    @testset "argument errors" begin
        X = reshape(collect(1.0:10.0), 10, 1)
        y = collect(1.0:10.0)
        @test_throws ArgumentError BasisSampler(X, y, ones(9))
        @test_throws ArgumentError BasisSampler(X, y, fill(NaN, 10))
        @test_throws ArgumentError BasisSampler(X, y, ones(10); leaf_covariance = [1.0 0; 0 1])
        @test_throws ArgumentError BasisSampler(
            X, y, ones(10, 2);
            leaf_covariance = [1.0 2.0; 2.0 1.0]
        )
        @test_throws ArgumentError BasisSampler(X, y, ones(10); sample_sigma2 = 1)
        @test_throws ArgumentError BasisSampler(X, y, ones(10); seed = 1, rng = StableRNG(1))
        s = BasisSampler(X, y, ones(10); ntrees = 2, seed = 1)
        @test_throws ArgumentError sample!(s, -1)
        @test_throws ArgumentError predict(s, X, ones(10, 2))
        @test_throws ArgumentError bart_basis(X, y, ones(10); nsave = 0)
    end
end
