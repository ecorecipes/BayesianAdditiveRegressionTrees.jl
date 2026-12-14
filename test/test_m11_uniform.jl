# Milestone M11 (design note milestones/m11-uniform-models): the model family
# made uniform where it is defined.
#
# - Several chains: for every entry point that gained `nchains`, a seed alone
#   reproduces a run (run this file with `--threads 2` to see the threaded
#   schedule; `Pkg.test` in CI and the milestone's recorded run do), and
#   chain 1 of a run with several chains is the one-chain run of that seed.
# - Observation weights: the weighted conditionals against references formed
#   here without the package (dense normal densities and Gaussian conditioning,
#   quadrature, complete enumeration of a small tree support with
#   tree_reference.jl), and unit weights against the unweighted chain bit for
#   bit. The derivations are in design note specs/observation-weights-models.
# - The draw-based verbs: `predict(...; draws = true)` against the posterior
#   mean, credible intervals against the quantiles of those draws, and the
#   posterior predictive draws against the draws of the mean plus the noise
#   variates of the same generator, exactly.
# - Serialization: every fit type that can be written round-trips bit for bit.
#
# Seeds are fixed and were not selected. Thresholds are 5 Monte Carlo
# standard errors with a separate bound on each standard error.

using LinearAlgebra: Symmetric, cholesky, logdet, I, dot, Diagonal
import Statistics

const M11_Z = 5.0
const _m11_loggamma = BayesianAdditiveRegressionTrees.loggamma

function m11_dense_logpdf(r, C)
    F = cholesky(Symmetric(C))
    z = F.L \ r
    return -length(r) / 2 * log(2pi) - logdet(F) / 2 - dot(z, z) / 2
end

# Batch-means frequencies of the states visited by `step!()`.
function m11_frequencies(step!, nstates; batches = 40, len = 5_000)
    means = zeros(nstates, batches)
    for b in 1:batches, _ in 1:len
        means[step!(), b] += 1 / len
    end
    mean = vec(sum(means; dims = 2)) ./ batches
    se = [sqrt(sum(abs2, means[s, :] .- mean[s]) / (batches - 1) / batches) for s in 1:nstates]
    return mean, se
end

function m11_check_frequencies(mean, se, exact, label)
    z = abs.(mean .- exact) ./ max.(se, 1.0e-12)
    @test maximum(z[exact .> 1.0e-3]) < M11_Z
    @test all(mean[exact .<= 1.0e-3] .< 5.0e-3)
    @test maximum(se) < 0.01
    get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
        println("  ", label, ": worst |z| = ", round(maximum(z[exact .> 1.0e-3]); digits = 2))
    return nothing
end

@testset "uniform models (M11)" begin
    BART = BayesianAdditiveRegressionTrees

    # ── Several chains ──────────────────────────────────────────────────────
    @testset "several chains: a seed reproduces a run" begin
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        z = repeat([0.0, 1.0], 25)
        g = repeat(1:2, 25)
        y = sin.(3 .* vec(X)) .+ 2 .* z
        rows = X[1:3, :]
        cases = [
            (
                "bart_basis", (; kw...) -> bart_basis(
                    X, y, z .+ 1; ntrees = 4, nsave = 8,
                    nburn = 5, kw...
                ), f -> predict(f, rows, [1.0, 2.0, 1.0]; draws = true),
            ),
            (
                "bart_random_effects", (; kw...) -> bart_random_effects(
                    X, y, g; ntrees = 4,
                    nsave = 8, nburn = 5, kw...
                ),
                f -> predict(f, rows, [1, 2, 1]; draws = true),
            ),
            (
                "bart_heteroskedastic", (; kw...) -> bart_heteroskedastic(
                    X, y; ntrees = 4,
                    ntrees_variance = 2, nsave = 8, nburn = 5, kw...
                ),
                f -> predict(f, rows; draws = true),
            ),
            (
                "bcf", (; kw...) -> bcf(
                    X, z, y; propensity = nothing, ntrees_mu = 4,
                    ntrees_tau = 2, nsave = 8, nburn = 5, kw...
                ),
                f -> predict(f, rows, [0.0, 1.0, 1.0]; propensity = nothing, draws = true),
            ),
            (
                "bart_cloglog", (; kw...) -> bart_cloglog(
                    X, Int.(vec(X) .> 0.5); ntrees = 4,
                    nsave = 8, nburn = 5, kw...
                ), f -> predict(f, rows; draws = true),
            ),
            (
                "bart_particle_gibbs", (; kw...) -> bart_particle_gibbs(
                    X,
                    mu -> -sum(abs2, mu .- y) / 2; leaf_sd = 0.5, ntrees = 3, nsave = 8,
                    nburn = 5, kw...
                ), f -> predict(f, rows; draws = true),
            ),
        ]
        for (name, run, draws) in cases
            a = run(; nchains = 3, seed = 21)
            b = run(; nchains = 3, seed = 21)
            one = run(; seed = 21)
            da, db, d1 = draws(a), draws(b), draws(one)
            @test size(da, 2) == 3 && size(d1, 2) == 1
            @test da == db
            @test selectdim(da, 2, 1:1) == d1
            # The other chains differ from the first.
            @test selectdim(da, 2, 2:2) != d1
            @test a.seed == 21 && a.nchains == 3
            # A generator gives a recorded seed that reproduces the run.
            c = run(; nchains = 2, rng = StableRNG(4))
            @test c.seed isa UInt64
            @test draws(run(; nchains = 2, seed = c.seed)) == draws(c)
            @test occursin("x 3 chains", sprint(show, a))
            @test_throws ArgumentError run(; nchains = 0, seed = 1)
        end
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println("  several chains checked with ", Threads.nthreads(), " thread(s)")
    end

    # ── Observation weights: leaf regression on a basis ─────────────────────
    @testset "weights: integrated likelihood of a basis leaf" begin
        rng = StableRNG(31)
        for d in 1:3, trial in 1:4
            n = 7
            X = reshape(collect(1.0:n), n, 1)
            W = randn(rng, n, d)
            A = randn(rng, d, d)
            w = 0.2 .+ 2 .* rand(rng, n)
            convention = isodd(trial) ? :precision : :sd_multiplier
            omega = convention === :precision ? w : 1 ./ w .^ 2
            s = BasisSampler(
                X, randn(rng, n), W; ntrees = 1, seed = trial,
                leaf_covariance = A * A' + 0.3I, sample_sigma2 = false, initial_sigma2 = 0.4,
                weights = w, weight_convention = convention
            )
            @test s.precision ≈ omega
            v = s.sigma2
            S0 = s.leaf_covariance
            r = randn(rng, n)
            s.residual .= r
            rows = [1, 3, 4, 6, 7]
            o = omega[rows]
            got = BART._basis_log_marginal(s, rows) - length(rows) / 2 * log(2pi * v) +
                sum(log, o) / 2 - sum(o .* r[rows] .^ 2) / (2v)
            want = m11_dense_logpdf(
                r[rows],
                v * Diagonal(1 ./ o) + W[rows, :] * S0 * W[rows, :]'
            )
            @test got ≈ want rtol = 1.0e-11
        end
    end

    @testset "weights: conditional of the basis coefficients" begin
        n, d = 9, 2
        X = reshape(collect(1.0:n), n, 1)
        W = hcat(ones(n), collect(range(-1.0, 1.0; length = n)))
        y = [0.3, -0.2, 0.5, 0.1, 0.4, -0.6, 0.2, 0.8, -0.1]
        w = [0.5, 2.0, 1.0, 3.0, 0.7, 1.5, 0.4, 2.5, 1.2]
        s = BasisSampler(
            X, y, W; ntrees = 1, seed = 22, leaf_covariance = [0.5 0.1; 0.1 0.3],
            sample_sigma2 = false, initial_sigma2 = 0.2, weights = w
        )
        v = s.sigma2
        S0 = s.leaf_covariance
        r = copy(s.residual)
        # Gaussian conditioning of beta on r = W beta + e, e ~ N(0, v / w), densely.
        C = W * S0 * W' + v * Diagonal(1 ./ w)
        m = S0 * W' * (C \ r)
        V = S0 - S0 * W' * (C \ (W * S0))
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
            @test abs(mean[a] - m[a]) / sqrt(V[a, a] / draws) < M11_Z
            @test abs(cov[a, a] - V[a, a]) / (sqrt(2 / draws) * V[a, a]) < M11_Z
        end
        # The noise-variance statistic is the weighted sum of squares.
        @test BART._weighted_sum_squares(r, s.precision) ≈ sum(w .* r .^ 2) rtol = 1.0e-14
    end

    @testset "weights: exact posterior of one basis tree" begin
        n = 6
        X = reshape(collect(0.0:(n - 1)), n, 1)
        W = hcat(ones(n), collect(range(-1.0, 1.0; length = n)))
        y = [0.4 * (i > n / 2 ? 1 : -1) * W[i, end] for i in 1:n] .+
            [0.2, -0.3, 0.1, 0.25, -0.15, 0.3]
        w = [0.5, 2.0, 1.0, 3.0, 0.6, 1.4]
        v = 0.15
        kw = (;
            cutpoints = [[0.5, 1.5, 2.5, 3.5, 4.5]], max_depth = 2, sample_sigma2 = false,
            initial_sigma2 = v, weights = w,
        )
        s = BasisSampler(X, y, W; ntrees = 1, seed = 41, kw...)
        S0 = s.leaf_covariance
        r = copy(s.data.y)
        support = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(s.data.cutpoints),
            s.prior.alpha, s.prior.beta, s.prior.max_depth, s.prior.min_leaf_n, ones(1)
        )
        function tree_ll(tree, rows = collect(1:n))
            if tree === nothing
                Ws = W[rows, :]
                return m11_dense_logpdf(r[rows], v * Diagonal(1 ./ w[rows]) + Ws * S0 * Ws')
            end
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
        sample!(s, 1_000)
        mean, se = m11_frequencies(length(trees)) do
            sample!(s, 1)
            index[tree_key(s.trees[1].tree)]
        end
        m11_check_frequencies(mean, se, exact, "weighted basis tree")
    end

    @testset "weights: unit weights reproduce the unweighted fits bit for bit" begin
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        z = repeat([0.0, 1.0], 25)
        g = repeat(1:2, 25)
        y = sin.(3 .* vec(X)) .+ 2 .* z
        u = ones(50)
        a = bart_basis(X, y, z .+ 1; ntrees = 4, nsave = 10, nburn = 10, seed = 5)
        b = bart_basis(X, y, z .+ 1; ntrees = 4, nsave = 10, nburn = 10, seed = 5, weights = u)
        @test a.sigma == b.sigma && a.coefficients == b.coefficients
        @test b.weights == u && b.weight_convention === :precision && a.weight_convention === :none
        a = bart_random_effects(X, y, g; ntrees = 4, nsave = 10, nburn = 10, seed = 5)
        b = bart_random_effects(
            X, y, g; ntrees = 4, nsave = 10, nburn = 10, seed = 5,
            weights = u
        )
        @test a.sigma == b.sigma && a.effects == b.effects
        a = bart_heteroskedastic(
            X, y; ntrees = 4, ntrees_variance = 2, nsave = 10, nburn = 10,
            seed = 5
        )
        b = bart_heteroskedastic(
            X, y; ntrees = 4, ntrees_variance = 2, nsave = 10, nburn = 10,
            seed = 5, weights = u
        )
        @test a.sigma2 == b.sigma2 && conditional_variance(a, X) == conditional_variance(b, X)
        a = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 2, nsave = 10,
            nburn = 10, seed = 5
        )
        b = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 2, nsave = 10,
            nburn = 10, seed = 5, weights = u
        )
        @test a.sigma == b.sigma && cate(a) == cate(b)
        # Standard-deviation multipliers are the precisions 1 / w^2.
        w = 0.5 .+ rand(StableRNG(6), 50)
        a = bart_basis(
            X, y, z .+ 1; ntrees = 4, nsave = 10, nburn = 10, seed = 7,
            weights = w, weight_convention = :sd_multiplier
        )
        b = bart_basis(
            X, y, z .+ 1; ntrees = 4, nsave = 10, nburn = 10, seed = 7,
            weights = 1 ./ w .^ 2
        )
        @test a.sigma ≈ b.sigma rtol = 1.0e-10
        @test_throws ArgumentError bart_basis(X, y, z; nsave = 1, weights = -u)
        @test_throws ArgumentError bart_basis(
            X, y, z; nsave = 1, weights = u,
            weight_convention = :variance
        )
    end

    # ── Observation weights: random effects ─────────────────────────────────
    @testset "weights: random-effects conditionals against Gaussian conditioning" begin
        rng = StableRNG(51)
        for k in 1:2, trial in 1:3
            G, n = 3, 12
            group = repeat(1:G, n ÷ G)
            B = k == 1 ? ones(n, 1) : hcat(ones(n), randn(rng, n))
            omega = 0.3 .+ 2 .* rand(rng, n)
            # Only the conditionals are read (no update), so the kernel's
            # scale move does not enter; the package's default is stated.
            st = BART._RandomEffectsState(
                group, B, G; working_variance = 1.3, shape = 1.0,
                scale = 1.0, precision = omega, scale_move = :composed
            )
            st.alpha .= 0.5 .+ rand(rng, k)
            st.xi .= randn(rng, k, G)
            st.s .= 0.2 .+ rand(rng, k)
            r = randn(rng, n)
            sigma2 = 0.4 + rand(rng)
            noise = sigma2 * Diagonal(1 ./ omega)
            # xi_g given the rest: r_g = W_g D xi_g + (other groups' terms) + e.
            for gg in 1:G
                rows = findall(==(gg), group)
                D = Diagonal(st.alpha)
                A = B[rows, :] * D
                prior = Diagonal(st.s)
                C = A * prior * A' + noise[rows, rows]
                m = prior * A' * (C \ r[rows])
                V = prior - prior * A' * (C \ (A * prior))
                mean, cov = BART._rfx_group_conditional(st, r, sigma2, gg)
                @test mean ≈ m rtol = 1.0e-10
                @test cov ≈ V rtol = 1.0e-10
            end
            # alpha given the xi: r = sum_g W_g diag(xi_g) alpha + e.
            A = zeros(n, k)
            for i in 1:n, a in 1:k
                A[i, a] = B[i, a] * st.xi[a, group[i]]
            end
            prior = 1.3 * Matrix(I, k, k)
            C = A * prior * A' + noise
            m = prior * A' * (C \ r)
            V = prior - prior * A' * (C \ (A * prior))
            mean, cov = BART._rfx_working_conditional(st, r, sigma2)
            @test mean ≈ m rtol = 1.0e-10
            @test cov ≈ V rtol = 1.0e-10
        end
        # The fit passes the sampler's precisions to the block.
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        g = repeat(1:2, 25)
        w = 0.5 .+ rand(StableRNG(8), 50)
        fit = bart_random_effects(
            X, vec(X) .+ g, g; ntrees = 4, nsave = 5, nburn = 5,
            seed = 1, weights = w, weight_convention = :sd_multiplier
        )
        @test fit.weights == w && fit.weight_convention === :sd_multiplier
    end

    # ── Observation weights: the variance ensemble ──────────────────────────
    @testset "weights: variance-ensemble leaf likelihood and exact tree posterior" begin
        X = reshape(collect(1.0:5.0), 5, 1)
        data = BARTData(X, zeros(5))
        ve = BART._VarianceEnsemble(data, TreePrior(), 1, 2.5, 1.5)
        r = [0.3, -1.2, 0.5, 0.9, -0.4]
        omega = [0.5, 2.0, 1.0, 3.0, 0.7]
        gminus = [0.2, -0.1, 0.4, 0.0, -0.3]
        sigma2 = 0.6
        a, b = 2.5, 1.5
        ve.s .= omega .* (r .^ 2 .* exp.(-gminus) ./ sigma2)
        got = BART._variance_leaf_log_marginal(ve, 1:5) -
            sum(0.5 * log(2pi * sigma2 * exp(gminus[i]) / omega[i]) for i in 1:5)
        grid = range(-25, 25; length = 200_001)
        logf = map(grid) do lt
            theta = exp(lt)
            ll = sum(
                -0.5 * log(2pi * sigma2 * exp(gminus[i]) * theta / omega[i]) -
                    omega[i] * r[i]^2 / (2 * sigma2 * exp(gminus[i]) * theta) for i in 1:5
            )
            ll + a * log(b) - _m11_loggamma(a) - (a + 1) * lt - b / theta + lt
        end
        top = maximum(logf)
        @test got ≈ top + log(step(grid) * sum(exp.(logf .- top))) rtol = 1.0e-9

        n = 6
        X = reshape(collect(0.0:(n - 1)), n, 1)
        r = [0.1, -0.15, 0.2, 1.4, -1.8, 1.1]
        omega = [2.0, 0.5, 1.5, 0.4, 1.0, 3.0]
        cutpoints = [[0.5, 1.5, 2.5, 3.5, 4.5]]
        data = BARTData(X, r; cutpoints)
        prior = TreePrior(; max_depth = 2)
        ve = BART._VarianceEnsemble(data, prior, 1, 2.0, 1.5)
        support = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints),
            prior.alpha, prior.beta, prior.max_depth, prior.min_leaf_n, ones(1)
        )
        sigma2 = 0.5
        leaf_ll(rows) = (
            S = sum(omega[i] * r[i]^2 / sigma2 for i in rows; init = 0.0);
            2.0 * log(1.5) - _m11_loggamma(2.0) + _m11_loggamma(2.0 + length(rows) / 2) -
                (2.0 + length(rows) / 2) * log(1.5 + S / 2)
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
        rng = StableRNG(9)
        for _ in 1:1_000
            BART._variance_sweep!(rng, ve, r, sigma2, omega)
        end
        mean, se = m11_frequencies(length(trees)) do
            BART._variance_sweep!(rng, ve, r, sigma2, omega)
            index[tree_key(ve.trees[1].tree)]
        end
        m11_check_frequencies(mean, se, exact, "weighted variance tree")
    end

    @testset "weights: refused where a model has no noise variance to scale" begin
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        y = Int.(vec(X) .> 0.5)
        @test_throws BayesianAdditiveRegressionTrees.NotImplementedError bart_cloglog(
            X, y;
            nsave = 1, weights = ones(50)
        )
        @test_throws ArgumentError bart_random_effects(
            X, vec(X), repeat(1:2, 25); nsave = 1,
            weights = ones(49)
        )
    end

    # ── The draw-based verbs ────────────────────────────────────────────────
    @testset "draw-based verbs against the draws" begin
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        z = repeat([0.0, 1.0], 25)
        g = repeat(1:2, 25)
        y = sin.(3 .* vec(X)) .+ 2 .* z
        rows = X[1:4, :]
        common = (; nsave = 12, nburn = 10, nchains = 2, seed = 3)
        # (fit, positional arguments after X, keywords of predict, noise sd or nothing)
        cases = Any[
            (bart_basis(X, y, z .+ 1; ntrees = 4, common...), ([1.0, 2.0, 1.0, 2.0],), (;)),
            (bart_random_effects(X, y, g; ntrees = 4, common...), ([1, 2, 1, 2],), (;)),
            (
                bcf(X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 2, common...),
                ([0.0, 1.0, 0.0, 1.0],), (; propensity = nothing),
            ),
            (bart_fixed_depth(X, y; max_depth = 2, ntrees = 4, common...), (), (;)),
            (bart_soft(X, y; ntrees = 3, common...), (), (;)),
            (bart_flex(X, y; ntrees = 4, common...), (), (;)),
            (bart_mia(X, y; ntrees = 4, common...), (), (;)),
        ]
        for (fit, extra, kw) in cases
            draws = predict(fit, rows, extra...; draws = true, kw...)
            @test size(draws) == (12, 2, 4)
            @test vec(sum(draws; dims = (1, 2))) ./ 24 ≈ predict(fit, rows, extra...; kw...) rtol = 1.0e-12
            ci = credible_interval(fit, rows, extra...; level = 0.8, kw...)
            for i in 1:4
                q = Statistics.quantile(vec(draws[:, :, i]), [0.1, 0.9])
                @test ci.lower[i] ≈ q[1] rtol = 1.0e-12
                @test ci.upper[i] ≈ q[2] rtol = 1.0e-12
            end
            sd = sigma(fit)
            @test size(sd) == (12, 2)
            pp = posterior_predictive(fit, rows, extra...; rng = StableRNG(5), kw...)
            want = copy(draws)
            rng = StableRNG(5)
            for i in 1:4, c in 1:2, d in 1:12
                want[d, c, i] += sd[d, c] * randn(rng)
            end
            @test pp == want
            band = predictive_interval(fit, rows, extra...; level = 0.8, rng = StableRNG(5), kw...)
            for i in 1:4
                q = Statistics.quantile(vec(want[:, :, i]), [0.1, 0.9])
                @test band.lower[i] ≈ q[1] rtol = 1.0e-12
                @test band.upper[i] ≈ q[2] rtol = 1.0e-12
            end
        end
        # The heteroskedastic fit: draws of the mean, and predictive draws with
        # each draw's conditional variance at the row.
        fit = bart_heteroskedastic(X, y; ntrees = 4, ntrees_variance = 2, common...)
        draws = predict(fit, rows; draws = true)
        @test vec(sum(draws; dims = (1, 2))) ./ 24 ≈ predict(fit, rows) rtol = 1.0e-12
        ci = credible_interval(fit, rows)
        @test all(ci.lower .<= predict(fit, rows) .<= ci.upper)
        v = conditional_variance(fit, rows)
        pp = posterior_predictive(fit, rows; rng = StableRNG(6))
        rng = StableRNG(6)
        want = zeros(4, 24)
        for k in 1:24, i in 1:4
            c, d = divrem(k - 1, 12)
            want[i, k] = draws[d + 1, c + 1, i] + sqrt(v[i, k]) * randn(rng)
        end
        @test pp ≈ want rtol = 1.0e-12
        band = predictive_interval(fit, rows; rng = StableRNG(6))
        @test band.lower ≈ [Statistics.quantile(want[i, :], 0.025) for i in 1:4] rtol = 1.0e-12
        # Probit fits: Bernoulli predictive draws, no predictive interval.
        labels = Float64.(vec(X) .> 0.5)
        fit = bart_soft(X, labels; outcome = ProbitOutcome(), ntrees = 3, common...)
        pp = posterior_predictive(fit, rows; rng = StableRNG(7))
        @test all(x -> x == 0 || x == 1, pp)
        @test_throws ArgumentError predictive_interval(fit, rows)
        @test_throws ArgumentError sigma(fit)
        # Vector outcomes: intervals per component.
        fit = bart_cloglog(X, Int.(vec(X) .> 0.5); ntrees = 3, common...)
        ci = credible_interval(fit, rows)
        draws = predict(fit, rows; draws = true)
        @test size(ci.lower) == (4, 2)
        @test ci.lower[2, 1] ≈ Statistics.quantile(vec(draws[:, :, 2, 1]), 0.025) rtol = 1.0e-12
        @test predict(fit, rows) ≈ dropdims(sum(draws; dims = (1, 2)); dims = (1, 2)) ./ 24 rtol = 1.0e-12
        fit = bart_multivariate(X, hcat(y, -y); max_depth = 2, ntrees = 3, common...)
        @test size(credible_interval(fit, rows).upper) == (4, 2)
        fit = bart_particle_gibbs(
            X, mu -> -sum(abs2, mu .- y) / 2; leaf_sd = 0.5, ntrees = 3,
            common...
        )
        draws = predict(fit, rows; draws = true)
        @test size(draws) == (12, 2, 4)
        @test credible_interval(fit, rows).upper[1] ≈
            Statistics.quantile(vec(draws[:, :, 1]), 0.975) rtol = 1.0e-12
    end

    # ── Serialization of every fit type ─────────────────────────────────────
    @testset "save_fit and load_fit for every fit type" begin
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        z = repeat([0.0, 1.0], 25)
        g = repeat(["a", "b"], 25)
        y = sin.(3 .* vec(X)) .+ 2 .* z
        times = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 6.0, 7.0, 7.0, 8.0]
        status = [1, 2, 0, 1, 2, 1, 0, 2, 1, 1, 2, 0]
        small = (; nsave = 5, nburn = 5, seed = 1)
        fits = Any[
            bart_basis(X, y, z .+ 1; ntrees = 3, nchains = 2, weights = 1 .+ z, small...),
            bart_random_effects(X, y, g; ntrees = 3, small...),
            bart_heteroskedastic(X, y; ntrees = 3, ntrees_variance = 2, small...),
            bcf(X, z, y; propensity = fill(0.5, 50), ntrees_mu = 3, ntrees_tau = 2, small...),
            bart_cloglog(X, Int.(vec(X) .> 0.5); ntrees = 3, small...),
            bart_multinomial(X, repeat(1:3, 17)[1:50]; ntrees = 3, small...),
            bart_survival(
                1 .+ round.(Int, 5 .* vec(X)), Int.(isodd.(1:50)), X; ntrees = 3,
                small...
            ),
            bart_competing_risks(times, status; ntrees = 3, small...),
            bart_recurrent(
                [1.0 3.0 6.0; 2.0 5.0 NaN; 2.0 4.0 7.0; 1.0 6.0 NaN],
                [1 1 0; 1 0 0; 1 1 0; 1 0 0]; ntrees = 3, small...
            ),
            bart_aft(
                collect(1.0:20.0), Int.(isodd.(1:20)), reshape(collect(0.05:0.05:1.0), 20, 1);
                ntrees = 3, small...
            ),
            bart_fixed_depth(X, y; max_depth = 2, ntrees = 3, small...),
            bart_fixed_depth(
                Float32.(X), Float32.(y); max_depth = 2, ntrees = 3,
                float_type = Float32, small...
            ),
            bart_multivariate(X, hcat(y, -y); max_depth = 2, ntrees = 3, small...),
            bart_soft(X, y; ntrees = 3, small...),
            bart_flex((g = g,), y; ntrees = 3, small...),
            bart_mia(X, y; ntrees = 3, small...),
            bart_bma(
                hcat(vec(X), cos.(1:50)), ifelse.(vec(X) .< 0.5, 0.0, 1.0) .+
                    0.01 .* sin.(1:50); ntrees = 2
            ),
            bart_particle_gibbs(
                X, mu -> -sum(abs2, mu .- y) / 2; leaf_sd = 0.5, ntrees = 3,
                small...
            ),
        ]
        for fit in fits, format in (:binary, :json)
            io = IOBuffer()
            save_fit(io, fit; format = format)
            bytes = take!(io)
            loaded = load_fit(IOBuffer(bytes))
            @test typeof(loaded) == typeof(fit)
            # Every field, bit for bit: the documents of the two are equal.
            @test isequal(BART._fit_document(loaded)["fit"], BART._fit_document(fit)["fit"])
            again = IOBuffer()
            save_fit(again, loaded; format = format)
            @test take!(again) == bytes
        end
        # Predictions of a loaded fit are those of the original.
        fit = fits[1]
        io = IOBuffer()
        save_fit(io, fit)
        loaded = load_fit(seekstart(io))
        @test predict(loaded, X, z .+ 1; draws = true) == predict(fit, X, z .+ 1; draws = true)
        @test sprint(show, loaded) == sprint(show, fit)
        mktempdir() do dir
            path = joinpath(dir, "soft.bart")
            @test save_fit(path, fits[14]) == path
            @test predict(load_fit(path), X) == predict(fits[14], X)
        end
        # A damaged tree is rejected.
        document = BART._fit_document(fits[1])
        tree = document["fit"]["fields"]["trees"]["items"][1]["items"][1]["fields"]
        tree["nleaves"]["v"] += 1
        @test_throws ArgumentError BART._fit_from_document(document)
        # A version 2 record must hold a BARTFit.
        document = BART._fit_document(fits[2])
        document["version"] = 2
        # As a version 2 record would be written: without the fields added later.
        BART._strip_added_fields!(document["fit"], 3)
        @test occursin(
            "does not hold a BARTFit",
            sprint(
                showerror, try
                    BART._fit_from_document(document)
                catch e
                    e
                end
            )
        )
    end
end
