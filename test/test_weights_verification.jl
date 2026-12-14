# Independent verification of design note specs/observation-weights-models
# (report: design note specs/observation-weights-models-verification).
#
# The checks here do not reuse the specification's argument. They are:
#
# - Replication, exactly. For integer precisions the weighted kernels of the
#   leaf-regression and random-effects conditionals equal those of the
#   unweighted model with every row repeated omega_i times (same grid, same
#   noise variance), at 1e-11; and the weighted constant-leaf kernel (block 1
#   of the composite models) gives the same Metropolis-Hastings ratios. The
#   noise-variance and variance-forest conditionals are NOT those of
#   replicated rows (precision weights are not frequency weights); the test
#   states the difference.
# - Replication, statistically: the unweighted sampler on replicated rows
#   with the noise variance fixed against the exact weighted posterior of one
#   basis tree, formed with dense normal densities.
# - Scale: multiplying every precision by c = 4 and the noise prior's scale
#   by 4 (sigest by 2) gives the same trees and leaves and noise variances
#   times 4, bit for bit, in all four models (derived here, not claimed by
#   the specification).
# - Geweke joint-distribution tests with weights: a successive-conditional
#   chain (posterior sweep, then fresh data from the weighted likelihood)
#   must have the prior as its marginal. Run for the leaf-regression sampler,
#   the constant-leaf sampler, the variance ensemble, the random-effects
#   block, and the full heteroskedastic and BCF sweeps (mirrors tied bit for
#   bit to bart_heteroskedastic and bcf). Each has a negative control: the
#   same chain with data drawn under the other convention (variance
#   sigma2 * omega) must fail.
#
# Seeds are fixed and were not selected. Thresholds: 5 Monte Carlo standard
# errors with a separate bound on each standard error.

using LinearAlgebra: Symmetric, cholesky, logdet, I, dot, Diagonal
import Statistics

const WV_Z = 5.0

wv_nleaves(::Nothing) = 1
wv_nleaves(tree::Tuple) = wv_nleaves(tree[3]) + wv_nleaves(tree[4])

# The prior distribution of the number of leaves of one tree (1..maxleaves).
function wv_leaf_count_prior(X, cutpoints, alpha, beta, max_depth, maxleaves)
    support = TreeReference.Support(
        Matrix{Float64}(X), deepcopy(cutpoints), alpha, beta,
        max_depth, 1, ones(size(X, 2))
    )
    p = zeros(maxleaves)
    for (tree, q) in TreeReference.enumerate_trees(support)
        p[wv_nleaves(tree)] += q
    end
    return p
end

wv_leafcount(tree) = count(Returns(true), BayesianAdditiveRegressionTrees.leaves(tree))
wv_indicators(k, n) = [Float64(k == j) for j in 1:n]

# Batch means of the functionals returned by `step!()`.
function wv_batch_means(step!, nfun; batches = 40, len = 5_000)
    means = zeros(batches, nfun)
    for b in 1:batches, _ in 1:len
        means[b, :] .+= step!() ./ len
    end
    return m3_batch_summary(means)
end

# The largest |z| over the functionals, and whether every standard error is
# within its bound. The first `nprob` functionals are indicators; as in
# m11_check_frequencies (test_m11_uniform.jl), one whose exact probability is
# at most 1e-3 is a rare event whose batch-means standard error is not
# reliable, and is held to an absolute bound (frequency below 5e-3) instead
# of a z-score.
function wv_worst(estimate, mcse, exact, bound; nprob = 0)
    z = abs.(estimate .- exact) ./ max.(mcse, 1.0e-12)
    rare = [j <= nprob && exact[j] <= 1.0e-3 for j in eachindex(exact)]
    rare_ok = all(estimate[rare] .< 5.0e-3)
    return maximum(z[.!rare]), all(mcse .<= bound) && rare_ok
end

function wv_report(label, z)
    get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
        println("  ", label, ": worst |z| = ", round(z; digits = 2))
    return nothing
end

# Inverse-gamma(a, b) prior of sigma2: 1/sigma2 ~ Gamma(a, rate b).
wv_precision_moments(a, b) = [a / b, a * (a + 1) / b^2]

@testset "observation weights, independent verification" begin
    BART = BayesianAdditiveRegressionTrees

    # ── Replication, exactly ────────────────────────────────────────────────
    @testset "replication: leaf-regression kernel equals repeated rows" begin
        rng = StableRNG(101)
        n = 7
        X = reshape(collect(1.0:n), n, 1)
        cutpoints = [collect(1.5:1.0:6.5)]
        counts = [1, 3, 2, 1, 4, 2, 1]
        rep = reduce(vcat, [fill(i, counts[i]) for i in 1:n])
        for d in 1:3
            W = randn(rng, n, d)
            A = randn(rng, d, d)
            Sigma = A * A' + 0.4I
            y = randn(rng, n)
            common = (
                ntrees = 1, leaf_covariance = Sigma, sample_sigma2 = false,
                initial_sigma2 = 0.3, cutpoints = cutpoints, seed = 1,
            )
            sw = BasisSampler(X, y, W; weights = Float64.(counts), common...)
            sd = BasisSampler(X[rep, :], y[rep], W[rep, :]; common...)
            @test sw.data.cutpoints == sd.data.cutpoints
            # The transform depends on the response's range only, which
            # replication leaves unchanged; the kernels below use the same
            # residual on the same scale.
            @test sw.data.transform.offset == sd.data.transform.offset
            @test sw.data.transform.scale == sd.data.transform.scale
            @test sw.leaf_covariance == sd.leaf_covariance
            r = randn(rng, n)
            sw.residual .= r
            sd.residual .= r[rep]
            for rows in ([1, 2, 3, 4, 5, 6, 7], [2, 3, 5], [4], [1, 6, 7])
                drows = findall(in(rows), rep)
                lw, Fw, bw = BART._basis_leaf_terms(sw, rows)
                ld, Fd, bd = BART._basis_leaf_terms(sd, drows)
                @test lw ≈ ld rtol = 1.0e-11
                @test Matrix(Fw) ≈ Matrix(Fd) rtol = 1.0e-11
                @test bw ≈ bd rtol = 1.0e-11
            end
        end
    end

    @testset "replication: random-effects conditionals equal repeated rows" begin
        rng = StableRNG(102)
        G, k = 3, 2
        group = [1, 2, 3, 1, 2, 3, 1, 2, 3]
        n = length(group)
        counts = [2, 1, 3, 1, 1, 2, 4, 1, 2]
        rep = reduce(vcat, [fill(i, counts[i]) for i in 1:n])
        B = hcat(ones(n), randn(rng, n))
        # The scale move reads no weights; both states take the default.
        sw = BART._RandomEffectsState(
            group, B, G; working_variance = 1.3, shape = 1.0,
            scale = 1.0, precision = Float64.(counts), scale_move = :composed
        )
        sd = BART._RandomEffectsState(
            group[rep], B[rep, :], G; working_variance = 1.3,
            shape = 1.0, scale = 1.0, scale_move = :composed
        )
        for st in (sw, sd)
            st.alpha .= [0.7, 1.4]
            st.xi .= [0.3 -0.2 0.5; 1.1 0.4 -0.6]
            st.s .= [0.5, 1.7]
        end
        r = randn(rng, n)
        for gg in 1:G
            mw, Vw = BART._rfx_group_conditional(sw, r, 0.6, gg)
            md, Vd = BART._rfx_group_conditional(sd, r[rep], 0.6, gg)
            @test mw ≈ md rtol = 1.0e-11
            @test Vw ≈ Vd rtol = 1.0e-11
        end
        mw, Vw = BART._rfx_working_conditional(sw, r, 0.6)
        md, Vd = BART._rfx_working_conditional(sd, r[rep], 0.6)
        @test mw ≈ md rtol = 1.0e-11
        @test Vw ≈ Vd rtol = 1.0e-11
    end

    @testset "replication: constant-leaf kernel (block 1) gives the same ratios" begin
        # The weighted log marginal of a leaf differs from that of repeated
        # rows by terms that depend on the rows only through sum(log omega),
        # the count and sum(omega r^2), all additive over a partition, so a
        # grow or prune ratio is the same.
        r = [0.4, -1.2, 0.9, 0.3, -0.5, 1.6]
        counts = [2, 1, 3, 1, 2, 1]
        rep = reduce(vcat, [fill(i, counts[i]) for i in 1:6])
        v, tau2 = 0.45, 0.3
        lw(rows) = leaf_log_marginal(
            leaf_sufficient_stats(
                r, rows;
                weights = Float64.(counts)
            ), v, tau2
        )
        ld(rows) = leaf_log_marginal(
            leaf_sufficient_stats(r[rep], findall(in(rows), rep)), v,
            tau2
        )
        for (left, right) in (([1, 2], [3, 4, 5, 6]), ([1, 3, 5], [2, 4, 6]), ([6], [1, 2, 3, 4, 5]))
            both = sort(vcat(left, right))
            @test lw(left) + lw(right) - lw(both) ≈ ld(left) + ld(right) - ld(both) rtol = 1.0e-11
        end
        cw = leaf_conditional(leaf_sufficient_stats(r; weights = Float64.(counts)), v, tau2)
        cd = leaf_conditional(leaf_sufficient_stats(r[rep]), v, tau2)
        @test cw.mean ≈ cd.mean rtol = 1.0e-11
        @test cw.variance ≈ cd.variance rtol = 1.0e-11
    end

    @testset "replication does not hold for the noise variance and the variance forest" begin
        # Precision weights scale a variance; they are not frequency weights.
        # The noise-variance conditional keeps the count n in its shape
        # (repeated rows would give sum(omega)), and so does the variance
        # forest's leaf (shape a + n/2, not a + sum(omega)/2). Both follow
        # from the weighted likelihood, and the Geweke tests below check them.
        nu, lambda = 3.0, 0.2
        counts = [2.0, 1.0, 3.0]
        r = [0.5, -0.4, 0.8]
        weighted = noise_variance_conditional(nu, lambda, 3, sum(counts .* r .^ 2))
        repeated = noise_variance_conditional(nu, lambda, 6, sum(counts .* r .^ 2))
        @test weighted.shape == (nu + 3) / 2 && repeated.shape == (nu + 6) / 2
        @test weighted.scale == repeated.scale
        X = reshape([1.0, 2.0, 3.0], 3, 1)
        ve = BART._VarianceEnsemble(BARTData(X, zeros(3)), TreePrior(), 1, 2.0, 1.0)
        ve.s .= counts .* r .^ 2 ./ 0.7
        a, b = 2.0, 1.0
        S = sum(ve.s)
        @test BART._variance_leaf_log_marginal(ve, 1:3) ≈
            a * log(b) - _m11_loggamma(a) + _m11_loggamma(a + 3 / 2) -
            (a + 3 / 2) * log(b + S / 2) rtol = 1.0e-14
    end

    # ── Replication, statistically ──────────────────────────────────────────
    @testset "replication: repeated rows sample the exact weighted posterior" begin
        n = 6
        X = reshape(collect(0.0:(n - 1)), n, 1)
        W = hcat(ones(n), collect(range(-1.0, 1.0; length = n)))
        y = [0.4 * (i > n / 2 ? 1 : -1) * W[i, end] for i in 1:n] .+
            [0.2, -0.3, 0.1, 0.25, -0.15, 0.3]
        counts = [1, 2, 1, 3, 1, 2]
        rep = reduce(vcat, [fill(i, counts[i]) for i in 1:n])
        v = 0.15
        kw = (;
            cutpoints = [[0.5, 1.5, 2.5, 3.5, 4.5]], max_depth = 2, sample_sigma2 = false,
            initial_sigma2 = v,
        )
        sw = BasisSampler(X, y, W; ntrees = 1, seed = 41, weights = Float64.(counts), kw...)
        sd = BasisSampler(X[rep, :], y[rep], W[rep, :]; ntrees = 1, seed = 42, kw...)
        S0 = sw.leaf_covariance
        @test sd.leaf_covariance == S0
        r = copy(sw.data.y)
        support = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(sw.data.cutpoints),
            sw.prior.alpha, sw.prior.beta, sw.prior.max_depth, sw.prior.min_leaf_n, ones(1)
        )
        function tree_ll(tree, rows = collect(1:n))
            if tree === nothing
                Ws = W[rows, :]
                C = v * Diagonal(1 ./ counts[rows]) + Ws * S0 * Ws'
                return m11_dense_logpdf(r[rows], C)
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
        sample!(sd, 1_000)
        mean, se = m11_frequencies(length(trees)) do
            sample!(sd, 1)
            index[tree_key(sd.trees[1].tree)]
        end
        m11_check_frequencies(mean, se, exact, "repeated rows, weighted target")
    end

    # ── Scale ───────────────────────────────────────────────────────────────
    @testset "scale: precisions times 4 with sigest times 2 rescale sigma2 exactly" begin
        # With omega -> c omega the likelihood is that of sigma2 / c; with the
        # prior's lambda times c the posterior of (trees, leaves, sigma2 / c)
        # is unchanged. For c = 4 every operation is exact in binary floating
        # point, so the chains agree bit for bit.
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        z = repeat([0.0, 1.0], 25)
        g = repeat(1:2, 25)
        y = sin.(3 .* vec(X)) .+ 2 .* z .+ 0.3 .* cos.(17 .* (1:50))
        w = 0.5 .+ rand(StableRNG(6), 50)
        kw = (nsave = 20, nburn = 20, seed = 5)
        a = bart_basis(X, y, z .+ 1; ntrees = 4, sigest = 0.4, weights = 4 .* w, kw...)
        b = bart_basis(X, y, z .+ 1; ntrees = 4, sigest = 0.2, weights = w, kw...)
        @test a.coefficients == b.coefficients && a.sigma == 2 .* b.sigma
        a = bart_random_effects(X, y, g; ntrees = 4, sigest = 0.4, weights = 4 .* w, kw...)
        b = bart_random_effects(X, y, g; ntrees = 4, sigest = 0.2, weights = w, kw...)
        @test a.effects == b.effects && a.sigma == 2 .* b.sigma
        a = bart_heteroskedastic(
            X, y; ntrees = 4, ntrees_variance = 2, sigest = 0.4,
            weights = 4 .* w, kw...
        )
        b = bart_heteroskedastic(
            X, y; ntrees = 4, ntrees_variance = 2, sigest = 0.2,
            weights = w, kw...
        )
        @test a.sigma2 == 4 .* b.sigma2
        @test conditional_variance(a, X) == 4 .* conditional_variance(b, X)
        a = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 2, sigest = 0.4,
            weights = 4 .* w, kw...
        )
        b = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 2, sigest = 0.2,
            weights = w, kw...
        )
        @test cate(a) == cate(b) && a.sigma == 2 .* b.sigma
        # Without the prior rescaled the posterior changes: the weights' scale
        # is not ignored.
        b = bart_basis(X, y, z .+ 1; ntrees = 4, sigest = 0.4, weights = w, kw...)
        a = bart_basis(X, y, z .+ 1; ntrees = 4, sigest = 0.4, weights = 4 .* w, kw...)
        @test a.sigma != 2 .* b.sigma
    end

    # ── The convention and the refusals ─────────────────────────────────────
    @testset "standard-deviation multipliers are the precisions 1 / w^2 in every model" begin
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        z = repeat([0.0, 1.0], 25)
        g = repeat(1:2, 25)
        y = sin.(3 .* vec(X)) .+ 2 .* z
        w = 0.5 .+ rand(StableRNG(19), 50)
        kw = (nsave = 10, nburn = 10, seed = 7)
        a = bart_random_effects(
            X, y, g; ntrees = 4, weights = w,
            weight_convention = :sd_multiplier, kw...
        )
        b = bart_random_effects(X, y, g; ntrees = 4, weights = 1 ./ w .^ 2, kw...)
        @test a.sigma ≈ b.sigma rtol = 1.0e-10
        @test a.effects ≈ b.effects rtol = 1.0e-10
        a = bart_heteroskedastic(
            X, y; ntrees = 4, ntrees_variance = 2, weights = w,
            weight_convention = :sd_multiplier, kw...
        )
        b = bart_heteroskedastic(
            X, y; ntrees = 4, ntrees_variance = 2,
            weights = 1 ./ w .^ 2, kw...
        )
        @test a.sigma2 ≈ b.sigma2 rtol = 1.0e-10
        @test conditional_variance(a, X) ≈ conditional_variance(b, X) rtol = 1.0e-10
        a = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 2, weights = w,
            weight_convention = :sd_multiplier, kw...
        )
        b = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 2,
            weights = 1 ./ w .^ 2, kw...
        )
        @test a.sigma ≈ b.sigma rtol = 1.0e-10
        @test cate(a) ≈ cate(b) rtol = 1.0e-10
        @test a.weight_convention === :sd_multiplier && a.weights == w
    end

    @testset "the models the specification excludes refuse weights" begin
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        y = sin.(3 .* vec(X))
        labels = Float64.(vec(X) .> 0.5)
        u = ones(50)
        NIE = BayesianAdditiveRegressionTrees.NotImplementedError
        # (model, call, error type, a phrase of the message naming the model)
        refused = [
            (
                "probit", () -> bart(
                    X, labels; outcome = ProbitOutcome(), nsave = 1, nburn = 0,
                    weights = u
                ), NIE, "probit",
            ),
            (
                "logit", () -> bart(
                    X, labels; outcome = LogitOutcome(), nsave = 1, nburn = 0,
                    weights = u
                ), NIE, "logit",
            ),
            (
                "cloglog", () -> bart_cloglog(X, Int.(labels); nsave = 1, weights = u), NIE,
                "bart_cloglog",
            ),
            (
                "multinomial", () -> bart_multinomial(X, repeat(1:2, 25); nsave = 1, weights = u),
                ArgumentError, "bart_multinomial",
            ),
            (
                "particle Gibbs", () -> bart_particle_gibbs(
                    X, mu -> 0.0; leaf_sd = 0.5, nsave = 1,
                    weights = u
                ), ArgumentError, "bart_particle_gibbs",
            ),
            (
                "particle Gibbs sampler", () -> ParticleGibbsSampler(
                    X, mu -> 0.0; leaf_sd = 0.5,
                    weights = u
                ), ArgumentError, "ParticleGibbsSampler",
            ),
            # Backlog gap 8: bart_soft takes weights for a Gaussian outcome
            # (test/test_softbart_addendum.jl); a probit outcome refuses them.
            (
                "soft probit", () -> bart_soft(
                    X, labels; outcome = ProbitOutcome(), nsave = 1,
                    weights = u
                ), NIE, "probit",
            ),
            ("flex", () -> bart_flex(X, y; nsave = 1, weights = u), NIE, "bart_flex"),
            ("MIA", () -> bart_mia(X, y; nsave = 1, weights = u), NIE, "bart_mia"),
            # Backlog gap 7: the fixed-depth and multivariate models take
            # weights (test/test_fixed_depth_options.jl) on the host; a device
            # refuses them for the fixed-depth model.
            (
                "fixed depth on a device", () -> bart_fixed_depth(
                    X, y; max_depth = 2, nsave = 1,
                    weights = u, device = :unsupported
                ), NIE, "device",
            ),
        ]
        # Decision 0021 item 5a: the multivariate model now takes weights with a
        # binary component too (the latent error scaled, bartz's `step_z`;
        # test/test_fixed_depth_mv_scales.jl), where it refused them before.
        mvb = bart_multivariate(
            X, hcat(y, labels); outcome_types = [:continuous, :binary],
            max_depth = 2, nsave = 1, weights = u, seed = 1
        )
        @test mvb isa MultivariateFit && mvb.weights == u
        for (model, f, kind, name) in refused
            err = try
                f()
                nothing
            catch e
                e
            end
            # The package's own error, not a MethodError for an unknown keyword, and a
            # message that names the keyword and the model.
            @test err isa kind
            message = err === nothing ? "accepted" : sprint(showerror, err)
            @test occursin("weights", message)
            @test occursin(name, message)
            err isa kind || @info "weights refusal of $model" message
        end
        # Four of the five that used to fail with a MethodError also refuse
        # weight_convention (the fifth, bart_soft, takes weights since gap 8).
        for (name, f, kind) in [
                (
                    "bart_cloglog", () -> bart_cloglog(
                        X, Int.(labels); nsave = 1,
                        weight_convention = :precision
                    ), NIE,
                ),
                ("bart_flex", () -> bart_flex(X, y; nsave = 1, weight_convention = :precision), NIE),
                ("bart_mia", () -> bart_mia(X, y; nsave = 1, weight_convention = :precision), NIE),
                (
                    "bart_particle_gibbs", () -> bart_particle_gibbs(
                        X, mu -> 0.0; leaf_sd = 0.5,
                        nsave = 1, weight_convention = :sd_multiplier
                    ), ArgumentError,
                ),
            ]
            err = try
                f()
                nothing
            catch e
                e
            end
            @test err isa kind
            message = err === nothing ? "accepted" : sprint(showerror, err)
            @test occursin("weight_convention", message) && occursin(name, message)
        end
        # The exact wording of the shared refusal.
        @test sprint(
            showerror, try
                bart_mia(X, y; nsave = 1, weights = u)
            catch e
                e
            end
        ) == "NotImplementedError: weights = 50-element Vector{Float64} with bart_mia " *
            "is not implemented; supported: weights = nothing (the weighted kernel of " *
            "the missing-direction rules is not implemented)"
        @test sprint(
            showerror, try
                bart_particle_gibbs(X, mu -> 0.0; leaf_sd = 0.5, nsave = 1, weights = u)
            catch e
                e
            end
        ) == "ArgumentError: weights is not an option of bart_particle_gibbs, got " *
            "weights = 50-element Vector{Float64} (the likelihood is the caller's; write " *
            "any weighting of the observations into loglik)"
        # weights = nothing is no weights, and is accepted.
        @test bart_mia(X, y; ntrees = 2, nburn = 0, nsave = 1, seed = 1, weights = nothing) isa
            MIAFit
    end

    # ── Geweke joint-distribution tests ─────────────────────────────────────
    n = 6
    X = reshape(collect(0.0:(n - 1)), n, 1)
    cuts = [[1.5, 3.5]]
    omega = [0.5, 2.0, 1.0, 3.0, 0.6, 1.4]
    y0 = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
    W = hcat(ones(n), collect(range(-1.0, 1.0; length = n)))

    @testset "Geweke: leaf regression on a basis with weights" begin
        for wrong in (false, true)
            s = BasisSampler(
                X, y0, W; ntrees = 1, cutpoints = cuts, max_depth = 2,
                weights = omega, seed = 7, leaf_covariance = [0.5 0.1; 0.1 0.3]
            )
            rng = StableRNG(8)
            nu, lambda = s.model.nu, s.model.lambda
            S0 = s.leaf_covariance
            prior = wv_leaf_count_prior(X, s.data.cutpoints, s.prior.alpha, s.prior.beta, 2, 4)
            exact = vcat(
                prior, wv_precision_moments(nu / 2, nu * lambda / 2), 0.0,
                dot(W[1, :], S0 * W[1, :])
            )
            variance = wrong ? ones(n) : 1 ./ omega
            function regenerate!()
                for i in 1:n
                    s.residual[i] = sqrt(s.sigma2 * variance[i]) * randn(rng)
                end
            end
            function step!()
                sample!(s, 1)
                regenerate!()
                tree = s.trees[1].tree
                f1 = dot(W[1, :], s.coefficients[1][:, BART.leaf_node(tree, s.data.bins, 1)])
                return vcat(
                    wv_indicators(wv_leafcount(tree), 4),
                    [1 / s.sigma2, 1 / s.sigma2^2, f1, f1^2]
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = wv_batch_means(step!, length(exact))
            z, bounded = wv_worst(estimate, mcse, exact, 0.05 .* max.(1.0, abs.(exact)); nprob = 4)
            if wrong
                @test z > 3 * WV_Z
            else
                wv_report("Geweke basis", z)
                @test z < WV_Z
                @test bounded
            end
        end
    end

    @testset "Geweke: constant-leaf sampler (block 1) with weights" begin
        for wrong in (false, true)
            s = BARTSampler(
                X, y0; ntrees = 1, cutpoints = cuts, max_depth = 2,
                weights = omega, seed = 9
            )
            rng = StableRNG(10)
            nu, lambda = s.model.nu, s.model.lambda
            transform = s.data.transform
            scale = Float64(transform.scale)
            prior = wv_leaf_count_prior(X, s.data.cutpoints, s.prior.alpha, s.prior.beta, 2, 4)
            exact = vcat(
                prior, wv_precision_moments(nu / 2, nu * lambda / 2), 0.0,
                Float64(s.tau2)
            )
            variance = wrong ? ones(n) : 1 ./ omega
            function regenerate!()
                fit = fitted(s)
                set_response!(
                    s, [
                        fit[i] + scale * sqrt(s.sigma2 * variance[i]) * randn(rng)
                            for i in 1:n
                    ]
                )
            end
            function step!()
                sample!(s, 1)
                regenerate!()
                tree = s.trees[1].tree
                f1 = tree.value[BART.leaf_node(tree, s.data.bins, 1)]
                return vcat(
                    wv_indicators(wv_leafcount(tree), 4),
                    [1 / s.sigma2, 1 / s.sigma2^2, f1, f1^2]
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = wv_batch_means(step!, length(exact))
            z, bounded = wv_worst(estimate, mcse, exact, 0.05 .* max.(1.0, abs.(exact)); nprob = 4)
            if wrong
                @test z > 3 * WV_Z
            else
                wv_report("Geweke constant leaf", z)
                @test z < WV_Z
                @test bounded
                @test validate_sampler(s)
            end
        end
    end

    @testset "Geweke: variance ensemble with weights" begin
        a, b = 2.5, 1.5
        sigma2 = 0.7
        for wrong in (false, true)
            data = BARTData(X, zeros(n); cutpoints = cuts)
            prior = TreePrior(; max_depth = 2)
            ve = BART._VarianceEnsemble(data, prior, 1, a, b)
            rng = StableRNG(11)
            leafprior = wv_leaf_count_prior(X, data.cutpoints, prior.alpha, prior.beta, 2, 4)
            exact = vcat(leafprior, a / b, a * (a + 1) / b^2)
            r = zeros(n)
            function regenerate!()
                for i in 1:n
                    v = sigma2 * exp(ve.g[i]) / (wrong ? 1.0 : omega[i])
                    r[i] = sqrt(v) * randn(rng)
                end
            end
            function step!()
                BART._variance_sweep!(rng, ve, r, sigma2, omega)
                regenerate!()
                return vcat(
                    wv_indicators(wv_leafcount(ve.trees[1].tree), 4),
                    [exp(-ve.g[1]), exp(-2 * ve.g[1])]
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = wv_batch_means(step!, length(exact))
            z, bounded = wv_worst(estimate, mcse, exact, 0.05 .* max.(1.0, abs.(exact)); nprob = 4)
            if wrong
                @test z > 3 * WV_Z
            else
                wv_report("Geweke variance ensemble", z)
                @test z < WV_Z
                @test bounded
            end
        end
    end

    @testset "Geweke: random-effects block with weights" begin
        group = [1, 2, 3, 1, 2, 3, 1, 2, 3]
        m = length(group)
        B = hcat(ones(m), collect(range(-1.0, 1.0; length = m)))
        w9 = [0.5, 2.0, 1.0, 3.0, 0.6, 1.4, 0.8, 2.5, 1.2]
        sigma2 = 0.5
        shape, scale, wvar = 2.0, 1.0, 1.3
        for wrong in (false, true)
            # The block with its scale move (`:composed`), which reads no
            # weights: the control (unweighted data) must still fail.
            st = BART._RandomEffectsState(
                group, B, 3; working_variance = wvar, shape = shape,
                scale = scale, precision = w9, scale_move = :composed
            )
            rng = StableRNG(12)
            effects = zeros(m)
            r = zeros(m)
            function regenerate!()
                BART._rfx_effects!(effects, st)
                for i in 1:m
                    v = wrong ? sigma2 : sigma2 / w9[i]
                    r[i] = effects[i] + sqrt(v) * randn(rng)
                end
            end
            function step!()
                BART._rfx_update!(rng, st, r, sigma2)
                regenerate!()
                return [
                    st.alpha[1], st.alpha[2]^2, 1 / st.s[1], 1 / st.s[2],
                    st.xi[1, 1]^2 / st.s[1], st.xi[2, 3]^2 / st.s[2],
                    st.alpha[2] * st.xi[2, 2],
                ]
            end
            exact = [0.0, wvar, shape / scale, shape / scale, 1.0, 1.0, 0.0]
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = wv_batch_means(step!, length(exact))
            z, bounded = wv_worst(estimate, mcse, exact, 0.08 .* max.(1.0, abs.(exact)))
            if wrong
                @test z > 3 * WV_Z
            else
                wv_report("Geweke random effects", z)
                @test z < WV_Z
                @test bounded
            end
        end
    end

    # The sweep of bart_heteroskedastic (src/heteroskedastic.jl), written out so
    # that the data can be redrawn between sweeps; tied to the fit below.
    function wv_hetero_sweep!(sampler, ve, omega, precision)
        for i in eachindex(precision)
            precision[i] = omega[i] * exp(-ve.g[i])
        end
        set_weights!(sampler, precision; weight_convention = :precision)
        sample!(sampler, 1)
        BART._variance_sweep!(sampler.rng, ve, sampler.residual, sampler.sigma2, omega)
        return nothing
    end

    @testset "Geweke: the heteroskedastic sweep with weights" begin
        a, b = 2.5, 1.5
        hkw = (cutpoints = cuts, max_depth = 2)
        # The mirror reproduces bart_heteroskedastic bit for bit.
        fit = bart_heteroskedastic(
            X, y0; ntrees = 1, ntrees_variance = 1, nsave = 6,
            nburn = 4, seed = 13, weights = omega, variance_shape = a, variance_scale = b,
            variance_max_depth = 2, variance_min_leaf_n = 1, hkw...
        )
        streams, _ = BART._chain_streams(13, nothing, 1)
        sampler = BARTSampler(X, y0; ntrees = 1, rng = streams[1], hkw...)
        ve = BART._VarianceEnsemble(sampler.data, TreePrior(; max_depth = 2), 1, a, b)
        precision = ones(n)
        sig = Float64[]
        for _ in 1:10
            wv_hetero_sweep!(sampler, ve, omega, precision)
            push!(sig, sampler.sigma2 * Float64(sampler.data.transform.scale)^2)
        end
        @test sig[5:10] == vec(fit.sigma2)
        for wrong in (false, true)
            sampler = BARTSampler(X, y0; ntrees = 1, seed = 14, hkw...)
            ve = BART._VarianceEnsemble(sampler.data, TreePrior(; max_depth = 2), 1, a, b)
            rng = StableRNG(15)
            nu, lambda = sampler.model.nu, sampler.model.lambda
            scale = Float64(sampler.data.transform.scale)
            leafprior = wv_leaf_count_prior(
                X, sampler.data.cutpoints, sampler.prior.alpha,
                sampler.prior.beta, 2, 4
            )
            exact = vcat(
                leafprior, leafprior, wv_precision_moments(nu / 2, nu * lambda / 2),
                Float64(sampler.tau2), a / b
            )
            function regenerate!()
                fit = fitted(sampler)
                set_response!(
                    sampler, [
                        fit[i] + scale * sqrt(
                            sampler.sigma2 * exp(ve.g[i]) *
                                (wrong ? 1.0 : 1 / omega[i])
                        ) * randn(rng) for i in 1:n
                    ]
                )
            end
            function step!()
                wv_hetero_sweep!(sampler, ve, omega, precision)
                regenerate!()
                tree = sampler.trees[1].tree
                f1 = tree.value[BART.leaf_node(tree, sampler.data.bins, 1)]
                return vcat(
                    wv_indicators(wv_leafcount(tree), 4),
                    wv_indicators(wv_leafcount(ve.trees[1].tree), 4),
                    [1 / sampler.sigma2, 1 / sampler.sigma2^2, f1^2, exp(-ve.g[1])]
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = wv_batch_means(step!, length(exact))
            z, bounded = wv_worst(estimate, mcse, exact, 0.05 .* max.(1.0, abs.(exact)); nprob = 8)
            if wrong
                @test z > 3 * WV_Z
            else
                wv_report("Geweke heteroskedastic", z)
                @test z < WV_Z
                @test bounded
            end
        end
    end

    # The sweep of bcf (src/bcf.jl), written out likewise.
    function wv_bcf_sweep!(mu, tau, scale, ystar, mu_fit, tau_fit, offset)
        for i in eachindex(offset)
            offset[i] = scale * tau_fit[i]
        end
        set_offset!(mu, offset)
        sample!(mu, 1)
        for i in eachindex(offset)
            mu_fit[i] = Float64(mu.target[i] - mu.residual[i])
            tau.residual[i] = ystar[i] - mu_fit[i] - tau_fit[i]
        end
        tau.sigma2 = Float64(mu.sigma2)
        sample!(tau, 1)
        for i in eachindex(offset)
            tau_fit[i] = ystar[i] - mu_fit[i] - tau.residual[i]
        end
        return nothing
    end

    function wv_bcf_pair(X, z, y, rng)
        mu = BARTSampler(
            X, y; ntrees = 1, k = 2.0, alpha = 0.95, beta = 2.0, min_leaf_n = 1,
            max_depth = 2, rng = rng, weights = omega
        )
        tau = BasisSampler(
            X, y, z; ntrees = 1, k = 2.0, alpha = 0.25, beta = 3.0,
            min_leaf_n = 1, max_depth = 2, sigest = mu.sigest, sample_sigma2 = false,
            initial_sigma2 = Float64(mu.sigma2), rng = rng, weights = omega
        )
        return mu, tau
    end

    @testset "Geweke: the BCF sweep with weights" begin
        zt = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
        # The mirror reproduces bcf bit for bit.
        fit = bcf(
            X, zt, y0; propensity = nothing, ntrees_mu = 1, ntrees_tau = 1,
            max_depth_mu = 2, max_depth_tau = 2, nsave = 6, nburn = 4, seed = 16,
            weights = omega
        )
        streams, _ = BART._chain_streams(16, nothing, 1)
        mu, tau = wv_bcf_pair(X, zt, y0, streams[1])
        scale = Float64(mu.data.transform.scale)
        ystar = tau.data.y
        mu_fit, tau_fit, offset = zeros(n), zeros(n), zeros(n)
        sig = Float64[]
        for _ in 1:10
            wv_bcf_sweep!(mu, tau, scale, ystar, mu_fit, tau_fit, offset)
            push!(sig, sqrt(Float64(mu.sigma2)) * scale)
        end
        @test sig[5:10] == vec(fit.sigma)
        for wrong in (false, true)
            rng = StableRNG(17)
            mu, tau = wv_bcf_pair(X, zt, y0, StableRNG(18))
            transform = mu.data.transform
            scale = Float64(transform.scale)
            ystar = tau.data.y
            mu_fit, tau_fit, offset = zeros(n), zeros(n), zeros(n)
            nu, lambda = mu.model.nu, mu.model.lambda
            muprior = wv_leaf_count_prior(X, mu.data.cutpoints, 0.95, 2.0, 2, 4)
            tauprior = wv_leaf_count_prior(X, tau.data.cutpoints, 0.25, 3.0, 2, 4)
            exact = vcat(
                muprior, tauprior, wv_precision_moments(nu / 2, nu * lambda / 2),
                Float64(mu.tau2), tau.leaf_covariance[1, 1]
            )
            function regenerate!()
                for i in 1:n
                    v = wrong ? mu.sigma2 : mu.sigma2 / omega[i]
                    ystar[i] = mu_fit[i] + tau_fit[i] + sqrt(v) * randn(rng)
                end
                set_response!(mu, [Float64(transform.offset) + scale * ystar[i] for i in 1:n])
            end
            function step!()
                wv_bcf_sweep!(mu, tau, scale, ystar, mu_fit, tau_fit, offset)
                regenerate!()
                mtree = mu.trees[1].tree
                ttree = tau.trees[1].tree
                f1 = mtree.value[BART.leaf_node(mtree, mu.data.bins, 1)]
                t2 = tau.coefficients[1][1, BART.leaf_node(ttree, tau.data.bins, 2)]
                return vcat(
                    wv_indicators(wv_leafcount(mtree), 4),
                    wv_indicators(wv_leafcount(ttree), 4),
                    [1 / mu.sigma2, 1 / mu.sigma2^2, f1^2, t2^2]
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = wv_batch_means(step!, length(exact))
            z, bounded = wv_worst(estimate, mcse, exact, 0.05 .* max.(1.0, abs.(exact)); nprob = 8)
            if wrong
                @test z > 3 * WV_Z
            else
                wv_report("Geweke BCF", z)
                @test z < WV_Z
                @test bounded
            end
        end
    end
end
