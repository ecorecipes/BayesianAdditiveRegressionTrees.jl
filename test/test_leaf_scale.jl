# Backlog gap 1: the sampled leaf variance (src/leafscale.jl), derived in
# design note provenance/sampled-leaf-variance.
#
# Checks, in the order of CLAUDE.md:
#
# - the closed-form conditional against a direct computation: the log of
#   prior times leaf likelihood minus the log of the stated inverse-gamma
#   density is the same constant at every tau2 (to 1e-11);
# - the exact posterior of a tiny problem with tau2 sampled, by complete
#   enumeration of the tree structures, the leaf values integrated
#   analytically and (v, tau2) integrated numerically on a two-dimensional
#   Simpson grid (written here, independent of the package), against the
#   long-run frequencies of the full sampler;
# - Geweke joint-distribution tests (successive-conditional: a sweep given
#   the data, then fresh data from the likelihood) for the Gaussian sampler,
#   the probit sampler and the bcf sweep, each with a negative control: the
#   chain run with the hyperparameters halved (StochTree's reading of its
#   documented IG(shape, scale), see the provenance page), compared with the
#   prior that was declared, must fail;
# - the prior-only chain, whose tau2 marginal is the prior;
# - composition: several chains and seeds, save and load, refusals, and that
#   the opt-in leaves every default fit bit for bit as it was.
#
# Seeds are fixed and were not selected. Thresholds: 5 Monte Carlo standard
# errors, with a separate bound on each standard error.

using LinearAlgebra: Symmetric, eigen
using SpecialFunctions: loggamma, digamma

const LS_Z = 5.0

ls_nleaves(::Nothing) = 1
ls_nleaves(tree::Tuple) = ls_nleaves(tree[3]) + ls_nleaves(tree[4])

# The prior distribution of the number of leaves of one tree (1..maxleaves).
function ls_leaf_count_prior(X, cutpoints, alpha, beta, max_depth, maxleaves)
    support = TreeReference.Support(
        Matrix{Float64}(X), deepcopy(cutpoints), alpha, beta,
        max_depth, 1, ones(size(X, 2))
    )
    p = zeros(maxleaves)
    for (tree, q) in TreeReference.enumerate_trees(support)
        p[ls_nleaves(tree)] += q
    end
    return p
end

ls_leafcount(tree) = count(Returns(true), BayesianAdditiveRegressionTrees.leaves(tree))
ls_indicators(k, n) = [Float64(k == j) for j in 1:n]

function ls_batch_means(step!, nfun; batches = 40, len = 5_000)
    means = zeros(batches, nfun)
    for b in 1:batches, _ in 1:len
        means[b, :] .+= step!() ./ len
    end
    return m3_batch_summary(means)
end

# Worst |z| over the functionals and whether every standard error is within
# its bound; the first `nprob` are indicators, and one whose probability is
# at most 1e-3 is held to an absolute bound instead (as in
# test_weights_verification.jl).
function ls_worst(estimate, mcse, exact, bound; nprob = 0)
    z = abs.(estimate .- exact) ./ max.(mcse, 1.0e-12)
    rare = [j <= nprob && exact[j] <= 1.0e-3 for j in eachindex(exact)]
    rare_ok = all(estimate[rare] .< 5.0e-3)
    return maximum(z[.!rare]), all(mcse .<= bound) && rare_ok
end

function ls_report(label, z)
    REFERENCE_MODE.progress && println(
        stderr, "  leaf scale, ", label, ": worst |z| = ",
        round(z; digits = 2)
    )
    return nothing
end

# 1/x and 1/x^2 under InverseGamma(a, b): the precision is Gamma(a, rate b).
ls_precision_moments(a, b) = [a / b, a * (a + 1) / b^2]

# The exact joint posterior of (T, v, tau2) of an ensemble of `m` trees with
# every leaf value N(0, tau2), tau2 ~ InverseGamma(a, b) and
# v ~ InverseGamma(nu / 2, nu lambda / 2), the leaf values integrated out as
# one multivariate normal (y | T, v, tau2 ~ N(0, v I + tau2 K)) and (v, tau2)
# by Simpson's rule in (log v, log tau2). Independent of the package.
function ls_exact_posterior(
        s::TreeReference.Support, y::Vector{Float64}, m::Int, a, b, nu,
        lambda; intervals = 600, lower = -25.0, upper = 15.0
    )
    n = length(y)
    enumerated = TreeReference.enumerate_trees(s)
    trees = first.(enumerated)
    tree_prior = last.(enumerated)
    leaf = [[EnsembleReference.leaf_path(s, tree, s.X[i, :]) for i in 1:n] for tree in trees]
    u = collect(range(lower, upper; length = intervals + 1))
    h = u[2] - u[1]
    wts = EnsembleReference.simpson_weights(intervals + 1) .* (h / 3)
    ev = exp.(u)
    # log densities of v and tau2 with respect to log v and log tau2.
    sv, rv = nu / 2, nu * lambda / 2
    log_pv = sv * log(rv) - loggamma(sv) .- sv .* u .- rv ./ ev
    log_pt = a * log(b) - loggamma(a) .- a .* u .- b ./ ev
    states = vec(collect(Iterators.product(ntuple(_ -> 1:length(trees), m)...)))
    logw = zeros(length(states), length(u), length(u))
    for (index, state) in enumerate(states)
        K = zeros(n, n)
        for j in state, i in 1:n, k in 1:n
            K[i, k] += leaf[j][i] == leaf[j][k]
        end
        dec = eigen(Symmetric(K))
        # K is positive semidefinite; rounding can leave an eigenvalue of
        # order -1e-16 where it is zero.
        d = max.(dec.values, 0.0)
        w = dec.vectors' * y
        lp = sum(log(tree_prior[j]) for j in state)
        for (gt, t) in enumerate(ev), (gv, v) in enumerate(ev)
            ll = 0.0
            for i in 1:n
                total = v + t * d[i]
                ll -= (log(2pi * total) + w[i]^2 / total) / 2
            end
            logw[index, gv, gt] = lp + log_pv[gv] + log_pt[gt] + ll
        end
    end
    top = maximum(logw)
    dens = exp.(logw .- top)
    for gt in eachindex(u), gv in eachindex(u)
        dens[:, gv, gt] .*= wts[gv] * wts[gt]
    end
    Z = sum(dens)
    probabilities = [sum(view(dens, i, :, :)) for i in eachindex(states)] ./ Z
    marg_v = vec(sum(dens; dims = (1, 3))) ./ Z
    marg_t = vec(sum(dens; dims = (1, 2))) ./ Z
    return (
        trees = trees, states = states, probabilities = probabilities,
        mean_precision = sum(marg_v ./ ev), mean_leaf_precision = sum(marg_t ./ ev),
        mean_log_tau2 = sum(marg_t .* u),
    )
end

@testset "sampled leaf variance (backlog gap 1)" begin
    BART = BayesianAdditiveRegressionTrees

    @testset "the conditional in closed form" begin
        # log[prior(tau2) * prod_l N(mu_l; 0, tau2)] - log IG(tau2; a + L/2, b + S/2)
        # does not depend on tau2.
        a, b = 1.5, 0.02
        mu = [0.3, -0.11, 0.07, 0.25, -0.4, 0.01, 0.12]
        L, S = length(mu), sum(abs2, mu)
        post = leaf_variance_conditional(a, b, L, S)
        @test post.shape == a + L / 2
        @test post.scale == b + S / 2
        logig(t, sh, sc) = sh * log(sc) - loggamma(sh) - (sh + 1) * log(t) - sc / t
        direct(t) = logig(t, a, b) + sum(-(log(2pi * t) + m^2 / t) / 2 for m in mu)
        diffs = [
            direct(t) - logig(t, post.shape, post.scale) for t in (
                    1.0e-3, 0.01, 0.05, 0.3,
                    2.0, 40.0,
                )
        ]
        @test maximum(abs, diffs .- diffs[1]) <= 1.0e-11 * max(1.0, abs(diffs[1]))
        # The same through the sampler's own sums.
        X = reshape(collect(0.0:0.1:1.9), 20, 1)
        sampler = sample!(
            BARTSampler(
                X, sin.(3 .* vec(X)); ntrees = 4, seed = 2,
                sample_leaf_scale = true
            ), 10
        )
        count, sumsq = BART._forest_leaf_sumsq(sampler.trees)
        values = [t.tree.value[l] for t in sampler.trees for l in leaves(t.tree)]
        @test count == length(values)
        @test isapprox(sumsq, sum(abs2, values); rtol = 1.0e-14)
        # Validation.
        @test_throws ArgumentError leaf_variance_conditional(0.0, 1.0, 2, 1.0)
        @test_throws ArgumentError leaf_variance_conditional(1.0, 1.0, -1, 1.0)
        @test_throws ArgumentError leaf_variance_conditional(1.0, 1.0, 2, -1.0)
        @test_throws ArgumentError leaf_variance_conditional(1.0, 1.0, 2, Inf)
    end

    @testset "the draw has the conditional's moments" begin
        rng = StableRNG(41)
        a, b, L, S = 1.5, 0.02, 9, 0.3
        post = leaf_variance_conditional(a, b, L, S)
        draws = [draw_leaf_variance(rng, a, b, L, S) for _ in 1:200_000]
        for (f, exact) in (
                (x -> 1 / x, post.shape / post.scale),
                (x -> log(x), log(post.scale) - digamma(post.shape)),
            )
            mom = m3_moments(f.(draws))
            @test abs(mom.mean - exact) <= LS_Z * mom.mean_se
            @test mom.mean_se < 0.01 * abs(exact)
        end
    end

    @testset "configuration, fingerprint and refusals" begin
        base = (
            response_offset = 0.0, response_scale = 1.0, sigest_transformed = 0.25,
            lambda = 0.012, cutpoints_sha256 = "0"^64, features_sha256 = "f"^64,
        )
        fixed = GaussianModelConfig(; base...)
        sampled = GaussianModelConfig(;
            base..., leaf_variance_prior = :inverse_gamma,
            leaf_variance_shape = 1.5, leaf_variance_scale = 0.001
        )
        # A fixed leaf variance keeps format 2 and its digest (pinned in
        # GaussianModelConfig's and model_fingerprint's docstrings).
        @test model_fingerprint(fixed) ==
            "ce99ae4d978a7514aba82991212e28d442e60f9c336ee67e42bfde5d0b3d70b1"
        string4 = BART._canonical_string(sampled)
        @test startswith(string4, "{\"format\":\"bart-gaussian-model/4\"")
        # Format 4 is shared with per-row offsets (`offset_sha256`, null here);
        # this pin was re-pinned when the two unreleased `/4` layouts were
        # merged into one (CHANGELOG).
        @test endswith(
            string4, "\"weights_sha256\":null,\"offset_sha256\":null," *
                "\"leaf_variance_prior\":" *
                "\"inverse_gamma\",\"leaf_variance_shape\":1.5," *
                "\"leaf_variance_scale\":0.001}"
        )
        @test model_fingerprint(sampled) != model_fingerprint(fixed)
        @test model_fingerprint(sampled) ==
            "4d47766967b518ec8668601c26e3d056694bb45f473af1bee9f2e16f9f62cff6"
        probit = ProbitModelConfig(;
            offset = 0.0, cutpoints_sha256 = "0"^64,
            features_sha256 = "f"^64, leaf_variance_prior = :inverse_gamma,
            leaf_variance_shape = 1.5, leaf_variance_scale = 0.1
        )
        @test startswith(BART._canonical_string(probit), "{\"format\":\"bart-probit-model/2\"")
        logit = LogitModelConfig(;
            offset = 0.0, cutpoints_sha256 = "0"^64,
            features_sha256 = "f"^64, leaf_variance_prior = :inverse_gamma,
            leaf_variance_shape = 1.5, leaf_variance_scale = 0.1
        )
        @test startswith(BART._canonical_string(logit), "{\"format\":\"bart-logit-model/2\"")
        @test startswith(
            BART._canonical_string(
                ProbitModelConfig(;
                    offset = 0.0,
                    cutpoints_sha256 = "0"^64, features_sha256 = "f"^64
                )
            ),
            "{\"format\":\"bart-probit-model/1\""
        )
        # Invalid and planned declarations.
        @test_throws ArgumentError GaussianModelConfig(;
            base...,
            leaf_variance_prior = :inverse_gamma
        )
        @test_throws ArgumentError GaussianModelConfig(; base..., leaf_variance_shape = 1.0)
        @test_throws BART.NotImplementedError GaussianModelConfig(;
            base...,
            leaf_variance_prior = :half_cauchy
        )
        @test_throws ArgumentError InverseGammaLeafScale(; scale = -1.0)
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        y = sin.(3 .* vec(X))
        @test_throws ArgumentError bart(X, y; nburn = 1, nsave = 1, sample_leaf_scale = 1.5)
        @test_throws BART.NotImplementedError bart(
            X, y; nburn = 1, nsave = 1, ngfr = 2,
            sample_leaf_scale = true
        )
        s = BARTSampler(X, y; ntrees = 3, seed = 1, sample_leaf_scale = true)
        @test_throws BART.NotImplementedError grow_from_root!(s, 1)
        @test_throws BART.NotImplementedError bart_heteroskedastic(
            X, y; nsave = 1, nburn = 1,
            sample_leaf_scale = true
        )
        @test_throws BART.NotImplementedError bart_random_effects(
            X, y, repeat([1, 2], 20);
            nsave = 1, nburn = 1, sample_leaf_scale = true
        )
        @test_throws BART.NotImplementedError bart_basis(
            X, y, hcat(ones(40), vec(X));
            nsave = 1, nburn = 1, sample_leaf_scale = true
        )
        # Backlog gap 7: the fixed-depth model takes it (test_fixed_depth_options.jl).
        @test bart_fixed_depth(
            X, y; nsave = 1, nburn = 1,
            sample_leaf_scale = true
        ).leaf_variance isa Matrix{Float64}
        fixed_fit = bart(X, y; ntrees = 3, nburn = 2, nsave = 2, seed = 1)
        @test_throws ArgumentError leaf_scale(fixed_fit)
        # The realized prior: harmonic mean the fixed leaf variance, or a
        # given scale divided by the squared response scale.
        model = s.model
        tau0 = BART._leaf_variance(model)
        @test model.leaf_variance_shape == 1.5
        @test model.leaf_variance_scale == 1.5 * tau0
        @test s.tau2 == tau0
        given = BARTSampler(
            X, y; ntrees = 3, seed = 1,
            sample_leaf_scale = InverseGammaLeafScale(; shape = 2.0, scale = 0.04)
        ).model
        @test given.leaf_variance_scale ≈ 0.04 / model.response_scale^2 rtol = 1.0e-15
    end

    @testset "the opt-in leaves default fits unchanged" begin
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        y = sin.(3 .* vec(X))
        a = bart(X, y; ntrees = 5, nburn = 10, nsave = 10, nchains = 2, seed = 4)
        b = bart(
            X, y; ntrees = 5, nburn = 10, nsave = 10, nchains = 2, seed = 4,
            sample_leaf_scale = false
        )
        @test a == b
        @test a.leaf_variance === nothing
        c = bart(
            X, y; ntrees = 5, nburn = 10, nsave = 10, nchains = 2, seed = 4,
            sample_leaf_scale = true
        )
        @test c.model_fingerprint != a.model_fingerprint
        @test c.transition_fingerprint == a.transition_fingerprint
        @test size(c.leaf_variance) == (10, 2)
    end

    @testset "chains, seeds, save and load, summaries" begin
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        y = sin.(3 .* vec(X))
        fit = bart(
            X, y; ntrees = 6, nburn = 20, nsave = 15, nchains = 3, seed = 8,
            sample_leaf_scale = true
        )
        @test fit == bart(
            X, y; ntrees = 6, nburn = 20, nsave = 15, nchains = 3, seed = 8,
            sample_leaf_scale = true
        )
        # Chain c is the stream of (seed, c) alone, whatever the threads.
        for c in 1:3
            s = BARTSampler(X, y; ntrees = 6, seed = 8, chain = c, sample_leaf_scale = true)
            sample!(s, 20)
            draws = Float64[]
            for _ in 1:15
                sample!(s, 1)
                push!(draws, Float64(s.tau2))
            end
            @test draws == fit.leaf_variance[:, c]
        end
        @test leaf_scale(fit) == sqrt.(fit.leaf_variance)
        for format in (:binary, :json)
            io = IOBuffer()
            save_fit(io, fit; format = format)
            loaded = load_fit(seekstart(io))
            @test loaded == fit
            @test predict(loaded, X) == predict(fit, X)
            @test leaf_scale(loaded) == leaf_scale(fit)
        end
        @test length(credible_interval(fit, X).lower) == 40
        @test size(posterior_predictive(fit, X; rng = StableRNG(1))) == (15, 3, 40)
        # Probit and logit outcomes.
        labels = Float64.(y .> 0)
        for outcome in (ProbitOutcome(), LogitOutcome())
            binary = bart(
                X, labels; outcome = outcome, ntrees = 5, nburn = 10, nsave = 10,
                seed = 3, sample_leaf_scale = true
            )
            @test size(leaf_scale(binary)) == (10, 1)
            io = IOBuffer()
            save_fit(io, binary)
            @test load_fit(seekstart(io)) == binary
        end
        # A record of format version 3 is read as a fit with a fixed leaf
        # variance; one that already has the field is damaged.
        fixed = bart(X, y; ntrees = 4, nburn = 5, nsave = 5, seed = 2)
        document = BART._fit_document(fixed)
        old = deepcopy(document)
        old["version"] = 3
        # A version 3 record has none of the fields of version 4 (the merged
        # version also adds offsets, warm-up draws and a starting-ensemble
        # digest).
        BART._strip_added_fields!(old["fit"], 3)
        @test !haskey(old["fit"]["fields"], "leaf_variance")
        @test !haskey(old["fit"]["fields"]["model"]["fields"], "leaf_variance_prior")
        @test BART._fit_from_document(deepcopy(old)) == BART._without_final_state(fixed)
        bad = deepcopy(document)
        bad["version"] = 3
        @test_throws ArgumentError BART._fit_from_document(bad)
    end

    @testset "leaf regression and bcf compose" begin
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        z = repeat([0.0, 1.0], 25)
        y = vec(X) .+ 2 .* z .+ 0.1 .* cos.(37 .* (1:50))
        fit = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3, nsave = 10,
            nburn = 10, nchains = 2, seed = 5, sample_leaf_scale_mu = true,
            sample_leaf_scale_tau = InverseGammaLeafScale(; shape = 2.0)
        )
        @test size(leaf_scale(fit, :mu)) == (10, 2)
        @test size(leaf_scale(fit, :tau)) == (10, 2)
        @test fit.tau_leaf_prior[1] == 2.0
        @test_throws ArgumentError leaf_scale(fit, :other)
        io = IOBuffer()
        save_fit(io, fit)
        loaded = load_fit(seekstart(io))
        @test loaded.mu_leaf_variance == fit.mu_leaf_variance
        @test loaded.tau_leaf_prior == fit.tau_leaf_prior
        @test cate(loaded) == cate(fit)
        again = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3, nsave = 10,
            nburn = 10, nchains = 2, seed = 5, sample_leaf_scale_mu = true,
            sample_leaf_scale_tau = InverseGammaLeafScale(; shape = 2.0)
        )
        @test again.tau_leaf_variance == fit.tau_leaf_variance && again.sigma == fit.sigma
        plain = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3, nsave = 10,
            nburn = 10, seed = 5
        )
        @test plain.mu_leaf_variance === nothing && plain.tau_leaf_prior === nothing
        basis = bart_basis(
            X, y, z .+ 0.5; ntrees = 4, nsave = 10, nburn = 10, seed = 3,
            sample_leaf_scale = true
        )
        @test size(leaf_scale(basis)) == (10, 1)
        # The fit records the initial covariance, not the last draw.
        @test basis.leaf_covariance ==
            bart_basis(X, y, z .+ 0.5; ntrees = 4, nsave = 10, nburn = 10, seed = 3).leaf_covariance
        io = IOBuffer()
        save_fit(io, basis)
        @test load_fit(seekstart(io)).leaf_variance == basis.leaf_variance
    end

    @testset "prior only: tau2 has its prior as marginal" begin
        X = reshape(collect(0.0:0.1:1.9), 20, 1)
        y = sin.(3 .* vec(X))
        for outcome in (GaussianOutcome(), ProbitOutcome())
            labels = outcome isa ProbitOutcome ? Float64.(y .> 0) : y
            s = BARTSampler(
                X, labels; outcome = outcome, ntrees = 3, seed = 31,
                prior_only = true, sample_leaf_scale = InverseGammaLeafScale(; shape = 3.0)
            )
            a, b = s.model.leaf_variance_shape, s.model.leaf_variance_scale
            exact = ls_precision_moments(a, b)
            step!() = (sample!(s, 1); [1 / s.tau2, 1 / s.tau2^2])
            for _ in 1:1_000
                step!()
            end
            estimate, mcse = ls_batch_means(step!, 2)
            z, bounded = ls_worst(estimate, mcse, exact, 0.05 .* exact)
            ls_report("prior only, $(typeof(outcome))", z)
            @test z < LS_Z
            @test bounded
        end
    end

    @testset "exact posterior of a tiny problem" begin
        x4 = reshape([0.0, 1.0, 2.0, 3.0], 4, 1)
        y4 = [1.0, 2.6, 3.1, 5.0]
        ystar = (y4 .- 3.0) ./ 4.0
        cases = [
            (m = 1, kw = (;), label = "one tree, 15 structures"),
            (m = 2, kw = (max_depth = 1, alpha = 0.8), label = "two trees, 16 joint states"),
        ]
        worst = 0.0
        for case in cases
            @testset "$(case.label)" begin
                m = case.m
                s0 = BARTSampler(
                    x4, y4; ntrees = m, k = 1.0, sigest = 0.8, seed = 0,
                    sample_leaf_scale = true, case.kw...
                )
                prior = s0.prior
                support = TreeReference.Support(
                    Matrix{Float64}(x4),
                    deepcopy(s0.data.cutpoints), prior.alpha, prior.beta, prior.max_depth,
                    prior.min_leaf_n, ones(1)
                )
                a, b = s0.model.leaf_variance_shape, s0.model.leaf_variance_scale
                @test b == 1.5 * 0.25 / m
                nu, lambda = s0.model.nu, s0.model.lambda
                @test s0.data.y == ystar
                ref = ls_exact_posterior(support, ystar, m, a, b, nu, lambda)
                coarse = ls_exact_posterior(
                    support, ystar, m, a, b, nu, lambda;
                    intervals = 300
                )
                @test isapprox(sum(ref.probabilities), 1.0; atol = 1.0e-12)
                @test maximum(abs, ref.probabilities .- coarse.probabilities) <= 1.0e-8
                @test isapprox(
                    ref.mean_leaf_precision, coarse.mean_leaf_precision;
                    rtol = 1.0e-8
                )
                @test isapprox(ref.mean_log_tau2, coarse.mean_log_tau2; rtol = 1.0e-8)
                tree_index = Dict(TreeReference.key(t) => i for (i, t) in enumerate(ref.trees))
                state_index = Dict(st => i for (i, st) in enumerate(ref.states))
                nstates = length(ref.states)
                exact = vcat(
                    ref.probabilities, ref.mean_precision, ref.mean_leaf_precision,
                    ref.mean_log_tau2
                )
                for seed in 1:2
                    s = BARTSampler(
                        x4, y4; ntrees = m, k = 1.0, sigest = 0.8, seed = seed,
                        sample_leaf_scale = true, case.kw...
                    )
                    sample!(s, 2_000)
                    function step!()
                        sample!(s, 1)
                        key = Tuple(tree_index[tree_key(t.tree)] for t in s.trees)
                        out = zeros(nstates + 3)
                        out[state_index[key]] = 1.0
                        out[nstates + 1] = 1 / s.sigma2
                        out[nstates + 2] = 1 / s.tau2
                        out[nstates + 3] = log(s.tau2)
                        return out
                    end
                    estimate, mcse = ls_batch_means(
                        step!, nstates + 3; batches = 60,
                        len = 20_000
                    )
                    @test validate_sampler(s)
                    bound = vcat(fill(0.01, nstates), 0.05 .* abs.(exact[(nstates + 1):end]))
                    z, bounded = ls_worst(estimate, mcse, exact, bound; nprob = nstates)
                    worst = max(worst, z)
                    @test z < LS_Z
                    @test bounded
                end
            end
        end
        ls_report("exact posterior", worst)
    end

    @testset "Geweke: the Gaussian sampler, several trees" begin
        n = 6
        X = reshape(collect(0.0:(n - 1)), n, 1)
        cuts = [[1.5, 3.5]]
        y0 = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
        declared = InverseGammaLeafScale(; shape = 3.0)
        for wrong in (false, true)
            s0 = BARTSampler(
                X, y0; ntrees = 2, cutpoints = cuts, max_depth = 2, seed = 1,
                sample_leaf_scale = declared
            )
            a, b = s0.model.leaf_variance_shape, s0.model.leaf_variance_scale
            scale = Float64(s0.data.transform.scale)
            # The negative control runs IG(a/2, b/2), StochTree's halving.
            prior = wrong ? InverseGammaLeafScale(; shape = a / 2, scale = b / 2 * scale^2) :
                declared
            s = BARTSampler(
                X, y0; ntrees = 2, cutpoints = cuts, max_depth = 2, seed = 12,
                sample_leaf_scale = prior
            )
            rng = StableRNG(13)
            nu, lambda = s.model.nu, s.model.lambda
            leafprior = ls_leaf_count_prior(
                X, s.data.cutpoints, s.prior.alpha, s.prior.beta,
                2, 4
            )
            exact = vcat(
                leafprior, ls_precision_moments(nu / 2, nu * lambda / 2),
                ls_precision_moments(a, b), 0.0
            )
            function regenerate!()
                fit = fitted(s)
                set_response!(s, [fit[i] + scale * sqrt(s.sigma2) * randn(rng) for i in 1:n])
            end
            function step!()
                sample!(s, 1)
                regenerate!()
                tree = s.trees[1].tree
                f1 = tree.value[BART.leaf_node(tree, s.data.bins, 1)]
                return vcat(
                    ls_indicators(ls_leafcount(tree), 4),
                    [1 / s.sigma2, 1 / s.sigma2^2, 1 / s.tau2, 1 / s.tau2^2, f1]
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = ls_batch_means(step!, length(exact))
            z, bounded = ls_worst(
                estimate, mcse, exact, 0.05 .* max.(1.0, abs.(exact));
                nprob = 4
            )
            if wrong
                ls_report("negative control (halved hyperparameters)", z)
                @test z > 3 * LS_Z
            else
                ls_report("Geweke Gaussian", z)
                @test z < LS_Z
                @test bounded
                @test validate_sampler(s)
            end
        end
    end

    @testset "Geweke: the probit sampler" begin
        n = 6
        X = reshape(collect(0.0:(n - 1)), n, 1)
        cuts = [[1.5, 3.5]]
        labels0 = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
        declared = InverseGammaLeafScale(; shape = 3.0)
        for wrong in (false, true)
            s0 = BARTSampler(
                X, labels0; outcome = ProbitOutcome(; offset = 0.0), ntrees = 2,
                cutpoints = cuts, max_depth = 2, seed = 1, sample_leaf_scale = declared
            )
            a, b = s0.model.leaf_variance_shape, s0.model.leaf_variance_scale
            prior = wrong ? InverseGammaLeafScale(; shape = a / 2, scale = b / 2) : declared
            s = BARTSampler(
                X, labels0; outcome = ProbitOutcome(; offset = 0.0), ntrees = 2,
                cutpoints = cuts, max_depth = 2, seed = 14, sample_leaf_scale = prior
            )
            rng = StableRNG(15)
            leafprior = ls_leaf_count_prior(
                X, s.data.cutpoints, s.prior.alpha, s.prior.beta,
                2, 4
            )
            exact = vcat(leafprior, ls_precision_moments(a, b), 0.0)
            function regenerate!()
                f = fitted(s)
                set_response!(s, [f[i] + randn(rng) > 0 ? 1.0 : 0.0 for i in 1:n])
            end
            function step!()
                sample!(s, 1)
                regenerate!()
                tree = s.trees[1].tree
                f1 = tree.value[BART.leaf_node(tree, s.data.bins, 1)]
                return vcat(
                    ls_indicators(ls_leafcount(tree), 4),
                    [1 / s.tau2, 1 / s.tau2^2, f1]
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = ls_batch_means(step!, length(exact); len = 10_000)
            z, bounded = ls_worst(
                estimate, mcse, exact, 0.05 .* max.(1.0, abs.(exact));
                nprob = 4
            )
            if wrong
                ls_report("negative control (halved hyperparameters)", z)
                @test z > 3 * LS_Z
            else
                ls_report("Geweke probit", z)
                @test z < LS_Z
                @test bounded
            end
        end
    end

    @testset "Geweke: the bcf sweep, both leaf scales sampled" begin
        n = 6
        X = reshape(collect(0.0:(n - 1)), n, 1)
        zt = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
        y0 = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
        function pair(rng, pmu, ptau)
            mu = BARTSampler(
                X, y0; ntrees = 1, k = 2.0, alpha = 0.95, beta = 2.0,
                max_depth = 2, rng = rng, sample_leaf_scale = pmu
            )
            tau = BasisSampler(
                X, y0, zt; ntrees = 1, k = 2.0, alpha = 0.25, beta = 3.0,
                max_depth = 2, sigest = mu.sigest, sample_sigma2 = false,
                initial_sigma2 = Float64(mu.sigma2), rng = rng, sample_leaf_scale = ptau
            )
            return mu, tau
        end
        # The sweep of bcf (src/bcf.jl), written out.
        function sweep!(mu, tau, scale, ystar, mu_fit, tau_fit, offset)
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
        declared = InverseGammaLeafScale(; shape = 3.0)
        # The mirror reproduces bcf bit for bit, leaf variances included.
        fit = bcf(
            X, zt, y0; propensity = nothing, ntrees_mu = 1, ntrees_tau = 1,
            max_depth_mu = 2, max_depth_tau = 2, nsave = 6, nburn = 4, seed = 16,
            sample_leaf_scale_mu = declared, sample_leaf_scale_tau = declared
        )
        streams, _ = BART._chain_streams(16, nothing, 1)
        mu, tau = pair(streams[1], declared, declared)
        scale = Float64(mu.data.transform.scale)
        ystar = tau.data.y
        mu_fit, tau_fit, offset = zeros(n), zeros(n), zeros(n)
        mu_leaf, tau_leaf = Float64[], Float64[]
        for _ in 1:10
            sweep!(mu, tau, scale, ystar, mu_fit, tau_fit, offset)
            push!(mu_leaf, Float64(mu.tau2))
            push!(tau_leaf, tau.leaf_covariance[1, 1])
        end
        @test mu_leaf[5:10] == vec(fit.mu_leaf_variance)
        @test tau_leaf[5:10] == vec(fit.tau_leaf_variance)
        for wrong in (false, true)
            mu0, tau0 = pair(StableRNG(1), declared, declared)
            amu, bmu = mu0.model.leaf_variance_shape, mu0.model.leaf_variance_scale
            atau, btau = tau0.model.leaf_variance_shape, tau0.model.leaf_variance_scale
            s2 = Float64(mu0.data.transform.scale)^2
            pmu = wrong ? InverseGammaLeafScale(; shape = amu / 2, scale = bmu / 2 * s2) :
                declared
            ptau = wrong ? InverseGammaLeafScale(; shape = atau / 2, scale = btau / 2 * s2) :
                declared
            rng = StableRNG(17)
            mu, tau = pair(StableRNG(18), pmu, ptau)
            transform = mu.data.transform
            scale = Float64(transform.scale)
            ystar = tau.data.y
            mu_fit, tau_fit, offset = zeros(n), zeros(n), zeros(n)
            nu, lambda = mu.model.nu, mu.model.lambda
            muprior = ls_leaf_count_prior(X, mu.data.cutpoints, 0.95, 2.0, 2, 4)
            tauprior = ls_leaf_count_prior(X, tau.data.cutpoints, 0.25, 3.0, 2, 4)
            exact = vcat(
                muprior, tauprior, ls_precision_moments(nu / 2, nu * lambda / 2),
                ls_precision_moments(amu, bmu), ls_precision_moments(atau, btau)
            )
            function regenerate!()
                for i in 1:n
                    ystar[i] = mu_fit[i] + tau_fit[i] + sqrt(mu.sigma2) * randn(rng)
                end
                set_response!(mu, [Float64(transform.offset) + scale * ystar[i] for i in 1:n])
            end
            function step!()
                sweep!(mu, tau, scale, ystar, mu_fit, tau_fit, offset)
                regenerate!()
                t_mu = 1 / Float64(mu.tau2)
                t_tau = 1 / tau.leaf_covariance[1, 1]
                return vcat(
                    ls_indicators(ls_leafcount(mu.trees[1].tree), 4),
                    ls_indicators(ls_leafcount(tau.trees[1].tree), 4),
                    [1 / mu.sigma2, 1 / mu.sigma2^2, t_mu, t_mu^2, t_tau, t_tau^2]
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = ls_batch_means(step!, length(exact))
            z, bounded = ls_worst(
                estimate, mcse, exact, 0.05 .* max.(1.0, abs.(exact));
                nprob = 8
            )
            if wrong
                ls_report("negative control (halved hyperparameters)", z)
                @test z > 3 * LS_Z
            else
                ls_report("Geweke bcf", z)
                @test z < LS_Z
                @test bounded
            end
        end
    end
end
