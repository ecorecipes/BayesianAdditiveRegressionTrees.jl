# Backlog gap 24: DART's `augment`, implemented as the data augmentation of
# Linero (2018, supplement, section S.2, Algorithm 1) for the update of the
# Dirichlet split probabilities (src/splitupdates.jl). R BART's
# `augment = TRUE` (fixed, truncated counts added at every grow proposal and
# kept for the rest of the run) is recorded as a divergence and not copied
# (decisions 0019 and 0020).
#
# Checks, in the order of CLAUDE.md:
#
# - the latent step in closed form: at one node with eligible weight P and
#   blocked weight Q, the failed attempts are geometric (P(F = 0) = P,
#   E F = Q / P, Var F = Q / P^2) and a group's share has mean
#   (its blocked weight) / P; beyond 2^52, where the counts are BigInt, the
#   mean of a share's log is -γ - log(-log(1 - P)) + log(share);
# - the exact draws of counts beyond 2^52 (decision 0020): the Bernoulli,
#   geometric and binomial samplers in BigInt against their exact laws, on
#   small parameters (where they share the Float64 samplers' law) and huge
#   ones, including low binary digits that a Float64 could not hold; the
#   node's counts with the BigInt path forced on small counts and with the
#   default limit, against the exact negative multinomial; the boundary at
#   2^52; exact group sums past 2^53; a whole update with BigInt counts;
# - the update of s on fixed trees, run as a chain, against the exact
#   conditional Dir(s; α/G + c) prod_u 1 / P_u(s) by Gauss-Legendre
#   quadrature (the same case as test_split_priors.jl), with negative
#   controls that must fail: the conjugate update without augmentation,
#   R BART-style floor counts s_j / (P_u Q_u) kept across updates, and the
#   paper's latent counts kept instead of redrawn;
# - prior simulation (the whole sampler, likelihood off) against the exact
#   marginal prior of the tree with s integrated out;
# - a Geweke joint-distribution test of the Gaussian sampler (a sweep given
#   the data, then fresh data from the likelihood), whose negative control
#   is the conjugate update without augmentation, which must fail;
# - composition: fingerprints, the transition format suffix, fit format 10,
#   reading a format 9 record, resume, refusals.
#
# Seeds are fixed and were not selected. Thresholds: 5 Monte Carlo standard
# errors, with a separate bound on each standard error.

import Random
using LinearAlgebra: SymTridiagonal, eigen

const DAU_Z = 5.0
const DAU_BATCHES = 60

function dau_legendre(n::Int)
    J = SymTridiagonal(zeros(n), [k / sqrt(4k^2 - 1) for k in 1:(n - 1)])
    decomposition = eigen(J)
    return (decomposition.values .+ 1) ./ 2, decomposition.vectors[1, :] .^ 2
end

dau_report(label, z) = REFERENCE_MODE.progress &&
    println(
    stderr, "  DART augment, ", label, ": worst |z| = ",
    round(z; digits = 2)
)

# A generator that returns scripted UInt64 digits, to check the exact
# Bernoulli comparison digit by digit.
struct DauDigits <: Random.AbstractRNG
    digits::Vector{UInt64}
end
Random.rand(r::DauDigits, ::Random.SamplerType{UInt64}) = popfirst!(r.digits)

# Worst |z| of batch means against exact values; whether every standard
# error is within `max_se` (and positive where the value is not tiny).
function dau_worst(means, exact; max_se = 0.01)
    estimate, mcse = m3_batch_summary(means)
    z = abs.(estimate .- exact) ./ max.(mcse, 1.0e-15)
    bounded = all(mcse .< max_se) && all(mcse[j] > 0 for j in eachindex(exact) if exact[j] > 1.0e-3)
    return maximum(z), bounded, estimate, mcse
end

# The fixed ensemble of test_split_priors.jl: x3 has no legal rule at the
# left child of tree 1, and only x1 has one at the right child of tree 2.
function dau_fixed_trees(alpha; augment = true)
    X = hcat(
        collect(0.0:7.0), [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    )
    data = BARTData(X, collect(1.0:8.0))
    realized = BART._realize_split_prior(
        DirichletSplitPrior(;
            concentration = alpha,
            augment = augment
        ), 3
    )
    state = BART._SplitState(realized, 3)
    prior = BART._tree_prior_with(TreePrior(), realized, state)
    tree1 = Tree()
    left, _ = grow!(tree1, 1, 1, 4)
    grow!(tree1, left, 2, 1)
    tree2 = Tree()
    _, right = grow!(tree2, 1, 3, 1)
    grow!(tree2, right, 1, 7)
    trees = [TreeState(tree1, data, prior), TreeState(tree2, data, prior)]
    return data, state, prior, trees
end

# The exact conditional's mean on the triangle s1 = a, s2 = (1 - a) b; the
# blocked sets are {3} (P = s1 + s2) and {2, 3} (P = s1).
function dau_exact_mean(shape, nodes)
    x, w = dau_legendre(nodes)
    total = 0.0
    first = zeros(3)
    for (i, a) in enumerate(x), (j, b) in enumerate(x)
        s = [a, (1 - a) * b, (1 - a) * (1 - b)]
        density = prod(s .^ (shape .- 1)) / (s[1] + s[2]) / s[1] * (1 - a)
        weight = w[i] * w[j] * density
        total += weight
        first .+= weight .* s
    end
    return first ./ total
end

# Runs `step!` (one update of s) as a chain and returns the batch means of s.
function dau_chain(step!, state; burn = 1_000, batch_length = 2_000)
    for _ in 1:burn
        step!()
    end
    means = zeros(DAU_BATCHES, length(state.log_s))
    for batch in 1:DAU_BATCHES, _ in 1:batch_length
        step!()
        means[batch, :] .+= exp.(state.log_s)
    end
    return means ./ batch_length
end

# The blocked sets and eligible weights of the internal nodes of `trees`.
function dau_blocked_sets(trees, data, prior)
    sets = Vector{Vector{Int}}()
    for t in trees, node in internal_nodes(t.tree)
        eligible = Set(rule.variable for rule in legal_rules(t, data, prior, node))
        push!(sets, [v for v in 1:size(data.bins, 2) if !(v in eligible)])
    end
    return sets
end

# A test-local update of s from the conjugate Dirichlet with extra counts.
function dau_conjugate!(rng, state, trees, extra)
    G = length(state.log_s)
    counts = BART._split_counts!(state, trees)
    shape = [state.concentration / G + counts[g] + extra[g] for g in 1:G]
    BART._log_rand_dirichlet!(rng, state.log_s, shape)
    for v in eachindex(state.log_weights)
        g = state.group[v]
        state.log_weights[v] = state.log_s[g] - log(state.group_size[g])
    end
    return state
end

# The marginal prior of one tree, p(T) = ∫ p(T | s) p(s) ds, for two
# predictors with s ~ Beta(1/2, 1/2) (concentration α = 1), by Gauss-Legendre
# quadrature after s = (1 - cos(π u)) / 2, under which the arcsine density
# is uniform in u on (0, 1) and the integrand is smooth.
function dau_marginal_prior(X, max_depth, beta; nodes = 64)
    cuts = M4Tiny.midpoints(Matrix{Float64}(X))
    s0 = TreeReference.Support(Matrix{Float64}(X), cuts, 0.95, beta, max_depth, 1, ones(2))
    trees = first.(TreeReference.enumerate_trees(s0))
    x, w = dau_legendre(nodes)
    probabilities = zeros(length(trees))
    for i in eachindex(x)
        s = (1 - cos(pi * x[i])) / 2
        support = TreeReference.Support(
            Matrix{Float64}(X), cuts, 0.95, beta, max_depth, 1,
            [s, 1 - s]
        )
        for (k, tree) in enumerate(trees)
            probabilities[k] += w[i] * TreeReference.tree_prior(support, tree)
        end
    end
    return trees, probabilities
end

@testset "DART augment (backlog gap 24)" begin

    @testset "construction, refusals, fingerprints and fit format 10" begin
        @test DirichletSplitPrior().augment === false
        @test_throws "augment must be true or false, got 1" DirichletSplitPrior(; augment = 1)
        @test BART._realize_split_prior(DirichletSplitPrior(; augment = true), 3).augment
        @test DirichletSplitPrior(; augment = true) != DirichletSplitPrior()
        @test_throws "sparse_augment must be true or false" TransitionConfig(;
            seed = 1,
            initial_sigma2 = 1.0, sparse_augment = 1
        )
        X = hcat(collect(0.0:0.1:1.9), repeat([0.0, 1.0], 10), collect(20:-1:1) ./ 3)
        y = sin.(3 .* X[:, 1]) .+ X[:, 2]
        off = bart(
            X, y; ntrees = 4, nburn = 10, nsave = 6, nchains = 2, seed = 3,
            split_prior = DirichletSplitPrior()
        )
        on = bart(
            X, y; ntrees = 4, nburn = 10, nsave = 6, nchains = 2, seed = 3,
            split_prior = DirichletSplitPrior(; augment = true)
        )
        @test on.model.split_prior.augment && !off.model.split_prior.augment
        # A seed alone reproduces a multi-chain run (threaded when
        # JULIA_NUM_THREADS > 1).
        @test on == bart(
            X, y; ntrees = 4, nburn = 10, nsave = 6, nchains = 2, seed = 3,
            split_prior = DirichletSplitPrior(; augment = true)
        )
        @test split_probabilities(on) != split_probabilities(off)
        # The two updates target the same posterior: one model fingerprint,
        # and the transition records the choice.
        @test on.model_fingerprint == off.model_fingerprint
        @test on.transition_fingerprint != off.transition_fingerprint
        @test on.transition.sparse_augment && !off.transition.sparse_augment
        text_on = BART._canonical_string(on.transition)
        text_off = BART._canonical_string(off.transition)
        @test startswith(text_on, "{\"format\":\"bart-transition/1+sparse-augment-1\"")
        @test endswith(text_on, ",\"sparse_augment\":true}")
        @test !occursin("sparse_augment", text_off)
        @test replace(
            text_on, "+sparse-augment-1" => "",
            ",\"sparse_augment\":true" => ""
        ) == text_off
        threaded = bart(
            X, y; ntrees = 4, nburn = 2, nsave = 2, seed = 3, row_block = 8,
            split_prior = DirichletSplitPrior(; augment = true)
        )
        @test occursin(
            "\"format\":\"bart-transition/1+row-block-1+sparse-augment-1\"",
            BART._canonical_string(threaded.transition)
        )
        @test endswith(
            BART._canonical_string(threaded.transition),
            "\"row_block\":8,\"sparse_augment\":true}"
        )
        # Every update of s is kept.
        sampler = BARTSampler(
            X, y; ntrees = 4, seed = 1,
            split_prior = DirichletSplitPrior(; augment = true)
        )
        sample!(sampler, 30)
        state = split_state(sampler)
        @test state.accepted == state.proposed == 30
        @test sum(state.probabilities) ≈ 1
        @test validate_sampler(sampler)
        # Probit and logit outcomes take it through the same sampler.
        bits = Int.(y .> 0.5)
        for outcome in (ProbitOutcome(), LogitOutcome())
            b = bart(
                X, bits; outcome = outcome, ntrees = 4, nburn = 5, nsave = 3, seed = 2,
                split_prior = DirichletSplitPrior(; augment = true)
            )
            @test b.transition.sparse_augment
        end
        # The fixed-depth model always updates s by data augmentation.
        @test_throws "augment = true is not an option of DirichletSplitPrior with " *
            "constraint_policy = :globally_conditioned_prior" FixedDepthSampler(
            X, y;
            max_depth = 2, ntrees = 2, seed = 1, min_leaf_n = 0,
            split_prior = DirichletSplitPrior(; augment = true)
        )
        @test FixedDepthSampler(
            X, y; max_depth = 2, ntrees = 2, seed = 1, min_leaf_n = 0,
            split_prior = DirichletSplitPrior()
        ) isa FixedDepthSampler
        # R BART's omega stays refused (decision 0019).
        @test_throws "omega = 1 is not an option of DirichletSplitPrior" DirichletSplitPrior(;
            augment = true, omega = 1
        )

        # Fit format 10: the record round-trips; a format 9 record (without
        # the new fields) reads as a fit without augmentation, fingerprints
        # unchanged; a record whose transition disagrees with its prior is
        # damaged.
        document = BART._fit_document(on)
        @test document["version"] == 15
        @test BART._FIELDS_ADDED[10 - 3] == (10 => BART._FIELDS_ADDED_V10)
        @test Dict(t => first.(l) for (t, l) in BART._FIELDS_ADDED_V10) ==
            Dict("DirichletSplitPrior" => ["augment"], "TransitionConfig" => ["sparse_augment"])
        @test BART._fit_from_document(deepcopy(document)) == on
        io = IOBuffer()
        save_fit(io, on)
        @test load_fit(seekstart(io)) == on
        old = BART._fit_document(off)
        BART._strip_added_fields!(old, 9)
        old["version"] = 9
        loaded = BART._fit_from_document(old)
        @test loaded == off && loaded.transition_fingerprint == off.transition_fingerprint
        @test !loaded.model.split_prior.augment
        damaged = BART._fit_document(on)
        damaged["fit"]["fields"]["transition"]["fields"]["sparse_augment"] =
            BART._node("bool", "v" => false)
        @test_throws ArgumentError BART._fit_from_document(damaged)
        # A resumed run keeps the update.
        resumed = resume(on; nburn = 0, nsave = 4, seed = 9)
        @test resumed.transition.sparse_augment
        @test resumed.model_fingerprint == on.model_fingerprint
    end

    @testset "failed attempts at one node: closed form" begin
        # Four predictors in three groups, [1, 2, 2, 3]; predictors 2 and 4
        # have no legal rule at the node.
        realized = BART._realize_split_prior(
            DirichletSplitPrior(;
                groups = [1, 2, 2, 3],
                augment = true
            ), 4
        )
        state = BART._SplitState(realized, 4)
        s = [0.3, 0.5, 0.2]
        state.log_s .= log.(s)
        for v in 1:4
            g = state.group[v]
            state.log_weights[v] = state.log_s[g] - log(state.group_size[g])
        end
        w = exp.(state.log_weights)
        blocked = [false, true, false, true]
        P = w[1] + w[3]
        Q = w[2] + w[4]
        log_p, log_q = log(P), log(Q)
        rng = StableRNG(41)
        ndraws = 400_000
        zero_count = 0
        total = zeros(ndraws)
        groups = zeros(ndraws, 3)
        for i in 1:ndraws
            fill!(state.latent, 0.0)
            BART._draw_failed_attempts!(rng, state, blocked, log_p, log_q)
            total[i] = sum(state.latent)
            groups[i, :] .= state.latent
            zero_count += total[i] == 0
        end
        @test all(iszero, state.big_latent)
        @test all(isinteger, total)
        @test all(groups[:, 1] .== 0)
        # P(F = 0) = P, E F = Q / P, Var F = Q / P^2, and the shares w_v / P.
        p0 = zero_count / ndraws
        z_p0 = abs(p0 - P) / sqrt(P * (1 - P) / ndraws)
        moments = m3_moments(total)
        mean_f, var_f, se_mean, se_var = moments.mean, moments.variance, moments.mean_se,
            moments.variance_se
        z_mean = abs(mean_f - Q / P) / se_mean
        z_var = abs(var_f - Q / P^2) / se_var
        share_mean = [sum(groups[:, g]) / ndraws for g in 2:3]
        share_se = [
            sqrt(sum(abs2, groups[:, g] .- share_mean[g - 1]) / (ndraws - 1) / ndraws)
                for g in 2:3
        ]
        z_share = abs.(share_mean .- [w[2], w[4]] ./ P) ./ share_se
        worst = maximum([z_p0, z_mean, z_var, z_share...])
        dau_report("latent counts at one node", worst)
        @test worst < DAU_Z
        @test se_mean < 0.01 && maximum(share_se) < 0.01

        # Eligible weight exp(-800) (only predictor 1 has a legal rule, and
        # s_1 = exp(-800)): the counts are BigInt (decision 0020). log F =
        # log E - log(-log(1 - P)) with E ~ Exp(1), and each group's share is
        # its binomial mean to a relative spread far below double precision,
        # so the mean of its log is -γ - log P + log(share).
        state.log_s .= [-800.0, log(0.6), log(0.4)]
        for v in 1:4
            g = state.group[v]
            state.log_weights[v] = state.log_s[g] - log(state.group_size[g])
        end
        tiny_blocked = [false, true, true, true]
        log_p_tiny = state.log_weights[1]
        log_q_one = BART._log_sum_weights(state.log_weights, tiny_blocked)
        @test log_p_tiny == -800.0 && abs(log_q_one) < 1.0e-15
        nlog = 20_000
        logs = zeros(nlog, 2)
        float_counts = 0
        for i in 1:nlog
            fill!(state.latent, 0.0)
            fill!(state.big_latent, BigInt(0))
            BART._draw_failed_attempts!(rng, state, tiny_blocked, log_p_tiny, log_q_one)
            float_counts += any(!iszero, state.latent)
            logs[i, 1] = Float64(log(BigFloat(state.big_latent[2])))
            logs[i, 2] = Float64(log(BigFloat(state.big_latent[3])))
        end
        @test float_counts == 0 && all(isfinite, logs)
        expected = -Base.MathConstants.eulergamma - log_p_tiny .+ log.([0.6, 0.4])
        means = vec(sum(logs; dims = 1)) ./ nlog
        se = sqrt(pi^2 / 6 / nlog)
        z_log = maximum(abs.(means .- expected) ./ se)
        dau_report("latent counts beyond 2^52 (BigInt)", z_log)
        @test z_log < DAU_Z
        # The two groups' logs differ by the log of their weight ratio.
        @test maximum(abs.(logs[:, 1] .- logs[:, 2] .- log(0.6 / 0.4))) < 1.0e-6
    end

    @testset "exact draws of large counts (decision 0020)" begin
        # Above 2^52 the counts are drawn exactly in BigInt: a Bernoulli
        # compared digit by digit with a uniform, a geometric from its
        # independent binary digits, a binomial by rejection. Each is checked
        # against its exact law, on small parameters (where the Float64
        # samplers have the same law) and on huge ones.

        # The Bernoulli on scripted base-2^64 digits of U: 2^-60 + 2^-100 has
        # the digits 2^4 and 2^28 and no more.
        two_digits = 2.0^-60 + 2.0^-100
        @test BART._exact_bernoulli(DauDigits([UInt64(15)]), two_digits)
        @test !BART._exact_bernoulli(DauDigits([UInt64(17)]), two_digits)
        @test BART._exact_bernoulli(DauDigits([UInt64(16), UInt64(2)^28 - 1]), two_digits)
        @test !BART._exact_bernoulli(DauDigits([UInt64(16), UInt64(2)^28]), two_digits)
        third = setprecision(() -> BigFloat(1) / 3, BigFloat, 200)
        digit = 0x5555555555555555
        @test BART._exact_bernoulli(DauDigits([digit, digit, digit, UInt64(0)]), third)
        @test !BART._exact_bernoulli(DauDigits([digit, digit + 1]), third)
        @test !BART._exact_bernoulli(DauDigits(UInt64[]), 0.0)
        @test BART._exact_bernoulli(DauDigits(UInt64[]), 1.0)
        @test_throws BART.NumericalStateError BART._exact_bernoulli(DauDigits(UInt64[]), NaN)
        rng = StableRNG(2401)
        nbern = 200_000
        hits = count(_ -> BART._exact_bernoulli(rng, 0.3), 1:nbern)
        z_bern = abs(hits / nbern - 0.3) / sqrt(0.3 * 0.7 / nbern)

        # Geometric, rate 0.3: P(F = k) = (1 - q) q^k, q = exp(-0.3).
        q = exp(-0.3)
        ngeo = 200_000
        cells = zeros(Int, 11)
        for _ in 1:ngeo
            f = BART._big_geometric(rng, log(0.3))
            cells[Int(min(f, 10)) + 1] += 1
        end
        exact_cells = [[(1 - q) * q^k for k in 0:9]; q^10]
        z_geo = maximum(
            abs.(cells ./ ngeo .- exact_cells) ./
                sqrt.(exact_cells .* (1 .- exact_cells) ./ ngeo)
        )

        # Geometric, rate 2^-100 (counts near 10^30): F λ is exponential to
        # within 2^-100, E[F λ] = λ / (exp(λ) - 1), the median is near
        # log(2) / λ, and the low digits are fair (P(F odd) = 1 / (1 + q),
        # 1/2 to within 2^-101; the digit 2^60 likewise): a count rounded to
        # a Float64 could not have them.
        lambda = 2.0^-100
        nbig = 20_000
        big_draws = [BART._big_geometric(rng, log(lambda)) for _ in 1:nbig]
        scaled = [Float64(f * big(lambda)) for f in big_draws]
        moments = m3_moments(scaled)
        z_scaled = abs(moments.mean - 1) / moments.mean_se
        median_cut = BigInt(ceil(big(log(2.0)) / big(lambda)))
        above = count(>=(median_cut), big_draws) / nbig
        z_median = abs(above - 0.5) / sqrt(0.25 / nbig)
        residues = [count(f -> mod(f, 4) == r, big_draws) / nbig for r in 0:3]
        z_mod = maximum(abs.(residues .- 0.25) ./ sqrt(0.25 * 0.75 / nbig))
        bit60 = count(f -> isodd(f >> 60), big_draws) / nbig
        z_bit = abs(bit60 - 0.5) / sqrt(0.25 / nbig)
        @test moments.mean_se < 0.01
        @test_throws BART.NumericalStateError BART._big_geometric(rng, Inf)

        # Binomial on small sizes (the BigInt sampler forced where the
        # Float64 one also applies): both against the exact probabilities,
        # including tied modes (n = 9, p = 1/2) and a mode at 0.
        z_small = 0.0
        nsmall = 40_000
        for (n, p) in ((1, 0.5), (7, 0.3), (9, 0.5), (20, 0.05))
            exact_pmf = [binomial(n, k) * p^k * (1 - p)^(n - k) for k in 0:n]
            for sampler in (
                    () -> BART._big_binomial(rng, BigInt(n), p),
                    () -> BigInt(BART._fd_binomial(rng, Float64(n), p)),
                )
                tally = zeros(Int, n + 1)
                for _ in 1:nsmall
                    tally[Int(sampler()) + 1] += 1
                end
                z = abs.(tally ./ nsmall .- exact_pmf) ./
                    sqrt.(exact_pmf .* (1 .- exact_pmf) ./ nsmall)
                z_small = max(z_small, maximum(z[exact_pmf .> 1.0e-4]))
                @test all(tally[exact_pmf .== 0] .== 0)
            end
        end
        @test BART._big_binomial(rng, BigInt(0), 0.3) == 0
        @test BART._big_binomial(rng, big(2)^90, 0.0) == 0
        @test BART._big_binomial(rng, big(2)^90, 1.0) == big(2)^90
        @test_throws BART.NumericalStateError BART._big_binomial(rng, BigInt(-1), 0.3)
        @test_throws BART.NumericalStateError BART._big_binomial(rng, BigInt(5), 1.5)

        # Binomial on huge sizes: n = 2^80 + 12345, p = 0.3, standardized
        # mean 0 and variance 1, and P(k even) = (1 + 0.4^n) / 2 = 1/2.
        n = big(2)^80 + 12345
        p = 0.3
        mean_k = n * big(p)
        sd_k = sqrt(mean_k * (1 - big(p)))
        nhuge = 20_000
        draws = [BART._big_binomial(rng, n, p) for _ in 1:nhuge]
        @test all(0 .<= draws .<= n)
        standardized = [Float64((k - mean_k) / sd_k) for k in draws]
        moments_huge = m3_moments(standardized)
        z_huge = max(
            abs(moments_huge.mean) / moments_huge.mean_se,
            abs(moments_huge.variance - 1) / moments_huge.variance_se
        )
        even = count(iseven, draws) / nhuge
        z_even = abs(even - 0.5) / sqrt(0.25 / nhuge)
        # n = 2^100, p = 3 * 2^-100: np = 3, the law is Poisson(3) to within
        # 10^-29 in each probability.
        n_rare = big(2)^100
        tally = zeros(Int, 10)
        for _ in 1:nsmall
            tally[Int(min(BART._big_binomial(rng, n_rare, 3 * 2.0^-100), 9)) + 1] += 1
        end
        poisson = [exp(-3.0) * 3.0^k / factorial(k) for k in 0:8]
        poisson = [poisson; 1 - sum(poisson)]
        z_rare = maximum(
            abs.(tally ./ nsmall .- poisson) ./
                sqrt.(poisson .* (1 .- poisson) ./ nsmall)
        )
        # p close to one: n - k has mean n (1 - p) = 2^30 and variance
        # n p (1 - p).
        p_high = 1 - 2.0^-50
        misses = [
            Float64(big(2)^80 - BART._big_binomial(rng, big(2)^80, p_high))
                for _ in 1:nhuge
        ]
        moments_high = m3_moments(misses)
        z_high = abs(moments_high.mean - 2.0^30) / moments_high.mean_se
        @test moments_high.mean_se < 2.0^30 * 1.0e-3

        # The failed attempts at one node (four predictors in three groups,
        # predictors 2 and 4 blocked) with the Float64 limit lowered to 2, so
        # that 41% of the counts take the BigInt path, and with the default
        # limit: the same negative multinomial law, E A_g = w_g / P,
        # Var A_g = w_g (P + w_g) / P^2, Cov(A_2, A_3) = w_2 w_4 / P^2, and
        # P(F = k) = P Q^k.
        realized = BART._realize_split_prior(
            DirichletSplitPrior(;
                groups = [1, 2, 2, 3],
                augment = true
            ), 4
        )
        state = BART._SplitState(realized, 4)
        state.log_s .= log.([0.06, 0.6, 0.34])
        for v in 1:4
            g = state.group[v]
            state.log_weights[v] = state.log_s[g] - log(state.group_size[g])
        end
        w = exp.(state.log_weights)
        blocked = [false, true, false, true]
        P = w[1] + w[3]
        Q = w[2] + w[4]
        log_p, log_q = log(P), log(Q)
        nnode = 60_000
        z_node = 0.0
        big_fraction = 0.0
        for limit in (2.0, BART._AUGMENT_FLOAT_LIMIT)
            counts = zeros(Int, nnode, 3)
            nbig_path = 0
            for i in 1:nnode
                fill!(state.latent, 0.0)
                fill!(state.big_latent, BigInt(0))
                BART._draw_failed_attempts!(rng, state, blocked, log_p, log_q; limit = limit)
                nbig_path += any(!iszero, state.big_latent)
                for g in 1:3
                    counts[i, g] = Int(state.big_latent[g]) + Int(state.latent[g])
                end
            end
            limit == 2.0 && (big_fraction = nbig_path / nnode)
            if limit != 2.0
                @test nbig_path == 0
            end
            @test all(counts[:, 1] .== 0)
            a2 = Float64.(counts[:, 2])
            a3 = Float64.(counts[:, 3])
            exact_mean = [w[2], w[4]] ./ P
            exact_var = [w[2] * (P + w[2]), w[4] * (P + w[4])] ./ P^2
            z = Float64[]
            for (j, a) in enumerate((a2, a3))
                m = m3_moments(a)
                push!(
                    z, abs(m.mean - exact_mean[j]) / m.mean_se,
                    abs(m.variance - exact_var[j]) / m.variance_se
                )
            end
            products = (a2 .- sum(a2) / nnode) .* (a3 .- sum(a3) / nnode)
            cov_moments = m3_moments(products)
            push!(z, abs(cov_moments.mean - w[2] * w[4] / P^2) / cov_moments.mean_se)
            totals = counts[:, 2] .+ counts[:, 3]
            for k in 0:5
                exact_k = P * Q^k
                push!(
                    z, abs(count(==(k), totals) / nnode - exact_k) /
                        sqrt(exact_k * (1 - exact_k) / nnode)
                )
            end
            z_node = max(z_node, maximum(z))
        end
        @test abs(big_fraction - Q^2) < 0.02

        # The boundary: eligible weight P = 2^-52, so that P(F >= 2^52) is
        # exp(-2^52 λ), about exp(-1), with λ = -log(1 - P). Below the limit
        # every count is a Float64 and above it a BigInt; F λ has mean
        # λ / (exp(λ) - 1); P(F >= 2^53) = exp(-2^53 λ); and the counts
        # above 2^53, which a Float64 holds only when even, are odd half the
        # time.
        tiny_blocked = [false, true, true, true]
        state.log_s .= [-52 * log(2.0), log(0.6), log(0.4)]
        for v in 1:4
            g = state.group[v]
            state.log_weights[v] = state.log_s[g] - log(state.group_size[g])
        end
        log_p_edge = state.log_weights[1]
        log_q_edge = BART._log_sum_weights(state.log_weights, tiny_blocked)
        rate = big(-log1p(-exp(log_p_edge)))
        nedge = 20_000
        totals = Vector{BigInt}(undef, nedge)
        mixed = 0
        for i in 1:nedge
            fill!(state.latent, 0.0)
            fill!(state.big_latent, BigInt(0))
            BART._draw_failed_attempts!(rng, state, tiny_blocked, log_p_edge, log_q_edge)
            in_big = any(!iszero, state.big_latent)
            in_float = any(!iszero, state.latent)
            mixed += in_big && in_float
            totals[i] = sum(state.big_latent) + BigInt(sum(state.latent))
            mixed += in_big != (totals[i] >= big(2)^52)
        end
        @test mixed == 0
        beyond = count(>=(big(2)^52), totals) / nedge
        beyond2 = count(>=(big(2)^53), totals) / nedge
        exact_beyond = Float64(exp(-big(2)^52 * rate))
        exact_beyond2 = Float64(exp(-big(2)^53 * rate))
        edge_moments = m3_moments([Float64(t * rate) for t in totals])
        odd_beyond = [isodd(t) for t in totals if t >= big(2)^53]
        z_edge = maximum(
            [
                abs(beyond - exact_beyond) / sqrt(exact_beyond * (1 - exact_beyond) / nedge),
                abs(beyond2 - exact_beyond2) / sqrt(exact_beyond2 * (1 - exact_beyond2) / nedge),
                abs(edge_moments.mean - Float64(rate / expm1(rate))) / edge_moments.mean_se,
                abs(sum(odd_beyond) / length(odd_beyond) - 0.5) / sqrt(0.25 / length(odd_beyond)),
            ]
        )
        @test length(odd_beyond) > 1_000

        worst = maximum(
            [
                z_bern, z_geo, z_scaled, z_median, z_mod, z_bit, z_small, z_huge,
                z_even, z_rare, z_high, z_node, z_edge,
            ]
        )
        dau_report("exact large counts", worst)
        @test worst < DAU_Z

        # Group sums stay exact past 2^53, where they move to BigInt.
        fill!(state.latent, 0.0)
        fill!(state.big_latent, BigInt(0))
        state.latent[2] = 2.0^53 - 1
        BART._add_latent!(state, 2, 5.0)
        @test state.latent[2] == 0 && state.big_latent[2] == big(2)^53 + 4
        BART._add_latent!(state, 2, 3.0)
        @test state.latent[2] == 3 && state.big_latent[2] == big(2)^53 + 4

        # A whole update whose counts are BigInt (s_1 = exp(-800), the only
        # predictor with a legal rule at one node): s stays a probability
        # vector and the BigInt counts reach the Dirichlet.
        data, fixed_state, fixed_prior, trees = dau_fixed_trees(6.0)
        fixed_state.log_s .= [-800.0, log(0.6), log(0.4)]
        for v in 1:3
            fixed_state.log_weights[v] = fixed_state.log_s[v]
        end
        workspace = ProposalWorkspace(data)
        BART._update_split_state!(
            rng, fixed_state, trees, data.bins, fixed_prior,
            workspace.legal_first, workspace.legal_count, workspace.hist
        )
        @test sum(!iszero, fixed_state.big_latent) == 2
        @test all(isfinite, fixed_state.log_s) && sum(exp, fixed_state.log_s) ≈ 1
        @test fixed_state.accepted == fixed_state.proposed == 1
    end

    @testset "s given fixed trees: the exact conditional, and negative controls" begin
        alpha = 6.0
        data, state, prior, trees = dau_fixed_trees(alpha)
        @test BART._split_counts!(state, trees) == [2, 1, 1]
        blocked_sets = dau_blocked_sets(trees, data, prior)
        @test blocked_sets == [Int[], [3], Int[], [2, 3]]
        shape = alpha / 3 .+ [2, 1, 1]
        exact = dau_exact_mean(shape, 60)
        @test maximum(abs, exact .- dau_exact_mean(shape, 120)) <= 1.0e-12
        workspace = ProposalWorkspace(data)
        rng = StableRNG(43)
        package_step!() = BART._update_split_state!(
            rng, state, trees, data.bins, prior,
            workspace.legal_first, workspace.legal_count, workspace.hist
        )
        means = dau_chain(package_step!, state)
        z, bounded, estimate, mcse = dau_worst(means, exact)
        dau_report("s on fixed trees", z)
        @test z < DAU_Z
        @test bounded
        @test state.accepted == state.proposed
        @test prior.log_weights ≈ state.log_s

        # Negative control 1: the conjugate update without augmentation.
        naive = shape ./ sum(shape)
        @test maximum(abs.(naive .- exact) ./ mcse) > 20

        # Negative control 2: R BART-style floor counts, floor(s_j / (P_u Q_u))
        # for each predictor without a legal rule at each internal node,
        # added at every update and kept across updates. The counts grow
        # without bound; once an increment is no longer a finite number (as
        # in R BART, design note specs/bart-r-dart-augment-omega,
        # consequence 7) the chain stops moving and is recorded as diverged.
        _, state_floor, _, _ = dau_fixed_trees(alpha)
        floor_kept = zeros(3)
        diverged = Ref(false)
        function floor_step!()
            diverged[] && return nothing
            s = exp.(state_floor.log_s)
            for B in blocked_sets
                isempty(B) && continue
                Q = sum(s[B])
                P = sum(s[j] for j in 1:3 if !(j in B))
                for j in B
                    increment = floor(s[j] / (P * Q))
                    isfinite(increment) || (diverged[] = true; return nothing)
                    floor_kept[j] += increment
                end
            end
            dau_conjugate!(rng, state_floor, trees, floor_kept)
            return nothing
        end
        means_floor = dau_chain(floor_step!, state_floor)
        z_floor, _, _, _ = dau_worst(means_floor, exact)
        dau_report("negative control, kept floor counts (diverged: $(diverged[]))", z_floor)
        @test diverged[] || z_floor > 20

        # Negative control 3: the paper's latent counts, kept across updates
        # instead of redrawn.
        _, state_kept, _, _ = dau_fixed_trees(alpha)
        kept = zeros(3)
        function kept_step!()
            for B in blocked_sets
                isempty(B) && continue
                mask = [v in B for v in 1:3]
                log_q = BART._log_sum_weights(state_kept.log_weights, mask)
                log_p = BART._log_sum_weights(state_kept.log_weights, .!mask)
                fill!(state_kept.latent, 0.0)
                BART._draw_failed_attempts!(rng, state_kept, mask, log_p, log_q)
                kept .+= state_kept.latent
            end
            dau_conjugate!(rng, state_kept, trees, kept)
        end
        means_kept = dau_chain(kept_step!, state_kept)
        z_kept, _, _, _ = dau_worst(means_kept, exact)
        dau_report("negative control, latent counts kept", z_kept)
        @test z_kept > 20
    end

    @testset "prior simulation: the whole sampler with the likelihood off" begin
        # x2 is binary: below a split on it, it has no legal rule.
        X = hcat([0.0, 1.0, 2.0, 3.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        alpha, beta, max_depth = 1.0, 1.0, 2
        trees, exact = dau_marginal_prior(X, max_depth, beta)
        _, finer = dau_marginal_prior(X, max_depth, beta; nodes = 128)
        @test maximum(abs, exact .- finer) <= 1.0e-10
        @test isapprox(sum(exact), 1.0; atol = 1.0e-12)
        index = Dict(TreeReference.key(tree) => k for (k, tree) in enumerate(trees))
        sampler = BARTSampler(
            X, collect(1.0:6.0); ntrees = 1, sigest = 1.0,
            prior_only = true, alpha = 0.95, beta = beta, max_depth = max_depth, seed = 47,
            split_prior = DirichletSplitPrior(; concentration = alpha, augment = true)
        )
        sample!(sampler, 1_000)
        means = zeros(DAU_BATCHES, length(trees) + 2)
        batch_length = 3_000
        for batch in 1:DAU_BATCHES, _ in 1:batch_length
            sample!(sampler, 1)
            means[batch, index[tree_key(sampler.trees[1].tree)]] += 1
            s1 = exp(sampler.split.log_s[1])
            means[batch, end - 1] += s1
            means[batch, end] += s1^2
        end
        means ./= batch_length
        # s ~ Beta(α/2, α/2): E s1 = 1/2, E s1^2 = (α/2)(α/2 + 1) / (α(α + 1)).
        target = vcat(exact, 0.5, (alpha / 2) * (alpha / 2 + 1) / (alpha * (alpha + 1)))
        z, bounded, _, _ = dau_worst(means, target)
        dau_report("prior simulation", z)
        @test z < DAU_Z
        @test bounded
        @test validate_sampler(sampler)
    end

    @testset "Geweke joint-distribution test, with a negative control" begin
        # Two trees on six rows; x2 is binary, so below a split on it, it has
        # no legal rule. The marginal of each tree's structure is the prior
        # with s integrated out, whatever the other tree.
        X = hcat([0.0, 1.0, 2.0, 3.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        y0 = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
        alpha, beta, max_depth = 1.0, 1.0, 2
        trees, exact_tree = dau_marginal_prior(X, max_depth, beta)
        index = Dict(TreeReference.key(tree) => k for (k, tree) in enumerate(trees))
        K = length(trees)
        for control in (false, true)
            s = BARTSampler(
                X, y0; ntrees = 2, max_depth = max_depth, beta = beta,
                seed = control ? 53 : 51,
                split_prior = DirichletSplitPrior(; concentration = alpha, augment = true)
            )
            nu, lambda = s.model.nu, s.model.lambda
            scale = Float64(s.data.transform.scale)
            rng = StableRNG(control ? 59 : 57)
            # The control replaces the package's update of s by the conjugate
            # update that ignores the predictors without a legal rule.
            control && (s.split.dirichlet = false)
            function regenerate!()
                fit = fitted(s)
                set_response!(s, [fit[i] + scale * sqrt(s.sigma2) * randn(rng) for i in 1:6])
            end
            function step!()
                sample!(s, 1)
                control && dau_conjugate!(rng, s.split, s.trees, zeros(2))
                regenerate!()
                out = zeros(K + 5)
                out[index[tree_key(s.trees[1].tree)]] += 0.5
                out[index[tree_key(s.trees[2].tree)]] += 0.5
                s1 = exp(s.split.log_s[1])
                tree = s.trees[1].tree
                out[K + 1] = s1
                out[K + 2] = s1^2
                out[K + 3] = 1 / s.sigma2
                out[K + 4] = 1 / s.sigma2^2
                out[K + 5] = tree.value[BART.leaf_node(tree, s.data.bins, 1)]
                return out
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            batch_length = 5_000
            means = zeros(40, K + 5)
            for b in 1:40, _ in 1:batch_length
                means[b, :] .+= step!() ./ batch_length
            end
            exact = vcat(
                exact_tree, 0.5,
                (alpha / 2) * (alpha / 2 + 1) / (alpha * (alpha + 1)),
                nu / 2 / (nu * lambda / 2), (nu / 2) * (nu / 2 + 1) / (nu * lambda / 2)^2, 0.0
            )
            estimate, mcse = m3_batch_summary(means)
            z = maximum(abs.(estimate .- exact) ./ max.(mcse, 1.0e-12))
            if control
                dau_report("Geweke negative control (no augmentation)", z)
                @test z > 3 * DAU_Z
            else
                dau_report("Geweke", z)
                @test z < DAU_Z
                @test all(mcse .<= 0.05 .* max.(1.0, abs.(exact)))
                @test validate_sampler(s)
            end
        end
    end
end
