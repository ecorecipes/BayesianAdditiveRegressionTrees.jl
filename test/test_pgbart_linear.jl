# Backlog gap 10, item 4 (decision 0021, item 1): linear leaves on a basis
# supplied by the caller in particle Gibbs (src/pgbart_linear.jl), the
# package's own model (the leaf model of bart_basis with the caller's
# likelihood). Uses PGReference (test/pgbart_reference.jl, exact posteriors
# written without the package), TreeReference and M4Tiny, and
# m3_batch_summary (test/sampler_test_support.jl).
#
# Checks, in the order of CLAUDE.md:
#
# - closed forms: the fitted local Gaussian proposal of a node's
#   coefficients under a Gaussian likelihood is the conjugate update of
#   bart_basis (precision Sigma0^-1 + W_S'W_S / v, mean P^-1 W_S'r_S / v),
#   with one, two and three basis columns; with a basis of ones it is the
#   constant-leaf proposal of src/pgbart.jl; the log prior - log proposal
#   ratio; the fallback to the prior; and the reference with a basis of ones
#   against the constant-leaf reference;
# - the chain against exact posteriors on enumerable supports: the prior
#   (a flat likelihood), the CSMC kernel alone with coefficients proposed
#   from the prior and from the local Gaussian (two trees, two basis
#   columns, Gaussian likelihood, noise variance fixed), the default kernel
#   with the elliptical slice refresh, and a Poisson likelihood with two
#   basis columns (one tree, two-dimensional quadrature); a negative control
#   with half the prior covariance fails;
# - the state's bookkeeping, seeded reproducibility and chains on threads;
# - the fit: prediction with a basis, the shared verbs, fit format 11 and its
#   upgrade, and every refusal (PyMC-BART's "mix" among them).
#
# Method as in test_pgbart.jl: batch means over PGL_BATCHES batches; a
# comparison passes within PGL_Z = 5 Monte Carlo standard errors, and every
# standard error has its own bound (0.01 for a probability, 0.02 max(1, |t|)
# for a moment t of f at a probe). Seeds are fixed and were not selected.

using LinearAlgebra: I, Symmetric, cholesky, diag, dot, inv, logdet

const PGL_BATCHES = 50
const PGL_BATCH_LENGTH = 2_000
const PGL_Z = 5.0

# Batch means of a linear-leaf chain: the first tree's structure, the total
# number of leaves, and f and f^2 at the probes (basis rows `Wp`).
function pgl_chain_batches(
        s, trees, probes::Matrix{Float64}, Wp::Matrix{Float64};
        burn = 500, batches = PGL_BATCHES, length = PGL_BATCH_LENGTH
    )
    tree_index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(trees))
    leaf_count = [count_leaves_pgl(tree) for tree in trees]
    m = Base.length(s.trees)
    maxleaves = m * maximum(leaf_count)
    bins = bin_predictors(s.ensemble.data, probes)
    nq = size(bins, 1)
    K = Base.length(trees)
    columns = K + maxleaves + 2nq
    BART._pg_advance!(s, burn)
    bm = zeros(batches, columns)
    for b in 1:batches, _ in 1:length
        BART._pg_advance!(s, 1)
        keys = [tree_index[tree_key(state.tree)] for state in s.trees]
        bm[b, keys[1]] += 1
        bm[b, K + sum(leaf_count[k] for k in keys)] += 1
        for q in 1:nq
            f = 0.0
            for (j, state) in enumerate(s.trees)
                f += dot(
                    view(Wp, q, :),
                    view(s.coefficients[j], :, leaf_node(state.tree, bins, q))
                )
            end
            bm[b, K + maxleaves + q] += f
            bm[b, K + maxleaves + nq + q] += f^2
        end
    end
    bm ./= length
    return bm
end

count_leaves_pgl(@nospecialize(tree)) = tree === nothing ? 1 :
    count_leaves_pgl(tree[3]) + count_leaves_pgl(tree[4])

# Targets and standard-error bounds, with the column groups of the batch
# means they compare (pooled as in test_pgbart_subset.jl: a first-tree
# structure or a number of leaves whose exact probability is at least
# PGL_TRACK is compared on its own, the rest pooled when their total is at
# least PGL_TRACK; a total below it is not compared, since a batch rarely
# visits it and its standard error is not reliable).
const PGL_TRACK = 0.002

function pgl_targets(reference, m::Int)
    trees = reference.trees
    leaf_count = [count_leaves_pgl(tree) for tree in trees]
    first_tree = zeros(Base.length(trees))
    leaves = zeros(m * maximum(leaf_count))
    states = hasproperty(reference, :states) ? reference.states :
        [(i,) for i in eachindex(trees)]
    for (state, p) in zip(states, reference.probabilities)
        first_tree[state[1]] += p
        leaves[sum(leaf_count[k] for k in state)] += p
    end
    raw = vcat(first_tree, leaves)
    groups = Vector{Int}[]
    for (offset, block) in ((0, first_tree), (Base.length(first_tree), leaves))
        tracked = findall(>=(PGL_TRACK), block)
        append!(groups, [[offset + i] for i in tracked])
        rest = [offset + i for i in eachindex(block) if !(i in tracked)]
        sum(raw[rest]; init = 0.0) >= PGL_TRACK && push!(groups, rest)
    end
    nraw = Base.length(raw)
    nq = Base.length(reference.probe_mean)
    append!(groups, [[nraw + c] for c in 1:2nq])
    moments = vcat(reference.probe_mean, reference.probe_second)
    target = vcat([sum(raw[g]) for g in groups[1:(end - 2nq)]], moments)
    nprob = Base.length(groups) - 2nq
    bounds = vcat(fill(0.01, nprob), [0.02 * max(1, abs(t)) for t in moments])
    return (target = target, bounds = bounds, groups = groups)
end

function pgl_compare(bm, targets)
    grouped = reduce(hcat, [vec(sum(view(bm, :, g); dims = 2)) for g in targets.groups])
    estimate, mcse = m3_batch_summary(grouped)
    worst_z = 0.0
    worst_se = 0.0
    for c in eachindex(targets.target)
        worst_z = max(worst_z, abs(estimate[c] - targets.target[c]) / mcse[c])
        worst_se = max(worst_se, mcse[c] / targets.bounds[c])
    end
    return (worst_z = worst_z, worst_se = worst_se)
end

function pgl_report(name, result)
    return if get(ENV, "BART_TEST_PROGRESS", "false") == "true"
        println(
            stderr, "  particle Gibbs, linear leaves, ", name, ": worst |z| ",
            round(result.worst_z; digits = 2), ", worst se / bound ",
            round(result.worst_se; digits = 2)
        )
    end
end

pgl_message(f) = try
    f()
    ""
catch err
    sprint(showerror, err)
end

# The values of every tree at the training rows from its structure and
# coefficients.
function pgl_tree_values(s, j)
    state = s.trees[j]
    W = s.ensemble.basis
    return [
        dot(
            view(W, i, :), view(
                s.coefficients[j], :,
                leaf_node(state.tree, s.ensemble.data.bins, i)
            )
        ) for i in axes(W, 1)
    ]
end

@testset "particle Gibbs with linear leaves (gap 10)" begin
    P1 = M4Tiny.P1
    X1 = Matrix{Float64}(P1.X)
    y1 = M4Tiny.transformed(P1.y).ystar
    probes1 = Matrix{Float64}(P1.probes)
    support1 = TreeReference.Support(
        X1, M4Tiny.midpoints(X1), P1.alpha, P1.beta, nothing,
        1, ones(1)
    )
    n1 = Base.length(y1)
    # A second basis column that varies inside every cell of X1.
    z1 = [((i - 1) % 5 - 2) / 2 for i in 1:n1]
    W1 = hcat(ones(n1), z1)
    Wp1 = [1.0 0.5; 1.0 -1.0; 1.0 0.25]
    Sigma1 = [0.04 0.01; 0.01 0.03]
    v1 = 0.04
    gaussian1(mu) = -sum(abs2, y1 .- mu) / (2v1)

    @testset "closed forms: the proposal is the conjugate update" begin
        rows = 4:17
        for (d, Sigma) in (
                (1, fill(0.3, 1, 1)), (2, [0.5 0.1; 0.1 0.3]),
                (3, [0.4 0.1 0.0; 0.1 0.3 -0.05; 0.0 -0.05 0.2]),
            )
            W = hcat(ones(n1), z1, sin.(1:n1))[:, 1:d]
            ens, _ = BART._pgl_ensemble(X1, W; leaf_covariance = Sigma, ntrees = 2)
            s = BART._pgl_sampler(ens, gaussian1; seed = 1)
            # Another tree's values in the base, the node's rows at beta0.
            other = 0.1 .* cos.(1:n1)
            copyto!(s.base, other)
            beta0 = [0.3, -0.2, 0.1][1:d]
            g = zeros(n1)
            for i in rows
                g[i] = dot(W[i, :], beta0)
            end
            g0 = copy(g)
            l0 = BART._pg_loglik_at!(s, g)
            m, U = BART._pgl_proposal(s, g, rows, beta0, l0)
            @test g == g0                                    # restored exactly
            Ws = W[rows, :]
            r = y1[rows] .- other[rows]
            P = inv(Sigma) + Ws' * Ws ./ v1
            @test Matrix(U' * U) ≈ P rtol = 1.0e-9
            @test m ≈ P \ (Ws' * r ./ v1) rtol = 1.0e-9
            # The log prior - log proposal ratio of a value.
            beta = [-0.1, 0.4, 0.2][1:d]
            logN(x, mean, S) = -(x - mean)' * (S \ (x - mean)) / 2 - logdet(S) / 2 -
                d * log(2pi) / 2
            @test BART._pgl_log_ratio(s, beta, m, U) ≈
                logN(beta, zeros(d), Sigma) - logN(beta, P \ (Ws' * r ./ v1), inv(P)) rtol = 1.0e-9
            # The prior proposal.
            sp = BART._pgl_sampler(ens, gaussian1; seed = 1, leaf_proposal = :prior)
            mp, Up = BART._pgl_proposal(sp, g, rows, beta0, l0)
            @test mp == zeros(d)
            @test Matrix(Up' * Up) ≈ inv(Sigma) rtol = 1.0e-12
            @test BART._pgl_log_ratio(sp, beta, mp, Up) ≈ 0 atol = 1.0e-12
            # A likelihood whose curvature makes the precision indefinite:
            # the prior.
            convex = BART._pgl_sampler(ens, mu -> 1.0e3 * sum(abs2, mu); seed = 1)
            mc, Uc = BART._pgl_proposal(convex, g, rows, beta0, convex.loglik(g))
            @test mc == zeros(d) && Uc === convex.prior_factor
        end
        # A curvature that is concave in one direction and convex in another
        # (C = -H with eigenvalues 15 and -5) while P = C + Sigma0^-1 is
        # positive definite (Sigma0^-1 = I / 0.09): the prior, as for a convex
        # likelihood. The one-sided mixed differences give such a C for a
        # concave Poisson log likelihood; P was then nearly singular, and the
        # proposal's mean so far out that every particle had log likelihood
        # -Inf (docs CI 2026-12-06).
        let W = zeros(n1, 2)
            W[1, 1] = 1.0
            W[2, 2] = 1.0
            ens, _ = BART._pgl_ensemble(X1, W; leaf_sd = 0.3, ntrees = 2)
            saddle(mu) = -(5 * mu[1]^2 + 20 * mu[1] * mu[2] + 5 * mu[2]^2) / 2
            s = BART._pgl_sampler(ens, saddle; seed = 1)
            g = zeros(n1)
            m, U = BART._pgl_proposal(s, g, 1:2, [0.1, -0.2], BART._pg_loglik_at!(s, g))
            @test m == zeros(2) && U === s.prior_factor
            # Concave with the same diagonal: the fitted Gaussian, which is
            # the conjugate update (the quadratic is fitted exactly).
            bowl(mu) = -(5 * mu[1]^2 + 2 * mu[1] * mu[2] + 5 * mu[2]^2) / 2
            s = BART._pgl_sampler(ens, bowl; seed = 1)
            beta0 = [0.1, -0.2]
            g[1:2] = beta0
            m, U = BART._pgl_proposal(s, g, 1:2, beta0, BART._pg_loglik_at!(s, g))
            P = [5.0 1.0; 1.0 5.0] + I / 0.09
            @test Matrix(U' * U) ≈ P rtol = 1.0e-6
            @test m ≈ zeros(2) atol = 1.0e-6
        end
        # With a basis of ones and Sigma0 = tau^2, the constant-leaf proposal.
        tau = 0.4
        ens, _ = BART._pgl_ensemble(X1, ones(n1); leaf_sd = tau, ntrees = 2)
        s = BART._pgl_sampler(ens, gaussian1; seed = 1)
        c = BART._particle_gibbs_sampler(X1, gaussian1; leaf_sd = tau, ntrees = 2, seed = 1)
        g = fill(0.2, n1)
        m, U = BART._pgl_proposal(s, g, rows, [0.2], BART._pg_loglik_at!(s, g))
        mc, sdc = BART._pg_value_proposal(c, g, rows, 0.2, BART._pg_loglik_at!(c, g))
        @test m[1] ≈ mc rtol = 1.0e-12
        @test 1 / U[1, 1] ≈ sdc rtol = 1.0e-12
        # The reference with a basis of ones is the constant-leaf reference.
        tau2 = 0.05
        a = PGReference.gaussian_fixed_v_basis(
            support1, y1, ones(n1, 1), 2, fill(tau2, 1, 1),
            v1, probes1, ones(3, 1)
        )
        b = PGReference.gaussian_fixed_v(support1, y1, 2, tau2, v1, probes1)
        @test a.probabilities ≈ b.probabilities rtol = 1.0e-10
        @test a.probe_mean ≈ b.probe_mean rtol = 1.0e-10
        @test a.probe_second ≈ b.probe_second rtol = 1.0e-10
    end

    @testset "the fitted curvature: central differences" begin
        # The proposal's precision is U'U = C + Sigma0^-1, so the fitted
        # curvature is C = U'U - Sigma0^-1, with steps h_k = sqrt(Sigma0[k, k]).
        n = 12
        Xc = reshape(collect(1.0:n), n, 1)
        rows = 1:7
        function fitted_C(W, Sigma, loglik, beta0)
            ens, _ = BART._pgl_ensemble(Xc, W; leaf_covariance = Sigma, ntrees = 2)
            s = BART._pgl_sampler(ens, loglik; seed = 1)
            copyto!(s.base, 0.05 .* sin.(1:n))
            g = zeros(n)
            for i in rows
                g[i] = dot(W[i, :], beta0)
            end
            _, U = BART._pgl_proposal(s, g, rows, beta0, BART._pg_loglik_at!(s, g))
            @test U !== s.prior_factor           # the fitted proposal, not the prior
            return Matrix(U' * U) - s.prior_precision
        end
        # Quadratic log likelihoods with a dense precision across the node's
        # rows: the fit is exact up to rounding (d = 2 and 3, steps of
        # unequal scale, from 0.2 to 3).
        rng = Xoshiro(20261206)
        for (d, Sigma) in (
                (2, [0.04 0.0; 0.0 2.25]),
                (3, [0.04 0.01 0.0; 0.01 1.0 0.2; 0.0 0.2 9.0]),
            )
            W = hcat(ones(n), randn(rng, n, d - 1) .* [0.5 2.0][:, 1:(d - 1)])
            A = randn(rng, length(rows), length(rows))
            Q = A' * A + I
            c = randn(rng, length(rows))
            quad(mu) = -dot(mu[rows] .- c, Q * (mu[rows] .- c)) / 2
            C = fitted_C(W, Sigma, quad, randn(rng, d) .* 0.3)
            Ws = W[rows, :]
            exact = Ws' * Q * Ws
            @test maximum(abs, C .- exact) <= 1.0e-9 * maximum(abs, exact)
        end
        # A Poisson log likelihood (not quadratic): every entry's error falls
        # as h^2, a factor of 4 per halving of the steps (one-sided mixed
        # partials fall as h, a factor of 2).
        W = hcat(ones(n), [((i - 1) % 3 - 1) / 2 for i in 1:n], cos.(1:n))
        y = [1, 0, 3, 2, 1, 4, 2, 0, 1, 2, 3, 1]
        pois(mu) = sum(y[i] * mu[i] - exp(mu[i]) for i in eachindex(mu))
        beta0 = [0.2, -0.3, 0.1]
        base = 0.05 .* sin.(1:n)
        Ws = W[rows, :]
        rate = exp.(base[rows] .+ Ws * beta0)
        exact = Ws' * (rate .* Ws)
        errors = map((0.2, 0.1, 0.05)) do scale
            Sigma = scale^2 .* [1.0 0.0 0.0; 0.0 4.0 0.0; 0.0 0.0 2.0]
            E = fitted_C(W, Sigma, pois, beta0) .- exact
            [abs(E[k, l]) for k in 1:3 for l in k:3]
        end
        for (a, b) in ((errors[1], errors[2]), (errors[2], errors[3]))
            @test all(3.5 .<= a ./ b .<= 4.5)
        end
        @test maximum(errors[3]) < 1.0e-3 * maximum(abs, exact)
    end

    @testset "the prior: a flat likelihood" begin
        m = 2
        reference = PGReference.gaussian_fixed_v_basis(
            support1, y1, W1, m, Sigma1, Inf,
            probes1, Wp1
        )
        @test sum(reference.probabilities) ≈ 1
        ens, options = BART._pgl_ensemble(
            X1, W1; leaf_covariance = Sigma1, ntrees = m,
            alpha = P1.alpha, beta = P1.beta
        )
        s = BART._pgl_sampler(ens, mu -> 0.0; seed = 2026120201, options...)
        targets = pgl_targets(reference, m)
        result = pgl_compare(pgl_chain_batches(s, reference.trees, probes1, Wp1), targets)
        pgl_report("prior", result)
        @test result.worst_z <= PGL_Z
        @test result.worst_se <= 1
    end

    @testset "the CSMC kernel alone, Gaussian likelihood ($proposal)" for (proposal, seed, len) in ((:prior, 2026120202, 4_000), (:local_gaussian, 2026120203, PGL_BATCH_LENGTH))
        # leaf_refresh = :none: the coefficients change only through the
        # particle-Gibbs replacement, so this is the invariance of the CSMC
        # kernel with coefficients proposed from the prior and from the
        # fitted local Gaussian. Coefficient vectors drawn from the prior
        # are rarely kept, so that chain mixes more slowly: with batches of
        # 2,000 sweeps its largest standard error was 1.15 times its bound
        # (worst |z| 3.52), and the chain was lengthened to batches of 4,000.
        m = 2
        reference = PGReference.gaussian_fixed_v_basis(
            support1, y1, W1, m, Sigma1, v1,
            probes1, Wp1
        )
        @test sum(reference.probabilities) ≈ 1
        ens, _ = BART._pgl_ensemble(
            X1, W1; leaf_covariance = Sigma1, ntrees = m,
            alpha = P1.alpha, beta = P1.beta
        )
        s = BART._pgl_sampler(
            ens, gaussian1; seed = seed, leaf_refresh = :none,
            leaf_proposal = proposal
        )
        targets = pgl_targets(reference, m)
        result = pgl_compare(
            pgl_chain_batches(
                s, reference.trees, probes1, Wp1;
                length = len
            ), targets
        )
        pgl_report("CSMC kernel, Gaussian, 2 trees, $proposal", result)
        @test result.worst_z <= PGL_Z
        @test result.worst_se <= 1
    end

    @testset "the default kernel with the elliptical slice refresh" begin
        m = 2
        reference = PGReference.gaussian_fixed_v_basis(
            support1, y1, W1, m, Sigma1, v1,
            probes1, Wp1
        )
        ens, _ = BART._pgl_ensemble(
            X1, W1; leaf_covariance = Sigma1, ntrees = m,
            alpha = P1.alpha, beta = P1.beta
        )
        s = BART._pgl_sampler(ens, gaussian1; seed = 2026120204)
        targets = pgl_targets(reference, m)
        result = pgl_compare(pgl_chain_batches(s, reference.trees, probes1, Wp1), targets)
        pgl_report("default kernel, Gaussian, 2 trees", result)
        @test result.worst_z <= PGL_Z
        @test result.worst_se <= 1
    end

    @testset "Poisson likelihood, two basis columns" begin
        # One tree on tiny_p2's design (18 rows, 2 predictors) with Poisson
        # counts on a log link and the basis (1, z); the exact posterior by
        # enumeration and two-dimensional Simpson quadrature in each leaf.
        P2 = M4Tiny.P2
        X2 = Matrix{Float64}(P2.X)
        counts = [0, 1, 0, 2, 1, 0, 3, 2, 1, 4, 2, 3, 6, 4, 7, 5, 3, 6]
        n2 = Base.length(counts)
        z2 = [((i - 1) % 3 - 1) / 2 for i in 1:n2]
        W2 = hcat(ones(n2), z2)
        probes2 = Matrix{Float64}(P2.probes)
        Wp2 = hcat(ones(size(probes2, 1)), [0.5, -0.5, 0.0, 0.5, -0.5])
        Sigma2 = [0.5 0.05; 0.05 0.25]
        support2 = TreeReference.Support(
            X2, M4Tiny.midpoints(X2), P2.alpha, P2.beta,
            nothing, 1, ones(2)
        )
        reference = PGReference.poisson_one_tree_basis(
            support2, counts, W2, Sigma2, probes2,
            Wp2
        )
        coarse = PGReference.poisson_one_tree_basis(
            support2, counts, W2, Sigma2, probes2,
            Wp2; intervals = 200
        )
        # The quadrature has converged far below the Monte Carlo errors.
        @test maximum(abs, reference.probabilities .- coarse.probabilities) < 1.0e-6
        @test maximum(abs, reference.probe_mean .- coarse.probe_mean) < 1.0e-6
        @test maximum(abs, reference.probe_second .- coarse.probe_second) < 1.0e-6
        loglik(mu) = sum(counts[i] * mu[i] - exp(mu[i]) for i in eachindex(mu))
        ens, _ = BART._pgl_ensemble(
            X2, W2; leaf_covariance = Sigma2, ntrees = 1,
            alpha = P2.alpha, beta = P2.beta
        )
        s = BART._pgl_sampler(ens, loglik; seed = 2026120205)
        # One tree moves between its modes slowly: batches of 4,000 sweeps,
        # as for the constant-leaf Poisson check of test_pgbart.jl.
        targets = pgl_targets(reference, 1)
        result = pgl_compare(
            pgl_chain_batches(
                s, reference.trees, probes2, Wp2;
                length = 4_000
            ), targets
        )
        pgl_report("Poisson, 1 tree, 2 basis columns", result)
        @test result.worst_z <= PGL_Z
        @test result.worst_se <= 1
    end

    @testset "Poisson likelihood, ten trees: the chain stays defined" begin
        # The example of docs/src/particle_gibbs.md. Before the proposal
        # required a concave fitted curvature, about half of the seeds 1:100
        # stopped within 400 sweeps on the development machine (an
        # ArgumentError, every particle at log likelihood -Inf; or a weight of
        # +Inf and the index 0, a BoundsError), among them seeds 2 and 7; the
        # docs build failed on CI with seed 1. Which seeds fail depends on the
        # floating-point platform; these are a regression check, not a proof.
        Xl = reshape(collect(range(0, 1; length = 60)), 60, 1)
        dose = repeat([0.0, 0.5, 1.0], 20)
        yl = [round(Int, exp(0.3 + (x < 0.5 ? 0.2 : 1.0) * d)) for (x, d) in zip(Xl, dose)]
        Wl = [ones(60) dose]
        for seed in (1, 2, 7)
            fit = bart_particle_gibbs(
                Xl, mu -> sum(yl .* mu .- exp.(mu)); basis = Wl,
                leaf_sd = 0.3, ntrees = 10, nburn = 200, nsave = 200, seed = seed
            )
            @test all(isfinite, fit.draws)
            @test maximum(abs, fit.draws) < 5
        end
    end

    @testset "negative control: half the prior covariance" begin
        m = 2
        reference = PGReference.gaussian_fixed_v_basis(
            support1, y1, W1, m, Sigma1, v1,
            probes1, Wp1
        )
        ens, _ = BART._pgl_ensemble(
            X1, W1; leaf_covariance = Sigma1 ./ 2, ntrees = m,
            alpha = P1.alpha, beta = P1.beta
        )
        s = BART._pgl_sampler(ens, gaussian1; seed = 2026120206)
        targets = pgl_targets(reference, m)
        result = pgl_compare(pgl_chain_batches(s, reference.trees, probes1, Wp1), targets)
        pgl_report("negative control", result)
        @test result.worst_z > 2 * PGL_Z
        @test result.worst_se <= 1
    end

    # A small problem: a step in x1 times a slope in the basis column z.
    n = 60
    x = collect(range(0, 1; length = n))
    X = hcat(x, cos.(1:n))
    zb = sin.(2 .* (1:n))
    W = hcat(ones(n), zb)
    y = ifelse.(x .< 0.5, 1.0, -1.0) .* (1 .+ zb) .+ 0.05 .* cos.(3 .* (1:n))
    ll(mu) = -sum(abs2, y .- mu) / 0.02

    @testset "the sampler's state" begin
        ens, options = BART._pgl_ensemble(X, W; leaf_sd = 0.5, ntrees = 4)
        s = BART._pgl_sampler(ens, ll; seed = 7, options...)
        BART._pg_advance!(s, 30)
        @test s.nsteps == 30 && s.nupdates == 120
        for j in 1:4
            @test s.fits[:, j] ≈ pgl_tree_values(s, j) rtol = 1.0e-12
            @test size(s.coefficients[j], 1) == 2
        end
        @test s.mu ≈ vec(sum(s.fits; dims = 2))
        @test s.loglik_value ≈ ll(s.mu)
        t = BART._pgl_sampler(ens, ll; seed = 7, options...)
        BART._pg_advance!(t, 30)
        @test t.mu == s.mu
        b = BART._pgl_sampler(ens, ll; seed = 1, batch = 3)
        BART._pg_advance!(b, 1)
        @test b.cursor == 4 && b.nupdates == 3
        # Both proposals and no refresh keep the bookkeeping.
        for (proposal, refresh) in (
                (:prior, :none), (:local_gaussian, :none),
                (:prior, :elliptical_slice),
            )
            u = BART._pgl_sampler(
                ens, ll; seed = 3, leaf_proposal = proposal,
                leaf_refresh = refresh
            )
            BART._pg_advance!(u, 5)
            @test all(u.fits[:, j] ≈ pgl_tree_values(u, j) for j in 1:4)
            @test u.loglik_value ≈ ll(u.mu)
        end
    end

    @testset "fit, prediction and threads" begin
        fit = bart_particle_gibbs(
            X, ll; basis = W, leaf_sd = 0.5, ntrees = 6, nburn = 40,
            nsave = 20, nchains = 2, seed = 11
        )
        @test fit isa ParticleGibbsFit{Float64, UInt8}
        @test BART._pg_is_linear(fit) && !BART._pg_is_subset(fit)
        @test fit.ensemble.leaf_covariance == 0.25 * Matrix(I, 2, 2)
        @test length(fit.forests) == 40 && length(fit.leaf_coefficients) == 40
        @test sprint(show, fit) == "ParticleGibbsFit(20 draws x 2 chains, 6 trees, " *
            "linear leaves on 2 basis columns, 10 particles, Float64)"
        D = predict(fit, X, W; draws = true)
        @test size(D) == (20, 2, n)
        @test all(
            isapprox(D[d, c, :], fit.draws[:, (c - 1) * 20 + d]; rtol = 1.0e-12)
                for d in 1:20, c in 1:2
        )
        @test predict(fit, X, W) ≈ fitted(fit)
        ci = credible_interval(fit, X, W)
        @test all(ci.lower .<= ci.upper)
        # The fit follows the response, slope and all.
        @test sqrt(sum(abs2, fitted(fit) .- y) / n) < 0.2
        # Chains on threads: each chain equals the chain run alone from its
        # stream.
        for c in 1:2
            ens, options = BART._pgl_ensemble(X, W; leaf_sd = 0.5, ntrees = 6)
            s = BART._pgl_sampler(ens, ll; rng = BART._chain_rng(UInt64(11), c), options...)
            BART._pg_advance!(s, 40)
            for d in 1:20
                BART._pg_advance!(s, 1)
                @test s.mu == fit.draws[:, (c - 1) * 20 + d]
            end
        end
        again = bart_particle_gibbs(
            X, ll; basis = W, leaf_sd = 0.5, ntrees = 6, nburn = 40,
            nsave = 20, nchains = 2, seed = 11
        )
        @test again.draws == fit.draws
        # leaf_model and leaf_covariance; a vector basis is one column.
        Sigma = [0.3 0.05; 0.05 0.2]
        fc = bart_particle_gibbs(
            X, ll; basis = W, leaf_model = :linear_basis,
            leaf_covariance = Sigma, ntrees = 3, nburn = 3, nsave = 2, seed = 2
        )
        @test fc.ensemble.leaf_covariance == Sigma
        fs = bart_particle_gibbs(
            X, ll; basis = zb,
            leaf_model = "linear_basis", leaf_sd = 0.5, ntrees = 3, nburn = 3, nsave = 2,
            seed = 2
        )
        @test size(fs.ensemble.basis) == (n, 1)
        @test size(predict(fs, X, zb)) == (n,)
        # The burn-in batch and both leaf options.
        fb = bart_particle_gibbs(
            X, ll; basis = W, leaf_sd = 0.5, ntrees = 4, nburn = 3,
            nsave = 2, batch = (4, 1), leaf_refresh = :none, leaf_proposal = :prior,
            seed = 3
        )
        @test fb.batch == 1 && fb.tuning_batch == 4 && fb.leaf_refresh === :none
        # Constant leaves are unchanged by the new keywords' defaults.
        c1 = bart_particle_gibbs(
            X, ll; leaf_sd = 0.5, ntrees = 3, nburn = 5, nsave = 3,
            seed = 4
        )
        c2 = bart_particle_gibbs(
            X, ll; leaf_model = :constant, leaf_sd = 0.5, ntrees = 3,
            nburn = 5, nsave = 3, seed = 4
        )
        @test c1.draws == c2.draws && c1.leaf_coefficients === nothing
    end

    @testset "shared verbs" begin
        fit = bart_particle_gibbs(
            X, ll; basis = W, leaf_sd = 0.5, ntrees = 6, nburn = 40,
            nsave = 30, nchains = 2, seed = 21
        )
        counts = varcount(fit)
        @test size(counts) == (30, 2, 2)
        for c in 1:2, d in 1:30
            forest = fit.forests[(c - 1) * 30 + d]
            @test sum(counts[d, c, :]) == sum(count(_ -> true, internal_nodes(tree)) for tree in forest)
        end
        @test variable_inclusion(fit).counts == counts
        @test acceptance_rates(fit).overall ≈ 1 - fit.kept_fraction
        diagnostics = convergence_diagnostics(fit)
        @test diagnostics.parameters == ["mean_f"]
        # Partial dependence on the training rows, with their basis rows.
        pd = partial_dependence(fit, 1; ngrid = 4)
        @test size(pd.draws) == (30, 2, 4)
        Xg = copy(X)
        Xg[:, 1] .= pd.grid[2]
        @test pd.mean[2] ≈ sum(predict(fit, Xg, W)) / n
        @test_throws ArgumentError partial_dependence(fit, 1; X = X)   # needs the basis
        @test_throws BART.NotImplementedError submodel_importance(fit)
    end

    @testset "fit format 11" begin
        fit = bart_particle_gibbs(
            X, ll; basis = W, leaf_sd = 0.5, ntrees = 3, nburn = 5,
            nsave = 4, seed = 31
        )
        @test BART._FIT_FORMAT_VERSION == 15
        @test Dict(BART._FIELDS_ADDED)[11] == BART._FIELDS_ADDED_V11
        # Version 11 is shared with the other items of decision 0021; the
        # union is pinned in test_format5_interactions.jl.
        @test first.(BART._FIELDS_ADDED_V11["ParticleGibbsFit"]) == ["leaf_coefficients"]
        @test "_PGLinearEnsemble" in BART._TYPES_ADDED_V11
        document = BART._fit_document(fit)
        @test document["version"] == 15
        loaded = BART._fit_from_document(deepcopy(document))
        @test predict(loaded, X, W; draws = true) == predict(fit, X, W; draws = true)
        @test loaded.draws == fit.draws && BART._pg_is_linear(loaded)
        for format in (:binary, :json)
            io = IOBuffer()
            save_fit(io, fit; format = format)
            seekstart(io)
            again = load_fit(io)
            @test predict(again, X, W; draws = true) == predict(fit, X, W; draws = true)
            @test varcount(again) == varcount(fit)
        end
        # A record older than version 11 cannot hold linear leaves.
        old = deepcopy(document)
        old["version"] = 10
        @test occursin(
            "_PGLinearEnsemble, added in version 11",
            pgl_message(() -> BART._fit_from_document(deepcopy(old)))
        )
        BART._strip_added_fields!(old["fit"], 10)
        @test occursin(
            "_PGLinearEnsemble, added in version 11",
            pgl_message(() -> BART._fit_from_document(old))
        )
        # A constant-leaf fit of version 10 loads without coefficients; one
        # that holds the new field is damaged.
        plain = bart_particle_gibbs(
            X, ll; leaf_sd = 0.5, ntrees = 2, nburn = 2, nsave = 2,
            seed = 32
        )
        ten = BART._fit_document(plain)
        ten["version"] = 10
        @test occursin(
            "older than version 11 has the field",
            pgl_message(() -> BART._fit_from_document(deepcopy(ten)))
        )
        BART._strip_added_fields!(ten["fit"], 10)
        loaded = BART._fit_from_document(ten)
        @test loaded.leaf_coefficients === nothing && !BART._pg_is_linear(loaded)
        @test predict(loaded, X; draws = true) == predict(plain, X; draws = true)
        # Damaged: the coefficients do not match the ensemble or the trees.
        bad = deepcopy(document)
        bad["fit"]["fields"]["leaf_coefficients"] = BART._node("nothing")
        @test occursin("disagree on the leaves", pgl_message(() -> BART._fit_from_document(bad)))
        short = BART._fit_from_document(deepcopy(document))
        pop!(short.leaf_coefficients)
        @test occursin("coefficient sets", pgl_message(() -> BART._check_loaded(short)))
    end

    @testset "refusals" begin
        kw = (leaf_sd = 0.5, ntrees = 2, nburn = 2, nsave = 2, seed = 1)
        # PyMC-BART's "mix" is undefined in its published material.
        for mix in (:mix, "mix")
            message = pgl_message(
                () -> bart_particle_gibbs(
                    X, ll; leaf_model = mix,
                    basis = W, kw...
                )
            )
            @test startswith(message, "ArgumentError: leaf_model = $(repr(mix))")
            @test occursin("not defined", message) && occursin("at random", message)
        end
        @test_throws ArgumentError bart_particle_gibbs(X, ll; leaf_model = :mix, kw...)
        @test occursin(
            "PyMC-BART's response = \"linear\"",
            pgl_message(
                () -> bart_particle_gibbs(
                    X, ll; leaf_model = :linear, basis = W,
                    kw...
                )
            )
        )
        @test occursin(
            "needs basis",
            pgl_message(() -> bart_particle_gibbs(X, ll; leaf_model = :linear_basis, kw...))
        )
        @test occursin(
            "with leaf_model = :constant",
            pgl_message(
                () -> bart_particle_gibbs(
                    X, ll; leaf_model = :constant, basis = W,
                    kw...
                )
            )
        )
        @test occursin(
            "leaf_covariance is the prior covariance",
            pgl_message(() -> bart_particle_gibbs(X, ll; leaf_covariance = [1.0;;], kw...))
        )
        # The coefficient prior.
        base = (ntrees = 2, nburn = 2, nsave = 2, seed = 1)
        @test occursin(
            "need the prior of a leaf's coefficients",
            pgl_message(() -> bart_particle_gibbs(X, ll; basis = W, base...))
        )
        @test occursin(
            "not both", pgl_message(
                () -> bart_particle_gibbs(
                    X, ll; basis = W,
                    leaf_sd = 0.5, leaf_covariance = Matrix(1.0I, 2, 2), base...
                )
            )
        )
        @test occursin(
            "must be a 2 x 2 matrix", pgl_message(
                () -> bart_particle_gibbs(
                    X, ll;
                    basis = W, leaf_covariance = Matrix(1.0I, 3, 3), base...
                )
            )
        )
        @test occursin(
            "positive definite", pgl_message(
                () -> bart_particle_gibbs(
                    X, ll;
                    basis = W, leaf_covariance = [1.0 2.0; 2.0 1.0], base...
                )
            )
        )
        @test occursin(
            "symmetric", pgl_message(
                () -> bart_particle_gibbs(
                    X, ll;
                    basis = W, leaf_covariance = [1.0 0.1; 0.2 1.0], base...
                )
            )
        )
        # The basis.
        @test occursin(
            "one row per observation", pgl_message(
                () -> bart_particle_gibbs(
                    X, ll;
                    basis = W[1:10, :], kw...
                )
            )
        )
        Wn = copy(W)
        Wn[3, 2] = NaN
        @test occursin(
            "finite", pgl_message(
                () -> bart_particle_gibbs(
                    X, ll; basis = Wn,
                    kw...
                )
            )
        )
        # Options not implemented with linear leaves.
        for (key, value) in (
                (:noutputs, 2), (:separate_trees, true),
                (:adapt_split_variables, true),
            )
            @test_throws BART.NotImplementedError bart_particle_gibbs(
                X, ll; basis = W,
                key => value, kw...
            )
        end
        st = BART._particle_gibbs_sampler(X, ll; leaf_sd = 0.5, ntrees = 2).trees
        @test_throws BART.NotImplementedError bart_particle_gibbs(
            X, ll; basis = W,
            trees = st, kw...
        )
        @test_throws BART.NotImplementedError bart_particle_gibbs(
            X, ll; basis = W,
            categorical = ["x1"], kw...
        )
        @test_throws BART.NotImplementedError bart_particle_gibbs(
            (a = x, b = zb), ll;
            basis = W, kw...
        )
        @test occursin(
            "no keyword sparse", pgl_message(
                () -> bart_particle_gibbs(
                    X, ll;
                    basis = W, sparse = true, kw...
                )
            )
        )
        # The sampler and Turing's prior have constant leaves.
        for f in (
                () -> ParticleGibbsSampler(X, ll; leaf_sd = 0.5, basis = W),
                () -> ParticleGibbsSampler(X, ll; leaf_sd = 0.5, leaf_covariance = [1.0;;]),
                () -> bart_prior(X; leaf_sd = 0.5, basis = W),
            )
            @test_throws BART.NotImplementedError f()
        end
        @test_throws ArgumentError ParticleGibbsSampler(X, ll; leaf_sd = 0.5, leaf_model = :mix)
        @test ParticleGibbsSampler(
            X, ll; leaf_sd = 0.5, leaf_model = :constant, ntrees = 2,
            seed = 1
        ) isa ParticleGibbsSampler
        # Prediction: a linear fit needs the basis, a constant fit takes none.
        fit = bart_particle_gibbs(X, ll; basis = W, kw...)
        @test occursin("needs the basis", pgl_message(() -> predict(fit, X)))
        @test_throws ArgumentError credible_interval(fit, X)
        @test occursin("must have 2 columns", pgl_message(() -> predict(fit, X, zb)))
        @test_throws ArgumentError predict(fit, X, W[1:5, :])
        plain = bart_particle_gibbs(X, ll; kw...)
        @test occursin("takes no basis", pgl_message(() -> predict(plain, X, W)))
    end
end
