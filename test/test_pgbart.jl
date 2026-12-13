# M9, particle Gibbs with a likelihood supplied by the caller
# (src/pgbart.jl). Analytic tests: the chain against exact posteriors on
# supports small enough to enumerate (pgbart_reference.jl, written without
# the package), the composition with an outer Gibbs step against the exact
# posterior with the noise variance integrated (ensemble_reference.jl) and
# against the package's Metropolis-Hastings sampler, and the interface.
#
# Method as in test_sampler_exact.jl: a chain is cut into PG_BATCHES batches
# and the Monte Carlo standard error of a mean is the standard deviation of
# the batch means over sqrt(PG_BATCHES). A comparison passes within PG_Z = 5
# standard errors, and every standard error has its own upper bound so that
# a comparison cannot pass by being uninformative. Seeds are fixed and were
# not selected. The particle-Gibbs chain renews a tree almost every sweep
# (about 90 per cent of the updates leave the reference particle), so its
# autocorrelation time on these problems is a few sweeps and batches of 2,000
# sweeps are about a hundred times longer.
#
# Functionals: the marginal distribution of the first tree's structure, the
# distribution of the total number of leaves, and the posterior mean of f(x)
# and f(x)^2 at the probes. Single joint states of two trees include many of
# probability below 1e-3, whose batch-means errors are unreliable; their
# marginals are what is compared.

const PG_BATCHES = 50
const PG_BATCH_LENGTH = 2_000
const PG_Z = 5.0

# Batch means of the functionals of a particle-Gibbs chain on an enumerated
# support. `trees` are the enumerated one-tree structures; `outer!` is called
# after every sweep (the outer Gibbs step, or nothing).
function pg_chain_batches(
        s::ParticleGibbsSampler, trees, probes::Matrix{Float64};
        outer! = identity, burn = 500, batches = PG_BATCHES, length = PG_BATCH_LENGTH,
        extra = nothing
    )
    tree_index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(trees))
    leaf_count = [count_leaves(tree) for tree in trees]
    m = Base.length(s.trees)
    maxleaves = m * maximum(leaf_count)
    bins = bin_predictors(s.ensemble.data, probes)
    nq = size(bins, 1)
    ntrees_enumerated = Base.length(trees)
    nextra = extra === nothing ? 0 : Base.length(extra(s))
    columns = ntrees_enumerated + maxleaves + 2nq + nextra
    for _ in 1:burn
        sample!(s, 1)
        outer!(s)
    end
    bm = zeros(batches, columns)
    for b in 1:batches, _ in 1:length
        sample!(s, 1)
        outer!(s)
        keys = [tree_index[tree_key(state.tree)] for state in s.trees]
        bm[b, keys[1]] += 1
        bm[b, ntrees_enumerated + sum(leaf_count[k] for k in keys)] += 1
        for q in 1:nq
            f = 0.0
            for state in s.trees
                f += state.tree.value[leaf_node(state.tree, bins, q)]
            end
            bm[b, ntrees_enumerated + maxleaves + q] += f
            bm[b, ntrees_enumerated + maxleaves + nq + q] += f^2
        end
        if extra !== nothing
            bm[b, (columns - nextra + 1):columns] .+= extra(s)
        end
    end
    bm ./= length
    return bm
end

count_leaves(@nospecialize(tree)) = tree === nothing ? 1 :
    count_leaves(tree[3]) + count_leaves(tree[4])

# Targets in the column order of `pg_chain_batches`, from the state
# probabilities of the reference (joint states of m trees, or one tree).
function pg_targets(reference, m::Int; extra = Float64[])
    trees = reference.trees
    leaf_count = [count_leaves(tree) for tree in trees]
    maxleaves = m * maximum(leaf_count)
    first_tree = zeros(Base.length(trees))
    leaves = zeros(maxleaves)
    states = hasproperty(reference, :states) ? reference.states :
        [(i,) for i in eachindex(trees)]
    for (state, p) in zip(states, reference.probabilities)
        first_tree[state[1]] += p
        leaves[sum(leaf_count[k] for k in state)] += p
    end
    return vcat(first_tree, leaves, reference.probe_mean, reference.probe_second, extra)
end

# Compare batch means with targets: worst |z| and the largest standard error
# relative to its bound; columns with target and estimate both zero (a
# number of leaves no state has) are skipped.
function pg_compare(bm, target, se_bound)
    estimate, mcse = m3_batch_summary(bm)
    worst_z = 0.0
    worst_se = 0.0
    for c in eachindex(target)
        (target[c] == 0 && estimate[c] == 0) && continue
        worst_z = max(worst_z, abs(estimate[c] - target[c]) / mcse[c])
        worst_se = max(worst_se, mcse[c] / se_bound[c])
    end
    return (worst_z = worst_z, worst_se = worst_se, estimate = estimate, mcse = mcse)
end

function pg_report(name, result)
    return if get(ENV, "BART_TEST_PROGRESS", "false") == "true"
        println(
            stderr, "  particle Gibbs, ", name, ": worst |z| ",
            round(result.worst_z; digits = 2), ", worst se / bound ",
            round(result.worst_se; digits = 2)
        )
    end
end

# Standard-error bounds: 0.01 for a probability, 0.01 for a probe moment of
# order 0.1 to 1 here, and a bound per extra column.
pg_se_bounds(target, nprob, extra_bounds = Float64[]) =
    vcat(
    fill(0.01, nprob), fill(
        0.01, Base.length(target) - nprob -
            Base.length(extra_bounds)
    ), extra_bounds
)

@testset "particle Gibbs (M9)" begin
    P1 = M4Tiny.P1
    X1 = Matrix{Float64}(P1.X)
    y1 = M4Tiny.transformed(P1.y).ystar
    probes1 = Matrix{Float64}(P1.probes)
    support1 = TreeReference.Support(
        X1, M4Tiny.midpoints(X1), P1.alpha, P1.beta, nothing,
        1, ones(1)
    )

    @testset "the CSMC kernel alone, Gaussian likelihood with known variance ($proposal)" for (proposal, seed) in ((:prior, 2026112901), (:local_gaussian, 2026112909))
        # Two trees on the 20-row, 15-tree support of tiny_p1; leaves
        # N(0, tau2), noise variance fixed. leaf_refresh = :none, so the
        # leaf values change only through the particle-Gibbs replacement:
        # this is the invariance of the CSMC kernel itself, with values
        # proposed from the prior and from the fitted local Gaussian.
        m = 2
        tau2 = 0.25 / (P1.k^2 * m)
        v = 0.04
        reference = PGReference.gaussian_fixed_v(support1, y1, m, tau2, v, probes1)
        @test sum(reference.probabilities) ≈ 1
        loglik(mu) = -sum(abs2, y1 .- mu) / (2v)
        s = ParticleGibbsSampler(
            X1, loglik; leaf_sd = sqrt(tau2), ntrees = m,
            alpha = P1.alpha, beta = P1.beta, leaf_refresh = :none,
            leaf_proposal = proposal, seed = seed
        )
        bm = pg_chain_batches(s, reference.trees, probes1)
        target = pg_targets(reference, m)
        nprob = Base.length(target) - 2 * size(probes1, 1)
        result = pg_compare(bm, target, pg_se_bounds(target, nprob))
        pg_report("CSMC kernel, Gaussian, 2 trees, $proposal", result)
        @test result.worst_z <= PG_Z
        @test result.worst_se <= 1
    end

    @testset "with the elliptical slice refresh, Poisson likelihood" begin
        # One tree on a 2-predictor support (tiny_p2's design, 18 rows, 3 x 2
        # cells) with Poisson counts on a log link; the exact posterior by
        # enumeration and Simpson quadrature of each leaf value.
        P2 = M4Tiny.P2
        X2 = Matrix{Float64}(P2.X)
        counts = [0, 1, 0, 2, 1, 0, 3, 2, 1, 4, 2, 3, 6, 4, 7, 5, 3, 6]
        probes2 = Matrix{Float64}(P2.probes)
        support2 = TreeReference.Support(
            X2, M4Tiny.midpoints(X2), P2.alpha, P2.beta,
            nothing, 1, ones(2)
        )
        tau2 = 0.5
        reference = PGReference.poisson_one_tree(support2, counts, tau2, probes2)
        coarse = PGReference.poisson_one_tree(
            support2, counts, tau2, probes2;
            intervals = 2000
        )
        @test reference.probabilities ≈ coarse.probabilities rtol = 1.0e-10
        @test reference.probe_mean ≈ coarse.probe_mean rtol = 1.0e-10
        loglik(mu) = sum(counts[i] * mu[i] - exp(mu[i]) for i in eachindex(mu))
        s = ParticleGibbsSampler(
            X2, loglik; leaf_sd = sqrt(tau2), ntrees = 1,
            alpha = P2.alpha, beta = P2.beta, seed = 2026112902
        )
        # One tree moves between its modes more slowly than two trees of
        # smaller leaves: batches of 4,000 sweeps. (With values proposed
        # from the prior, batches of 2,000 gave standard errors of 0.019 for
        # the two dominant structures; with the default local proposal
        # batches of 10,000 gave about a third of the bound.)
        bm = pg_chain_batches(s, reference.trees, probes2; length = 4_000)
        target = pg_targets(reference, 1)
        nprob = Base.length(target) - 2 * size(probes2, 1)
        # The probe moments are of order 1 here (log rates up to 1.6): their
        # bound is 0.02 times the larger of 1 and the moment.
        bounds = vcat(fill(0.01, nprob), [0.02 * max(1, abs(t)) for t in target[(nprob + 1):end]])
        result = pg_compare(bm, target, bounds)
        pg_report("Poisson, 1 tree", result)
        @test result.worst_z <= PG_Z
        @test result.worst_se <= 1
    end

    @testset "inside an outer Gibbs loop: noise variance integrated" begin
        # The model of test_sampler_exact.jl on tiny_p1 (2 trees, the
        # package's calibrated noise prior), with the noise variance drawn
        # from its inverse-gamma conditional after every sweep and the
        # likelihood replaced through set_loglikelihood!. The target is the
        # exact posterior with v integrated (ensemble_reference.jl).
        m = 2
        bs = BARTSampler(
            X1, P1.y; ntrees = m, k = P1.k, sigest = P1.sigest,
            alpha = P1.alpha, beta = P1.beta, seed = 0
        )
        nu, lambda = bs.model.nu, bs.model.lambda
        tau2 = 0.25 / (P1.k^2 * m)
        reference = EnsembleReference.posterior(
            support1, y1, m, tau2, nu, lambda,
            probes1
        )
        n = Base.length(y1)
        state = Ref(lambda)
        gaussian(v) = mu -> -sum(abs2, y1 .- mu) / (2v)
        s = ParticleGibbsSampler(
            X1, gaussian(lambda); leaf_sd = sqrt(tau2), ntrees = m,
            alpha = P1.alpha, beta = P1.beta, seed = 2026112903
        )
        rng = Xoshiro(2026112904)
        function outer!(s)
            state[] = draw_noise_variance(rng, nu, lambda, n, sum(abs2, y1 .- s.mu))
            set_loglikelihood!(s, gaussian(state[]))
        end
        bm = pg_chain_batches(
            s, reference.trees, probes1; outer! = outer!,
            extra = s -> [1 / state[]]
        )
        target = pg_targets(reference, m; extra = [reference.mean_precision])
        nprob = Base.length(target) - 2 * size(probes1, 1) - 1
        bounds = pg_se_bounds(target, nprob, [0.02 * reference.mean_precision])
        result = pg_compare(bm, target, bounds)
        pg_report("outer Gibbs, v integrated", result)
        @test result.worst_z <= PG_Z
        @test result.worst_se <= 1
    end

    @testset "agreement with the Metropolis-Hastings sampler" begin
        # A problem too large to enumerate (40 rows, 2 predictors, 5 trees):
        # the particle-Gibbs chain with the outer noise-variance step against
        # BARTSampler on the same model. Both chains are cut into batches;
        # a difference passes within 5 combined standard errors.
        rng = Xoshiro(2026112905)
        n = 40
        X = rand(rng, n, 2)
        y = [x[1] < 0.5 ? -1.0 : 1.0 for x in eachrow(X)] .+ 0.5 .* X[:, 2] .+
            0.4 .* randn(rng, n)
        probes = [0.25 0.5; 0.75 0.5; 0.5 0.1]
        m, k = 5, 2.0
        bs = BARTSampler(X, y; ntrees = m, k = k, seed = 2026112906)
        ystar = bs.data.y
        nu, lambda = bs.model.nu, bs.model.lambda
        tau2 = 0.25 / (k^2 * m)
        nbatches, nlength = 40, 2_500
        probe_bins = bin_predictors(bs.data, probes)
        function functionals(trees, v)
            f = [
                sum(state.tree.value[leaf_node(state.tree, probe_bins, q)] for state in trees)
                    for q in 1:size(probes, 1)
            ]
            return vcat(f, 1 / v, sum(state.tree.nleaves for state in trees))
        end
        sample!(bs, 1_000)
        mh = zeros(nbatches, size(probes, 1) + 2)
        for b in 1:nbatches, _ in 1:nlength
            sample!(bs, 1)
            mh[b, :] .+= functionals(bs.trees, bs.sigma2)
        end
        mh ./= nlength
        v = Ref(lambda)
        gaussian(v) = mu -> -sum(abs2, ystar .- mu) / (2v)
        s = ParticleGibbsSampler(
            X, gaussian(lambda); leaf_sd = sqrt(tau2), ntrees = m,
            seed = 2026112907
        )
        outer_rng = Xoshiro(2026112908)
        pg = zeros(nbatches, size(probes, 1) + 2)
        for sweep in 1:(1_000 + nbatches * nlength)
            sample!(s, 1)
            v[] = draw_noise_variance(outer_rng, nu, lambda, n, sum(abs2, ystar .- s.mu))
            set_loglikelihood!(s, gaussian(v[]))
            sweep > 1_000 || continue
            pg[(sweep - 1_001) ÷ nlength + 1, :] .+= functionals(s.trees, v[])
        end
        pg ./= nlength
        a, se_a = m3_batch_summary(mh)
        b, se_b = m3_batch_summary(pg)
        z = abs.(a .- b) ./ sqrt.(se_a .^ 2 .+ se_b .^ 2)
        if get(ENV, "BART_TEST_PROGRESS", "false") == "true"
            println(
                stderr, "  particle Gibbs against MH: |z| ", round.(z; digits = 2),
                ", se ", round.(sqrt.(se_a .^ 2 .+ se_b .^ 2); digits = 4)
            )
        end
        @test maximum(z) <= PG_Z
        # Informative: probe means to 0.01 on the transformed scale, the
        # precision to 2 per cent, the number of leaves to 0.1.
        se = sqrt.(se_a .^ 2 .+ se_b .^ 2)
        @test all(se[1:size(probes, 1)] .<= 0.01)
        @test se[end - 1] <= 0.02 * a[end - 1]
        @test se[end] <= 0.1
    end

    @testset "particle weights: the draw of an index" begin
        # Ordinary weights: every index is in 1:N, and -Inf has probability 0.
        logw = [-Inf, 0.3, -1.0, -Inf, 2.0]
        top, total = BART._pg_weight_total(logw)
        @test top == 2.0
        @test total ≈ exp(0.3 - 2) + exp(-3) + 1 rtol = 1.0e-15
        rng = Xoshiro(20261206)
        draws = [BART._pg_draw_index(rng, logw, top, total) for _ in 1:2_000]
        @test all(in((2, 3, 5)), draws)
        # Undefined weights are refused. A reference particle whose log
        # likelihood went from -Inf to a finite value has the increment +Inf;
        # with it the draw once returned the index 0 (a BoundsError on the
        # particles, docs CI 2026-12-06). NaN likewise.
        for bad in (
                [Inf, 0.0, 0.0, -2.0], [0.0, NaN, -1.0], [-Inf, NaN],
                [Inf, -Inf, -Inf], [Inf, Inf],
            )
            @test_throws BART.NumericalStateError BART._pg_weight_total(bad)
        end
        @test_throws ArgumentError BART._pg_weight_total([-Inf, -Inf])
    end

    @testset "interface" begin
        X = reshape(collect(1.0:12.0), 12, 1)
        ll(mu) = -sum(abs2, mu .- 1)
        @test_throws ArgumentError ParticleGibbsSampler(X, ll)               # no leaf_sd
        @test_throws ArgumentError ParticleGibbsSampler(X, ll; leaf_sd = -1.0)
        @test_throws ArgumentError ParticleGibbsSampler(
            X, ll; leaf_sd = 1.0, ntrees = 2,
            batch = 3
        )
        @test_throws ArgumentError ParticleGibbsSampler(
            X, ll; leaf_sd = 1.0,
            leaf_refresh = :gibbs
        )
        @test_throws ArgumentError ParticleGibbsSampler(
            X, ll; leaf_sd = 1.0,
            leaf_proposal = :residual_mean
        )
        @test_throws ArgumentError ParticleGibbsSampler(X, ll; leaf_sd = 1.0, nparticles = 1)
        @test_throws ArgumentError ParticleGibbsSampler(
            X, ll; leaf_sd = 1.0, seed = 1,
            rng = Xoshiro(1)
        )
        @test_throws ArgumentError ParticleGibbsSampler(X, mu -> NaN; leaf_sd = 1.0)
        @test_throws ArgumentError ParticleGibbsSampler(X, mu -> "x"; leaf_sd = 1.0)
        @test_throws ArgumentError ParticleGibbsSampler(randn(3), ll; leaf_sd = 1.0)
        # The entry points of the extension say which packages to load.
        @test_throws ArgumentError BART._ppl_type(:NotAType)

        # A seed reproduces the chain; rng is used in place.
        a = sample!(ParticleGibbsSampler(X, ll; leaf_sd = 0.5, ntrees = 3, seed = 9), 30)
        b = sample!(ParticleGibbsSampler(X, ll; leaf_sd = 0.5, ntrees = 3, seed = 9), 30)
        @test a.mu == b.mu && a.seed == UInt64(9)
        c = ParticleGibbsSampler(X, ll; leaf_sd = 0.5, ntrees = 3, rng = Xoshiro(9))
        @test c.seed === nothing
        @test occursin(
            "ParticleGibbsSampler{Float64}(12 observations, 1 predictors, 3 trees",
            sprint(show, a)
        )
        # The state is consistent: per-tree values, their sum and the trees.
        for (j, state) in enumerate(a.trees)
            @test validate_state(state, a.ensemble.data, a.ensemble.prior)
            g = zeros(12)
            BART._pg_tree_values!(g, state)
            @test g == a.fits[:, j]
        end
        @test a.mu ≈ vec(sum(a.fits; dims = 2))
        @test predict(a, X) ≈ fitted(a)
        @test a.loglik_value ≈ ll(a.mu)
        # batch: the cursor runs over the trees in cyclic order.
        d = ParticleGibbsSampler(X, ll; leaf_sd = 0.5, ntrees = 4, batch = 3, seed = 1)
        sample!(d, 1)
        @test d.cursor == 4 && d.nupdates == 3
        sample!(d, 1)
        @test d.cursor == 3 && d.nupdates == 6
        # A likelihood of -Inf everywhere has no admissible particle.
        e = ParticleGibbsSampler(X, ll; leaf_sd = 0.5, ntrees = 2, seed = 1)
        set_loglikelihood!(e, mu -> -Inf)
        @test_throws ArgumentError sample!(e, 1)

        fit = bart_particle_gibbs(
            X, ll; leaf_sd = 0.5, ntrees = 3, nburn = 5, nsave = 7, nthin = 2,
            seed = 3
        )
        @test size(fit.draws) == (12, 7) && length(fit.forests) == 7
        @test fitted(fit) ≈ vec(sum(fit.draws; dims = 2)) ./ 7
        @test predict(fit, X; draws = true)[:, 1, :] ≈ permutedims(fit.draws)
        @test predict(fit, X) ≈ fitted(fit)
        @test 0 <= fit.kept_fraction <= 1
        @test sprint(show, fit) == "ParticleGibbsFit(7 draws, 3 trees, 10 particles, Float64)"
        @test_throws ArgumentError bart_particle_gibbs(X, ll; leaf_sd = 0.5, nsave = 0)
    end
end
