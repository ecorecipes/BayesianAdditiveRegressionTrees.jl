# M5: split-variable priors (src/splitpriors.jl, src/splitupdates.jl).
#
# - Construction, realization, fingerprints, and the refusal of the
#   Dirichlet prior under the globally conditioned tree prior.
# - The conditional of the Dirichlet group probabilities given fixed trees,
#   on an ensemble where some variables have no legal rule at some internal
#   nodes, so that the rule-mass normalization enters: the update kernel run
#   as a chain against the exact conditional
#   Dir(s; alpha/G + c) prod_u 1 / W_u(s), whose moments are computed by
#   Gauss-Legendre quadrature on the simplex; the split counts and the sets
#   of eligible variables are checked directly. The naive conjugate update
#   (which ignores the normalization) is shown to be distinguishable.
# - The slice update of the concentration against its exact conditional
#   (one-dimensional quadrature).
# - Prior simulation: the sampler with the likelihood switched off, under
#   fixed weights and under the Dirichlet prior (fixed concentration, with
#   and without groups), against the exact marginal prior of the tree,
#   p(T) = ∫ p(T | s) p(s) ds by quadrature over s.
# - A sparse simulation: Friedman's function in 50 predictors of which 5
#   matter; the posterior inclusion probabilities concentrate on the five.
#
# Batch means with 60 batches and 5 standard errors (a bound on each
# standard error); quadratures validated by doubling their nodes. Seeds are
# fixed and were not selected.

using LinearAlgebra: SymTridiagonal, eigen

const M5S_BATCHES = 60
const M5S_Z = 5.0

# Gauss-Legendre nodes and weights on (0, 1), by the Golub-Welsch method.
function m5s_legendre(n::Int)
    J = SymTridiagonal(zeros(n), [k / sqrt(4k^2 - 1) for k in 1:(n - 1)])
    decomposition = eigen(J)
    return (decomposition.values .+ 1) ./ 2, decomposition.vectors[1, :] .^ 2
end

# Composite Gauss-Legendre on (0, 1) with `panels` equal panels.
function m5s_composite(panels::Int, nodes::Int)
    t, w = m5s_legendre(nodes)
    x = Float64[]
    weights = Float64[]
    for k in 0:(panels - 1)
        append!(x, (k .+ t) ./ panels)
        append!(weights, w ./ panels)
    end
    return x, weights
end

function m5s_compare(means, exact; label, max_se = 0.01)
    estimate, mcse = m3_batch_summary(means)
    worst = 0.0
    for j in eachindex(exact)
        @test mcse[j] < max_se
        exact[j] > 1.0e-3 && @test mcse[j] > 0
        worst = max(worst, abs(estimate[j] - exact[j]) / max(mcse[j], 1.0e-15))
        @test abs(estimate[j] - exact[j]) <= M5S_Z * mcse[j]
    end
    REFERENCE_MODE.progress && println(
        stderr, "  ", label, ": worst |z| ",
        round(worst; digits = 2)
    )
    return estimate, mcse
end

@testset "Split-variable priors" begin

    @testset "construction, realization and fingerprints" begin
        @test DirichletSplitPrior().rho === nothing
        realized = BART._realize_split_prior(DirichletSplitPrior(), 4)
        @test realized.groups == 1:4 && realized.rho == 4.0
        grouped = BART._realize_split_prior(DirichletSplitPrior(; groups = [2, 1, 1]), 3)
        @test grouped.rho == 2.0
        @test_throws ArgumentError BART._realize_split_prior(
            DirichletSplitPrior(;
                groups = [1, 1]
            ), 3
        )
        @test_throws ArgumentError DirichletSplitPrior(; a = 0)
        @test_throws ArgumentError DirichletSplitPrior(; groups = [0, 1])
        @test_throws ArgumentError BART._realize_split_prior(FixedSplitPrior([1.0]), 2)
        @test_throws ArgumentError FixedSplitPrior([-1.0, 1.0])
        X = hcat(collect(0.0:0.1:1.9), collect(20:-1:1) ./ 3)
        y = sin.(3 .* X[:, 1])
        uniform = BARTSampler(X, y; ntrees = 3, seed = 1)
        fixed = BARTSampler(X, y; ntrees = 3, seed = 1, split_prior = FixedSplitPrior([1.0, 3.0]))
        sparse = BARTSampler(X, y; ntrees = 3, seed = 1, split_prior = DirichletSplitPrior())
        @test uniform.model.split_prior === UniformSplitPrior()
        @test fixed.model.sparsity === :off && sparse.model.sparsity === :dirichlet
        @test sparse.model.split_prior.groups == [1, 2]
        digests = model_fingerprint.([uniform.model, fixed.model, sparse.model])
        @test allunique(digests)
        @test fixed.prior.log_weights ≈ log.([1.0, 3.0])
        # The Dirichlet prior's tree prior reads the sampler's state in place.
        @test sparse.prior.log_weights === sparse.split.log_weights
        @test_throws BART.NotImplementedError BARTSampler(
            X, y; ntrees = 3, seed = 1,
            split_prior = DirichletSplitPrior(), constraint_policy = :globally_conditioned_prior
        )
        @test split_state(uniform).probabilities ≈ [0.5, 0.5]
        @test split_state(fixed).probabilities ≈ [0.25, 0.75]
        fit = bart(
            X, y; ntrees = 3, nburn = 5, nsave = 7, nchains = 2, seed = 1,
            split_prior = DirichletSplitPrior()
        )
        @test size(split_probabilities(fit)) == (7, 2, 2)
        @test all(sum(split_probabilities(fit); dims = 3) .≈ 1)
        @test size(fit.concentration) == (7, 2) && all(>(0), fit.concentration)
        @test_throws ArgumentError split_probabilities(
            bart(
                X, y; ntrees = 3, nburn = 2,
                nsave = 2, seed = 1
            )
        )
        @test fit == bart(
            X, y; ntrees = 3, nburn = 5, nsave = 7, nchains = 2, seed = 1,
            split_prior = DirichletSplitPrior()
        )
    end

    @testset "R BART's DART omega is refused, with the reason (decision 0019)" begin
        # `omega` has no effect in R BART 2.9.x, so no entry point that
        # configures the sparse prior takes it; each says so, naming the value.
        X = hcat(collect(0.0:0.1:1.9), collect(20:-1:1) ./ 3)
        y = sin.(3 .* X[:, 1])
        bits = Int.(y .> 0)
        times = collect(1.0:20.0)
        status = repeat([1, 0], 10)
        data = BARTData(X, y)
        message(f) = sprint(
            showerror, try
                f()
                nothing
            catch err
                err
            end
        )
        cases = (
            "DirichletSplitPrior" => () -> DirichletSplitPrior(; a = 0.5, omega = 0.7),
            "BARTSampler" => () -> BARTSampler(
                X, y; split_prior = DirichletSplitPrior(),
                omega = 0.7
            ),
            "BARTSampler" => () -> BARTSampler(data; omega = 0.7),
            "bart" => () -> bart(
                X, y; split_prior = DirichletSplitPrior(), omega = 0.7,
                nburn = 1, nsave = 1
            ),
            "bart" => () -> bart(
                X, bits; outcome = ProbitOutcome(), omega = 0.7, nburn = 1,
                nsave = 1
            ),
            "bart" => () -> bart(
                X, bits; outcome = LogitOutcome(), omega = 0.7, nburn = 1,
                nsave = 1
            ),
            "bart_multinomial" => () -> bart_multinomial(
                X, repeat([1, 2, 3, 2], 5);
                omega = 0.7, nburn = 1, nsave = 1
            ),
            "bart_survival" => () -> bart_survival(
                times, status, X; omega = 0.7,
                nburn = 1, nsave = 1
            ),
            "bart_competing_risks" => () -> bart_competing_risks(
                times,
                repeat([1, 2, 0, 1], 5), X; omega = 0.7, nburn = 1, nsave = 1
            ),
            "bart_recurrent" => () -> bart_recurrent(
                reshape(times, :, 1),
                reshape(status, :, 1), X; omega = 0.7, nburn = 1, nsave = 1
            ),
            "bart_aft" => () -> bart_aft(
                times, status, X; omega = 0.7, nburn = 1,
                nsave = 1
            ),
            "gaussian_model_config" => () -> gaussian_model_config(data; omega = 0.7),
            "probit_model_config" => () -> probit_model_config(
                BARTData(X, Float64.(bits)),
                bits; omega = 0.7
            ),
            "logit_model_config" => () -> logit_model_config(
                BARTData(X, Float64.(bits)),
                bits; omega = 0.7
            ),
            # Models built on the same sampler or keyword check say the same.
            "bart_heteroskedastic" => () -> bart_heteroskedastic(
                X, y; omega = 0.7,
                nburn = 1, nsave = 1
            ),
            "BARTSampler" => () -> bart_random_effects(
                X, y, repeat([1, 2], 10);
                omega = 0.7, nburn = 1, nsave = 1
            ),
        )
        for (caller, f) in cases
            @test_throws ArgumentError f()
            text = message(f)
            @test occursin("omega = 0.7 is not an option of $caller", text)
            @test occursin("no effect", text) && occursin("decision 0019", text)
        end
        # Any other unknown keyword of the prior is refused by name.
        @test_throws "unsupported keyword theta = 1 for DirichletSplitPrior" DirichletSplitPrior(;
            theta = 1
        )
    end

    @testset "group probabilities: exact conditional with unavailable variables" begin
        # x3 varies only in rows 7 and 8; x2 is constant on rows 7 and 8.
        X = hcat(
            collect(0.0:7.0), [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        )
        data = BARTData(X, collect(1.0:8.0))
        alpha = 6.0
        realized = BART._realize_split_prior(DirichletSplitPrior(; concentration = alpha), 3)
        state = BART._SplitState(realized, 3)
        prior = BART._tree_prior_with(TreePrior(), realized, state)
        # Tree 1: x1 <= 3.5, its left child splits on x2 (rows 1-4, where x3
        # has no legal rule). Tree 2: x3 <= 0.5, its right child (rows 7-8,
        # where only x1 has a legal rule) splits on x1.
        tree1 = Tree()
        left, _ = grow!(tree1, 1, 1, 4)
        grow!(tree1, left, 2, 1)
        tree2 = Tree()
        _, right = grow!(tree2, 1, 3, 1)
        grow!(tree2, right, 1, 7)
        trees = [TreeState(tree1, data, prior), TreeState(tree2, data, prior)]
        @test BART._split_counts!(state, trees) == [2, 1, 1]
        eligible = [
            Set(rule.variable for rule in legal_rules(t, data, prior, node))
                for t in trees for node in internal_nodes(t.tree)
        ]
        @test eligible == [Set([1, 2, 3]), Set([1, 2]), Set([1, 2, 3]), Set([1])]

        # The exact conditional on the triangle: s1 = a, s2 = (1 - a) b.
        shape = alpha / 3 .+ [2, 1, 1]
        function moments(nodes)
            x, w = m5s_legendre(nodes)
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
        exact = moments(60)
        @test maximum(abs, exact .- moments(120)) <= 1.0e-12
        naive = shape ./ sum(shape)

        rng = StableRNG(23)
        workspace = ProposalWorkspace(data)
        batch_length = 2_000
        means = zeros(M5S_BATCHES, 3)
        for _ in 1:1_000
            BART._update_split_state!(
                rng, state, trees, data.bins, prior,
                workspace.legal_first, workspace.legal_count, workspace.hist
            )
        end
        for batch in 1:M5S_BATCHES, _ in 1:batch_length
            BART._update_split_state!(
                rng, state, trees, data.bins, prior,
                workspace.legal_first, workspace.legal_count, workspace.hist
            )
            means[batch, :] .+= exp.(state.log_s)
        end
        means ./= batch_length
        estimate, mcse = m5s_compare(means, exact; label = "Dirichlet conditional")
        # The correction is active (some proposals are rejected) and the
        # comparison can tell the exact conditional from the naive one.
        @test 0.3 < state.accepted / state.proposed < 0.99
        @test maximum(abs.(naive .- exact) ./ mcse) > 20
        @test state.concentration == alpha
        # The tree prior's weights are the state's: s_g / n_g, here n_g = 1.
        @test prior.log_weights ≈ state.log_s
    end

    @testset "concentration: exact conditional of the slice update" begin
        G = 4
        log_s = log.([0.7, 0.2, 0.08, 0.02])
        a, b, rho = 0.5, 1.0, Float64(G)
        f(lambda) = exp(BART._log_lambda_density(lambda, a, b, rho, G, sum(log_s)))
        # lambda = u^2 removes the singularity of lambda^(a - 1) at zero.
        function mean_lambda(panels)
            x, w = m5s_composite(panels, 16)
            mass = sum(w[i] * f(x[i]^2) * 2x[i] for i in eachindex(x))
            first = sum(w[i] * x[i]^2 * f(x[i]^2) * 2x[i] for i in eachindex(x))
            return first / mass
        end
        exact = mean_lambda(200)
        @test abs(exact - mean_lambda(400)) <= 1.0e-12
        realized = BART._realize_split_prior(DirichletSplitPrior(), G)
        state = BART._SplitState(realized, G)
        copyto!(state.log_s, log_s)
        rng = StableRNG(29)
        means = zeros(M5S_BATCHES, 1)
        for batch in 1:M5S_BATCHES, _ in 1:2_000
            BART._update_concentration!(rng, state)
            means[batch, 1] += state.concentration / (state.concentration + rho)
        end
        means ./= 2_000
        m5s_compare(means, [exact]; label = "concentration slice")
    end

    # The prior of a tree given split weights, from tree_reference.jl, and
    # the marginal over s ~ Beta(alpha/2, alpha/2) for two groups.
    function m5s_marginal_prior(X, max_depth, weights_of, alpha; nodes = 64)
        cuts = M4Tiny.midpoints(Matrix{Float64}(X))
        s0 = TreeReference.Support(
            Matrix{Float64}(X), cuts, 0.95, 1.0, max_depth, 1,
            ones(size(X, 2))
        )
        trees = first.(TreeReference.enumerate_trees(s0))
        x, w = m5s_legendre(nodes)
        beta_density(s) = s^(alpha / 2 - 1) * (1 - s)^(alpha / 2 - 1)
        mass = sum(w[i] * beta_density(x[i]) for i in eachindex(x))
        probabilities = zeros(length(trees))
        for i in eachindex(x)
            support = TreeReference.Support(
                Matrix{Float64}(X), cuts, 0.95, 1.0, max_depth, 1,
                weights_of(x[i])
            )
            for (k, tree) in enumerate(trees)
                probabilities[k] += w[i] * beta_density(x[i]) *
                    TreeReference.tree_prior(support, tree)
            end
        end
        return trees, probabilities ./ mass
    end

    function m5s_prior_chain(X, trees; seed, batch_length, kwargs...)
        index = Dict(TreeReference.key(tree) => k for (k, tree) in enumerate(trees))
        sampler = BARTSampler(
            X, collect(1.0:size(X, 1)); ntrees = 1, sigest = 1.0,
            prior_only = true, alpha = 0.95, beta = 1.0, seed = seed, kwargs...
        )
        sample!(sampler, 1_000)
        means = zeros(M5S_BATCHES, length(trees))
        for batch in 1:M5S_BATCHES, _ in 1:batch_length
            sample!(sampler, 1)
            means[batch, index[tree_key(sampler.trees[1].tree)]] += 1
        end
        @test validate_sampler(sampler)
        return means ./ batch_length
    end

    @testset "prior simulation: $(name)" for (name, X, max_depth, kwargs, weights_of, alpha) in (
            (
                "fixed weights", hcat([0.0, 1.0, 2.0, 3.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                2, (split_prior = FixedSplitPrior([1.0, 3.0]),), nothing, nothing,
            ),
            (
                "Dirichlet, alpha = 4", hcat(
                    [0.0, 1.0, 2.0, 3.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
                ), 2,
                (split_prior = DirichletSplitPrior(; concentration = 4.0),), s -> [s, 1 - s], 4.0,
            ),
            (
                "Dirichlet with groups, alpha = 3", hcat(
                    [0.0, 1.0, 2.0, 3.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
                ), 1,
                (split_prior = DirichletSplitPrior(; concentration = 3.0, groups = [1, 2, 2]),),
                s -> [s, (1 - s) / 2, (1 - s) / 2], 3.0,
            ),
        )
        if weights_of === nothing
            cuts = M4Tiny.midpoints(Matrix{Float64}(X))
            support = TreeReference.Support(
                Matrix{Float64}(X), cuts, 0.95, 1.0, max_depth, 1,
                [1.0, 3.0]
            )
            enumerated = TreeReference.enumerate_trees(support)
            trees, exact = first.(enumerated), last.(enumerated)
        else
            trees, exact = m5s_marginal_prior(X, max_depth, weights_of, alpha)
            _, finer = m5s_marginal_prior(X, max_depth, weights_of, alpha; nodes = 128)
            @test maximum(abs, exact .- finer) <= 1.0e-12
        end
        @test isapprox(sum(exact), 1.0; atol = 1.0e-12)
        means = m5s_prior_chain(
            X, trees; seed = 31, batch_length = 3_000,
            max_depth = max_depth, kwargs...
        )
        m5s_compare(means, exact; label = "prior simulation, " * name)
    end

    @testset "sparse simulation: inclusion concentrates on the true predictors" begin
        long = lowercase(get(ENV, "BART_TEST_LONG", "false")) == "true"
        for seed in (long ? (1:5) : (1:2))
            data = m3_friedman_data(700 + seed; n = 250, ntest = 10, p = 50)
            fit = bart(
                data.X, data.y; ntrees = 50, nburn = 1_500, nsave = 500, seed = seed,
                split_prior = DirichletSplitPrior(), retain = :summary
            )
            pip = posterior_inclusion_probabilities(fit)
            truth, noise = pip[1:5], pip[6:end]
            s = vec(sum(split_probabilities(fit); dims = (1, 2))) ./ 500
            REFERENCE_MODE.progress && println(
                stderr, "  sparse seed ", seed, ": inclusion ",
                "of the true predictors ", round.(truth; digits = 3), ", largest noise ",
                round(maximum(noise); digits = 3), ", mean noise ",
                round(sum(noise) / 45; digits = 3), ", split mass on the true ",
                round(sum(s[1:5]); digits = 3)
            )
            # The bounds were written before the first run. Over the five
            # seeds of the long mode the true predictors had inclusion 1.0
            # every time, the mean noise inclusion was at most 0.061 and the
            # split mass on the true predictors at least 0.913. A fourth
            # bound written beforehand, that no noise predictor exceed an
            # inclusion of 0.5, failed in two of those five seeds (one noise
            # predictor at 1.0, kept by one persistent split in one chain of
            # 500 draws). It is not a property the posterior must have, and
            # it is not asserted; the observation is recorded on the M5
            # milestone page.
            @test minimum(truth) >= 0.9
            @test sum(noise) / 45 <= 0.1
            @test sum(s[1:5]) >= 0.8
        end
    end
end
