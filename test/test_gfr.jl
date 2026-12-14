# Grow-from-root sweeps of the native sampler (milestone M7, src/gfr.jl).
#
# The reference. For a node with rows R at depth d the grow-from-root draw
# chooses "no split" with weight (1 - p) L(R) and a legal rule (v, c) with
# weight p pi(v, c) L(R_left) L(R_right), where p, pi and L are the tree
# prior's split probability and rule mass and the integrated leaf
# likelihood. `gfr_reference_tree_probability` below computes the
# probability that the recursion produces a given tree from TreeReference
# (test/tree_reference.jl), which does not use the package: legal rules by
# brute force, the rule mass by counting, the likelihood by the printed
# formula. So the tests compare the package with an independent derivation:
#
# 1. the package's option weights at a node, normalized, against the
#    reference's, to 1e-12, on supports with ties, a minimum leaf size,
#    unequal variable weights, observation weights and a depth limit;
# 2. with the likelihood switched off, the reference probability of every
#    tree of a support against the tree prior, to 1e-12: the recursion is then
#    the generative definition of the prior;
# 3. the frequencies of the trees the package actually grows, by many
#    independent draws with fixed seeds, against the reference probabilities,
#    within 5 binomial standard errors, with each standard error bounded so
#    that a comparison cannot pass by being uninformative;
# 4. the exact chain after a warm start: the frequencies of the one-tree
#    structures on a four-row problem against the exact posterior
#    (EnsembleReference), with the batch method and bounds of
#    test_sampler_exact.jl, within 5 batch standard errors.

const GFR_Z = 5.0

# The probability that the recursion grows `tree` (TreeReference format)
# for residuals `r`, precision weights `w`, noise variance `v` and leaf
# variance `tau2`; with `prior_only` every likelihood factor is one.
function gfr_reference_tree_probability(
        s::TreeReference.Support, @nospecialize(tree), r, w,
        v, tau2, prior_only; rows = TreeReference.all_rows(s), depth = 0
    )
    rules = TreeReference.legal(s, rows, depth)
    isempty(rules) && return tree === nothing ? 1.0 : 0.0
    options = gfr_reference_options(s, rows, depth, r, w, v, tau2, prior_only)
    total = sum(last, options)
    choice = tree === nothing ? (0, 0) : (tree[1], tree[2])
    weight = sum((o[2] for o in options if o[1] == choice); init = 0.0)
    weight == 0 && return 0.0
    tree === nothing && return weight / total
    left_rows, right_rows = TreeReference.split_rows(s, rows, tree[1], tree[2])
    return weight / total *
        gfr_reference_tree_probability(
        s, tree[3], r, w, v, tau2, prior_only;
        rows = left_rows, depth = depth + 1
    ) *
        gfr_reference_tree_probability(
        s, tree[4], r, w, v, tau2, prior_only;
        rows = right_rows, depth = depth + 1
    )
end

# The weighted leaf likelihood: observation i has variance v / w[i].
function gfr_reference_leaf(r, w, rows, v, tau2)
    isempty(rows) && return 0.0
    W = sum(w[i] for i in rows)
    S = sum(w[i] * r[i] for i in rows)
    Q = sum(w[i] * r[i]^2 for i in rows)
    return -length(rows) / 2 * log(2pi * v) + sum(log(w[i]) for i in rows) / 2 -
        log1p(W * tau2 / v) / 2 - (Q - tau2 * S^2 / (v + W * tau2)) / (2v)
end

# [(rule or (0, 0), weight)], weights relative to "no split".
function gfr_reference_options(s, rows, depth, r, w, v, tau2, prior_only)
    p = TreeReference.node_split(s, rows, depth)
    base = prior_only ? 0.0 : gfr_reference_leaf(r, w, rows, v, tau2)
    out = Tuple{Tuple{Int, Int}, Float64}[((0, 0), 1 - p)]
    for (variable, k) in TreeReference.legal(s, rows, depth)
        left, right = TreeReference.split_rows(s, rows, variable, k)
        ll = prior_only ? 0.0 :
            gfr_reference_leaf(r, w, left, v, tau2) + gfr_reference_leaf(r, w, right, v, tau2) -
            base
        push!(
            out, (
                (variable, k),
                p * TreeReference.rule_mass(s, rows, depth, variable, k) * exp(ll),
            )
        )
    end
    return out
end

function gfr_support(
        X, cutpoints; alpha = 0.95, beta = 2.0, max_depth = nothing,
        min_leaf_n = 1, variable_weights = nothing
    )
    p = size(X, 2)
    prior = TreePrior(;
        alpha, beta, max_depth, min_leaf_n,
        (variable_weights === nothing ? (;) : (; variable_weights))...
    )
    data = BARTData(X, zeros(size(X, 1)); cutpoints)
    weights = variable_weights === nothing ? ones(p) : Float64.(variable_weights)
    support = TreeReference.Support(
        Matrix{Float64}(X), deepcopy(data.cutpoints), alpha, beta,
        max_depth, min_leaf_n, weights
    )
    return (; data, prior, support)
end

const GFR_CASES = [
    (
        name = "one predictor, four rows",
        X = reshape([0.0, 1.0, 2.0, 3.0], 4, 1), cutpoints = [[0.5, 1.5, 2.5]],
        r = [-0.9, -0.2, 0.4, 1.1], kw = (;),
    ),
    (
        name = "two predictors, ties, unequal weights",
        X = [0.0 1.0; 1.0 1.0; 1.0 2.0; 2.0 3.0; 3.0 3.0],
        cutpoints = [[0.5, 1.5, 2.5], [1.5, 2.5]],
        r = [0.3, -0.4, 0.8, -1.0, 0.6], kw = (; variable_weights = [2.0, 1.0]),
    ),
    (
        name = "minimum leaf size 2, depth limit 2",
        X = reshape([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 6, 1),
        cutpoints = [[0.5, 1.5, 2.5, 3.5, 4.5]],
        r = [-1.0, -0.7, 0.1, 0.2, 0.9, 1.3], kw = (; min_leaf_n = 2, max_depth = 2),
    ),
    (
        name = "unused cutpoints between rows",
        X = reshape([0.0, 0.0, 3.0, 3.0], 4, 1), cutpoints = [[-1.0, 1.0, 2.0, 4.0]],
        r = [-0.5, -0.4, 0.6, 0.7], kw = (; alpha = 0.6, beta = 1.0),
    ),
]

@testset "Grow-from-root (M7)" begin
    BART = BayesianAdditiveRegressionTrees
    v, tau2 = 0.3, 0.2

    @testset "option weights at a node against the reference" begin
        for case in GFR_CASES, observation_weights in (false, true), prior_only in (false, true)
            g = gfr_support(case.X, case.cutpoints; case.kw...)
            n = size(case.X, 1)
            w = observation_weights ? [0.5 + 0.25 * i for i in 1:n] : ones(n)
            ws = BART._GFRWorkspace(g.data)
            # Every node of every tree of the support: the root and the
            # nodes of the trees that split it.
            for (tree, _) in TreeReference.enumerate_trees(g.support)
                state = TreeState(m2_to_tree(tree), g.data, g.prior)
                for node in BART._node_ids(state.tree)
                    (state.tree.used[node] && state.splittable[node]) || continue
                    count = BART._gfr_candidates!(
                        ws, state, g.data, g.prior, node, case.r,
                        observation_weights ? w : Float64[], v, tau2, prior_only
                    )
                    got = Dict(
                        (Int(ws.candidate_variable[k]), Int(ws.candidate_cutpoint[k])) =>
                            ws.candidate_logweight[k] for k in 1:count
                    )
                    rows = sort(collect(BART._node_rows(state, node)))
                    options = gfr_reference_options(
                        g.support, rows,
                        Int(state.tree.depth[node]), case.r, w, v, tau2, prior_only
                    )
                    want = Dict(o[1] => o[2] for o in options if o[2] > 0)
                    @test Set(keys(got)) == Set(keys(want))
                    top = maximum(values(got))
                    total_got = sum(exp(x - top) for x in values(got))
                    total_want = sum(values(want))
                    @test all(
                        isapprox(
                            exp(got[key] - top) / total_got, want[key] / total_want;
                            atol = 1.0e-12
                        ) for key in keys(want)
                    )
                end
            end
        end
    end

    @testset "without the likelihood the recursion is the tree prior" begin
        for case in GFR_CASES
            g = gfr_support(case.X, case.cutpoints; case.kw...)
            trees = TreeReference.enumerate_trees(g.support)
            n = size(case.X, 1)
            total = 0.0
            for (tree, prior_probability) in trees
                q = gfr_reference_tree_probability(g.support, tree, case.r, ones(n), v, tau2, true)
                @test isapprox(q, prior_probability; atol = 1.0e-12)
                state = TreeState(m2_to_tree(tree), g.data, g.prior)
                @test isapprox(q, exp(logprior(state, g.data, g.prior)); atol = 1.0e-12)
                total += q
            end
            @test isapprox(total, 1.0; atol = 1.0e-12)
        end
    end

    # Grow `ndraws` trees with the package's code path and compare the
    # frequency of every tree with its reference probability.
    function gfr_frequencies(case, prior_only, observation_weights, seed; ndraws = 40_000)
        g = gfr_support(case.X, case.cutpoints; case.kw...)
        n = size(case.X, 1)
        w = observation_weights ? [0.5 + 0.25 * i for i in 1:n] : ones(n)
        trees = TreeReference.enumerate_trees(g.support)
        index = Dict(TreeReference.key(t) => k for (k, (t, _)) in enumerate(trees))
        counts = zeros(Int, length(trees))
        ws = BART._GFRWorkspace(g.data)
        rng = BART.Xoshiro(seed)
        for _ in 1:ndraws
            state = BART._gfr_tree(
                rng, g.data, g.prior, case.r,
                observation_weights ? w : Float64[], v, tau2, prior_only, ws
            )
            counts[index[tree_key(state.tree)]] += 1
        end
        probabilities = [
            gfr_reference_tree_probability(
                g.support, t, case.r, w, v, tau2,
                prior_only
            ) for (t, _) in trees
        ]
        return counts ./ ndraws, probabilities, ndraws
    end

    @testset "frequencies of grown trees against the reference" begin
        worst = 0.0
        seed = 20261128
        for case in GFR_CASES, prior_only in (false, true), observation_weights in (false, true)
            prior_only && observation_weights && continue
            seed += 1
            frequency, probability, ndraws = gfr_frequencies(
                case, prior_only,
                observation_weights, seed
            )
            @test isapprox(sum(probability), 1.0; atol = 1.0e-12)
            for k in eachindex(probability)
                se = sqrt(probability[k] * (1 - probability[k]) / ndraws)
                if probability[k] == 0
                    @test frequency[k] == 0
                    continue
                end
                @test se <= 0.0026          # informative: at most 1/sqrt(4 * 40000) + rounding
                z = abs(frequency[k] - probability[k]) / se
                worst = max(worst, z)
                @test z <= GFR_Z
            end
        end
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println("  grow-from-root tree frequencies: worst |z| = ", round(worst; digits = 2))
    end

    @testset "warm start, then the exact chain" begin
        x4 = reshape([0.0, 1.0, 2.0, 3.0], 4, 1)
        y4 = [1.0, 2.6, 3.1, 5.0]
        sampler = BARTSampler(x4, y4; ntrees = 1, k = 1.0, sigest = 0.8, seed = 71)
        prior = sampler.prior
        support = TreeReference.Support(
            Matrix{Float64}(x4), deepcopy(sampler.data.cutpoints),
            prior.alpha, prior.beta, prior.max_depth, prior.min_leaf_n, ones(1)
        )
        lo, hi = extrema(y4)
        ystar = (y4 .- (lo + hi) / 2) ./ (hi - lo)
        reference = EnsembleReference.posterior(
            support, ystar, 1, 0.25, sampler.model.nu,
            sampler.model.lambda, zeros(0, 1)
        )
        index = Dict(
            TreeReference.key(only(state)) => i for (i, state) in
                enumerate(Tuple(reference.trees[k] for k in s) for s in reference.states)
        )
        grow_from_root!(sampler, 10)
        @test sampler.nsweeps == 10
        @test validate_sampler(sampler)
        # Sixty batches of 20,000 exact sweeps, as in test_sampler_exact.jl
        # for this problem (integrated autocorrelation time about 250).
        nbatches, length_batch = 60, 20_000
        batch_means = zeros(nbatches, length(reference.states))
        for batch in 1:nbatches, _ in 1:length_batch
            sample!(sampler, 1)
            batch_means[batch, index[tree_key(sampler.trees[1].tree)]] += 1
        end
        batch_means ./= length_batch
        @test validate_sampler(sampler)
        estimate, mcse = m3_batch_summary(batch_means)
        worst = 0.0
        for j in eachindex(reference.probabilities)
            @test 0 < mcse[j] <= 0.01
            z = abs(estimate[j] - reference.probabilities[j]) / mcse[j]
            worst = max(worst, z)
            @test z <= GFR_Z
        end
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println("  exact chain after grow-from-root: worst |z| = ", round(worst; digits = 2))
    end

    @testset "bart(...; ngfr): the warm start inside a fit (M10)" begin
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        y = sin.(3 .* vec(X))
        run(; kw...) = bart(X, y; ntrees = 8, nburn = 5, nsave = 4, nthin = 2, seed = 11, kw...)
        warm = run(; ngfr = 3, nchains = 2)
        @test warm.transition.ngfr == 3
        @test warm.transition.adaptation === :grow_from_root_warm_start
        @test warm.transition_fingerprint == transition_fingerprint(warm.transition)
        @test JSON.parse(BART._canonical_string(warm.transition))["format"] ==
            "bart-transition/2"
        # The sweeps count in nsweeps, and are not saved.
        @test warm.nsweeps == [3 + 5 + 4 * 2, 3 + 5 + 4 * 2]
        @test size(sigma(warm)) == (4, 2)
        @test warm == run(; ngfr = 3, nchains = 2)
        # Each chain is the embeddable sampler warmed up and then sampled.
        for chain in 1:2
            sampler = BARTSampler(X, y; ntrees = 8, seed = 11, chain = chain)
            grow_from_root!(sampler, 3)
            sample!(sampler, 5)
            sigmas = Float64[]
            for _ in 1:4
                sample!(sampler, 2)
                push!(sigmas, sigma_to_original(sampler.data.transform, sqrt(sampler.sigma2)))
            end
            @test sigma(warm)[:, chain] ≈ sigmas
        end
        # ngfr = 0 is the run without warm start, bit for bit (format 1).
        cold = run()
        @test cold.transition.ngfr == 0 && cold.transition.adaptation === :none
        @test cold == run(; ngfr = 0)
        @test cold.transition_fingerprint != run(; ngfr = 1).transition_fingerprint
        # Refusals.
        @test_throws ArgumentError run(; ngfr = -1)
        @test_throws BART.NotImplementedError run(;
            ngfr = 1,
            constraint_policy = :globally_conditioned_prior
        )
        # A warm-started fit is saved and loaded as any other.
        @test BART._fit_from_document(BART._fit_document(warm)) == warm
    end

    @testset "sampler state, models and options" begin
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        y = sin.(3 .* vec(X))
        a = BARTSampler(X, y; ntrees = 8, seed = 5)
        b = BARTSampler(X, y; ntrees = 8, seed = 5)
        grow_from_root!(a, 3)
        grow_from_root!(b, 3)
        @test [tree_key(t.tree) for t in a.trees] == [tree_key(t.tree) for t in b.trees]
        @test a.sigma2 == b.sigma2 && a.residual == b.residual
        @test validate_sampler(a)
        # The trees have grown: a few sweeps of the exact sampler from the
        # root rarely give so many leaves on this function.
        @test sum(t.tree.nleaves for t in a.trees) > length(a.trees)
        sample!(a, 20)
        @test a.nsweeps == 23 && validate_sampler(a)

        # Observation weights, a probit outcome, a Dirichlet split prior and
        # Float32 run and leave a valid state.
        Xw = hcat(X, reverse(X; dims = 1))
        weighted = BARTSampler(Xw, y; ntrees = 5, seed = 6, weights = fill(2.0, 40))
        @test validate_sampler(grow_from_root!(weighted, 2))
        probit = BARTSampler(Xw, y .> 0; ntrees = 5, seed = 7, outcome = ProbitOutcome())
        @test validate_sampler(grow_from_root!(probit, 2))
        sparse = BARTSampler(Xw, y; ntrees = 5, seed = 8, split_prior = DirichletSplitPrior())
        @test validate_sampler(grow_from_root!(sparse, 2))
        single = BARTSampler(Xw, y; ntrees = 5, seed = 9, float_type = Float32)
        @test validate_sampler(grow_from_root!(single, 2))
        prior = BARTSampler(Xw, y; ntrees = 5, seed = 10, prior_only = true)
        @test validate_sampler(grow_from_root!(prior, 2))

        @test grow_from_root!(BARTSampler(X, y; ntrees = 2, seed = 1), 0).nsweeps == 0
        @test_throws ArgumentError grow_from_root!(a, -1)
        grid = BARTSampler(
            X, y; ntrees = 2, seed = 1,
            constraint_policy = :globally_conditioned_prior
        )
        @test_throws BART.NotImplementedError grow_from_root!(grid, 1)
    end
end
