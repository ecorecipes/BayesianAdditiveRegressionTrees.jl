# Backlog gap 11: grow-from-root sweeps in bcf, bart_basis,
# bart_random_effects, bart_heteroskedastic and bart_cloglog, and feature
# subsampling (src/gfr.jl and the model files; derivation in
# design note provenance/grow-from-root-models).
#
# Checks, in the order of CLAUDE.md:
#
# 1. P0 kernels: in test_gfr_kernels.jl (run also by
#    test/reference/stochtree/check-fixtures.jl --m7).
# 2. The option weights of every node of every tree of small supports
#    against an independent enumeration (tree_reference.jl; leaf likelihoods
#    written here: the dense normal marginal for the basis model, the closed
#    forms of the log-gamma models, checked against quadrature), to 1e-12.
# 3. The frequencies of grown trees against the probabilities of the
#    recursion, 40,000 draws per kernel, within 5 binomial standard errors,
#    each bounded.
# 4. Feature subsampling: the frequencies of the drawn subsets against the
#    probabilities of successive sampling, and the prior-only trees grown
#    with a subsample against the mixture of the restricted tree priors.
# 5. The exact chain after a warm start: random effects enter the trees as
#    offsets, so the one-tree posterior with offsets (EnsembleReference) must
#    be reached by the exact sweeps after grow-from-root sweeps. (The exact
#    one-tree posteriors of the basis model, the variance ensemble, the
#    cloglog model and bcf after a warm start are in their own test files.)
# 6. Geweke joint-distribution tests of the basis sampler started by
#    grow-from-root sweeps (successive-conditional: an exact sweep, then fresh
#    data), with a negative control: the same chain with a grow-from-root
#    sweep in place of the exact one must fail, since grow-from-root sweeps do
#    not leave the posterior invariant.
# 7. Composition: mirrors of the fits, determinism, fit format 5 and
#    refusals.
#
# Seeds are fixed and were not selected.

using LinearAlgebra: Symmetric, cholesky, logdet, dot, I, inv
using SpecialFunctions: loggamma

const GM_Z = 5.0

gm_nleaves(::Nothing) = 1
gm_nleaves(tree::Tuple) = gm_nleaves(tree[3]) + gm_nleaves(tree[4])

function gm_dense_logpdf(r, C)
    F = cholesky(Symmetric(C))
    z = F.L \ r
    return -length(r) / 2 * log(2pi) - logdet(F) / 2 - dot(z, z) / 2
end

# The options of the draw at a node, weights relative to the node's own
# likelihood; `leaf_ll(rows)` is the log integrated likelihood of a leaf.
function gm_reference_options(s, rows, depth, leaf_ll)
    p = TreeReference.node_split(s, rows, depth)
    base = leaf_ll(rows)
    out = Tuple{Tuple{Int, Int}, Float64}[((0, 0), 1 - p)]
    for (variable, k) in TreeReference.legal(s, rows, depth)
        left, right = TreeReference.split_rows(s, rows, variable, k)
        push!(
            out, (
                (variable, k), p * TreeReference.rule_mass(s, rows, depth, variable, k) *
                    exp(leaf_ll(left) + leaf_ll(right) - base),
            )
        )
    end
    return out
end

function gm_tree_probability(
        s, @nospecialize(tree), leaf_ll;
        rows = TreeReference.all_rows(s), depth = 0
    )
    isempty(TreeReference.legal(s, rows, depth)) && return tree === nothing ? 1.0 : 0.0
    options = gm_reference_options(s, rows, depth, leaf_ll)
    total = sum(last, options)
    choice = tree === nothing ? (0, 0) : (tree[1], tree[2])
    weight = sum((o[2] for o in options if o[1] == choice); init = 0.0)
    weight == 0 && return 0.0
    tree === nothing && return weight / total
    left, right = TreeReference.split_rows(s, rows, tree[1], tree[2])
    return weight / total *
        gm_tree_probability(s, tree[3], leaf_ll; rows = left, depth = depth + 1) *
        gm_tree_probability(s, tree[4], leaf_ll; rows = right, depth = depth + 1)
end

function gm_support(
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

const GM_CASES = [
    (
        name = "one predictor, five rows",
        X = reshape([0.0, 1.0, 2.0, 3.0, 4.0], 5, 1), cutpoints = [[0.5, 1.5, 2.5, 3.5]],
        kw = (;),
    ),
    (
        name = "two predictors, ties, unequal weights",
        X = [0.0 1.0; 1.0 1.0; 1.0 2.0; 2.0 3.0; 3.0 3.0],
        cutpoints = [[0.5, 1.5, 2.5], [1.5, 2.5]], kw = (; variable_weights = [2.0, 1.0]),
    ),
    (
        name = "minimum leaf size 2, depth limit 2",
        X = reshape([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 6, 1),
        cutpoints = [[0.5, 1.5, 2.5, 3.5, 4.5]], kw = (; min_leaf_n = 2, max_depth = 2),
    ),
]

# The three kernels on a problem of n rows, each with the independent leaf
# likelihood of the reference: (name, kernel, leaf_ll).
function gm_kernels(n; seed = 1)
    rng = StableRNG(seed)
    BART = BayesianAdditiveRegressionTrees
    out = Any[]
    # Leaf regression with two basis columns and precisions.
    W = hcat(ones(n), collect(range(-1.0, 1.0; length = n)))
    r = randn(rng, n)
    omega = [0.6 + 0.2 * i for i in 1:n]
    v = 0.4
    S0 = [0.3 0.05; 0.05 0.2]
    basis = BART._GFRBasisKernel(W, r, omega, v, inv(S0), logdet(S0))
    basis_ll(rows) = isempty(rows) ? 0.0 :
        gm_dense_logpdf(
            r[rows], Matrix(Diagonal(v ./ omega[rows])) +
            W[rows, :] * S0 * W[rows, :]'
        )
    push!(out, ("basis, two columns, precisions", basis, basis_ll))
    # One basis column, no precisions.
    W1 = reshape(collect(range(0.5, 1.5; length = n)), n, 1)
    basis1 = BART._GFRBasisKernel(W1, r, Float64[], v, fill(1 / 0.25, 1, 1), log(0.25))
    basis1_ll(rows) = isempty(rows) ? 0.0 :
        gm_dense_logpdf(r[rows], v * I + 0.25 .* (W1[rows, :] * W1[rows, :]'))
    push!(out, ("basis, one column", basis1, basis1_ll))
    # The variance ensemble: s_i = r_i^2 exp(-g_i) / sigma2.
    s = abs2.(randn(rng, n)) .+ 0.1
    a, b = 2.5, 1.5
    variance = BART._GFRGammaKernel(ones(n), s, 0.5, 0.5, a, b)
    variance_ll(rows) = (
        m = length(rows); S = sum(s[rows]; init = 0.0);
        a * log(b) - loggamma(a) + loggamma(a + m / 2) - (a + m / 2) * log(b + S / 2)
    )
    push!(out, ("variance ensemble", variance, variance_ll))
    # The cloglog forest: x = indicator below the last label, y = w.
    below = Float64.(rand(rng, n) .< 0.6)
    w = rand(rng, n) .* 2
    ac, bc = 1.7, 2.2
    cloglog = BART._GFRGammaKernel(below, w, 1.0, 1.0, ac, bc)
    cloglog_ll(rows) = (
        A = sum(below[rows]; init = 0.0); B = sum(w[rows]; init = 0.0);
        ac * log(bc) - loggamma(ac) + loggamma(ac + A) - (ac + A) * log(bc + B)
    )
    push!(out, ("cloglog forest", cloglog, cloglog_ll))
    return out
end

using LinearAlgebra: Diagonal

@testset "Grow-from-root in the other models (backlog gap 11)" begin
    BART = BayesianAdditiveRegressionTrees

    @testset "option weights at a node against the reference" begin
        for case in GM_CASES
            g = gm_support(case.X, case.cutpoints; case.kw...)
            n = size(case.X, 1)
            for (name, kernel, leaf_ll) in gm_kernels(n)
                kws = BART._GFRKernelWorkspace(g.data, BART._gfr_nstats(kernel))
                for (tree, _) in TreeReference.enumerate_trees(g.support)
                    state = TreeState(m2_to_tree(tree), g.data, g.prior)
                    for node in BART._node_ids(state.tree)
                        (state.tree.used[node] && state.splittable[node]) || continue
                        count = BART._gfr_kernel_candidates!(
                            kws, state, g.data, g.prior, node,
                            kernel
                        )
                        ws = kws.base
                        got = Dict(
                            (Int(ws.candidate_variable[k]), Int(ws.candidate_cutpoint[k])) =>
                                ws.candidate_logweight[k] for k in 1:count
                        )
                        rows = sort(collect(BART._node_rows(state, node)))
                        options = gm_reference_options(
                            g.support, rows,
                            Int(state.tree.depth[node]), leaf_ll
                        )
                        want = Dict(o[1] => o[2] for o in options if o[2] > 0)
                        @test Set(keys(got)) == Set(keys(want))
                        top = maximum(values(got))
                        total_got = sum(exp(x - top) for x in values(got))
                        total_want = sum(values(want))
                        @test all(
                            isapprox(
                                exp(got[key] - top) / total_got,
                                want[key] / total_want; atol = 1.0e-12
                            ) for key in keys(want)
                        )
                    end
                end
            end
        end
    end

    @testset "frequencies of grown trees against the reference" begin
        worst = 0.0
        seed = 20261130
        case = GM_CASES[2]
        g = gm_support(case.X, case.cutpoints; case.kw...)
        n = size(case.X, 1)
        trees = TreeReference.enumerate_trees(g.support)
        index = Dict(TreeReference.key(t) => k for (k, (t, _)) in enumerate(trees))
        ndraws = 40_000
        for (name, kernel, leaf_ll) in gm_kernels(n; seed = 9)
            seed += 1
            rng = StableRNG(seed)
            kws = BART._GFRKernelWorkspace(g.data, BART._gfr_nstats(kernel))
            counts = zeros(Int, length(trees))
            for _ in 1:ndraws
                state = BART._gfr_grow(rng, g.data, g.prior, kernel, kws)
                counts[index[tree_key(state.tree)]] += 1
            end
            probability = [gm_tree_probability(g.support, t, leaf_ll) for (t, _) in trees]
            @test isapprox(sum(probability), 1.0; atol = 1.0e-12)
            for k in eachindex(probability)
                if probability[k] == 0
                    @test counts[k] == 0
                    continue
                end
                se = sqrt(probability[k] * (1 - probability[k]) / ndraws)
                @test se <= 0.0026
                z = abs(counts[k] / ndraws - probability[k]) / se
                worst = max(worst, z)
                @test z <= GM_Z
            end
        end
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  grow-from-root kernels, tree frequencies: worst |z| = ",
            round(worst; digits = 2)
        )
    end

    @testset "feature subsampling" begin
        # Successive sampling of two of four predictors with weights 3, 1, 2, 1.
        weights = [3.0, 1.0, 2.0, 1.0]
        prior = TreePrior(; variable_weights = weights)
        total = sum(weights)
        probability = Dict{Tuple{Int, Int}, Float64}()
        for i in 1:4, j in (i + 1):4
            probability[(i, j)] = weights[i] / total * weights[j] / (total - weights[i]) +
                weights[j] / total * weights[i] / (total - weights[j])
        end
        @test sum(values(probability)) ≈ 1
        rng = StableRNG(31)
        scratch = Float64[]
        ndraws = 40_000
        counts = Dict(key => 0 for key in keys(probability))
        for _ in 1:ndraws
            restricted = BART._gfr_subsample_prior(rng, prior, 2, 4, scratch)
            chosen = findall(isfinite, restricted.log_weights)
            @test restricted.log_weights[chosen] == prior.log_weights[chosen]
            counts[(chosen[1], chosen[2])] += 1
        end
        worst = 0.0
        for (key, q) in probability
            se = sqrt(q * (1 - q) / ndraws)
            z = abs(counts[key] / ndraws - q) / se
            worst = max(worst, z)
            @test z <= GM_Z
        end
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println("  feature subsets: worst |z| = ", round(worst; digits = 2))
        # With at most m predictors of positive weight the prior is kept and
        # no random number is drawn.
        sparse = TreePrior(; variable_weights = [1.0, 0.0, 2.0, 0.0])
        before = copy(rng)
        @test BART._gfr_subsample_prior(rng, sparse, 2, 4, scratch) === sparse
        @test rand(rng) == rand(before)
        # Weights spanning more than the range of a float (a Dirichlet split
        # prior's draws): the largest is drawn first, and every draw finds a
        # predictor.
        extreme = BART._tree_prior_unchecked(
            TreePrior(), nothing,
            [-2000.0, 0.0, -1000.0, -3000.0]
        )
        for _ in 1:20
            drawn = BART._gfr_subsample_prior(rng, extreme, 3, 4, scratch).log_weights
            @test count(isfinite, drawn) == 3
            @test drawn[1:3] == [-2000.0, 0.0, -1000.0]
        end

        # Prior-only trees grown with a subsample of one of two predictors:
        # the mixture, over the predictor drawn, of the tree prior restricted
        # to it.
        X = [0.0 1.0; 1.0 1.0; 1.0 2.0; 2.0 3.0; 3.0 3.0]
        cuts = [[0.5, 1.5, 2.5], [1.5, 2.5]]
        g = gm_support(X, cuts; variable_weights = [2.0, 1.0])
        trees = TreeReference.enumerate_trees(g.support)
        index = Dict(TreeReference.key(t) => k for (k, (t, _)) in enumerate(trees))
        restricted_prior(v) = TreeReference.Support(
            g.support.X, g.support.cuts,
            g.support.alpha, g.support.beta, g.support.max_depth, g.support.min_leaf_n,
            [Float64(h == v) * g.support.weights[h] for h in 1:2]
        )
        mixture = [
            sum(
                g.support.weights[v] / 3 *
                    TreeReference.tree_prior(restricted_prior(v), t) for v in 1:2
            )
                for (t, _) in trees
        ]
        @test sum(mixture) ≈ 1
        ws = BART._GFRWorkspace(g.data)
        counts = zeros(Int, length(trees))
        rng = StableRNG(32)
        for _ in 1:ndraws
            grown = BART._gfr_tree_prior(rng, g.prior, 1, 2, ws.subsample_weights)
            state = BART._gfr_tree(rng, g.data, grown, zeros(5), Float64[], 1.0, 1.0, true, ws)
            state = BART._gfr_restate(state, g.data, grown, g.prior)
            counts[index[tree_key(state.tree)]] += 1
        end
        for k in eachindex(mixture)
            mixture[k] == 0 && (@test counts[k] == 0; continue)
            se = sqrt(mixture[k] * (1 - mixture[k]) / ndraws)
            @test abs(counts[k] / ndraws - mixture[k]) / se <= GM_Z
        end
        # The full prior's flags after a restricted growth.
        state = BART._gfr_tree(
            StableRNG(1), g.data,
            BART._tree_prior_unchecked(g.prior, nothing, [0.0, -Inf]), zeros(5), Float64[],
            1.0, 1.0, true, ws
        )
        full = BART._gfr_restate(
            state, g.data,
            BART._tree_prior_unchecked(g.prior, nothing, [0.0, -Inf]), g.prior
        )
        @test validate_state(full, g.data, g.prior)
        @test full.splittable == TreeState(full.tree, g.data, g.prior).splittable

        # Samplers and every model run with subsamples and leave valid states,
        # under a Dirichlet split prior too.
        Xs = hcat(
            collect(0.0:0.05:1.95), reverse(collect(0.0:0.05:1.95)),
            sin.(collect(1.0:40.0))
        )
        ys = sin.(3 .* Xs[:, 1])
        for kw in ((;), (; split_prior = DirichletSplitPrior()))
            sampler = BARTSampler(Xs, ys; ntrees = 6, seed = 33, kw...)
            grow_from_root!(sampler, 3; num_features_subsample = 1)
            @test validate_sampler(sampler)
            sample!(sampler, 5)
            @test validate_sampler(sampler)
        end
        @test_throws ArgumentError grow_from_root!(
            BARTSampler(Xs, ys; ntrees = 2, seed = 1), 1;
            num_features_subsample = 4
        )
        @test_throws ArgumentError grow_from_root!(
            BARTSampler(Xs, ys; ntrees = 2, seed = 1), 1;
            num_features_subsample = 0
        )
    end

    @testset "random effects: the exact chain with offsets after a warm start" begin
        # The trees of bart_random_effects see the response with the current
        # random effects removed (offsets). After grow-from-root sweeps with
        # offsets, the exact sweeps must reach the one-tree posterior of the
        # offset response.
        x4 = reshape([0.0, 1.0, 2.0, 3.0], 4, 1)
        y4 = [1.0, 2.6, 3.1, 5.0]
        sampler = BARTSampler(x4, y4; ntrees = 1, k = 1.0, sigest = 0.8, seed = 72)
        set_offset!(sampler, [0.4, -0.3, 0.5, -0.2])
        prior = sampler.prior
        support = TreeReference.Support(
            Matrix{Float64}(x4), deepcopy(sampler.data.cutpoints),
            prior.alpha, prior.beta, prior.max_depth, prior.min_leaf_n, ones(1)
        )
        reference = EnsembleReference.posterior(
            support, Float64.(sampler.target), 1, 0.25,
            sampler.model.nu, sampler.model.lambda, zeros(0, 1)
        )
        index = Dict(
            TreeReference.key(only(state)) => i for (i, state) in
                enumerate(Tuple(reference.trees[k] for k in s) for s in reference.states)
        )
        grow_from_root!(sampler, 10)
        @test validate_sampler(sampler)
        nbatches, length_batch = 60, 40_000
        batch_means = zeros(nbatches, length(reference.states))
        for batch in 1:nbatches, _ in 1:length_batch
            sample!(sampler, 1)
            batch_means[batch, index[tree_key(sampler.trees[1].tree)]] += 1
        end
        batch_means ./= length_batch
        estimate, mcse = m3_batch_summary(batch_means)
        worst = 0.0
        for j in eachindex(reference.probabilities)
            @test 0 < mcse[j] <= 0.01
            z = abs(estimate[j] - reference.probabilities[j]) / mcse[j]
            worst = max(worst, z)
            @test z <= GM_Z
        end
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  exact chain with offsets after grow-from-root: worst |z| = ",
            round(worst; digits = 2)
        )
    end

    @testset "Geweke: the basis sampler after grow-from-root sweeps" begin
        n = 6
        X = reshape(collect(0.0:(n - 1)), n, 1)
        cuts = [[1.5, 3.5]]
        W = reshape(collect(range(0.5, 1.5; length = n)), n, 1)
        y0 = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
        support = TreeReference.Support(
            Matrix{Float64}(X), [[1.5, 3.5]], 0.95, 2.0, 2, 1,
            ones(1)
        )
        leafprior = zeros(4)
        for (tree, q) in TreeReference.enumerate_trees(support)
            leafprior[gm_nleaves(tree)] += q
        end
        worst_ok = 0.0
        for gfr_in_loop in (false, true)
            s = BasisSampler(X, y0, W; ntrees = 2, cutpoints = cuts, max_depth = 2, seed = 41)
            rng = StableRNG(42)
            nu, lambda = s.model.nu, s.model.lambda
            tau2 = s.leaf_covariance[1, 1]
            a, b = nu / 2, nu * lambda / 2
            exact = vcat(leafprior, [a / b, a * (a + 1) / b^2, 0.0, tau2])
            # Fresh data from the likelihood: the residual is the noise.
            regenerate!() = (s.residual .= sqrt(s.sigma2) .* randn(rng, n); nothing)
            grow_from_root!(s, 10)
            regenerate!()
            workspace = BART._GFRKernelWorkspace(s.data, 2)
            function step!()
                gfr_in_loop ? BART._basis_gfr_sweep!(s, workspace, nothing) : sample!(s, 1)
                regenerate!()
                state = s.trees[1]
                leaf = BART.leaf_node(state.tree, s.data.bins, 1)
                beta = s.coefficients[1][1, leaf]
                nleaves = state.tree.nleaves
                return vcat(
                    [Float64(nleaves == j) for j in 1:4],
                    [1 / s.sigma2, 1 / s.sigma2^2, beta, beta^2]
                )
            end
            for _ in 1:2_000
                step!()
            end
            batches, len = 40, 5_000
            means = zeros(batches, length(exact))
            for bch in 1:batches, _ in 1:len
                means[bch, :] .+= step!() ./ len
            end
            estimate, mcse = m3_batch_summary(means)
            z = abs.(estimate .- exact) ./ max.(mcse, 1.0e-12)
            informative = [exact[j] > 1.0e-3 || j > 4 for j in eachindex(exact)]
            worst = maximum(z[informative])
            if gfr_in_loop
                get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
                    println(
                    "  Geweke negative control (grow-from-root in the loop): worst |z| = ",
                    round(worst; digits = 2)
                )
                @test worst > GM_Z
            else
                worst_ok = worst
                @test worst < GM_Z
                @test all(mcse .<= 0.05 .* max.(1.0, abs.(exact)))
                @test all(estimate[.!informative] .< 5.0e-3)
                @test all(
                    BART.validate_state(t, s.data, s.prior)
                        for t in s.trees
                )
            end
        end
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  Geweke basis sampler after grow-from-root: worst |z| = ",
            round(worst_ok; digits = 2)
        )
    end

    @testset "fits: mirrors, determinism, format 5 and refusals" begin
        X = hcat(
            collect(0.005:0.01:0.995), reverse(collect(0.005:0.01:0.995)),
            cos.(collect(1.0:100.0))
        )
        y = sin.(6 .* X[:, 1]) .+ 0.1 .* cos.(97 .* (1:100))
        z = repeat([0.0, 1.0], 50)
        g = repeat(1:4, 25)
        w = repeat([-1.0, 1.0], 50)
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        roundtrip(f) = BART._fit_from_document(BART._fit_document(f))

        # bart_basis is its sampler warmed up and then sampled.
        fit = bart_basis(
            X, y .* w, w; ntrees = 4, nsave = 3, nburn = 2, ngfr = 3,
            num_features_subsample = 2, seed = 51
        )
        @test fit.ngfr == 3 && fit.num_features_subsample == 2
        streams, _ = BART._chain_streams(51, nothing, 1)
        s = BasisSampler(X, y .* w, w; ntrees = 4, rng = streams[1])
        grow_from_root!(s, 3; num_features_subsample = 2)
        @test s.nsweeps == 3
        sample!(s, 2)
        sigmas = Float64[]
        for _ in 1:3
            sample!(s, 1)
            push!(sigmas, sqrt(s.sigma2) * Float64(s.data.transform.scale))
        end
        @test vec(fit.sigma) == sigmas
        @test same(roundtrip(fit), fit)
        # ngfr = 0 draws nothing: the run without warm start.
        cold = bart_basis(X, y .* w, w; ntrees = 4, nsave = 3, nburn = 2, seed = 51)
        @test cold.ngfr == 0 && cold.num_features_subsample === nothing
        @test same(
            cold, bart_basis(
                X, y .* w, w; ntrees = 4, nsave = 3, nburn = 2, ngfr = 0,
                seed = 51
            )
        )
        @test same(
            bart_basis(
                X, y .* w, hcat(ones(100), w); ntrees = 4, nsave = 3, nburn = 2,
                ngfr = 2, nchains = 2, seed = 52
            ),
            bart_basis(
                X, y .* w, hcat(ones(100), w); ntrees = 4, nsave = 3, nburn = 2,
                ngfr = 2, nchains = 2, seed = 52
            )
        )

        # bcf: the two blocks with grow-from-root sweeps, written out.
        fit = bcf(
            X, z, y .+ z; propensity = fill(0.5, 100), ntrees_mu = 4, ntrees_tau = 2,
            nsave = 3, nburn = 2, ngfr = 2, num_features_subsample_mu = 2,
            num_features_subsample_tau = 1, seed = 53
        )
        @test fit.ngfr == 2 && fit.num_features_subsample_mu == 2 &&
            fit.num_features_subsample_tau == 1
        @test same(roundtrip(fit), fit)
        @test same(
            fit, bcf(
                X, z, y .+ z; propensity = fill(0.5, 100), ntrees_mu = 4,
                ntrees_tau = 2, nsave = 3, nburn = 2, ngfr = 2, num_features_subsample_mu = 2,
                num_features_subsample_tau = 1, seed = 53
            )
        )
        @test_throws BART.NotImplementedError bcf(
            X, z, y; propensity = nothing, ntrees_mu = 2,
            ntrees_tau = 2, nsave = 2, nburn = 0, ngfr = 1, sample_leaf_scale_mu = true, seed = 1
        )
        @test_throws BART.NotImplementedError bcf(
            X, z, y; propensity = nothing, ntrees_mu = 2,
            ntrees_tau = 2, nsave = 2, nburn = 0, ngfr = 1, sample_leaf_scale_tau = true, seed = 1
        )
        @test_throws ArgumentError bcf(
            X, z, y; propensity = nothing, ntrees_mu = 2,
            ntrees_tau = 2, nsave = 2, nburn = 0, num_features_subsample_tau = 1, seed = 1
        )
        @test_throws ArgumentError bcf(
            X, z, y; propensity = nothing, ntrees_mu = 2,
            ntrees_tau = 2, nsave = 2, nburn = 0, ngfr = 1, num_features_subsample_mu = 4,
            seed = 1
        )
        # With the propensity the prognostic forest has four predictors.
        @test bcf(
            X, z, y; propensity = fill(0.5, 100), ntrees_mu = 2, ntrees_tau = 2, nsave = 2,
            nburn = 0, ngfr = 1, num_features_subsample_mu = 4, seed = 1
        ).ngfr == 1

        # bart_random_effects: written out.
        fit = bart_random_effects(
            X, y .+ g, g; ntrees = 3, nsave = 3, nburn = 2, ngfr = 2,
            num_features_subsample = 1, seed = 54
        )
        @test fit.ngfr == 2 && fit.num_features_subsample == 1
        # The hand-built state takes the scale move of the working parameter
        # (`:composed`, design note specs/rfx-scale-move), so this is also a
        # bit-for-bit test of that move inside the package's fit.
        streams, _ = BART._chain_streams(54, nothing, 1)
        sampler = BARTSampler(X, y .+ g; ntrees = 3, rng = streams[1])
        st = BART._RandomEffectsState(
            g, ones(100, 1), 4; working_variance = 1.0,
            shape = 1.0, scale = 1.0, precision = copy(sampler.workspace.weights),
            scale_move = :composed
        )
        scale = Float64(sampler.data.transform.scale)
        effects_t = zeros(100)
        partial = zeros(100)
        workspace = BART._GFRWorkspace(sampler.data)
        function rfx_sweep!(gfr)
            gfr ? BART._gfr_sweep!(sampler, workspace, 1) : sample!(sampler, 1)
            partial .= sampler.residual .+ effects_t
            BART._rfx_update!(sampler.rng, st, partial, Float64(sampler.sigma2))
            BART._rfx_effects!(effects_t, st)
            # The level translation along the all-ones column (design note
            # specs/rfx-level-ridge-and-detection), the package's own move.
            BART._rfx_level_translate!(
                sampler, st, effects_t, partial,
                BART._RfxRidge(ones(1, 1), ones(1, 1))
            )
            set_offset!(sampler, effects_t .* scale)
        end
        foreach(_ -> rfx_sweep!(true), 1:2)
        foreach(_ -> rfx_sweep!(false), 1:2)
        sigmas = Float64[]
        for _ in 1:3
            rfx_sweep!(false)
            push!(sigmas, sqrt(Float64(sampler.sigma2)) * scale)
        end
        @test vec(fit.sigma) == sigmas
        @test same(roundtrip(fit), fit)
        @test_throws BART.NotImplementedError bart_random_effects(
            X, y, g; ntrees = 2, nsave = 2,
            nburn = 0, ngfr = 1, constraint_policy = :globally_conditioned_prior, seed = 1
        )
        @test_throws ArgumentError bart_random_effects(
            X, y, g; ntrees = 2, nsave = 2,
            nburn = 0, num_features_subsample = 1, seed = 1
        )

        # bart_heteroskedastic and bart_cloglog: determinism, the record and
        # valid ensembles.
        fit = bart_heteroskedastic(
            X, y; ntrees = 4, ntrees_variance = 3, nsave = 3, nburn = 2,
            ngfr = 2, num_features_subsample = 2, variance_num_features_subsample = 1,
            seed = 55
        )
        @test fit.ngfr == 2 && fit.num_features_subsample == 2 &&
            fit.variance_num_features_subsample == 1
        @test same(
            fit, bart_heteroskedastic(
                X, y; ntrees = 4, ntrees_variance = 3, nsave = 3,
                nburn = 2, ngfr = 2, num_features_subsample = 2,
                variance_num_features_subsample = 1, seed = 55
            )
        )
        @test same(roundtrip(fit), fit)
        @test_throws ArgumentError bart_heteroskedastic(
            X, y; ntrees = 2, nsave = 2, nburn = 0,
            variance_num_features_subsample = 1, seed = 1
        )
        @test_throws BART.NotImplementedError bart_heteroskedastic(
            X, y; ntrees = 2, nsave = 2,
            nburn = 0, ngfr = 1, constraint_policy = :globally_conditioned_prior, seed = 1
        )
        labels = Int.(y .> 0) .+ Int.(y .> 0.5)
        fit = bart_cloglog(
            X, labels; ntrees = 4, nsave = 3, nburn = 2, ngfr = 2,
            num_features_subsample = 2, seed = 56
        )
        @test fit.ngfr == 2 && fit.num_features_subsample == 2
        @test same(
            fit, bart_cloglog(
                X, labels; ntrees = 4, nsave = 3, nburn = 2, ngfr = 2,
                num_features_subsample = 2, seed = 56
            )
        )
        @test same(roundtrip(fit), fit)
        @test_throws ArgumentError bart_cloglog(
            X, labels; ntrees = 2, nsave = 2, nburn = 0,
            num_features_subsample = 1, seed = 1
        )
        @test_throws ArgumentError bart_cloglog(
            X, labels; ntrees = 2, nsave = 2, nburn = 0,
            ngfr = -1, seed = 1
        )

        # The basis sampler: refusals and valid states.
        s = BasisSampler(X, y .* w, w; ntrees = 3, seed = 57)
        grow_from_root!(s, 2; num_features_subsample = 1)
        @test all(validate_state(t, s.data, s.prior) for t in s.trees)
        @test all(t.splittable == TreeState(t.tree, s.data, s.prior).splittable for t in s.trees)
        @test_throws BART.NotImplementedError grow_from_root!(
            BasisSampler(
                X, y .* w, w;
                ntrees = 2, seed = 1, sample_leaf_scale = true
            ), 1
        )
        @test_throws BART.NotImplementedError bart_basis(
            X, y .* w, w; ntrees = 2, nsave = 2,
            nburn = 0, ngfr = 1, sample_leaf_scale = true, seed = 1
        )
        @test_throws ArgumentError bart_basis(
            X, y .* w, w; ntrees = 2, nsave = 2, nburn = 0,
            num_features_subsample = 1, seed = 1
        )
        @test_throws ArgumentError grow_from_root!(s, -1)

        # Fit format 5: a record of version 4 has none of the new fields and
        # loads as a fit without grow-from-root sweeps; one that holds them is
        # damaged.
        cold = bart_cloglog(X, labels; ntrees = 2, nsave = 2, nburn = 1, seed = 58)
        document = BART._fit_document(cold)
        @test document["version"] == BART._FIT_FORMAT_VERSION
        old = deepcopy(document)
        old["version"] = 4
        @test occursin(
            "older than version 5 has the field",
            sprint(
                showerror, try
                    BART._fit_from_document(deepcopy(old))
                catch err
                    err
                end
            )
        )
        BART._strip_added_fields!(old["fit"], 4)
        @test !haskey(old["fit"]["fields"], "ngfr")
        @test same(BART._fit_from_document(old), cold)
    end

    @testset "bart(...; num_features_subsample)" begin
        X = hcat(collect(0.0:0.05:1.95), reverse(collect(0.0:0.05:1.95)), sin.(1.0:40.0))
        y = sin.(3 .* X[:, 1])
        run(; kw...) = bart(X, y; ntrees = 6, nburn = 3, nsave = 4, seed = 61, kw...)
        warm = run(; ngfr = 3, num_features_subsample = 2, nchains = 2)
        @test warm.transition.num_features_subsample == 2
        @test warm.transition_fingerprint == transition_fingerprint(warm.transition)
        canonical = JSON.parse(BART._canonical_string(warm.transition))
        @test canonical["format"] == "bart-transition/5"
        @test canonical["num_features_subsample"] == 2
        @test warm == run(; ngfr = 3, num_features_subsample = 2, nchains = 2)
        @test warm.transition_fingerprint != run(; ngfr = 3, nchains = 2).transition_fingerprint
        # Each chain is the sampler warmed up with the subsample.
        for chain in 1:2
            sampler = BARTSampler(X, y; ntrees = 6, seed = 61, chain = chain)
            grow_from_root!(sampler, 3; num_features_subsample = 2)
            sample!(sampler, 3)
            sigmas = Float64[]
            for _ in 1:4
                sample!(sampler, 1)
                push!(sigmas, sigma_to_original(sampler.data.transform, sqrt(sampler.sigma2)))
            end
            @test sigma(warm)[:, chain] ≈ sigmas
        end
        # Kept grow-from-root draws use the subsample too.
        kept = run(; ngfr = 3, num_features_subsample = 2, keep_gfr = true)
        @test kept.transition == run(; ngfr = 3, num_features_subsample = 2).transition
        @test sigma(kept) == sigma(run(; ngfr = 3, num_features_subsample = 2))
        # Without it the run and its format are those of before.
        plain = run(; ngfr = 3)
        @test plain.transition.num_features_subsample === nothing
        @test JSON.parse(BART._canonical_string(plain.transition))["format"] ==
            "bart-transition/2"
        @test BART._fit_from_document(BART._fit_document(warm)) == warm
        @test_throws ArgumentError run(; num_features_subsample = 2)
        @test_throws ArgumentError run(; ngfr = 1, num_features_subsample = 4)
        @test_throws ArgumentError run(; ngfr = 1, num_features_subsample = 0)
        @test_throws ArgumentError TransitionConfig(;
            seed = 1, initial_sigma2 = 1.0,
            num_features_subsample = 2
        )
        # A record of version 4 loads with no subsample (and, gap 12, no
        # final chain states).
        document = BART._fit_document(plain)
        old = deepcopy(document)
        old["version"] = 4
        BART._strip_added_fields!(old["fit"], 4)
        @test BART._fit_from_document(old) == BART._without_final_state(plain)
    end
end
