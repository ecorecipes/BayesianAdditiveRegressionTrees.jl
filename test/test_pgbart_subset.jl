# Backlog gap 10, item 3: subset split rules for categorical predictors in
# particle Gibbs (src/pgbart_subset.jl). Uses FlexReference
# (test/flex_reference.jl, an enumeration of the rule prior written without
# the package) and m3_batch_summary (test/sampler_test_support.jl).
#
# Checks, in the order of CLAUDE.md:
#
# - the chain against exact posteriors by complete enumeration of the tree
#   supports of the subset rule prior: one tree with uniform subset rules
#   (the CSMC kernel alone, with values proposed from the prior and from the
#   local Gaussian), numeric and categorical predictors together, a network
#   predictor, nested predictors, and two trees; the leaf values are
#   integrated analytically in the reference (Gaussian likelihood with a
#   fixed noise variance, N(0, tau^2) leaves);
# - the state's bookkeeping (each tree's values at the rows, their sum, the
#   likelihood) and seeded reproducibility, with chains on threads;
# - the fit: prediction, the shared verbs, submodel importance's closed forms,
#   fit format 7 and its upgrade, and every refusal.
#
# Method as in test_pgbart.jl: batch means over PGS_BATCHES batches; a
# comparison passes within PGS_Z = 5 Monte Carlo standard errors, and every
# standard error has its own bound. Seeds are fixed and were not selected.

using Random: Xoshiro
using LinearAlgebra: I, Diagonal, Symmetric, cholesky, diag

const PGS_BATCHES = 50
const PGS_BATCH_LENGTH = 2_000
const PGS_Z = 5.0
# First-tree structures (and numbers of leaves) with at least this exact
# probability are compared one by one, and the rest pooled when their total
# is at least this much; a total below it is not compared (a batch rarely
# visits it, so its standard error is not reliable).
const PGS_TRACK = 0.002

const PGSR = FlexReference

function pgs_graph(K, edges)
    G = falses(K, K)
    for (a, b) in edges
        G[a + 1, b + 1] = G[b + 1, a + 1] = true
    end
    return Matrix(G)
end

# The package's rule prior for a reference setting (as test_flex.jl does).
function pgs_prior_of(S::PGSR.Setting)
    p = length(S.kinds)
    cut = [S.kinds[j] === :numeric ? collect(1.0:S.ncut[j]) : Float64[] for j in 1:p]
    lev = [S.kinds[j] === :categorical ? string.(0:(S.K[j] - 1)) : String[] for j in 1:p]
    adj = Union{Nothing, BitMatrix}[
        S.adj[j] === nothing ? nothing : BitMatrix(S.adj[j])
            for j in 1:p
    ]
    layout = BART._FlexLayout(
        ["x$j" for j in 1:p], copy(S.kinds), cut, lev,
        [String[] for _ in 1:p], fill(-1, p), adj, copy(S.nest)
    )
    return BART._FlexRulePrior(
        layout, S.vars; alpha = S.alpha, beta = S.beta,
        graph_cut = S.cut, nest_v = S.nest_v, nest_option = S.option, nest_c = S.nest_c
    )
end

# The exact posterior of `m` trees from the subset rule prior of `S`, leaves
# N(0, tau^2), noise variance `v` fixed: the probability of each joint state,
# and the posterior mean and second moment of f = sum of the trees at the
# probes `Xq` (codes), each state's leaves integrated analytically.
function pgs_exact(S, m::Int, codes, y, v, tau, Xq)
    support = PGSR.all_trees(S)
    trees = first.(support)
    logprior = log.(last.(support))
    D1 = [PGSR.design(t, codes) for t in trees]
    Q1 = [PGSR.design(t, Xq) for t in trees]
    states = vec(collect(Iterators.product(ntuple(_ -> 1:length(trees), m)...)))
    n, nq = length(y), size(Xq, 1)
    logw = zeros(length(states))
    means = zeros(length(states), nq)
    seconds = zeros(length(states), nq)
    for (k, state) in enumerate(states)
        D = reduce(hcat, [D1[i] for i in state])
        Q = reduce(hcat, [Q1[i] for i in state])
        C = Symmetric(v * Matrix(I, n, n) + tau^2 * D * D')
        F = cholesky(C)
        logw[k] = sum(logprior[i] for i in state) + PGSR.lognormal(y, zeros(n), Matrix(C))
        post_mean = tau^2 * (D' * (F \ y))
        post_cov = tau^2 * I - tau^4 * (D' * (F \ D))
        f = Q * post_mean
        means[k, :] = f
        seconds[k, :] = diag(Q * post_cov * Q') .+ f .^ 2
    end
    w = exp.(logw .- maximum(logw))
    w ./= sum(w)
    return (
        trees = trees, keys = PGSR.key.(trees), states = states, probabilities = w,
        probe_mean = vec(w' * means), probe_second = vec(w' * seconds),
    )
end

pgs_count_leaves(t) = t === nothing ? 1 : pgs_count_leaves(t[5]) + pgs_count_leaves(t[6])

# Targets: the tracked first-tree structures and the rest pooled, the tracked
# numbers of leaves of all the trees and the rest pooled, and f, f^2 at the
# probes.
function pgs_targets(reference, m::Int)
    leaves = pgs_count_leaves.(reference.trees)
    first_tree = zeros(length(reference.trees))
    maxleaves = m * maximum(leaves)
    leaf_total = zeros(maxleaves)
    for (state, p) in zip(reference.states, reference.probabilities)
        first_tree[state[1]] += p
        leaf_total[sum(leaves[i] for i in state)] += p
    end
    tracked = findall(>=(PGS_TRACK), first_tree)
    counts = findall(>=(PGS_TRACK), leaf_total)
    other_tree = 1 - sum(first_tree[tracked])
    other_count = 1 - sum(leaf_total[counts])
    pool_tree = other_tree >= PGS_TRACK
    pool_count = other_count >= PGS_TRACK
    target = vcat(
        first_tree[tracked], pool_tree ? [other_tree] : Float64[],
        leaf_total[counts], pool_count ? [other_count] : Float64[], reference.probe_mean,
        reference.probe_second
    )
    nprob = length(tracked) + length(counts) + pool_tree + pool_count
    return (
        target = target, nprob = nprob, tracked = reference.keys[tracked],
        counts = counts, pool_tree = pool_tree, pool_count = pool_count,
    )
end

# Batch means of the same functionals along a chain of the subset sampler.
function pgs_chain(
        s, targets, Xq; burn = 500, batches = PGS_BATCHES,
        length = PGS_BATCH_LENGTH
    )
    # Column of each tracked structure and number of leaves, of the pooled
    # rest (0: not compared).
    ntracked = Base.length(targets.tracked)
    index = Dict(key => i for (i, key) in enumerate(targets.tracked))
    other_tree = targets.pool_tree ? ntracked + 1 : 0
    offset = ntracked + targets.pool_tree
    count_index = Dict(L => offset + i for (i, L) in enumerate(targets.counts))
    other_count = targets.pool_count ? offset + Base.length(targets.counts) + 1 : 0
    nq = size(Xq, 1)
    numeric = s.ensemble.prior.numeric
    columns = targets.nprob + 2nq
    BART._pg_advance!(s, burn)
    bm = zeros(batches, columns)
    for b in 1:batches, _ in 1:length
        BART._pg_advance!(s, 1)
        column = get(index, BART._flex_key(s.trees[1]), other_tree)
        column > 0 && (bm[b, column] += 1)
        column = get(count_index, sum(BART._flex_nleaves, s.trees), other_count)
        column > 0 && (bm[b, column] += 1)
        for q in 1:nq
            f = 0.0
            for tree in s.trees
                f += tree.value[BART._flex_leaf(tree, Xq, q, numeric)]
            end
            bm[b, targets.nprob + q] += f
            bm[b, targets.nprob + nq + q] += f^2
        end
    end
    bm ./= length
    return bm
end

function pgs_compare(bm, targets)
    estimate, mcse = m3_batch_summary(bm)
    worst_z = 0.0
    worst_se = 0.0
    for c in eachindex(targets.target)
        t = targets.target[c]
        (t == 0 && estimate[c] == 0) && continue
        bound = c <= targets.nprob ? 0.01 : 0.02 * max(1, abs(t))
        worst_z = max(worst_z, abs(estimate[c] - t) / mcse[c])
        worst_se = max(worst_se, mcse[c] / bound)
    end
    if get(ENV, "BART_TEST_PROGRESS", "false") == "true"
        println(
            stderr, "  particle Gibbs, subset rules: worst |z| ", round(worst_z; digits = 2),
            ", worst se / bound ", round(worst_se; digits = 2)
        )
    end
    return (worst_z = worst_z, worst_se = worst_se)
end

pgs_message(f) = try
    f()
    ""
catch err
    sprint(showerror, err)
end

@testset "particle Gibbs with subset split rules (gap 10)" begin
    # The noise variance is large enough for the chain to move between the
    # trees that represent one partition: with v = 0.3 the trees whose first
    # split isolates a single level of uniform K = 4 were never visited in
    # 100,000 sweeps (their intermediate particles explain little of the
    # response and are resampled away), although their exact probability is
    # 0.025 each. That is slow mixing of particle Gibbs with 10 particles,
    # not a wrong target; with v = 1 every functional mixes.
    tau = 0.7
    v = 1.0
    codes4 = collect(Int32[0 0 0 1 1 1 2 2 2 3 3 3]')
    y4 = [1.0, 1.3, 0.8, 1.1, 0.9, 1.2, -1, -0.7, -1.2, 0.1, 0.3, -0.1]
    cases = [
        (
            "uniform K=4, CSMC alone, prior proposal", PGSR.Setting(
                kinds = [:categorical],
                K = [4]
            ), 1, codes4, y4, (leaf_refresh = :none, leaf_proposal = :prior),
            2026120101,
        ),
        (
            "uniform K=4, CSMC alone, local Gaussian proposal",
            PGSR.Setting(kinds = [:categorical], K = [4]), 1, codes4, y4,
            (leaf_refresh = :none, leaf_proposal = :local_gaussian), 2026120102,
        ),
        (
            "numeric and categorical, elliptical slice refresh",
            PGSR.Setting(
                kinds = [:numeric, :categorical], ncut = [2, 0], K = [0, 3],
                alpha = 0.9, beta = 1.0
            ),
            1, Int32[0 0; 1 0; 2 0; 0 1; 1 1; 2 1; 0 2; 1 2; 2 2; 2 2],
            [0.0, 0.2, 1.0, 0.1, 0.3, 1.2, -1.0, -0.8, 0.5, 0.4], NamedTuple(), 2026120103,
        ),
        (
            "network path, uniform edge", PGSR.Setting(
                kinds = [:categorical], K = [4],
                adj = Any[pgs_graph(4, [(0, 1), (1, 2), (2, 3)])]
            ), 1, codes4,
            [1.0, 1.3, 0.8, -1.1, -0.9, -1.2, 1, 0.7, 1.2, 0.1, 0.3, -0.1], NamedTuple(),
            2026120104,
        ),
        (
            "nested, option 1, nest_c", PGSR.Setting(
                kinds = [:categorical, :categorical],
                K = [4, 2], nest = [(1, 2, [0, 0, 1, 1])], nest_v = true, option = 1,
                nest_c = true, alpha = 0.8, beta = 1.0
            ), 1,
            Int32[0 0; 1 0; 2 1; 3 1; 0 0; 1 0; 2 1; 3 1],
            [1.0, 0.0, -1.0, -1.2, 1.1, 0.1, -0.9, -1.0], NamedTuple(), 2026120105,
        ),
        (
            "two trees, uniform K=3", PGSR.Setting(
                kinds = [:categorical], K = [3],
                alpha = 0.9, beta = 1.0
            ), 2, collect(Int32[0 0 0 0 1 1 1 1 2 2 2 2]'),
            [1.0, 1.2, 0.9, 1.1, -0.5, -0.4, -0.6, -0.5, 0.3, 0.1, 0.2, 0.4], NamedTuple(),
            2026120106,
        ),
    ]
    @testset "exact posterior: $name" for (name, S, m, codes, y, options, seed) in cases
        Xq = unique(codes; dims = 1)
        reference = pgs_exact(S, m, codes, y, v, tau, Xq)
        @test sum(reference.probabilities) ≈ 1
        targets = pgs_targets(reference, m)
        ens = BART._PGSubsetEnsemble(pgs_prior_of(S), codes, m, tau)
        s = BART._pgs_sampler(ens, mu -> -sum(abs2, y .- mu) / (2v); seed = seed, options...)
        result = pgs_compare(pgs_chain(s, targets, Xq), targets)
        @test result.worst_z <= PGS_Z
        @test result.worst_se <= 1
    end

    @testset "negative control: a leaf scale other than the reference's" begin
        # The same comparison fails for a chain whose leaf prior is not the
        # one the reference integrates (leaf_sd = tau / 2), so passing it is
        # informative.
        S = PGSR.Setting(kinds = [:categorical], K = [4])
        Xq = unique(codes4; dims = 1)
        targets = pgs_targets(pgs_exact(S, 1, codes4, y4, v, tau, Xq), 1)
        ens = BART._PGSubsetEnsemble(pgs_prior_of(S), codes4, 1, tau / 2)
        s = BART._pgs_sampler(ens, mu -> -sum(abs2, y4 .- mu) / (2v); seed = 2026120107)
        result = pgs_compare(pgs_chain(s, targets, Xq), targets)
        @test result.worst_z > 2 * PGS_Z
        @test result.worst_se <= 1
    end

    # A small problem with a table: a categorical and a numeric predictor.
    n = 48
    groups = ["a", "b", "c", "d"][1 .+ (0:(n - 1)) .% 4]
    x = collect(range(0, 1; length = n))
    X = (g = groups, x = x)
    y = [g in ("a", "c") ? 1.0 : -1.0 for g in groups] .+ 0.5 .* x .+ 0.1 .* sin.(1:n)
    ll(mu) = -sum(abs2, y .- mu) / 0.08

    @testset "the sampler's state" begin
        ens, options = BART._pgs_ensemble(X; leaf_sd = 0.4, ntrees = 4)
        s = BART._pgs_sampler(ens, ll; seed = 7, options...)
        BART._pg_advance!(s, 30)
        @test s.nsteps == 30 && s.nupdates == 120
        numeric = ens.prior.numeric
        for (j, tree) in enumerate(s.trees)
            @test all(
                s.fits[i, j] == tree.value[BART._flex_leaf(tree, ens.codes, i, numeric)]
                    for i in 1:n
            )
            @test isempty(tree.free)
        end
        @test s.mu ≈ vec(sum(s.fits; dims = 2))
        @test s.loglik_value ≈ ll(s.mu)
        # A seed reproduces the chain; batch runs the cursor cyclically.
        t = BART._pgs_sampler(ens, ll; seed = 7, options...)
        BART._pg_advance!(t, 30)
        @test t.mu == s.mu
        b = BART._pgs_sampler(ens, ll; seed = 1, batch = 3)
        BART._pg_advance!(b, 1)
        @test b.cursor == 4 && b.nupdates == 3
    end

    @testset "fit, prediction and threads" begin
        fit = bart_particle_gibbs(
            X, ll; leaf_sd = 0.4, ntrees = 6, nburn = 30, nsave = 20,
            nchains = 2, seed = 11
        )
        @test fit isa ParticleGibbsFit{Float64, UInt8}
        @test BART._pg_is_subset(fit) && isempty(fit.forests)
        @test length(fit.subset_forests) == 40 && size(fit.draws) == (n, 40)
        @test sprint(show, fit) ==
            "ParticleGibbsFit(20 draws x 2 chains, 6 trees, subset rules, 10 particles, Float64)"
        D = predict(fit, X; draws = true)
        @test size(D) == (20, 2, n)
        @test all(D[d, c, :] == fit.draws[:, (c - 1) * 20 + d] for d in 1:20, c in 1:2)
        @test predict(fit, X) ≈ fitted(fit)
        ci = credible_interval(fit, X)
        @test all(ci.lower .<= ci.upper)
        # Chains on threads: the same draws as each chain run alone from its
        # stream (chain c uses a generator from the seed and c only).
        for c in 1:2
            ens, options = BART._pgs_ensemble(X; leaf_sd = 0.4, ntrees = 6)
            s = BART._pgs_sampler(ens, ll; rng = BART._chain_rng(UInt64(11), c), options...)
            BART._pg_advance!(s, 30)
            for d in 1:20
                BART._pg_advance!(s, 1)
                @test s.mu == fit.draws[:, (c - 1) * 20 + d]
            end
        end
        again = bart_particle_gibbs(
            X, ll; leaf_sd = 0.4, ntrees = 6, nburn = 30,
            nsave = 20, nchains = 2, seed = 11
        )
        @test again.draws == fit.draws
        # The same for the adapted split proposal of a cutpoint fit. (Each
        # chain's weights were one variable shared by the chains' tasks before
        # this change; the window of that race is too short for this check to
        # have caught it, so it checks the result, not the fix.)
        Xn = hcat(x, cos.(1:n))
        adapted = bart_particle_gibbs(
            Xn, ll; leaf_sd = 0.4, ntrees = 4, nburn = 10,
            nsave = 2, nchains = 2, adapt_split_variables = true, seed = 13
        )
        for c in 1:2
            s = BART._particle_gibbs_sampler(
                Xn, ll; leaf_sd = 0.4, ntrees = 4,
                adapt_split_variables = true, rng = BART._chain_rng(UInt64(13), c)
            )
            sample!(s, 10)
            @test adapted.split_proposal[:, c] == 1 .+ s.rule_counts
        end
        # The fit learns the grouping.
        f = predict(fit, (g = ["a", "b", "c", "d"], x = [0.5, 0.5, 0.5, 0.5]))
        @test f[1] > f[2] && f[3] > f[4]
        # A matrix with a column declared categorical codes it as a table
        # column with the same level order does.
        codes = [findfirst(==(g), ["a", "b", "c", "d"]) for g in groups]
        Xm = hcat(Float64.(codes), x)
        fm = bart_particle_gibbs(
            Xm, ll; categorical = ["x1"], leaf_sd = 0.4, ntrees = 6,
            nburn = 30, nsave = 20, seed = 12
        )
        ft = bart_particle_gibbs(
            (x1 = groups, x2 = x), ll; leaf_sd = 0.4, ntrees = 6,
            nburn = 30, nsave = 20, seed = 12
        )
        @test fm.draws == ft.draws
        @test fm.ensemble.prior.layout.kind == [:categorical, :numeric]
        # The burn-in batch and both leaf options.
        fb = bart_particle_gibbs(
            X, ll; leaf_sd = 0.4, ntrees = 4, nburn = 3, nsave = 2,
            batch = (4, 1), leaf_refresh = :none, leaf_proposal = :prior, seed = 3
        )
        @test fb.batch == 1 && fb.tuning_batch == 4 && fb.leaf_refresh === :none
        # An unseen level is an error.
        @test_throws ArgumentError predict(fit, (g = ["e"], x = [0.5]))
    end

    @testset "shared verbs and submodel importance" begin
        fit = bart_particle_gibbs(
            X, ll; leaf_sd = 0.4, ntrees = 6, nburn = 50, nsave = 30,
            nchains = 2, seed = 21
        )
        counts = varcount(fit)
        @test size(counts) == (30, 2, 2)
        for c in 1:2, d in 1:30
            forest = fit.subset_forests[(c - 1) * 30 + d]
            @test sum(counts[d, c, :]) ==
                sum(BART._flex_nleaves(tree) - 1 for tree in forest)
        end
        inclusion = variable_inclusion(fit)
        @test inclusion.names == ["g", "x"] && inclusion.counts == counts
        @test variable_inclusion(fit; by = :column).counts == counts
        @test_throws ArgumentError variable_inclusion(fit; by = :row)
        @test acceptance_rates(fit).overall ≈ 1 - fit.kept_fraction
        diagnostics = convergence_diagnostics(fit)
        @test diagnostics.parameters == ["mean_f"]
        pd = partial_dependence(fit, "g"; X = X)
        @test pd.grid == ["a", "b", "c", "d"] && size(pd.draws) == (30, 2, 4)
        # The partial dependence at a level is the mean over the rows of the
        # predictions with the level set.
        Xa = (g = fill("a", n), x = x)
        @test pd.mean[1] ≈ sum(predict(fit, Xa)) / n
        @test_throws ArgumentError partial_dependence(fit, "g")    # no training rows kept
        # Submodel predictions: all predictors give the forest, none the mean
        # of each tree over the training rows (leaves weighed by their rows;
        # a split no row reaches weighs its children equally).
        codes = fit.ensemble.codes
        numeric = fit.ensemble.prior.numeric
        forest = fit.subset_forests[7]
        c = [BART._submodel_node_counts(t, codes, numeric) for t in forest]
        out = zeros(n)
        BART._submodel_predict!(out, forest, c, codes, trues(2), numeric)
        @test out ≈ fit.draws[:, 7] atol = 1.0e-12
        BART._submodel_predict!(out, forest, c, codes, falses(2), numeric)
        means = sum(
            sum(t.value[BART._flex_leaf(t, codes, i, numeric)] for i in 1:n) / n
                for t in forest
        )
        @test all(o -> isapprox(o, means; atol = 1.0e-12), out)
        vi = submodel_importance(fit)
        @test vi.names == ["g", "x"] && vi.ranking[1] == 1
        @test size(vi.r2) == (50, 2) && vi.r2_mean[2] > 0.5
        @test submodel_importance(fit; X = X).r2 == vi.r2
        @test submodel_importance(fit; method = :backward).ranking[1] == 1
    end

    @testset "fit format 7" begin
        fit = bart_particle_gibbs(
            X, ll; leaf_sd = 0.4, ntrees = 3, nburn = 5, nsave = 4,
            seed = 31
        )
        @test BART._FIT_FORMAT_VERSION == 16
        @test BART._FIT_FORMAT_VERSIONS_READ == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
        @test BART._FIELDS_ADDED[7 - 3] == (7 => BART._FIELDS_ADDED_V7)
        @test Dict(t => first.(l) for (t, l) in BART._FIELDS_ADDED_V7) ==
            Dict("ParticleGibbsFit" => ["subset_forests"])
        document = BART._fit_document(fit)
        @test document["version"] == BART._FIT_FORMAT_VERSION
        loaded = BART._fit_from_document(deepcopy(document))
        @test predict(loaded, X; draws = true) == predict(fit, X; draws = true)
        @test loaded.draws == fit.draws && BART._pg_is_subset(loaded)
        for format in (:binary, :json)
            io = IOBuffer()
            save_fit(io, fit; format = format)
            seekstart(io)
            again = load_fit(io)
            @test predict(again, X; draws = true) == predict(fit, X; draws = true)
            @test varcount(again) == varcount(fit)
        end
        # A record older than version 7 cannot hold subset rules.
        old = deepcopy(document)
        old["version"] = 6
        @test occursin(
            "older than version 7 has the field",
            pgs_message(() -> BART._fit_from_document(deepcopy(old)))
        )
        BART._strip_added_fields!(old["fit"], 6)
        @test occursin(
            "subset split rules, added in version 7",
            pgs_message(() -> BART._fit_from_document(old))
        )
        # A cutpoint fit of version 6 loads without subset trees.
        plain = bart_particle_gibbs(
            hcat(x), ll; leaf_sd = 0.4, ntrees = 2, nburn = 2,
            nsave = 2, seed = 32
        )
        six = BART._fit_document(plain)
        six["version"] = 6
        BART._strip_added_fields!(six["fit"], 6)
        loaded = BART._fit_from_document(six)
        @test loaded.subset_forests === nothing && !BART._pg_is_subset(loaded)
        @test predict(loaded, hcat(x); draws = true) == predict(plain, hcat(x); draws = true)
        # Damaged: the trees do not match the ensemble.
        bad = deepcopy(document)
        bad["fit"]["fields"]["subset_forests"] = BART._node("nothing")
        @test occursin(
            "disagree on the rules",
            pgs_message(() -> BART._fit_from_document(bad))
        )
    end

    @testset "refusals" begin
        kw = (leaf_sd = 0.4, ntrees = 2, nburn = 2, nsave = 2, seed = 1)
        @test_throws BART.NotImplementedError bart_particle_gibbs(X, ll; noutputs = 2, kw...)
        @test_throws BART.NotImplementedError bart_particle_gibbs(
            X, ll; separate_trees = true,
            kw...
        )
        @test_throws BART.NotImplementedError bart_particle_gibbs(
            X, ll;
            adapt_split_variables = true, kw...
        )
        for (key, value) in (
                (:max_depth, 3), (:min_leaf_n, 1), (:variable_weights, [1, 2]),
                (:feature_names, ["a", "b"]), (:trees, []),
            )
            message = pgs_message(() -> bart_particle_gibbs(X, ll; key => value, kw...))
            @test occursin("$key = ", message) && occursin("cutpoint rule prior", message)
        end
        @test occursin(
            "no keyword sparse",
            pgs_message(() -> bart_particle_gibbs(X, ll; sparse = true, kw...))
        )
        @test_throws ArgumentError bart_particle_gibbs(X, ll; ntrees = 2, nsave = 2)  # leaf_sd
        @test_throws ArgumentError bart_particle_gibbs(X, ll; weights = ones(n), kw...)
        # Options of the subset rules with a matrix and no categorical.
        message = pgs_message(
            () -> bart_particle_gibbs(
                hcat(x), ll; adjacency = nothing,
                kw...
            )
        )
        @test occursin("adjacency = nothing is an option of the subset split rules", message)
        # The sampler and Turing's prior use cutpoint rules.
        @test_throws BART.NotImplementedError ParticleGibbsSampler(
            hcat(x), ll; leaf_sd = 0.4,
            categorical = ["x1"]
        )
        @test_throws BART.NotImplementedError bart_prior(
            hcat(x); leaf_sd = 0.4,
            categorical = ["x1"]
        )
        @test occursin(
            "selected by the keyword categorical",
            pgs_message(() -> ParticleGibbsSampler(X, ll; leaf_sd = 0.4))
        )
        # The rule prior's own checks.
        @test_throws ArgumentError bart_particle_gibbs(X, ll; nest_variables = true, kw...)
        @test_throws ArgumentError bart_particle_gibbs(X, ll; graph_cut = :spectral, kw...)
    end
end
