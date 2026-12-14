# Decision 0021 item 5b (backlog gap 22 item 1): XBART's no-split multiplier
# `nosplit_penalty` (He, Yalov and Hahn 2019, section 3.1 and its footnote;
# derivation in design note provenance/xbart-gfr-options) in the
# grow-from-root sweeps of `bart_basis`, `bart_random_effects`,
# `bart_heteroskedastic` (one multiplier per ensemble) and `bart_cloglog`.
#
# The multiplier kappa multiplies the weight of "no split" at every node:
#
#     no split:  kappa (1 - p_u) L(R_u)        (v, c):  p_u pi_u(v, c) L(R_l) L(R_r)
#
# Checks, in the order of CLAUDE.md:
#
# 1. The option weights of every node of every tree of small supports, for
#    each leaf kernel of these models (the basis kernel with one and two
#    columns, the variance ensemble's and the cloglog forest's log-gamma
#    kernels), against an independent enumeration with "no split" multiplied
#    by kappa (tree_reference.jl; the leaf likelihoods are the dense normal
#    marginal and the closed forms of test_gfr_models.jl), to 1e-12.
# 2. The frequencies of 40,000 trees grown by each kernel with kappa against
#    the probabilities of that recursion (the exact grow-from-root draw with
#    the penalty), within 5 binomial standard errors, each bounded; trees
#    expected fewer than 10 times are pooled into one cell, tested the same
#    way or, if the pooled cell is still that rare, by its exact Poisson tail
#    against the tail of 5 standard errors; negative control: the same
#    frequencies are far from the unpenalized recursion.
# 3. Each model written out: the fit with a multiplier equals its sweeps
#    run by hand with that multiplier, and the fit with `nosplit_penalty =
#    1.0` equals the fit without the keyword and the sweeps without a
#    multiplier, bit for bit (the default draws are those of earlier
#    versions).
# 4. Refusals (a multiplier without grow-from-root sweeps, invalid values)
#    and fit format 11.
#
# The leaf kernels, supports and cases are those of test_gfr_models.jl
# (`gm_kernels`, `gm_support`, `GM_CASES`), which runs earlier in the same
# process. Seeds are fixed and were not selected.

const NS_Z = 5.0
# Cells of the grown-tree frequencies with a smaller expected count are
# pooled; a pooled cell still below it is tested by its exact Poisson tail
# against the one-sided normal tail at NS_Z.
const NS_MIN_EXPECTED = 10.0
const NS_TAIL = 2.866515718791939e-7     # 1 - Phi(5)

# P(N >= c) for N ~ Poisson(lambda).
function ns_poisson_upper_tail(c::Integer, lambda::Float64)
    c <= 0 && return 1.0
    term = exp(-lambda)
    below = term
    for j in 1:(c - 1)
        term *= lambda / j
        below += term
    end
    return max(1.0 - below, 0.0)
end

# The message of the error `f` raises ("" when it raises none).
ns_message(f) = try
    f()
    ""
catch err
    sprint(showerror, err)
end

# The options of the draw at a node with "no split" multiplied by `kappa`,
# weights relative to the node's own likelihood.
function ns_reference_options(s, rows, depth, kappa, leaf_ll)
    p = TreeReference.node_split(s, rows, depth)
    base = leaf_ll(rows)
    out = Tuple{Tuple{Int, Int}, Float64}[((0, 0), kappa * (1 - p))]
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

# The probability that the recursion with multiplier `kappa` grows `tree`.
function ns_tree_probability(
        s, @nospecialize(tree), kappa, leaf_ll;
        rows = TreeReference.all_rows(s), depth = 0
    )
    isempty(TreeReference.legal(s, rows, depth)) && return tree === nothing ? 1.0 : 0.0
    options = ns_reference_options(s, rows, depth, kappa, leaf_ll)
    total = sum(last, options)
    choice = tree === nothing ? (0, 0) : (tree[1], tree[2])
    weight = sum((o[2] for o in options if o[1] == choice); init = 0.0)
    weight == 0 && return 0.0
    tree === nothing && return weight / total
    left, right = TreeReference.split_rows(s, rows, tree[1], tree[2])
    return weight / total *
        ns_tree_probability(s, tree[3], kappa, leaf_ll; rows = left, depth = depth + 1) *
        ns_tree_probability(s, tree[4], kappa, leaf_ll; rows = right, depth = depth + 1)
end

@testset "No-split multiplier in the grow-from-root models (gap 22 item 1)" begin
    BART = BayesianAdditiveRegressionTrees

    @testset "option weights at a node against the reference" begin
        for case in GM_CASES, kappa in (0.25, 7.5)
            g = gm_support(case.X, case.cutpoints; case.kw...)
            n = size(case.X, 1)
            for (name, kernel, leaf_ll) in gm_kernels(n)
                kws = BART._GFRKernelWorkspace(
                    g.data, BART._gfr_nstats(kernel);
                    nosplit_penalty = kappa
                )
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
                        options = ns_reference_options(
                            g.support, rows,
                            Int(state.tree.depth[node]), kappa, leaf_ll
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

    @testset "frequencies of grown trees against the penalized recursion" begin
        worst = 0.0
        weakest_control = Inf
        seed = 20261202
        case = GM_CASES[2]
        g = gm_support(case.X, case.cutpoints; case.kw...)
        n = size(case.X, 1)
        trees = TreeReference.enumerate_trees(g.support)
        index = Dict(TreeReference.key(t) => k for (k, (t, _)) in enumerate(trees))
        ndraws = 40_000
        for kappa in (0.25, 4.0), (name, kernel, leaf_ll) in gm_kernels(n; seed = 9)
            seed += 1
            rng = StableRNG(seed)
            kws = BART._GFRKernelWorkspace(
                g.data, BART._gfr_nstats(kernel);
                nosplit_penalty = kappa
            )
            counts = zeros(Int, length(trees))
            for _ in 1:ndraws
                state = BART._gfr_grow(rng, g.data, g.prior, kernel, kws)
                counts[index[tree_key(state.tree)]] += 1
            end
            probability = [ns_tree_probability(g.support, t, kappa, leaf_ll) for (t, _) in trees]
            @test isapprox(sum(probability), 1.0; atol = 1.0e-12)
            # Trees of expected count below NS_MIN_EXPECTED are pooled into
            # one cell: for them the normal approximation of the binomial
            # does not hold (a multiplier of 4 makes some trees as rare as
            # 6e-7, expected 0.02 times in 40,000 draws).
            rare = [
                probability[k] > 0 && probability[k] * ndraws < NS_MIN_EXPECTED
                    for k in eachindex(probability)
            ]
            for k in eachindex(probability)
                if probability[k] == 0
                    @test counts[k] == 0
                    continue
                end
                rare[k] && continue
                se = sqrt(probability[k] * (1 - probability[k]) / ndraws)
                @test se <= 0.0026
                z = abs(counts[k] / ndraws - probability[k]) / se
                worst = max(worst, z)
                @test z <= NS_Z
            end
            pooled_p = sum(probability[rare]; init = 0.0)
            pooled_count = sum(counts[rare]; init = 0)
            if pooled_p * ndraws >= NS_MIN_EXPECTED
                z = abs(pooled_count / ndraws - pooled_p) /
                    sqrt(pooled_p * (1 - pooled_p) / ndraws)
                worst = max(worst, z)
                @test z <= NS_Z
            else
                # Still rare when pooled: the exact Poisson upper tail of the
                # count, against the one-sided tail of 5 standard errors.
                @test ns_poisson_upper_tail(pooled_count, pooled_p * ndraws) >= NS_TAIL
            end
            # Negative control: the recursion without the multiplier, on the
            # trees it does not make rare.
            plain = [ns_tree_probability(g.support, t, 1.0, leaf_ll) for (t, _) in trees]
            control = maximum(
                abs(counts[k] / ndraws - plain[k]) /
                    sqrt(plain[k] * (1 - plain[k]) / ndraws)
                    for k in eachindex(plain) if plain[k] * ndraws >= NS_MIN_EXPECTED
            )
            weakest_control = min(weakest_control, control)
            @test control > 20
        end
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  no-split multiplier, model kernels: worst |z| = ",
            round(worst; digits = 2), ", weakest control |z| = ",
            round(weakest_control; digits = 1)
        )
    end

    X = hcat(
        collect(0.005:0.01:0.995), reverse(collect(0.005:0.01:0.995)),
        cos.(collect(1.0:100.0))
    )
    y = sin.(6 .* X[:, 1]) .+ 0.1 .* cos.(97 .* (1:100))
    g = repeat(1:4, 25)
    w = repeat([-1.0, 1.0], 50)
    labels = Int.(y .> 0) .+ Int.(y .> 0.5)
    same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
    roundtrip(f) = BART._fit_from_document(BART._fit_document(f))
    keys_of(fit) = [tree_key(t) for draw in fit.trees for t in draw]

    @testset "bart_basis: written out" begin
        # The sampler warmed up with the multiplier, then sampled.
        function by_hand(seed, kappa)
            streams, _ = BART._chain_streams(seed, nothing, 1)
            s = BasisSampler(X, y .* w, w; ntrees = 4, rng = streams[1])
            kappa === nothing ? grow_from_root!(s, 3) :
                grow_from_root!(s, 3; nosplit_penalty = kappa)
            sample!(s, 2)
            sigmas = Float64[]
            for _ in 1:3
                sample!(s, 1)
                push!(sigmas, sqrt(s.sigma2) * Float64(s.data.transform.scale))
            end
            return sigmas
        end
        run(; kw...) = bart_basis(
            X, y .* w, w; ntrees = 4, nsave = 3, nburn = 2, ngfr = 3,
            seed = 61, kw...
        )
        fit = run(; nosplit_penalty = 4.0)
        @test fit.nosplit_penalty == 4.0
        @test vec(fit.sigma) == by_hand(61, 4.0)
        @test same(roundtrip(fit), fit)
        plain = run()
        @test plain.nosplit_penalty == 1.0
        @test vec(plain.sigma) == by_hand(61, nothing)
        @test same(plain, run(; nosplit_penalty = 1.0))
        @test !same(plain, fit)
        @test same(
            bart_basis(
                X, y .* w, w; ntrees = 4, nsave = 3, nburn = 2, ngfr = 2,
                nchains = 2, nosplit_penalty = 0.5, seed = 62
            ),
            bart_basis(
                X, y .* w, w; ntrees = 4, nsave = 3, nburn = 2, ngfr = 2,
                nchains = 2, nosplit_penalty = 0.5, seed = 62
            )
        )
    end

    @testset "bart_random_effects: written out" begin
        function by_hand(seed, kappa)
            streams, _ = BART._chain_streams(seed, nothing, 1)
            sampler = BARTSampler(X, y .+ g; ntrees = 3, rng = streams[1])
            # The scale move of the working parameter (`:composed`, design
            # note specs/rfx-scale-move): a bit-for-bit test of that move
            # inside the package's fit.
            st = BART._RandomEffectsState(
                g, ones(100, 1), 4; working_variance = 1.0,
                shape = 1.0, scale = 1.0, precision = copy(sampler.workspace.weights),
                scale_move = :composed
            )
            scale = Float64(sampler.data.transform.scale)
            effects_t = zeros(100)
            partial = zeros(100)
            workspace = kappa === nothing ? BART._GFRWorkspace(sampler.data) :
                BART._GFRWorkspace(sampler.data; nosplit_penalty = kappa)
            function sweep!(gfr)
                gfr ? BART._gfr_sweep!(sampler, workspace, nothing) : sample!(sampler, 1)
                partial .= sampler.residual .+ effects_t
                BART._rfx_update!(sampler.rng, st, partial, Float64(sampler.sigma2))
                BART._rfx_effects!(effects_t, st)
                # The level translation along the all-ones column (design
                # note specs/rfx-level-ridge-and-detection), the package's move.
                BART._rfx_level_translate!(
                    sampler, st, effects_t, partial,
                    BART._RfxRidge(ones(1, 1), ones(1, 1))
                )
                set_offset!(sampler, effects_t .* scale)
            end
            foreach(_ -> sweep!(true), 1:2)
            foreach(_ -> sweep!(false), 1:2)
            sigmas = Float64[]
            for _ in 1:3
                sweep!(false)
                push!(sigmas, sqrt(Float64(sampler.sigma2)) * scale)
            end
            return sigmas
        end
        run(; kw...) = bart_random_effects(
            X, y .+ g, g; ntrees = 3, nsave = 3, nburn = 2,
            ngfr = 2, seed = 63, kw...
        )
        fit = run(; nosplit_penalty = 0.2)
        @test fit.nosplit_penalty == 0.2
        @test vec(fit.sigma) == by_hand(63, 0.2)
        @test same(roundtrip(fit), fit)
        plain = run()
        @test plain.nosplit_penalty == 1.0
        @test vec(plain.sigma) == by_hand(63, nothing)
        @test same(plain, run(; nosplit_penalty = 1.0))
        @test !same(plain, fit)
    end

    @testset "bart_heteroskedastic: written out" begin
        function by_hand(seed, kappa, vkappa)
            streams, _ = BART._chain_streams(seed, nothing, 1)
            sampler = BARTSampler(X, y; ntrees = 4, rng = streams[1])
            m = 3
            a, b = m / 1.5^2 + 0.5, m / 1.5^2
            ve = BART._VarianceEnsemble(sampler.data, TreePrior(; min_leaf_n = 5), m, a, b)
            precision = ones(100)
            mean_ws = kappa === nothing ? BART._GFRWorkspace(sampler.data) :
                BART._GFRWorkspace(sampler.data; nosplit_penalty = kappa)
            var_ws = vkappa === nothing ? BART._GFRKernelWorkspace(sampler.data, 2) :
                BART._GFRKernelWorkspace(sampler.data, 2; nosplit_penalty = vkappa)
            function sweep!(gfr)
                precision .= exp.(.-ve.g)
                set_weights!(sampler, precision; weight_convention = :precision)
                if gfr
                    BART._gfr_sweep!(sampler, mean_ws, nothing)
                    BART._variance_gfr_sweep!(
                        sampler.rng, ve, sampler.residual,
                        sampler.sigma2, Float64[], var_ws, nothing, ones(100)
                    )
                else
                    sample!(sampler, 1)
                    BART._variance_sweep!(
                        sampler.rng, ve, sampler.residual, sampler.sigma2,
                        Float64[]
                    )
                end
            end
            foreach(_ -> sweep!(true), 1:2)
            foreach(_ -> sweep!(false), 1:2)
            sigma2 = Float64[]
            vkeys = String[]
            for _ in 1:3
                sweep!(false)
                push!(sigma2, Float64(sampler.sigma2) * Float64(sampler.data.transform.scale)^2)
                append!(vkeys, [tree_key(t.tree) for t in ve.trees])
            end
            return sigma2, vkeys
        end
        run(; kw...) = bart_heteroskedastic(
            X, y; ntrees = 4, ntrees_variance = 3, nsave = 3,
            nburn = 2, ngfr = 2, seed = 64, kw...
        )
        vkeys_of(fit) = [tree_key(t) for draw in fit.variance_trees for t in draw]
        for (kappa, vkappa) in ((4.0, 0.25), (1.0, 6.0), (0.3, 1.0))
            fit = run(; nosplit_penalty = kappa, variance_nosplit_penalty = vkappa)
            @test fit.nosplit_penalty == kappa && fit.variance_nosplit_penalty == vkappa
            sigma2, vkeys = by_hand(64, kappa, vkappa)
            @test vec(fit.sigma2) == sigma2
            @test vkeys_of(fit) == vkeys
            @test same(roundtrip(fit), fit)
        end
        plain = run()
        @test plain.nosplit_penalty == plain.variance_nosplit_penalty == 1.0
        sigma2, vkeys = by_hand(64, nothing, nothing)
        @test vec(plain.sigma2) == sigma2 && vkeys_of(plain) == vkeys
        @test same(plain, run(; nosplit_penalty = 1.0, variance_nosplit_penalty = 1.0))
        @test !same(plain, run(; nosplit_penalty = 4.0))
        @test !same(plain, run(; variance_nosplit_penalty = 4.0))
    end

    @testset "bart_cloglog: written out" begin
        function by_hand(seed, kappa)
            codes, _ = BART._cloglog_labels(labels)
            K = 3
            data = BARTData(X, Float64.(codes))
            prior = TreePrior()
            a, b = 4 / 1.5^2 + 0.5, 4 / 1.5^2
            streams, _ = BART._chain_streams(seed, nothing, 1)
            zero_residual = zeros(100)
            trees = [TreeState(data, prior) for _ in 1:4]
            foreach(t -> BART.refresh_leaf_stats!(t, zero_residual), trees)
            st = BART._CloglogState(
                data, prior, BART.GrowPruneProposal(), trees,
                BART.ProposalWorkspace(data), zero_residual, codes, K, a, b, 2.0, 2.0,
                zeros(100), zeros(100), zeros(K - 1), zeros(K), zeros(100), zeros(100),
                streams[1]
            )
            BART._cloglog_seg!(st)
            workspace = kappa === nothing ? BART._GFRKernelWorkspace(data, 2) :
                BART._GFRKernelWorkspace(data, 2; nosplit_penalty = kappa)
            foreach(_ -> BART._cloglog_gfr_sweep!(st, workspace, nothing), 1:2)
            foreach(_ -> BART._cloglog_sweep!(st), 1:2)
            gamma = Float64[]
            tkeys = String[]
            for _ in 1:3
                BART._cloglog_sweep!(st)
                append!(gamma, st.gamma)
                append!(tkeys, [tree_key(t.tree) for t in st.trees])
            end
            return gamma, tkeys
        end
        run(; kw...) = bart_cloglog(
            X, labels; ntrees = 4, nsave = 3, nburn = 2, ngfr = 2,
            seed = 65, kw...
        )
        fit = run(; nosplit_penalty = 5.0)
        @test fit.nosplit_penalty == 5.0
        gamma, tkeys = by_hand(65, 5.0)
        @test vec(fit.gamma) == gamma && keys_of(fit) == tkeys
        @test same(roundtrip(fit), fit)
        plain = run()
        @test plain.nosplit_penalty == 1.0
        gamma, tkeys = by_hand(65, nothing)
        @test vec(plain.gamma) == gamma && keys_of(plain) == tkeys
        @test same(plain, run(; nosplit_penalty = 1.0))
        @test !same(plain, fit)
    end

    @testset "refusals" begin
        fits = (
            (
                "bart_basis", kw -> bart_basis(
                    X, y .* w, w; ntrees = 2, nsave = 2, nburn = 0,
                    seed = 1, kw...
                ),
            ),
            (
                "bart_random_effects", kw -> bart_random_effects(
                    X, y, g; ntrees = 2, nsave = 2,
                    nburn = 0, seed = 1, kw...
                ),
            ),
            (
                "bart_heteroskedastic", kw -> bart_heteroskedastic(
                    X, y; ntrees = 2,
                    ntrees_variance = 2, nsave = 2, nburn = 0, seed = 1, kw...
                ),
            ),
            (
                "bart_cloglog", kw -> bart_cloglog(
                    X, labels; ntrees = 2, nsave = 2, nburn = 0,
                    seed = 1, kw...
                ),
            ),
        )
        for (name, f) in fits
            # Without grow-from-root sweeps a multiplier other than one is
            # refused, naming the value; one is accepted.
            @test_throws ArgumentError f((; nosplit_penalty = 2.0))
            @test occursin(
                "nosplit_penalty = 2.0 with ngfr = 0",
                ns_message(() -> f((; nosplit_penalty = 2.0)))
            )
            @test f((; nosplit_penalty = 1.0)).nosplit_penalty == 1.0
            for bad in (0.0, -1.0, Inf, NaN, true, "2")
                @test_throws ArgumentError f((; ngfr = 1, nosplit_penalty = bad))
            end
            @test occursin("got -1.0", ns_message(() -> f((; ngfr = 1, nosplit_penalty = -1.0))))
        end
        hetero = fits[3][2]
        @test occursin(
            "variance_nosplit_penalty = 0.5 with ngfr = 0",
            ns_message(() -> hetero((; variance_nosplit_penalty = 0.5)))
        )
        @test_throws ArgumentError hetero((; ngfr = 1, variance_nosplit_penalty = 0.0))
        @test_throws ArgumentError hetero((; ngfr = 1, variance_nosplit_penalty = Inf))
        # The basis model's warm start is not offered with a sampled leaf
        # scale, with or without a multiplier.
        @test_throws BART.NotImplementedError bart_basis(
            X, y .* w, w; ntrees = 2, nsave = 2,
            nburn = 0, ngfr = 1, nosplit_penalty = 2.0, sample_leaf_scale = true, seed = 1
        )
        # bart_composite still refuses the keyword, naming it.
        @test_throws BART.NotImplementedError bart_composite(
            X, y; ntrees = 2, nsave = 2,
            nburn = 0, ngfr = 1, nosplit_penalty = 2.0, seed = 1
        )
    end

    @testset "fit format 11" begin
        @test BART._FIELDS_ADDED[11 - 3] == (11 => BART._FIELDS_ADDED_V11)
        # Version 11 is shared with the other items of decision 0021; the
        # union is pinned in test_format5_interactions.jl.
        ours = ("BasisFit", "RandomEffectsFit", "CloglogFit", "HeteroskedasticFit")
        @test Dict(t => first.(BART._FIELDS_ADDED_V11[t]) for t in ours) ==
            Dict(
            "BasisFit" => ["nosplit_penalty"], "RandomEffectsFit" => ["nosplit_penalty"],
            "CloglogFit" => ["nosplit_penalty"],
            "HeteroskedasticFit" => ["nosplit_penalty", "variance_nosplit_penalty"]
        )
        for (type, list) in BART._FIELDS_ADDED_V11
            T = getfield(BART, Symbol(type))
            @test all(name -> Symbol(first(name)) in fieldnames(T), list)
        end
        # A record of version 10 lacks the fields and reads as a fit without
        # a multiplier; one that holds them is damaged.
        cold = (
            bart_basis(X, y .* w, w; ntrees = 2, nsave = 2, nburn = 1, ngfr = 1, seed = 66),
            bart_random_effects(X, y, g; ntrees = 2, nsave = 2, nburn = 1, ngfr = 1, seed = 66),
            bart_heteroskedastic(
                X, y; ntrees = 2, ntrees_variance = 2, nsave = 2, nburn = 1,
                ngfr = 1, seed = 66
            ),
            bart_cloglog(X, labels; ntrees = 2, nsave = 2, nburn = 1, ngfr = 1, seed = 66),
        )
        for fit in cold
            document = BART._fit_document(fit)
            @test document["version"] == BART._FIT_FORMAT_VERSION == 16
            old = deepcopy(document)
            old["version"] = 10
            @test occursin(
                "older than version 11 has the field",
                ns_message(() -> BART._fit_from_document(deepcopy(old)))
            )
            BART._strip_added_fields!(old["fit"], 10)
            @test !haskey(old["fit"]["fields"], "nosplit_penalty")
            # A record of version 10 predates the level translation and the
            # scale move of the random effects (fit format 16; the last two
            # fields): it loads with `:none` for both.
            expected = fit isa RandomEffectsFit ?
                RandomEffectsFit(
                    (
                        getfield(fit, f) for f in fieldnames(RandomEffectsFit)
                        if f ∉ (:level_translation, :rfx_scale_move)
                    )...,
                    :none, :none
                ) : fit
            @test same(BART._fit_from_document(old), expected)
            io = IOBuffer()
            save_fit(io, fit)
            @test same(load_fit(seekstart(io)), fit)
        end
        # A penalized fit round-trips through the binary format too.
        warm = bart_cloglog(
            X, labels; ntrees = 2, nsave = 2, nburn = 1, ngfr = 1,
            nosplit_penalty = 3.0, seed = 67
        )
        io = IOBuffer()
        save_fit(io, warm)
        @test load_fit(seekstart(io)).nosplit_penalty == 3.0
    end
end
