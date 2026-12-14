# M6: each faster kernel against the slower form it replaced, written out
# here independently. Every comparison is exact (`===` or `==` on integers):
# these optimisations are meant to change no bit of any result
# (design note milestones/m6-performance). test_pinned_draws.jl checks the
# same on whole runs.

# Neumaier's step as it was written before M6, with one sum per call.
function _scalar_neumaier(s::T, c::T, x::T) where {T}
    t = s + x
    c += ifelse(abs(s) >= abs(x), (s - t) + x, (x - t) + s)
    return t, c
end

# The two-pass statistics of M1, one scalar compensated sum per quantity.
function _reference_stats(r::AbstractVector{T}, rows; w = nothing) where {T}
    n = length(rows)
    n == 0 && return BART._leaf_stats_unchecked(0, zero(T), zero(T), zero(T), zero(T))
    s = q = W = L = zero(T)
    se = qe = We = Le = zero(T)
    for i in rows
        x = r[i]
        wi = w === nothing ? one(T) : w[i]
        wx = w === nothing ? x : wi * x
        s, se = _scalar_neumaier(s, se, wx)
        q, qe = _scalar_neumaier(q, qe, wx * x)
        if w !== nothing
            W, We = _scalar_neumaier(W, We, wi)
            L, Le = _scalar_neumaier(L, Le, log(wi))
        end
    end
    total, total_sq = s + se, q + qe
    wsum = w === nothing ? T(n) : W + We
    mean = total / wsum
    d1 = d2 = d1e = d2e = zero(T)
    for i in rows
        d = r[i] - mean
        wd = w === nothing ? d : w[i] * d
        d1, d1e = _scalar_neumaier(d1, d1e, wd)
        d2, d2e = _scalar_neumaier(d2, d2e, wd * d)
    end
    dev, dev_sq = d1 + d1e, d2 + d2e
    m2 = max(dev_sq - dev * (dev / wsum), zero(T))
    w === nothing && return BART._leaf_stats_unchecked(n, total, total_sq, mean + dev / n, m2)
    return BART._leaf_stats_unchecked(n, total, total_sq, mean + dev / wsum, m2, wsum, L + Le)
end

@testset "M6 kernels are bit-identical to the forms they replace" begin
    rng = BART.Xoshiro(20261128)

    @testset "paired compensated sums ($T)" for T in (Float64, Float32)
        # Magnitudes from tiny to huge, sign changes, cancellation, ties in
        # magnitude (where the select of Neumaier's step flips), zeros,
        # subnormals and nearly constant residuals.
        cases = Vector{Vector{T}}()
        push!(cases, T.(randn(rng, 500)))
        push!(cases, T.(randn(rng, 500) .* 10.0 .^ rand(rng, -20:20, 500)))
        push!(cases, T.(1.0e4 .+ 1.0e-3 .* randn(rng, 400)))
        push!(cases, T.(repeat([1.0, -1.0, 0.5, -0.5, 0.0], 60)))
        push!(cases, T[floatmin(T), -floatmin(T), nextfloat(zero(T)), one(T), -one(T)])
        push!(cases, fill(T(3.25), 7))
        push!(cases, T[1])
        for r in cases
            n = length(r)
            for rows in (1:n, sort(sortperm(rand(rng, n))[1:max(1, n ÷ 2)]), Int32[])
                @test BART._leaf_sufficient_stats(r, rows) === _reference_stats(r, rows)
                w = T.(0.25 .+ 3 .* rand(rng, n))
                @test BART._leaf_sufficient_stats(r, w, rows) === _reference_stats(r, rows; w = w)
            end
            # The fused add-back: values and statistics of the two-pass form.
            shift = T(0.375)
            a = copy(r)
            b = copy(r)
            rows = 1:n
            fused = BART._leaf_sufficient_stats(a, rows, shift)
            for i in rows
                b[i] += shift
            end
            @test a == b && fused === _reference_stats(b, rows)
        end
        # The vector step lane by lane against the scalar step.
        for _ in 1:2000
            s, c, x, y = T.(randn(rng, 4) .* 10.0 .^ rand(rng, -8:8, 4))
            t, e = BART._compensated_add2(BART._pair(s, x), BART._pair(c, y), BART._pair(x, s))
            @test (t[1].value, e[1].value) === _scalar_neumaier(s, c, x)
            @test (t[2].value, e[2].value) === _scalar_neumaier(x, y, s)
        end
    end

    @testset "branch-free stable partition" begin
        bins = rand(rng, UInt8(0):UInt8(9), 300, 2)
        indices = Int32.(sortperm(rand(rng, 300)))
        for (first, count) in ((1, 300), (17, 101), (300, 1), (5, 0)), k in 0:10
            scratch = zeros(Int32, 300)
            nleft = BART._split_into!(scratch, indices, first, count, bins, 2, k)
            rows = indices[first:(first + count - 1)]
            left = [i for i in rows if bins[i, 2] < k]
            right = [i for i in rows if !(bins[i, 2] < k)]
            @test nleft == length(left)
            @test scratch[1:count] == vcat(left, right)
        end
    end

    @testset "lazy enumeration of legal rules" begin
        X = hcat(randn(rng, 80), round.(randn(rng, 80)), ones(80), rand(rng, 1:3, 80))
        data = BARTData(X, randn(rng, 80))
        p = size(X, 2)
        for prior in (
                TreePrior(), TreePrior(; max_depth = 2),
                TreePrior(; variable_weights = [1.0, 2.0, 0.0, 0.5]), TreePrior(; min_leaf_n = 3),
            )
            for trial in 1:60
                rows = view(Int32.(sort(sortperm(rand(rng, 80))[1:rand(rng, 1:80)])), :)
                depth = rand(rng, 0:3)
                hist = BART._histogram_scratch(data)
                ff, fc = zeros(Int32, p), zeros(Int32, p)
                full = BART._enumerate_legal!(ff, fc, hist, data.bins, rows, prior, depth)
                lf, lc = zeros(Int32, p), zeros(Int32, p)
                lazy = BART._enumerate_legal_lazy!(lf, lc, hist, data.bins, rows, prior, depth)
                @test lazy[1] == full[1] && lazy[2] === full[2]
                @test (lc .> 0) == (fc .> 0)
                for v in 1:p
                    BART._resolve_legal!(lf, lc, hist, data.bins, rows, prior, v)
                end
                @test lf == ff && lc == fc
                @test BART._has_legal_rule(data.bins, rows, prior, depth, hist) == (full[1] > 0)
            end
        end
    end

    @testset "block prediction" begin
        X = randn(rng, 60, 3)
        y = X[:, 1] .+ 0.1 .* randn(rng, 60)
        fit = bart(X, y; ntrees = 15, nburn = 10, nsave = 12, nchains = 2, seed = 4)
        Xnew = randn(rng, 25, 3)
        bins = bin_predictors(fit.data, Xnew)
        acc = zeros(25)
        for (chain, forest) in enumerate(fit.forests), draw in 1:12
            BART._retained_fits!(acc, forest, draw, bins)
            @test all(acc[i] === BART._retained_fit(forest, draw, bins, i) for i in 1:25)
        end
    end
end

@testset "sweep: concrete inferred type and no allocation" begin
    # What JET's optimisation analysis checks (benchmark/jet_audit.jl, clean
    # at M6), in the two forms that matter for speed: dynamic dispatch in a
    # sweep would show as a non-concrete inferred type or as allocation.
    rng = BART.Xoshiro(7)
    X = randn(rng, 120, 4)
    y = X[:, 1] .+ X[:, 2] .^ 2 .+ 0.3 .* randn(rng, 120)
    samplers = (
        BARTSampler(X, y; ntrees = 10, seed = 1),
        BARTSampler(X, y; ntrees = 10, seed = 1, min_leaf_n = 4),
        BARTSampler(X, y; ntrees = 10, seed = 1, constraint_policy = :globally_conditioned_prior),
        BARTSampler(X, y; ntrees = 10, seed = 1, weights = fill(2.0, 120)),
        BARTSampler(X, y .> 1; ntrees = 10, seed = 1, outcome = ProbitOutcome()),
        BARTSampler(X, y; ntrees = 10, seed = 1, float_type = Float32),
        BARTSampler(X, y; ntrees = 10, seed = 1, split_prior = DirichletSplitPrior()),
    )
    one_sweep(s) = @allocated sample!(s, 1)
    for s in samplers
        @test isconcretetype(only(Base.return_types(BART._sweep!, (typeof(s),))))
        sample!(s, 50)
        # A tree may still outgrow its reserved capacity once; the minimum
        # over a few sweeps is the steady state.
        @test minimum(one_sweep(s) for _ in 1:5) == 0
    end
end

@testset "Dirichlet split update: lazy ratio, exact and bounded in cost" begin
    # The Metropolis-Hastings ratio of the split-probability update reads,
    # at each internal node, only which variables have a legal rule; it uses
    # the lazy enumeration (vignette 05 found the full one, a scan of every
    # row for every variable, made a sweep at p = 100 about ten times as
    # slow as under the uniform prior). The reference here is the ratio
    # written with the full enumeration; the two must agree to the bit.
    function reference_ratio(state, trees, data, prior)
        bins = data.bins
        p = length(state.log_weights)
        lf, lc = zeros(Int32, p), zeros(Int32, p)
        hist = BART._histogram_scratch(data)
        total = 0.0
        for tree_state in trees
            tree = tree_state.tree
            for node in BART._node_ids(tree)
                (tree.used[node] && !BART._is_leaf(tree, node)) || continue
                nv, current = BART._enumerate_legal!(
                    lf, lc, hist, bins,
                    BART._node_rows(tree_state, node), prior, tree.depth[node]
                )
                nv == p && continue
                total += current - BART._log_sum_weights(state.proposal_log_weights, lc)
            end
        end
        return total
    end
    rng = BART.Xoshiro(23)
    X = hcat(randn(rng, 150, 3), round.(randn(rng, 150)), rand(rng, 1:3, 150), ones(150))
    y = X[:, 1] .+ X[:, 4] .+ 0.3 .* randn(rng, 150)
    for (min_leaf_n, groups) in ((1, nothing), (3, nothing), (1, [1, 1, 2, 3, 3, 4]))
        s = BARTSampler(
            X, y; ntrees = 15, seed = 3, min_leaf_n = min_leaf_n,
            split_prior = DirichletSplitPrior(; groups = groups)
        )
        ws = s.workspace
        for _ in 1:10
            sample!(s, 5)
            # A proposal point away from the current one, so the ratio is not zero.
            BART._log_rand_dirichlet!(rng, s.split.proposal_log_s, fill(0.5, length(s.split.log_s)))
            for v in eachindex(s.split.proposal_log_weights)
                g = s.split.group[v]
                s.split.proposal_log_weights[v] = s.split.proposal_log_s[g] - log(s.split.group_size[g])
            end
            lazy = BART._log_normalizer_ratio(
                s.split, s.trees, s.data.bins, s.prior,
                ws.legal_first, ws.legal_count, ws.hist
            )
            @test lazy === reference_ratio(s.split, s.trees, s.data, s.prior)
        end
    end

    # Cost: at n = 1,000 and p = 200 the ratio took 27 times as long as a
    # whole sweep under the uniform prior with the full enumeration and 0.3
    # times with the lazy one (under --check-bounds=yes, Apple M3 Pro); the
    # bound of 2 is far from both. Minima over repetitions, against a sweep
    # timed in the same process, so that load slows both sides.
    rng = BART.Xoshiro(11)
    X = rand(rng, 1000, 200)
    y = 10 .* sin.(pi .* X[:, 1] .* X[:, 2]) .+ 10 .* X[:, 3] .+ randn(rng, 1000)
    u = BARTSampler(X, y; ntrees = 200, seed = 1)
    d = BARTSampler(X, y; ntrees = 200, seed = 1, split_prior = DirichletSplitPrior())
    sample!(u, 100)
    sample!(d, 100)
    ws = d.workspace
    ratio_time() = @elapsed for _ in 1:10
        BART._log_normalizer_ratio(
            d.split, d.trees, d.data.bins, d.prior, ws.legal_first,
            ws.legal_count, ws.hist
        )
    end
    sweep_time() = @elapsed sample!(u, 10)
    relative = minimum(ratio_time() for _ in 1:5) / minimum(sweep_time() for _ in 1:5)
    @test relative < 2
end
