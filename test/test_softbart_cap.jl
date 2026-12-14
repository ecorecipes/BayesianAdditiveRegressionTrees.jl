# The bound on the soft-tree prior-redraw and tree-count-birth proposals
# (design note specs/soft-bounded-redraw): the acceptance of each is
# multiplied by 1{L(T) <= N} 1{L(T') <= N} (the tree created or removed for
# the count pair), a proposal is abandoned as soon as it passes N leaves, and
# a redraw of a tree already over N is skipped. The checks follow the note's
# test plan:
#
# 1. exhaustive checks on tree shapes (a depth-truncated branching prior):
#    (a) the bounded redraw composed with birth and death keeps the target
#    exactly, the redraw alone is in detailed balance, and the one-sided rule
#    does not keep it; (b) the bounded count pair on multisets of shapes keeps
#    the product of the halved geometric count law and iid prior shapes, and
#    a one-sided or a restricted death does not; (c) the same composed with
#    the independence steps of learned (alpha, beta) on a grid that includes
#    a near-critical point;
# 2. the capped draw against the exact leaf law of the prior, and its
#    generator consumption when the bound does not act;
# 3. prior recovery under a flat likelihood with a binding bound (with the
#    one-sided redraw as the negative control);
# 4. the count pair under a flat likelihood with a binding bound (one-sided
#    and restricted deaths as the negative controls);
# 6. bit-for-bit identity of fits in which the bound never acts, with a
#    binding bound as the control that the comparison has power;
# 7. the regression of the diagnosed hang (beta near 0 with alpha > 1/2),
#    fixed and learned;
# 8. the warnings, the counters, the keyword, the model rule and fit format
#    13;
# 9. a seeded two-chain fit in which the bound acts does not depend on the
#    number of threads.
#
# Test 5 (the joint Geweke check with a binding bound) is in
# test_softbart_addendum.jl, whose harness it reruns.
#
# Seeds are fixed and were not selected. Thresholds: 5 Monte Carlo standard
# errors (batch means) with a separate bound on each standard error; a
# negative control must exceed 5 of its own standard errors.

using LinearAlgebra: I, lu
using StableRNGs: StableRNG
using Statistics: mean, std
using SHA: sha256
using Base.CoreLogging: Warn   # Logging is not a test dependency

@testset "soft trees: the bound on the proposals" begin
    S = BART
    report(label, values...) = REFERENCE_MODE.progress &&
        println(stderr, "  soft bound, ", label, ": ", values...)
    round3(x) = round(x; sigdigits = 3)

    # The exact law of the leaf count of the branching-process prior with
    # q(d) = alpha (1 + d)^-beta, P(L = k) for k = 0..K (independent of the
    # package): the generating function G_d(z) = (1 - q_d) z + q_d G_{d+1}(z)^2
    # truncated at degree K (a tree with at most K leaves has depth < K).
    function leaf_pmf(alpha, beta, K)
        q(d) = alpha * (1 + d)^(-beta)
        G = zeros(K + 1)
        G[2] = 1 - q(K)
        for d in (K - 1):-1:0
            H = zeros(K + 1)
            for i in 1:(K + 1), j in 1:(K + 2 - i)
                H[i + j - 1] += G[i] * G[j]
            end
            G = q(d) .* H
            G[2] += 1 - q(d)
        end
        return G[2:end]          # P(L = 1), ..., P(L = K)
    end

    # Batch-means mean and standard error of the rows of `chains x draws`.
    function batch_mean(x::AbstractMatrix; nb = 25)
        len = size(x, 2) ÷ nb
        means = [mean(x[c, ((b - 1) * len + 1):(b * len)]) for c in axes(x, 1) for b in 1:nb]
        return mean(means), std(means) / sqrt(length(means))
    end

    # Settings of a sampler (positional), with the bound `cap`.
    settings(;
        T = 3, alpha = 0.95, beta = 0.5, update_bandwidth = true,
        update_sigma_mu = false, sigma = 1.0, sigma_mu = 0.5, P = 2, update_alpha = false,
        update_beta = false, update_ntrees = false, q = 0.5, cap = typemax(Int)
    ) =
        S._SoftSettings(
        T, alpha, beta, 0.4, 0.7, log(5.0), 0.1, 10.0, update_bandwidth,
        false, update_sigma_mu, false, 1, Float64(P), (0.5, 1.0), sigma, sigma_mu,
        update_alpha, update_beta, false, update_ntrees, q, 1.0, cap
    )

    # ─── 1. Exhaustive checks on tree shapes ───────────────────────────────

    # Shapes of a branching prior truncated at depth D: `:leaf` or (left,
    # right). Their prior is the branching process with q(D) = 0.
    function shapes(d, D)
        d == D && return Any[:leaf]
        sub = shapes(d + 1, D)
        return vcat(Any[:leaf], Any[(l, r) for l in sub for r in sub])
    end
    nleaves(t) = t === :leaf ? 1 : nleaves(t[1]) + nleaves(t[2])
    function logprior(t, d, a, b, D)
        q = d >= D ? 0.0 : a * (1 + d)^(-b)
        t === :leaf && return log1p(-q)
        return log(q) + logprior(t[1], d + 1, a, b, D) + logprior(t[2], d + 1, a, b, D)
    end
    births(t) = t === :leaf ? Any[(:leaf, :leaf)] :
        vcat(Any[(x, t[2]) for x in births(t[1])], Any[(t[1], x) for x in births(t[2])])
    isnog(t) = t !== :leaf && t[1] === :leaf && t[2] === :leaf
    deaths(t) = t === :leaf ? Any[] : isnog(t) ? Any[:leaf] :
        vcat(Any[(x, t[2]) for x in deaths(t[1])], Any[(t[1], x) for x in deaths(t[2])])
    nnogs(t) = t === :leaf ? 0 : isnog(t) ? 1 : nnogs(t[1]) + nnogs(t[2])
    # Depth counts of a shape (branches and leaves by depth + 1), the leaves at
    # depth D left out: their factor 1 - q(D) is 1 under the truncated prior.
    function depth_counts(t, D)
        branches, leaves = zeros(Int, D + 1), zeros(Int, D + 1)
        walk(u, d) = u === :leaf ? (d < D && (leaves[d + 1] += 1)) :
            (branches[d + 1] += 1; walk(u[1], d + 1); walk(u[2], d + 1))
        walk(t, 0)
        return branches, leaves
    end

    # The stationary vector of the transition matrix P.
    function stationary(P)
        n = size(P, 1)
        A = Matrix(P' - I)
        A[end, :] .= 1.0
        b = zeros(n)
        b[end] = 1.0
        return lu(A) \ b
    end

    # One tree's kernel on shapes at (a, b): the redraw (probability 0.4 of
    # the package's settings, proposal from the prior, acceptance
    # min(1, M'/M) times the package's `_soft_cap_admissible`, or the
    # one-sided rule) followed by birth or death with the package's
    # `_soft_move_probabilities` (a change is the identity on shapes); the
    # target is p(T) exp(g L(T)). Returns (R, BD).
    function shape_kernels(S_, lp, lm, N, mode)
        n = length(S_)
        idx = Dict(s => i for (i, s) in enumerate(S_))
        st = settings()
        L = nleaves.(S_)
        R = zeros(n, n)
        for i in 1:n, j in 1:n
            i == j && continue
            h = mode === :exact ? S._soft_cap_admissible(L[i], L[j], N) :
                mode === :one_sided ? S._soft_cap_admissible(1, L[j], N) : true
            R[i, j] = st.redraw_probability * exp(lp[j]) * min(1.0, exp(lm[j] - lm[i])) * h
        end
        for i in 1:n
            R[i, i] = 1 - sum(R[i, :])
        end
        BD = zeros(n, n)
        for i in 1:n
            t = S_[i]
            pb, pd, _ = S._soft_move_probabilities(st, L[i])
            for u in births(t)
                haskey(idx, u) || continue     # a branch at depth D: prior zero
                j = idx[u]
                r = exp(lp[j] + lm[j] - lp[i] - lm[i]) *
                    (S._soft_move_probabilities(st, L[i] + 1)[2] / nnogs(u)) / (pb / L[i])
                BD[i, j] += pb / L[i] * min(1.0, r)
            end
            for u in deaths(t)
                j = idx[u]
                r = exp(lp[j] + lm[j] - lp[i] - lm[i]) *
                    (S._soft_move_probabilities(st, L[i] - 1)[1] / (L[i] - 1)) /
                    (pd / nnogs(t))
                BD[i, j] += pd / nnogs(t) * min(1.0, r)
            end
            BD[i, i] = 1 - sum(BD[i, :])
        end
        return R, BD
    end

    @testset "1(a) redraw with birth and death on shapes" begin
        D = 4
        S4 = shapes(0, D)
        @test length(S4) == 677
        for (a, b, g, N) in ((0.95, 0.5, 0.3, 3), (0.95, 0.2, 0.0, 4), (0.6, 0.0, 0.5, 2))
            lp = [logprior(s, 0, a, b, D) for s in S4]
            lm = [g * nleaves(s) for s in S4]
            target = exp.(lp .+ lm)
            target ./= sum(target)
            R, BD = shape_kernels(S4, lp, lm, N, :exact)
            err = maximum(abs.(stationary(R * BD) .- target))
            balance = maximum(abs.(target .* R .- (target .* R)'))
            @test err <= 1.0e-12
            @test balance <= 1.0e-15
            # The bound binds: most of the target is over it.
            @test sum(target[nleaves.(S4) .> N]) > 0.5
            # Negative control: the one-sided rule changes the stationary law.
            R1, _ = shape_kernels(S4, lp, lm, N, :one_sided)
            control = maximum(abs.(stationary(R1 * BD) .- target))
            @test control >= 0.1
            report(
                "1(a) ($a, $b, $g, N = $N)", "max |stat - pi| ", round3(err),
                ", redraw balance ", round3(balance), ", one-sided ", round3(control)
            )
        end
    end

    @testset "1(b) the count pair on multisets" begin
        # Multisets of shapes of depth at most 2 (five shapes, 1 to 4 leaves),
        # with 1 to Tmax trees; a flat likelihood. The count pair: a birth
        # (probability 1, or 1/2 from T >= 2) draws a shape from the prior and
        # is accepted with min(1, 1 - q); a death (probability 1/2 from T >= 2)
        # removes an element chosen uniformly among all T and is accepted with
        # min(1, 1 / (1 - q)); both times 1{L(t*) <= N} and the symmetric
        # truncation 1{T' <= Tmax}. Each sweep then applies the one-tree
        # kernel of 1(a) to an element chosen uniformly. Target: P~(T) with
        # the mass at T = 1 halved, times iid prior shapes.
        D, a, b, q, N, Tmax = 2, 0.95, 0.5, 0.5, 2, 5
        S2 = shapes(0, D)
        K = length(S2)
        @test K == 5
        lp = [logprior(s, 0, a, b, D) for s in S2]
        L = nleaves.(S2)
        R, BD = shape_kernels(S2, lp, zeros(K), N, :exact)
        Ktree = R * BD
        # States: sorted tuples of shape indices.
        states = Vector{Vector{Int}}()
        function grow(prefix, start)
            isempty(prefix) || push!(states, copy(prefix))
            length(prefix) == Tmax && return
            for k in start:K
                grow(vcat(prefix, k), k)
            end
        end
        grow(Int[], 1)
        index = Dict(s => i for (i, s) in enumerate(states))
        n = length(states)
        Ptilde(T) = T == 1 ? q / 2 : q * (1 - q)^(T - 1)
        logmultinomial(s) = sum(log, 1:length(s); init = 0.0) -
            sum(k -> sum(log, 1:count(==(k), s); init = 0.0), unique(s))
        target = [Ptilde(length(s)) * exp(logmultinomial(s) + sum(lp[s])) for s in states]
        target ./= sum(target)
        add(s, k) = sort(vcat(s, k))
        remove(s, pos) = deleteat!(copy(s), pos)
        function count_kernel(death)
            C = zeros(n, n)
            for (i, s) in enumerate(states)
                T = length(s)
                pbirth = T == 1 ? 1.0 : 0.5
                if T < Tmax
                    for k in 1:K
                        S._soft_cap_admissible(1, L[k], N) || continue
                        C[i, index[add(s, k)]] += pbirth * exp(lp[k]) * min(1.0, 1 - q)
                    end
                end
                if T >= 2
                    if death === :restricted
                        small = findall(k -> L[k] <= N, s)
                        for pos in small
                            C[i, index[remove(s, pos)]] += 0.5 / length(small)
                        end
                    else
                        for pos in 1:T
                            ok = death === :one_sided ||
                                S._soft_cap_admissible(L[s[pos]], 1, N)
                            ok && (C[i, index[remove(s, pos)]] += 0.5 / T)
                        end
                    end
                end
                C[i, i] += 1 - sum(C[i, :])
            end
            return C
        end
        # The one-tree kernel on a uniformly chosen element.
        E = zeros(n, n)
        for (i, s) in enumerate(states), pos in eachindex(s), k in 1:K
            E[i, index[sort(vcat(remove(s, pos), k))]] += Ktree[s[pos], k] / length(s)
        end
        Tmarginal(v) = [
            sum(v[i] for (i, s) in enumerate(states) if length(s) == T)
                for T in 1:Tmax
        ]
        exact = stationary(count_kernel(:exact) * E)
        err = maximum(abs.(exact .- target))
        @test err <= 1.0e-12
        @test sum(target[i] for (i, s) in enumerate(states) if any(>(N), L[s])) > 0.5
        controls = map((:one_sided, :restricted)) do death
            wrong = stationary(count_kernel(death) * E)
            maximum(abs.(Tmarginal(wrong) .- Tmarginal(target)))
        end
        @test all(>=(0.05), controls)
        report(
            "1(b) $n multisets", "max |stat - pi| ", round3(err),
            ", count marginal one-sided ", round3(controls[1]), ", restricted ",
            round3(controls[2])
        )
    end

    @testset "1(c) composition with learned alpha and beta" begin
        # (alpha, beta) on a grid with a uniform prior, including the
        # near-critical point (0.95, 0.05); per sweep the one-tree kernel of
        # 1(a) at the current (alpha, beta), then the package's ten
        # independence steps of beta and then of alpha, each proposed from
        # its prior on the grid and accepted on the package's
        # `_soft_shape_loglik` of the shape (the truncated prior).
        D, g, N = 4, 0.3, 3
        S4 = shapes(0, D)
        K = length(S4)
        alphas, betas = (0.6, 0.95), (0.05, 0.5, 2.0)
        grid = [(a, b) for a in alphas for b in betas]
        G = length(grid)
        lm = [g * nleaves(s) for s in S4]
        lp = [[logprior(s, 0, a, b, D) for s in S4] for (a, b) in grid]
        counts = [depth_counts(s, D) for s in S4]
        for (k, s) in enumerate(S4), (j, (a, b)) in enumerate(grid)
            @test S._soft_shape_loglik(counts[k]..., a, b) ≈ lp[j][k] atol = 1.0e-12
        end
        st = (i, j) -> (j - 1) * K + i      # state (shape i, grid point j)
        n = K * G
        Tree = zeros(n, n)
        for j in 1:G
            R, BD = shape_kernels(S4, lp[j], lm, N, :exact)
            Tree[st.(1:K, j), st.(1:K, j)] = R * BD
        end
        function step(move)
            M = zeros(n, n)
            for i in 1:K, j in 1:G
                a, b = grid[j]
                props = move === :beta ? [findfirst(==((a, b2)), grid) for b2 in betas] :
                    [findfirst(==((a2, b)), grid) for a2 in alphas]
                for j2 in props
                    j2 == j && continue
                    r = exp(
                        S._soft_shape_loglik(counts[i]..., grid[j2]...) -
                            S._soft_shape_loglik(counts[i]..., a, b)
                    )
                    M[st(i, j), st(i, j2)] += min(1.0, r) / length(props)
                end
                M[st(i, j), st(i, j)] = 1 - sum(M[st(i, j), :])
            end
            return M^S._SOFT_DEPTH_STEPS
        end
        P = Tree * step(:beta) * step(:alpha)
        target = [exp(lp[j][i] + lm[i]) for j in 1:G for i in 1:K]
        target ./= sum(target)
        err = maximum(abs.(stationary(P) .- target))
        @test err <= 1.0e-12
        report("1(c) $n states", "max |stat - pi| ", round3(err))
    end

    # ─── 2. The capped draw ──────────────────────────────────────────────

    @testset "2. the capped draw against the exact leaf law" begin
        a, b, N, ndraws = 0.95, 0.5, 4, 100_000
        st = settings(; T = 1, alpha = a, beta = b, P = 1)
        s = S._SoftSampler(
            rand(StableRNG(201), 5, 1), zeros(5), nothing, 0.0, [1], st,
            Xoshiro(202)
        )
        pmf = leaf_pmf(a, b, 64)
        over_exact = 1 - sum(pmf[1:N])
        @test isapprox(over_exact, 0.687; atol = 5.0e-4)
        sizes = zeros(Int, ndraws)
        for d in 1:ndraws
            t = S._soft_draw_tree(s, 0.1, N)
            sizes[d] = t === nothing ? 0 : S._soft_nleaves(t)
        end
        z = map(
            (
                (over_exact, mean(sizes .== 0)),
                ((pmf[k], mean(sizes .== k)) for k in 1:N)...,
            )
        ) do (p, observed)
            (observed - p) / sqrt(p * (1 - p) / ndraws)
        end
        @test all(x -> abs(x) < 5, z)
        report("2 capped draw", "z (over, 1..4) ", round.(z; digits = 2))
        # Where the bound does not act, the draw and the generator are those
        # of the unbounded draw; one leaf fewer abandons it.
        same(t, u) = all(getfield(t, f) == getfield(u, f) for f in fieldnames(S._SoftTree))
        for _ in 1:300
            start = copy(s.rng)
            free = S._soft_draw_tree(s, 0.1)
            after = copy(s.rng)
            Lf = S._soft_nleaves(free)
            copy!(s.rng, start)
            capped = S._soft_draw_tree(s, 0.1, Lf)
            @test capped !== nothing && same(capped, free) && s.rng == after
            if Lf > 1
                copy!(s.rng, start)
                @test S._soft_draw_tree(s, 0.1, Lf - 1) === nothing
            end
            copy!(s.rng, after)
        end
    end

    # Per-draw fraction of trees with 1, ..., 6 and at least 7 leaves, as
    # `chains x draws` matrices, from forests (draws x chains).
    function leaf_fractions(forests)
        cat(L) = min(L, 7)
        return [
            permutedims(
                [
                    count(t -> cat(S._soft_nleaves(t)) == c, f) / length(f)
                        for f in forests
                ]
            ) for c in 1:7
        ]
    end
    prior_categories(a, b) = (p = leaf_pmf(a, b, 64); vcat(p[1:6], 1 - sum(p[1:6])))

    # ─── 3. Prior recovery under a flat likelihood ─────────────────────────

    @testset "3. prior recovery with a binding bound" begin
        a, b, N = 0.95, 0.5, 4
        exact = prior_categories(a, b)
        X = rand(StableRNG(301), 20, 2)
        y = randn(StableRNG(302), 20)
        # Four chains of 60,000 draws, lengthened from one of 30,000 (the
        # note's run), whose standard errors (to 0.017) exceeded their bound.
        fit = @test_logs (:warn, r"proposal_max_leaves = 4") bart_soft(
            X, y; ntrees = 5,
            sigma_hat = 1.0e6, update_sigma = false, alpha = a, beta = b, sparse = false,
            proposal_max_leaves = N, nburn = 1000, nsave = 60_000, nchains = 4, seed = 303
        )
        @test fit.proposal_max_leaves == N
        events = proposal_cap_events(fit)
        @test all(>(0), events[:redraw_proposal]) && all(>(0), events[:redraw_current])
        F = leaf_fractions(fit.forests)
        z = map(1:7) do c
            est, se = batch_mean(F[c]; nb = 50)
            @test se < 0.01
            (est - exact[c]) / se
        end
        @test all(x -> abs(x) < 5, z)
        # Trees over the bound keep their prior frequency: the target is not
        # truncated.
        over = sum(F[c] for c in 5:7)
        est, se = batch_mean(over; nb = 50)
        @test se < 0.01
        zover = (est - (1 - sum(leaf_pmf(a, b, 64)[1:N]))) / se
        @test abs(zover) < 5
        report(
            "3 prior recovery", "z (1..6, >= 7) ", round.(z; digits = 2), ", over ",
            round(zover; digits = 2), " (", round3(est), "), events ", events
        )
        # Negative control: the one-sided redraw, the same model, one chain of
        # 30,000 draws.
        st = settings(;
            T = 5, alpha = a, beta = b, sigma = 1.0e6,
            sigma_mu = 3 / (2 * sqrt(5)), update_sigma_mu = true, cap = N
        )
        s = S._SoftSampler(fit.X, zeros(20), nothing, 0.0, [1, 2], st, S._chain_rng(UInt64(303), 1))
        forests = Matrix{Vector{S._SoftTree}}(undef, 30_000, 1)
        for d in 1:31_000
            S._soft_iterate!(s; redraw = :one_sided)
            d > 1000 && (forests[d - 1000, 1] = [copy(t) for t in s.trees])
        end
        bad = leaf_fractions(forests)
        zbad = map(1:7) do c
            est, se = batch_mean(bad[c]; nb = 50)
            abs(est - exact[c]) / se
        end
        @test maximum(zbad) > 5
        report("3 one-sided control", "max |z| ", round(maximum(zbad); digits = 1))
    end

    # ─── 4. The count pair under a flat likelihood ─────────────────────────

    @testset "4. the count pair with a binding bound" begin
        a, b, q, N, T0 = 0.95, 0.5, 0.5, 2, 3
        exact_leaves = prior_categories(a, b)
        exact_T = [1 / 3, 1 / 3, 1 / 6, 1 / 12, 1 / 24]
        X = rand(StableRNG(401), 10, 2)
        st = settings(;
            T = T0, alpha = a, beta = b, sigma = 1.0e6, sigma_mu = 0.5,
            update_sigma_mu = true, q = q, cap = N
        )
        # With N = 2 the count mixes slowly (a birth is accepted only for a
        # tree of at most 2 leaves, prior probability 0.15, and a tree over
        # the bound leaves only by shrinking first): 150,000 draws a chain,
        # lengthened from 15,000, whose standard errors (to 0.02) exceeded
        # their bound.
        function run(death; nchains = 4, warm = 500, nsave = 150_000)
            Tdraws = zeros(Int, nchains, nsave)
            forests = Matrix{Vector{S._SoftTree}}(undef, nsave, nchains)
            for c in 1:nchains
                s = S._SoftSampler(
                    X, zeros(10), nothing, 0.0, [1, 2], st,
                    S._chain_rng(UInt64(402), c)
                )
                s.proposed[:ntrees] = 0
                s.accepted[:ntrees] = 0
                for d in 1:(warm + nsave)
                    S._soft_iterate!(s)
                    S._soft_ntrees_move!(s; death)
                    if d > warm
                        Tdraws[c, d - warm] = length(s.trees)
                        forests[d - warm, c] = [copy(t) for t in s.trees]
                    end
                end
                death === :exact && c == 1 &&
                    @test s.cap_events[:ntrees_birth] > 0 && s.cap_events[:ntrees_death] > 0
            end
            zT = map(1:5) do T
                est, se = batch_mean(Float64.(Tdraws .== T))
                (abs(est - exact_T[T]) / se, se)
            end
            F = leaf_fractions(forests)
            zL = map(1:7) do c
                est, se = batch_mean(F[c])
                (abs(est - exact_leaves[c]) / se, se)
            end
            return zT, zL
        end
        zT, zL = run(:exact)
        @test all(x -> x[2] < 0.01, zT) && all(x -> x[2] < 0.01, zL)
        @test maximum(first, zT) < 5 && maximum(first, zL) < 5
        report(
            "4 count pair", "max |z| counts ", round(maximum(first, zT); digits = 2),
            ", leaves ", round(maximum(first, zL); digits = 2)
        )
        # Negative controls: a death without the indicator fails on both
        # functionals; a death restricted to the trees within the bound on
        # the count frequencies (the leaf law does not detect it).
        zT, zL = run(:one_sided)
        @test maximum(first, zT) > 5 && maximum(first, zL) > 5
        report(
            "4 one-sided death", "max |z| counts ", round(maximum(first, zT); digits = 1),
            ", leaves ", round(maximum(first, zL); digits = 1)
        )
        zT, zL = run(:restricted)
        @test maximum(first, zT) > 5
        report(
            "4 restricted death", "max |z| counts ", round(maximum(first, zT); digits = 1),
            ", leaves (not asserted) ", round(maximum(first, zL); digits = 1)
        )
    end

    # ─── 6. Bit-for-bit identity where the bound never acts ────────────────

    # Equality of two fits, the forests field by field (`_SoftTree` has no
    # `==`) and the bound itself left out.
    same_tree(t, u) = all(getfield(t, f) == getfield(u, f) for f in fieldnames(S._SoftTree))
    same_forests(A, B) = size(A) == size(B) &&
        all(length(x) == length(y) && all(same_tree.(x, y)) for (x, y) in zip(A, B))
    function same_value(x, y)
        x isa Matrix{Vector{S._SoftTree}} && return same_forests(x, y)
        x isa S._SoftEnsembleDraws && return all(
            f -> same_value(getfield(x, f), getfield(y, f)),
            fieldnames(S._SoftEnsembleDraws)
        )
        x isa Vector{S._SoftColumnMap} &&
            return all(u.kind == v.kind && u.sorted == v.sorted for (u, v) in zip(x, y))
        return isequal(x, y)
    end
    same_fit(a, b) = all(
        f -> f === :proposal_max_leaves || same_value(getfield(a, f), getfield(b, f)),
        fieldnames(typeof(a))
    )
    events_of(fit) = fit isa SoftVaryingFit ? [
            fit.intercept.proposal_cap_events,
            fit.slope.proposal_cap_events,
        ] :
        fit isa SoftPartialLinearFit ? [fit.forest.proposal_cap_events] :
        [fit.proposal_cap_events]
    total_events(fit) = sum(e -> sum(sum, values(e)), events_of(fit))

    @testset "6. bit-for-bit identity of fits in which the bound never acts" begin
        rng = StableRNG(601)
        n = 120
        X = rand(rng, n, 4)
        y = 10 .* sin.(pi .* X[:, 1] .* X[:, 2]) .+ 5 .* X[:, 3] .+ randn(rng, n)
        z = randn(rng, n)
        Z = randn(rng, n, 2)
        run = (nburn = 100, nsave = 50, nchains = 2, seed = 7)
        configurations = (
            cap -> bart_soft(X, y; run..., proposal_max_leaves = cap),
            cap -> bart_soft(
                X, y; run..., update_ntrees = true, update_alpha = true,
                proposal_max_leaves = cap
            ),
            cap -> bart_soft(
                X, y; run..., update_beta = true, update_alpha = true,
                update_ntrees = true, proposal_max_leaves = cap
            ),
            cap -> bart_soft_varying(X, z, y; run..., proposal_max_leaves = cap),
            cap -> bart_soft_partial_linear(X, Z, y; run..., proposal_max_leaves = cap),
        )
        for f in configurations
            bounded = f(256)
            free = f(nothing)
            @test bounded.proposal_max_leaves == 256 && free.proposal_max_leaves === nothing
            @test same_fit(bounded, free)
            @test total_events(bounded) == 0
            @test all(e -> all(v -> length(v) == 2, values(e)), events_of(bounded))
            # The comparison has power: a binding bound changes the fit.
            tight = @test_logs (:warn, r"proposal_max_leaves = 4") match_mode = :any f(4)
            @test total_events(tight) > 0
            @test !same_fit(tight, free)
            report(
                "6 identity", typeof(free), ": identical at 256 with 0 events; N = 4: ",
                total_events(tight), " events, differs"
            )
        end
    end

    # ─── 7. The diagnosed hang ───────────────────────────────────────────

    # A Friedman-type response with n = 100 rows and five predictors.
    hang_data() = let rng = StableRNG(701)
        X = rand(rng, 100, 5)
        y = 10 .* sin.(pi .* X[:, 1] .* X[:, 2]) .+ 20 .* (X[:, 3] .- 0.5) .^ 2 .+
            10 .* X[:, 4] .+ 5 .* X[:, 5] .+ randn(rng, 100)
        (X, y)
    end
    hang_fit(; kw...) = bart_soft(
        hang_data()...; ntrees = 20, alpha = 0.58, beta = 0.0215,
        nburn = 50, nsave = 50, seed = 702, kw...
    )

    @testset "7. regression of the diagnosed hang" begin
        # At (0.58, 0.0215) P(L > 1024) = 0.20 for each redraw: without the
        # bound this does not terminate. No wall-clock assertion; a
        # regression shows as the suite's time-out. The recorded trees may
        # exceed the bound through births, so no assertion is made on them.
        @test 1 - sum(leaf_pmf(0.58, 0.0215, 1024)) > 0.19
        fixed = @test_logs (:warn, r"proposal_max_leaves = 256") hang_fit()
        @test proposal_cap_events(fixed)[:redraw_proposal][1] > 0
        learned = @test_logs (:warn, r"expected") match_mode = :any hang_fit(
            update_beta = true,
            update_alpha = true
        )
        @test sum(sum, values(proposal_cap_events(learned))) > 0
        @test size(learned.tree_beta) == (50, 1) && all(learned.tree_beta .>= 0)
        report(
            "7 hang", "fixed ", proposal_cap_events(fixed), "; learned ",
            proposal_cap_events(learned), ", beta in ", extrema(learned.tree_beta)
        )
    end

    # ─── 8. Counters, warnings, keyword, model rule and format ─────────────

    @testset "8. warnings, counters, keyword, model rule and fit format 13" begin
        X, y = hang_data()
        # A fit in which the bound acts warns once, naming the keyword and the
        # counts; one in which it does not is silent.
        @test_logs (:warn, r"proposal_max_leaves = 256(.|\n)*redraw_proposal: chain 1") hang_fit()
        @test_logs min_level = Warn bart_soft(X, y; ntrees = 5, nburn = 20, nsave = 10, seed = 3)
        # The fixed-prior warning does not call the events expected; the
        # learned one does.
        logger = Test.TestLogger(min_level = Warn)
        Base.CoreLogging.with_logger(() -> hang_fit(), logger)
        @test length(logger.logs) == 1 && !occursin("expected", logger.logs[1].message)
        # The live sampler warns on the first call in which the counts rise
        # and on no later call; the accessor returns the rising counts.
        s = SoftSampler(X, y; ntrees = 20, alpha = 0.58, beta = 0.0215, seed = 703)
        @test all(iszero, values(proposal_cap_events(s)))
        first_rise = nothing
        warned = 0
        previous = 0
        for call in 1:30
            logger = Test.TestLogger(min_level = Warn)
            Base.CoreLogging.with_logger(() -> sample!(s, 1), logger)
            total = sum(values(proposal_cap_events(s)))
            @test total >= previous
            if total > previous && first_rise === nothing
                first_rise = call
                @test length(logger.logs) == 1 &&
                    occursin("proposal_max_leaves", logger.logs[1].message)
            else
                @test isempty(logger.logs)
            end
            previous = total
        end
        @test first_rise !== nothing && previous > 0 && s.cap_warned
        @test occursin("proposal-bound events", sprint(show, s))
        @test proposal_cap_events(s) isa Dict{Symbol, Int}
        @test Set(keys(proposal_cap_events(s))) == Set(S._SOFT_CAP_KINDS)
        # The keyword: refused values name what was received; `nothing` is
        # accepted and recorded.
        for v in (0, -1, 2.5, true, :auto)
            @test_throws "proposal_max_leaves" bart_soft(
                X, y; ntrees = 2, nburn = 1, nsave = 1,
                proposal_max_leaves = v
            )
            @test_throws ArgumentError bart_soft(
                X, y; ntrees = 2, nburn = 1, nsave = 1,
                proposal_max_leaves = v
            )
            @test_throws ArgumentError SoftSampler(X, y; proposal_max_leaves = v)
            @test_throws ArgumentError bart_soft_varying(
                X, X[:, 1], y; nburn = 1, nsave = 1,
                proposal_max_leaves = v
            )
            @test_throws ArgumentError bart_soft_partial_linear(
                X[:, 1:3], X[:, 4], y;
                nburn = 1, nsave = 1, proposal_max_leaves = v
            )
        end
        @test_throws "got 2.5" bart_soft(X, y; nburn = 1, nsave = 1, proposal_max_leaves = 2.5)
        @test_throws "got -1" bart_soft(X, y; nburn = 1, nsave = 1, proposal_max_leaves = -1)
        free = bart_soft(X, y; ntrees = 2, nburn = 1, nsave = 1, proposal_max_leaves = nothing)
        @test free.proposal_max_leaves === nothing
        # The model rule: beta = 0 is refused with alpha > 1/2 or a learned
        # alpha (also as the starting value under update_beta), naming the
        # values; beta = 0 with alpha = 1/2 runs under the bound.
        @test_throws "beta = 0 with alpha = 0.95" bart_soft(
            X, y; beta = 0, nburn = 1,
            nsave = 1
        )
        @test_throws "update_alpha = true" bart_soft(
            X, y; beta = 0.0, alpha = 0.7,
            update_alpha = true, nburn = 1, nsave = 1
        )
        @test_throws "beta = 0.0 with alpha = 0.8" bart_soft(
            X, y; beta = 0.0, alpha = 0.8,
            update_beta = true, nburn = 1, nsave = 1
        )
        for f in (
                () -> SoftSampler(X, y; beta = 0),
                () -> bart_soft_varying(X, X[:, 1], y; beta = 0, nburn = 1, nsave = 1),
                () -> bart_soft_partial_linear(
                    X[:, 1:3], X[:, 4], y; beta = 0, nburn = 1,
                    nsave = 1
                ),
            )
            @test_throws ArgumentError f()
        end
        half = bart_soft(
            X, y; ntrees = 5, beta = 0, alpha = 0.5, nburn = 20, nsave = 10,
            seed = 4, proposal_max_leaves = 64
        )
        @test half isa SoftFit
        # Fit format 13: the bound and the per-ensemble counts are kept by a
        # round trip; a record of format 12 loads with no bound and zero
        # counts, one per chain, in every ensemble.
        fixed = hang_fit(nchains = 2)
        Z = hcat(X[:, 5], X[:, 4])
        run = (
            ntrees = 20, alpha = 0.58, beta = 0.0215, nburn = 10, nsave = 5, seed = 704,
            nchains = 2,
        )
        v = bart_soft_varying(X[:, 1:3], X[:, 4], y; run..., proposal_max_leaves = 128)
        pl = bart_soft_partial_linear(X[:, 1:3], Z, y; run...)
        @test sum(sum, values(proposal_cap_events(v).slope)) > 0
        @test proposal_cap_events(pl) == pl.forest.proposal_cap_events
        @test occursin("proposal-bound events", sprint(show, v))
        for fit in (fixed, v, pl), format in (:binary, :json)
            io = IOBuffer()
            save_fit(io, fit; format = format)
            back = load_fit(seekstart(io))
            @test back.proposal_max_leaves === fit.proposal_max_leaves
            @test events_of(back) == events_of(fit)
            @test isequal(S._fit_document(back)["fit"], S._fit_document(fit)["fit"])
        end
        @test v.proposal_max_leaves == 128 && pl.proposal_max_leaves == 256
        for fit in (fixed, v, pl)
            document = S._fit_document(fit)
            @test document["version"] == 16 == S._FIT_FORMAT_VERSION
            old = deepcopy(document)
            old["version"] = 12
            S._strip_added_fields!(old["fit"], 12)
            twelve = S._fit_from_document(old)
            @test twelve.proposal_max_leaves === nothing
            for e in events_of(twelve)
                @test Set(keys(e)) == Set(S._SOFT_CAP_KINDS)
                @test all(==(zeros(Int, 2)), values(e))
            end
            # A format-12 record already holding a field of format 13 is damaged.
            bad = deepcopy(document)
            bad["version"] = 12
            @test_throws ArgumentError S._fit_from_document(bad)
        end
        @test S._FIT_FORMAT_VERSIONS_READ[end - 3] == 13
        @test S._FIELDS_ADDED[end - 3] == (13 => S._FIELDS_ADDED_V13)
    end

    # ─── 9. Threads ──────────────────────────────────────────────────────

    @testset "9. a binding two-chain fit does not depend on the threads" begin
        code = """
        using BayesianAdditiveRegressionTrees, SHA, StableRNGs
        using Base.CoreLogging: with_logger, NullLogger
        X, y = let rng = StableRNG(701)
            X = rand(rng, 100, 5)
            y = 10 .* sin.(pi .* X[:, 1] .* X[:, 2]) .+ 20 .* (X[:, 3] .- 0.5) .^ 2 .+
                10 .* X[:, 4] .+ 5 .* X[:, 5] .+ randn(rng, 100)
            (X, y)
        end
        f = with_logger(NullLogger()) do
            bart_soft(X, y; ntrees = 20, alpha = 0.58, beta = 0.0215, nburn = 50, nsave = 50,
                seed = 702, nchains = 2)
        end
        e = proposal_cap_events(f)
        counts = vcat((e[k] for k in sort!(collect(keys(e))))...)
        p = predict(f, X; draws = true)
        print(Threads.nthreads(), " ", sum(counts) > 0, " ",
            bytes2hex(sha256(reinterpret(UInt8, vcat(vec(f.sigma), vec(p), Float64.(counts),
                Float64.(vec(f.nleaves)))))))
        """
        project = Base.active_project()
        outputs = map((1, 2)) do threads
            cmd = addenv(
                `$(Base.julia_cmd()) --project=$project -e $code`,
                "JULIA_NUM_THREADS" => string(threads)
            )
            read(cmd, String)
        end
        one, two = split.(outputs)
        @test one[1] == "1" && two[1] == "2"
        @test one[2] == two[2] == "true"
        @test one[3] == two[3] && length(one[3]) == 64
        report("9 threads", outputs)
    end
end
