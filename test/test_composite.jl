# The composite model of backlog gap 4 (`bart_composite`, src/composite.jl;
# derivation design note specs/composite-model-conditionals):
#
# - every block's conditional given the chain's own state, against closed
#   forms computed here from the trees, effects and variance forest;
# - an exact posterior by enumeration of one basis tree with random
#   intercepts, weights and a fixed noise variance, with the random-effects
#   variance parameters integrated by quadrature;
# - Geweke joint-distribution tests (successive-conditional) of three
#   compositions, each with a negative control;
# - reductions: with components switched off, the draws of `bart`,
#   `bart_basis`, `bart_random_effects` and `bart_heteroskedastic`, bit for
#   bit;
# - the entry point: refusals, prediction, serialization, shared verbs,
#   threads.
#
# Seeds are fixed and were not selected. Thresholds: 5 Monte Carlo standard
# errors with a separate bound on each standard error.

using LinearAlgebra: Symmetric, cholesky, logdet, I, dot, Diagonal, diagm, det
using Random: Xoshiro

const CM_Z = 5.0

function cm_report(label, z)
    get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
        println("  composite, ", label, ": worst |z| = ", round(z; digits = 2))
    return nothing
end

# Batch means of the functionals returned by `step!()`: (estimate, mcse).
function cm_batch_means(step!, nfun; batches = 40, len = 5_000)
    means = zeros(batches, nfun)
    for b in 1:batches, _ in 1:len
        means[b, :] .+= step!() ./ len
    end
    return m3_batch_summary(means)
end

# Largest |z| over the functionals and whether every standard error is within
# its bound; indicators (the first `nprob`) of exact probability at most 1e-3
# are held to an absolute bound instead.
function cm_worst(estimate, mcse, exact, bound; nprob = 0)
    z = abs.(estimate .- exact) ./ max.(mcse, 1.0e-12)
    rare = [j <= nprob && exact[j] <= 1.0e-3 for j in eachindex(exact)]
    return maximum(z[.!rare]), all(mcse .<= bound) && all(estimate[rare] .< 5.0e-3)
end

# The prior of the number of leaves of one tree (1..maxleaves).
function cm_leaf_count_prior(X, cutpoints, alpha, beta, max_depth, maxleaves)
    support = TreeReference.Support(
        Matrix{Float64}(X), deepcopy(cutpoints), alpha, beta,
        max_depth, 1, ones(size(X, 2))
    )
    p = zeros(maxleaves)
    for (tree, q) in TreeReference.enumerate_trees(support)
        p[cm_nleaves(tree)] += q
    end
    return p
end
cm_nleaves(::Nothing) = 1
cm_nleaves(tree::Tuple) = cm_nleaves(tree[3]) + cm_nleaves(tree[4])
cm_leafcount(tree) = count(Returns(true), BART.leaves(tree))
cm_indicators(k, n) = [Float64(k == j) for j in 1:n]

# The fit of one tree at every training row (constant leaves).
cm_tree_fit(tree, bins) = [tree.value[BART.leaf_node(tree, bins, i)] for i in axes(bins, 1)]

# The mean forest's fit at the training rows on the transformed scale.
function cm_mean_fit(mean::BARTSampler)
    bins = mean.data.bins
    return reduce(+, (cm_tree_fit(t.tree, bins) for t in mean.trees))
end
function cm_mean_fit(mean::BasisSampler)
    bins = mean.data.bins
    f = zeros(size(bins, 1))
    for (state, beta) in zip(mean.trees, mean.coefficients), i in axes(bins, 1)
        leaf = BART.leaf_node(state.tree, bins, i)
        f[i] += dot(mean.basis[i, :], beta[:, leaf])
    end
    return f
end
cm_log_variance(ch) = ch.ve === nothing ? zeros(length(ch.effects)) :
    reduce(+, (cm_tree_fit(t.tree, ch.mean.data.bins) for t in ch.ve.trees))

# The standardized squared residuals lambda_i (y*_i - f_i - u_i)^2 / v of the
# response the sweep saw, with f recomputed from the trees and u from the
# effects (not from the residual cache), each of mean one under the joint.
# Recorded after the sweep and before the data are redrawn: after the redraw
# no statistic can see a prior-only move along a wrong direction (design
# note specs/rfx-level-ridge-and-detection, test item 4).
function cm_residual_stats(ch, ystar, omega, v)
    lambda = omega .* exp.(-cm_log_variance(ch))
    return lambda .* (ystar .- cm_mean_fit(ch.mean) .- ch.effects) .^ 2 ./ v
end

# Gaussian conditioning: x ~ N(0, S), r = Z x + e, e ~ N(0, Sigma).
function cm_conditioned(S, Z, r, Sigma)
    K = Z * S * Z' + Sigma
    return (S * Z' * (K \ r), S - S * Z' * (K \ (Z * S)))
end

cm_lognormal(r, K) = -0.5 * (length(r) * log(2pi) + logdet(Symmetric(K)) + dot(r, K \ r))

@testset "composite model (backlog gap 4)" begin
    n = 12
    X = reshape(collect(0.0:(n - 1)), n, 1)
    y = [0.4, -0.3, 0.9, 1.2, -0.5, 0.1, 0.7, 1.5, -0.2, 0.3, 1.1, 0.6]
    groups = repeat(["a", "b", "c"], 4)
    omega = [0.5, 2.0, 1.0, 3.0, 0.6, 1.4, 0.8, 2.5, 1.2, 0.7, 1.9, 1.1]
    W = hcat(ones(n), collect(range(-1.0, 1.0; length = n)))
    cuts = [[2.5, 5.5, 8.5]]

    @testset "the blocks' inputs and conditionals given the chain's state" begin
        for basis in (nothing, W[:, 2:2])
            prep = BART._composite_prepare(
                X, y, 1; basis, groups, rfx_basis = W,
                ntrees_variance = 2, weights = omega, ntrees = 3, cutpoints = cuts,
                variance_min_leaf_n = 1, seed = 3
            )
            ch = BART._CompositeChain(prep.spec, prep.first)
            for _ in 1:30
                BART._composite_sweep!(ch)
            end
            mean = ch.mean
            ystar = mean.data.y
            u = copy(ch.effects)
            f = cm_mean_fit(mean)
            gl = cm_log_variance(ch)
            lambda = omega .* exp.(-gl)
            # Step 5 used the precisions of the new g; the mean forest receives
            # them at the start of the next sweep (its first two calls).
            @test ch.rfx.precision ≈ lambda rtol = 1.0e-12
            BART._composite_precisions!(ch.precision, ch)
            BART._composite_set_precision!(mean, ch.precision)
            # Step 1: the residual is y* - u - f and the precisions omega exp(-g).
            @test mean.residual ≈ ystar .- u .- f atol = 1.0e-10
            precision = basis === nothing ? mean.workspace.weights : mean.precision
            @test precision ≈ lambda rtol = 1.0e-12
            # The integrated leaf likelihood of a split, with tree 1's fit added
            # back, against the dense normal marginal of the partial residual.
            sigma2 = Float64(mean.sigma2)
            if basis === nothing
                tau2 = Float64(mean.tau2)
                r = mean.residual .+ cm_tree_fit(mean.trees[1].tree, mean.data.bins)
                V = ones(n, 1)
                S0 = fill(tau2, 1, 1)
                # The package's weighted constant-leaf marginal.
                logm = rows -> leaf_log_marginal(
                    leaf_sufficient_stats(
                        r, collect(rows);
                        weights = lambda
                    ), sigma2, tau2
                )
            else
                BART._basis_apply_fit!(mean, 1, 1.0)
                r = copy(mean.residual)
                logm = rows -> BART._basis_log_marginal(mean, rows)
                V = mean.basis
                S0 = mean.leaf_covariance
            end
            L, R, A = 1:5, 6:12, 1:12
            dense = rows -> cm_lognormal(
                r[rows],
                sigma2 .* Diagonal(1 ./ lambda[rows]) .+ V[rows, :] * S0 * V[rows, :]'
            )
            @test logm(L) + logm(R) - logm(A) ≈ dense(L) + dense(R) - dense(A) atol = 1.0e-9
            basis === nothing || BART._basis_apply_fit!(mean, 1, -1.0)
            # Step 5: the random effects' conditionals with the partial residual
            # y* - f and noise covariance sigma2 / lambda.
            BART._composite_rfx_inputs!(ch)
            @test ch.partial ≈ ystar .- f atol = 1.0e-10
            st = ch.rfx
            group = st.group
            for g in 1:3
                rows = findall(==(g), group)
                Z = W[rows, :] * diagm(st.alpha)
                want = cm_conditioned(
                    diagm(st.s), Z, ch.partial[rows],
                    sigma2 .* Diagonal(1 ./ lambda[rows])
                )
                got = BART._rfx_group_conditional(st, ch.partial, sigma2, g)
                @test got[1] ≈ want[1] rtol = 1.0e-9 atol = 1.0e-12
                @test got[2] ≈ want[2] rtol = 1.0e-9 atol = 1.0e-12
            end
            Z = vcat([W[i:i, :] .* st.xi[:, group[i]]' for i in 1:n]...)
            want = cm_conditioned(
                Matrix(st.working_variance * I, 2, 2), Z, ch.partial,
                sigma2 .* Diagonal(1 ./ lambda)
            )
            got = BART._rfx_working_conditional(st, ch.partial, sigma2)
            @test got[1] ≈ want[1] rtol = 1.0e-9 atol = 1.0e-12
            @test got[2] ≈ want[2] rtol = 1.0e-9 atol = 1.0e-12
        end
    end

    @testset "the variance block's statistics include the random effect" begin
        prep = BART._composite_prepare(
            X, y, 1; groups, ntrees_variance = 1, weights = omega,
            ntrees = 2, cutpoints = cuts, variance_min_leaf_n = 1, seed = 5
        )
        ch = BART._CompositeChain(prep.spec, prep.first)
        for _ in 1:20
            BART._composite_sweep!(ch)
        end
        mean = ch.mean
        # The first half of a sweep, then the variance step by hand.
        BART._composite_precisions!(ch.precision, ch)
        BART._composite_set_precision!(mean, ch.precision)
        sample!(mean, 1)
        e = mean.data.y .- ch.effects .- cm_mean_fit(mean)
        @test mean.residual ≈ e atol = 1.0e-10
        sigma2 = Float64(mean.sigma2)
        BART._variance_sweep!(Xoshiro(1), ch.ve, mean.residual, sigma2, ch.omega)
        @test ch.ve.s ≈ omega .* e .^ 2 ./ sigma2 rtol = 1.0e-10
    end

    @testset "probit latents have the random effect in their mean" begin
        yb = [1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0]
        prep = BART._composite_prepare(
            X, yb, 1; groups, outcome = ProbitOutcome(;
                offset = 0.2
            ), ntrees = 2, cutpoints = cuts, seed = 7
        )
        ch = BART._CompositeChain(prep.spec, prep.first)
        mean = ch.mean
        # The root-only ensemble (f = 0) and fixed random effects.
        ch.effects .= [-0.8, 0.3, 1.1][ch.rfx.group]
        BART._composite_set_offsets!(ch)
        u = ch.effects
        N = 40_000
        total = zeros(n)
        total2 = zeros(n)
        for _ in 1:N
            BART._draw_latents!(mean)
            z = mean.target .+ 0.2 .+ u
            total .+= z
            total2 .+= z .^ 2
        end
        mz = total ./ N
        se = sqrt.((total2 ./ N .- mz .^ 2) ./ N)
        phi(x) = exp(-x^2 / 2) / sqrt(2pi)
        m = 0.2 .+ u
        want = [
            yb[i] == 1 ? m[i] + phi(m[i]) / BART._normal_cdf(m[i]) :
                m[i] - phi(m[i]) / (1 - BART._normal_cdf(m[i])) for i in 1:n
        ]
        z = maximum(abs.(mz .- want) ./ se)
        cm_report("probit latent mean", z)
        @test z < CM_Z
        @test all(se .< 0.01)
    end

    # ── Exact posterior by enumeration ──────────────────────────────────────
    @testset "exact posterior: basis tree, random intercepts, weights" begin
        m6 = 6
        X6 = reshape(collect(0.0:(m6 - 1)), m6, 1)
        cuts6 = [[1.5, 3.5]]
        g6 = [1, 2, 1, 2, 1, 2]
        w6 = [0.5, 2.0, 1.0, 3.0, 0.6, 1.4]
        v6 = [0.6, 1.4, -0.8, 1.0, 0.3, -1.2]
        y6 = [0.4, -0.6, 0.9, 0.3, -0.5, 1.2]
        sigma2 = 0.4
        vw, a, b = 1.3, 2.0, 1.0
        prep = BART._composite_prepare(
            X6, y6, 1; basis = v6, groups = g6, weights = w6,
            ntrees = 1, cutpoints = cuts6, max_depth = 2, sample_sigma2 = false,
            initial_sigma2 = sigma2, leaf_covariance = fill(0.5, 1, 1), rfx_shape = a,
            rfx_scale = b, working_variance = vw, seed = 11
        )
        ch = BART._CompositeChain(prep.spec, prep.first)
        mean = ch.mean
        ystar = mean.data.y
        tau2 = mean.leaf_covariance[1, 1]
        support = TreeReference.Support(
            X6, cuts6, mean.prior.alpha, mean.prior.beta, 2, 1,
            [1.0]
        )
        leafsets(tree, rows = collect(1:m6)) = tree === nothing ? [rows] :
            vcat(
                leafsets(tree[3], TreeReference.split_rows(support, rows, tree[1], tree[2])[1]),
                leafsets(tree[4], TreeReference.split_rows(support, rows, tree[1], tree[2])[2])
            )
        trees = TreeReference.enumerate_trees(support)
        partitions = unique([sort(leafsets(t)) for (t, _) in trees])
        # Quadrature over (alpha, log s): the random intercepts given (alpha, s)
        # are iid N(0, alpha^2 s); b given everything is Gaussian.
        alphas = range(-7, 7; length = 701)
        logs = range(log(1.0e-4), log(300); length = 600)
        same = [Float64(g6[i] == g6[j]) for i in 1:m6, j in 1:m6]
        noise = Diagonal(sigma2 ./ w6)
        post = zeros(length(partitions))
        eb1 = 0.0
        total = 0.0
        for (tree, prior) in trees
            leaves = sort(leafsets(tree))
            j = findfirst(==(leaves), partitions)
            C = zeros(m6, m6)
            for rows in leaves, i in rows, k in rows
                C[i, k] = tau2 * v6[i] * v6[k]
            end
            for al in alphas, ls in logs
                t = al^2 * exp(ls)
                K = noise + C + t .* same
                F = cholesky(Symmetric(K))
                logp = -al^2 / (2vw) + (-(a + 1) * ls - b / exp(ls)) + ls -
                    0.5 * logdet(F) - 0.5 * dot(ystar, F \ ystar)
                wgt = prior * exp(logp)
                post[j] += wgt
                total += wgt
                # E[b_1 | tree, alpha, s, y] = t * 1{g = 1}' K^-1 y*.
                eb1 += wgt * t * dot(same[:, 1], F \ ystar)
            end
        end
        post ./= total
        eb1 /= total
        exact = vcat(post, eb1)
        function step!()
            BART._composite_sweep!(ch)
            leaves = sort(
                [
                    sort(collect(BART._node_rows(mean.trees[1], l)))
                        for l in BART.leaves(mean.trees[1].tree)
                ]
            )
            j = findfirst(==(leaves), partitions)
            return vcat(cm_indicators(j, length(partitions)), ch.rfx.alpha[1] * ch.rfx.xi[1, 1])
        end
        for _ in 1:2_000
            step!()
        end
        estimate, mcse = cm_batch_means(step!, length(exact))
        z, bounded = cm_worst(
            estimate, mcse, exact, 0.03 .* max.(1.0, abs.(exact));
            nprob = length(partitions)
        )
        cm_report("exact posterior", z)
        @test z < CM_Z
        @test bounded
    end

    # The same posterior with the level translation in the sweep (design note
    # specs/rfx-level-ridge-and-detection, test item 3): the basis above has
    # no constant column, so the move never runs there. With a constant
    # column in the leaf basis it runs along (e_1, e_1); with constant leaves
    # along M-1, and the noise variance is then integrated by quadrature too
    # (a `BARTSampler` samples it), with the random intercepts' variance
    # t = alpha^2 s on a grid of log t whose prior density is integrated over
    # alpha once.
    @testset "exact posterior with the level translation: $label" for label in
        (
            :basis_with_ones,
            :constant_leaves,
        )
        m6 = 6
        X6 = reshape(collect(0.0:(m6 - 1)), m6, 1)
        cuts6 = [[1.5, 3.5]]
        g6 = [1, 2, 1, 2, 1, 2]
        w6 = [0.5, 2.0, 1.0, 3.0, 0.6, 1.4]
        v6 = [0.6, 1.4, -0.8, 1.0, 0.3, -1.2]
        y6 = [0.4, -0.6, 0.9, 0.3, -0.5, 1.2]
        vw, a, b = 1.3, 2.0, 1.0
        basis = label === :basis_with_ones ? hcat(ones(m6), v6) : nothing
        sigma2 = 0.4
        Sigma = [0.5 0.1; 0.1 0.3]
        prep = label === :basis_with_ones ?
            BART._composite_prepare(
                X6, y6, 1; basis, groups = g6, weights = w6, ntrees = 1,
                cutpoints = cuts6, max_depth = 2, sample_sigma2 = false, initial_sigma2 = sigma2,
                leaf_covariance = Sigma, rfx_shape = a, rfx_scale = b, working_variance = vw,
                seed = 13
            ) :
            BART._composite_prepare(
                X6, y6, 1; groups = g6, weights = w6, ntrees = 1,
                cutpoints = cuts6, max_depth = 2, rfx_shape = a, rfx_scale = b,
                working_variance = vw, seed = 17
            )
        @test prep.spec.ridge !== nothing && prep.spec.rfx_translation === :translation
        ch = BART._CompositeChain(prep.spec, prep.first)
        mean = ch.mean
        ystar = Float64.(mean.data.y)
        support = TreeReference.Support(
            X6, cuts6, mean.prior.alpha, mean.prior.beta, 2, 1,
            [1.0]
        )
        leafsets(tree, rows = collect(1:m6)) = tree === nothing ? [rows] :
            vcat(
                leafsets(tree[3], TreeReference.split_rows(support, rows, tree[1], tree[2])[1]),
                leafsets(tree[4], TreeReference.split_rows(support, rows, tree[1], tree[2])[2])
            )
        trees = TreeReference.enumerate_trees(support)
        partitions = unique([sort(leafsets(t)) for (t, _) in trees])
        # The prior density of log t, t = alpha^2 s, alpha ~ N(0, vw),
        # s ~ InverseGamma(a, b): p(log t) = int N(alpha) IG(t / alpha^2) t /
        # alpha^2 d alpha, by the trapezoidal rule in log |alpha| (both signs).
        logts = range(log(1.0e-5), log(400); length = 500)
        las = range(log(1.0e-4), log(40); length = 1_500)
        dla = step(las)
        logig(s) = a * log(b) - BART.loggamma(a) - (a + 1) * log(s) - b / s
        prior_logt = map(logts) do lt
            total = 0.0
            for la in las
                al2 = exp(2la)
                s = exp(lt) / al2
                # |alpha| e^{la} d la, times 2 for the sign, normal density.
                total += 2 * exp(-al2 / (2vw) - 0.5 * log(2pi * vw) + logig(s) + lt - 2la + la)
            end
            total * dla
        end
        same = [Float64(g6[i] == g6[j]) for i in 1:m6, j in 1:m6]
        post = zeros(length(partitions))
        eb1 = 0.0
        total = 0.0
        if label === :basis_with_ones
            noise = Diagonal(sigma2 ./ w6)
            for (tree, prior) in trees, (it, lt) in enumerate(logts)
                leaves = sort(leafsets(tree))
                j = findfirst(==(leaves), partitions)
                C = zeros(m6, m6)
                for rows in leaves, i in rows, k in rows
                    C[i, k] = dot(basis[i, :], mean.leaf_covariance * basis[k, :])
                end
                t = exp(lt)
                F = cholesky(Symmetric(noise + C + t .* same))
                wgt = prior * prior_logt[it] * exp(-0.5 * logdet(F) - 0.5 * dot(ystar, F \ ystar))
                post[j] += wgt
                total += wgt
                eb1 += wgt * t * dot(same[:, 1], F \ ystar)
            end
        else
            tau2 = Float64(mean.tau2)
            nu, lam = mean.model.nu, mean.model.lambda
            logvs = range(log(1.0e-4), log(50); length = 300)
            for (tree, prior) in trees
                leaves = sort(leafsets(tree))
                j = findfirst(==(leaves), partitions)
                C = zeros(m6, m6)
                for rows in leaves, i in rows, k in rows
                    C[i, k] = tau2
                end
                for (it, lt) in enumerate(logts), lv in logvs
                    v = exp(lv)
                    t = exp(lt)
                    # InverseGamma(nu/2, nu lam/2) in log v (with its Jacobian).
                    lpv = -(nu / 2) * lv - nu * lam / (2v)
                    F = cholesky(Symmetric(Diagonal(v ./ w6) + C + t .* same))
                    wgt = prior * prior_logt[it] *
                        exp(lpv - 0.5 * logdet(F) - 0.5 * dot(ystar, F \ ystar))
                    post[j] += wgt
                    total += wgt
                    eb1 += wgt * t * dot(same[:, 1], F \ ystar)
                end
            end
        end
        post ./= total
        eb1 /= total
        exact = vcat(post, eb1)
        function step!()
            BART._composite_sweep!(ch)
            leaves = sort(
                [
                    sort(collect(BART._node_rows(mean.trees[1], l)))
                        for l in BART.leaves(mean.trees[1].tree)
                ]
            )
            j = findfirst(==(leaves), partitions)
            return vcat(cm_indicators(j, length(partitions)), ch.rfx.alpha[1] * ch.rfx.xi[1, 1])
        end
        for _ in 1:2_000
            step!()
        end
        estimate, mcse = cm_batch_means(step!, length(exact))
        z, bounded = cm_worst(
            estimate, mcse, exact, 0.03 .* max.(1.0, abs.(exact));
            nprob = length(partitions)
        )
        cm_report("exact posterior with the level translation, $label", z)
        @test z < CM_Z
        @test bounded
    end

    # ── Geweke joint-distribution tests ─────────────────────────────────────
    # Each records, after the sweep and before the data are redrawn, the
    # standardized squared residuals (`cm_residual_stats`); with ntrees = 1
    # the weights of the level translation are one under any rule, and the
    # configurations of test/test_rfx_level_translation.jl test the move with
    # several trees.
    n6 = 6
    X6 = reshape(collect(0.0:(n6 - 1)), n6, 1)
    cuts6 = [[1.5, 3.5]]
    g6 = [1, 2, 3, 1, 2, 3]
    w6 = [0.5, 2.0, 1.0, 3.0, 0.6, 1.4]
    R6 = hcat(ones(n6), collect(range(-1.0, 1.0; length = n6)))
    y0 = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]

    @testset "Geweke: constant mean, random slopes, variance forest, weights" begin
        av, bv = 2.5, 1.5
        shape, scale, wvar = 2.0, 1.0, 1.3
        for wrong in (false, true)
            prep = BART._composite_prepare(
                X6, y0, 1; groups = g6, rfx_basis = R6,
                ntrees_variance = 1, weights = w6, ntrees = 1, cutpoints = cuts6,
                max_depth = 2, variance_max_depth = 2, variance_min_leaf_n = 1,
                variance_shape = av, variance_scale = bv, rfx_shape = shape,
                rfx_scale = scale, working_variance = wvar, seed = 21
            )
            ch = BART._CompositeChain(prep.spec, prep.first)
            s = ch.mean
            rng = StableRNG(22)
            nu, lam = s.model.nu, s.model.lambda
            c = Float64(s.data.transform.scale)
            lp = cm_leaf_count_prior(X6, s.data.cutpoints, s.prior.alpha, s.prior.beta, 2, 4)
            exact = vcat(
                lp, lp, nu / 2 / (nu * lam / 2),
                (nu / 2) * (nu / 2 + 1) / (nu * lam / 2)^2, Float64(s.tau2), av / bv, 0.0,
                wvar, shape / scale, 1.0, ones(n6)
            )
            ystar = zeros(n6)
            function regenerate!()
                f = cm_mean_fit(s)             # the trees on the transformed scale
                gl = cm_log_variance(ch)
                for i in 1:n6
                    ystar[i] = f[i] + (wrong ? 0.0 : ch.effects[i]) +
                        sqrt(s.sigma2 * exp(gl[i]) / w6[i]) * randn(rng)
                end
                set_response!(s, Float64(s.data.transform.offset) .+ c .* ystar)
            end
            function step!()
                BART._composite_sweep!(ch)
                resid = cm_residual_stats(ch, ystar, w6, Float64(s.sigma2))
                regenerate!()
                tree = s.trees[1].tree
                f1 = tree.value[BART.leaf_node(tree, s.data.bins, 1)]
                st = ch.rfx
                return vcat(
                    cm_indicators(cm_leafcount(tree), 4),
                    cm_indicators(cm_leafcount(ch.ve.trees[1].tree), 4),
                    [
                        1 / s.sigma2, 1 / s.sigma2^2, f1^2, exp(-ch.ve.g[1]), st.alpha[1],
                        st.alpha[2]^2, 1 / st.s[1], st.xi[2, 3]^2 / st.s[2],
                    ], resid
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = cm_batch_means(step!, length(exact))
            z, bounded = cm_worst(
                estimate, mcse, exact, 0.08 .* max.(1.0, abs.(exact));
                nprob = 8
            )
            if wrong
                @test z > 3 * CM_Z
            else
                cm_report("Geweke constant + rfx + variance", z)
                @test z < CM_Z
                @test bounded
                @test validate_sampler(s)
            end
        end
    end

    @testset "Geweke: basis forest, random intercepts, variance forest, leaf scale" begin
        av, bv = 2.5, 1.5
        shape, scale, wvar = 2.5, 1.5, 1.0
        v6 = [0.6, 1.4, -0.8, 1.0, 0.3, -1.2]
        for wrong in (false, true)
            prep = BART._composite_prepare(
                X6, y0, 1; basis = v6, groups = g6,
                ntrees_variance = 1, weights = w6, ntrees = 1, cutpoints = cuts6,
                max_depth = 2, variance_max_depth = 2, variance_min_leaf_n = 1,
                variance_shape = av, variance_scale = bv, rfx_shape = shape,
                rfx_scale = scale, working_variance = wvar,
                sample_leaf_scale = InverseGammaLeafScale(; shape = 3.0, scale = 0.6),
                seed = 31
            )
            ch = BART._CompositeChain(prep.spec, prep.first)
            s = ch.mean
            rng = StableRNG(32)
            nu, lam = s.model.nu, s.model.lambda
            at, bt = s.model.leaf_variance_shape, s.model.leaf_variance_scale
            lp = cm_leaf_count_prior(X6, s.data.cutpoints, s.prior.alpha, s.prior.beta, 2, 4)
            exact = vcat(
                lp, lp, nu / 2 / (nu * lam / 2),
                (nu / 2) * (nu / 2 + 1) / (nu * lam / 2)^2, at / bt, at * (at + 1) / bt^2,
                av / bv, wvar, shape / scale, 1.0, ones(n6)
            )
            ystar = zeros(n6)
            function regenerate!()
                gl = cm_log_variance(ch)
                f = cm_mean_fit(s)
                # The residual is y* - u - f: draw y* given everything.
                for i in 1:n6
                    s.residual[i] = (wrong ? -ch.effects[i] : 0.0) +
                        sqrt(s.sigma2 * exp(gl[i]) / w6[i]) * randn(rng)
                    ystar[i] = s.residual[i] + ch.effects[i] + f[i]
                end
            end
            function step!()
                BART._composite_sweep!(ch)
                resid = cm_residual_stats(ch, ystar, w6, s.sigma2)
                regenerate!()
                st = ch.rfx
                return vcat(
                    cm_indicators(cm_leafcount(s.trees[1].tree), 4),
                    cm_indicators(cm_leafcount(ch.ve.trees[1].tree), 4),
                    [
                        1 / s.sigma2, 1 / s.sigma2^2, 1 / s.leaf_covariance[1, 1],
                        1 / s.leaf_covariance[1, 1]^2, exp(-ch.ve.g[1]), st.alpha[1]^2,
                        1 / st.s[1], st.xi[1, 2]^2 / st.s[1],
                    ], resid
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = cm_batch_means(step!, length(exact))
            z, bounded = cm_worst(
                estimate, mcse, exact, 0.08 .* max.(1.0, abs.(exact));
                nprob = 8
            )
            if wrong
                @test z > 3 * CM_Z
            else
                cm_report("Geweke basis + rfx + variance + leaf scale", z)
                @test z < CM_Z
                @test bounded
            end
        end
    end

    @testset "Geweke: probit with random intercepts" begin
        shape, scale, wvar = 2.0, 1.0, 1.3
        yb0 = [1, 0, 1, 1, 0, 0]
        for wrong in (false, true)
            prep = BART._composite_prepare(
                X6, yb0, 1; groups = g6,
                outcome = ProbitOutcome(; offset = 0.1), ntrees = 1, cutpoints = cuts6,
                max_depth = 2, rfx_shape = shape, rfx_scale = scale, working_variance = wvar,
                seed = 41
            )
            ch = BART._CompositeChain(prep.spec, prep.first)
            s = ch.mean
            rng = StableRNG(42)
            lp = cm_leaf_count_prior(X6, s.data.cutpoints, s.prior.alpha, s.prior.beta, 2, 4)
            exact = vcat(lp, Float64(s.tau2), 0.0, wvar, shape / scale, 1.0, ones(n6))
            function regenerate!()
                f = cm_mean_fit(s)
                set_response!(
                    s, [
                        Int(
                            rand(rng) < BART._normal_cdf(
                                0.1 + f[i] +
                                    (wrong ? 0.0 : ch.effects[i])
                            )
                        )
                            for i in 1:n6
                    ]
                )
            end
            function step!()
                # The latents are drawn at the start of the sweep with the
                # offsets of the effects before it: z = target + o + offset.
                offsets = copy(ch.effects)
                BART._composite_sweep!(ch)
                latent = Float64.(s.target) .+ 0.1 .+ offsets
                resid = (latent .- 0.1 .- cm_mean_fit(s) .- ch.effects) .^ 2
                regenerate!()
                tree = s.trees[1].tree
                f1 = tree.value[BART.leaf_node(tree, s.data.bins, 1)]
                st = ch.rfx
                return vcat(
                    cm_indicators(cm_leafcount(tree), 4),
                    [f1^2, st.alpha[1], st.alpha[1]^2, 1 / st.s[1], st.xi[1, 2]^2 / st.s[1]],
                    resid
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = cm_batch_means(step!, length(exact))
            z, bounded = cm_worst(
                estimate, mcse, exact, 0.08 .* max.(1.0, abs.(exact));
                nprob = 4
            )
            if wrong
                @test z > 3 * CM_Z
            else
                cm_report("Geweke probit + rfx", z)
                @test z < CM_Z
                @test bounded
            end
        end
    end

    # ── Reductions ──────────────────────────────────────────────────────────
    Xr = reshape(collect(0.005:0.01:0.995), 100, 1)
    gr = repeat(1:4, 25)
    yr = sin.(6 .* vec(Xr)) .+ [-1.0, -0.3, 0.3, 1.0][gr] .+
        (0.05 .+ 0.3 .* vec(Xr)) .* cos.(97 .* (1:100))
    wr = collect(range(0.5, 2.0; length = 100))
    kw = (ntrees = 5, nsave = 15, nburn = 10, nthin = 2, nchains = 2, seed = 11)
    same_trees(a, b) = length(a) == length(b) &&
        all(
        length(A) == length(B) && all(
            x.value == z.value &&
                x.variable == z.variable &&
                x.cutpoint == z.cutpoint &&
                x.left == z.left
                for (x, z) in zip(A, B)
        )
            for (A, B) in zip(a, b)
    )

    @testset "reductions reproduce the single-component entry points" begin
        for ngfr in (0, 2)
            a = bart_random_effects(
                Xr, yr, gr; ngfr, weights = wr, basis = hcat(ones(100), wr),
                kw...
            )
            b = bart_composite(
                Xr, yr; groups = gr, rfx_basis = hcat(ones(100), wr), ngfr,
                weights = wr, kw...
            )
            @test same_trees(a.trees, b.trees)
            @test a.effects == b.effects && a.group_variance == b.group_variance
            @test a.sigma == b.sigma
            @test b.weights == a.weights && b.weight_convention === a.weight_convention

            a = bart_heteroskedastic(
                Xr, yr; ntrees_variance = 3, ngfr, weights = wr,
                variance_num_features_subsample = ngfr > 0 ? 1 : nothing, kw...
            )
            b = bart_composite(
                Xr, yr; ntrees_variance = 3, ngfr, weights = wr,
                variance_num_features_subsample = ngfr > 0 ? 1 : nothing, kw...
            )
            @test same_trees(a.trees, b.trees)
            @test same_trees(a.variance_trees, b.variance_trees)
            # HeteroskedasticFit stores s^2 sigma2, CompositeFit s sigma.
            @test sqrt.(a.sigma2) ≈ b.sigma rtol = 1.0e-14
            @test (b.variance_shape, b.variance_scale) == (a.shape, a.scale)
            @test conditional_variance(b, Xr) ≈ conditional_variance(a, Xr) rtol = 1.0e-13

            a = bart_basis(Xr, yr, hcat(ones(100), wr); ngfr, weights = wr, kw...)
            b = bart_composite(Xr, yr; basis = hcat(ones(100), wr), ngfr, weights = wr, kw...)
            @test same_trees(a.trees, b.trees)
            @test a.coefficients == b.coefficients && a.sigma == b.sigma
            @test basis_coefficients(b, Xr) == basis_coefficients(a, Xr)
        end
        a = bart_basis(Xr, yr, wr; sample_leaf_scale = true, kw...)
        b = bart_composite(Xr, yr; basis = wr, sample_leaf_scale = true, kw...)
        @test a.leaf_variance == b.leaf_variance && leaf_scale(a) == leaf_scale(b)
        for (outcome, response) in ((GaussianOutcome(), yr), (ProbitOutcome(), Int.(yr .> 0)))
            for ngfr in (0, 2)
                a = bart(Xr, response; outcome, ngfr, kw...)
                b = bart_composite(Xr, response; outcome, ngfr, kw...)
                for c in 1:2, d in 1:15
                    ta = retained_trees(a; draw = d, chain = c)
                    tb = b.trees[(c - 1) * 15 + d]
                    @test all(
                        cm_tree_fit(x, a.data.bins) == cm_tree_fit(z, b.data.bins)
                            for (x, z) in zip(ta, tb)
                    )
                end
                outcome isa GaussianOutcome && @test a.sigma == b.sigma
            end
        end
        a = bart(Xr, yr; sample_leaf_scale = true, kw...)
        b = bart_composite(Xr, yr; sample_leaf_scale = true, kw...)
        @test a.leaf_variance == b.leaf_variance
    end

    # ── The entry point ─────────────────────────────────────────────────────
    @testset "bart_composite: fits, readers, refusals" begin
        yb = Int.(yr .> 0.2)
        fit = bart_composite(
            Xr, yr; basis = hcat(ones(100), wr), groups = gr,
            rfx_basis = hcat(ones(100), wr), ntrees_variance = 3, weights = wr, ntrees = 10,
            nsave = 100, nburn = 100, seed = 5
        )
        @test sprint(show, fit) == "CompositeFit(gaussian, 100 draws, 10 trees, basis of 2, " *
            "4 groups, 3 variance trees)"
        rows = (; basis = hcat(ones(100), wr), groups = gr, rfx_basis = hcat(ones(100), wr))
        @test predict(fit, Xr; rows...) ≈ fitted(fit)
        @test size(
            predict(
                fit, Xr[1:3, :]; basis = hcat(ones(3), wr[1:3]), groups = gr[1:3],
                rfx_basis = hcat(ones(3), wr[1:3]), draws = true
            )
        ) == (100, 1, 3)
        @test maximum(abs, fitted(fit) .- yr) < 0.6
        @test size(random_effects(fit)) == (2, 4, 100)
        @test size(conditional_variance(fit, Xr)) == (100, 100)
        @test size(basis_coefficients(fit, Xr)) == (2, 100, 100)
        @test size(sigma(fit)) == (100, 1)
        # The predictive interval contains the credible interval in the limit
        # of many draws, not draw by draw: with the scale move of the random
        # effects (design note specs/rfx-scale-move) the 100 draws above put
        # one row's predictive 2.5% quantile 0.005 inside, so the containment
        # is checked on a longer run.
        long = bart_composite(
            Xr, yr; basis = hcat(ones(100), wr), groups = gr,
            rfx_basis = hcat(ones(100), wr), ntrees_variance = 3, weights = wr, ntrees = 10,
            nsave = 1000, nburn = 100, seed = 5
        )
        ci = credible_interval(long, Xr; rows...)
        pi = predictive_interval(long, Xr; rows..., rng = Xoshiro(1))
        @test all(pi.lower .<= ci.lower) && all(ci.upper .<= pi.upper)
        @test fit.weights == wr && fit.weight_convention === :precision
        again = bart_composite(
            Xr, yr; basis = hcat(ones(100), wr), groups = gr,
            rfx_basis = hcat(ones(100), wr), ntrees_variance = 3, weights = wr, ntrees = 10,
            nsave = 100, nburn = 100, seed = 5
        )
        @test random_effects(again) == random_effects(fit) && sigma(again) == sigma(fit)
        # Random effects under probit recover the group ordering.
        latent = sin.(6 .* vec(Xr)) .+ [-1.2, -0.4, 0.4, 1.2][gr]
        ybin = Int.(latent .+ 0.5 .* cos.(53 .* (1:100)) .> 0)
        pfit = bart_composite(
            Xr, ybin; groups = gr, outcome = ProbitOutcome(), ntrees = 10,
            nsave = 300, nburn = 300, seed = 6
        )
        @test pfit.outcome === :probit && pfit.sigma === nothing
        b = vec(sum(random_effects(pfit); dims = 3)) ./ 300
        @test b[4] > b[1]
        p = predict(pfit, Xr; groups = gr)
        @test all(0 .<= p .<= 1)
        @test sum((p .> 0.5) .== (ybin .== 1)) >= 80
        @test Set(posterior_predictive(pfit, Xr[1:2, :]; groups = gr[1:2], rng = Xoshiro(2))) ⊆
            Set([0.0, 1.0])
        @test_throws ArgumentError sigma(pfit)
        @test_throws ArgumentError conditional_variance(pfit, Xr)
        @test_throws ArgumentError basis_coefficients(pfit, Xr)
        @test_throws ArgumentError leaf_scale(pfit)
        plain = bart_composite(Xr, yr; ntrees = 5, nsave = 5, nburn = 5, seed = 1)
        @test_throws ArgumentError random_effects(plain)
        @test conditional_variance(plain, Xr[1:2, :]) == repeat(vec(sigma(plain))', 2) .^ 2
        # Per-row inputs the fit does or does not have.
        @test_throws ArgumentError predict(fit, Xr; groups = gr, rfx_basis = rows.rfx_basis)
        @test_throws ArgumentError predict(fit, Xr; basis = rows.basis, rfx_basis = rows.rfx_basis)
        @test_throws ArgumentError predict(fit, Xr; rows..., groups = fill(9, 100))
        @test_throws ArgumentError predict(plain, Xr; groups = gr)
        @test_throws ArgumentError predict(plain, Xr; basis = wr)
        # Refused combinations and options.
        refused = BART.NotImplementedError
        @test_throws refused bart_composite(
            Xr, yb; outcome = ProbitOutcome(),
            ntrees_variance = 2, nsave = 1
        )
        @test_throws refused bart_composite(
            Xr, yb; outcome = ProbitOutcome(), basis = wr,
            nsave = 1
        )
        @test_throws refused bart_composite(
            Xr, yb; outcome = ProbitOutcome(), weights = wr,
            nsave = 1
        )
        @test_throws refused bart_composite(Xr, yb; outcome = LogitOutcome(), nsave = 1)
        @test_throws refused bart_composite(Xr, yr; ntrees = 0, nsave = 1)
        @test_throws refused bart_composite(Xr, yr; prior_only = true, nsave = 1)
        @test_throws refused bart_composite(Xr, yr; chain = 2, nsave = 1)
        @test_throws refused bart_composite(Xr, yr; float_type = Float32, nsave = 1)
        @test_throws refused bart_composite(
            Xr, yr; sample_leaf_scale = true, ngfr = 1,
            nsave = 1
        )
        @test_throws refused bart_composite(
            Xr, yr; basis = hcat(ones(100), wr),
            sample_leaf_scale = true, nsave = 1
        )
        @test_throws ArgumentError bart_composite(Xr, yr; rfx_basis = wr, nsave = 1)
        @test_throws ArgumentError bart_composite(Xr, yr; rfx_shape = 2.0, nsave = 1)
        @test_throws ArgumentError bart_composite(Xr, yr; variance_shape = 2.0, nsave = 1)
        @test_throws ArgumentError bart_composite(Xr, yr; variance_alpha = 0.5, nsave = 1)
        @test_throws ArgumentError bart_composite(Xr, yr; variance_min_leaf_n = 2, nsave = 1)
        @test_throws ArgumentError bart_composite(
            Xr, yr; num_features_subsample = 1,
            nsave = 1
        )
        @test_throws ArgumentError bart_composite(Xr, yr; groups = fill(1, 100), nsave = 1)
        @test_throws ArgumentError bart_composite(Xr, yr; groups = gr[1:99], nsave = 1)
        @test_throws ArgumentError bart_composite(
            Xr, yr; split_prior = UniformSplitPrior(),
            basis = wr, nsave = 1
        )
        @test_throws ArgumentError bart_composite(Xr, yr; not_a_keyword = 1, nsave = 1)
        err = try
            bart_composite(Xr, yb; outcome = ProbitOutcome(), ntrees_variance = 2, nsave = 1)
        catch e
            e
        end
        @test occursin("ntrees_variance", sprint(showerror, err))
        # A Dirichlet split prior and a sampled leaf scale pass to the sampler.
        d = bart_composite(
            Xr, yr; groups = gr, ntrees_variance = 2,
            split_prior = DirichletSplitPrior(), sample_leaf_scale = true, ntrees = 5,
            nsave = 5, nburn = 5, seed = 2
        )
        @test size(leaf_scale(d)) == (5, 1)
    end

    @testset "serialization, shared verbs, threads" begin
        fits = [
            bart_composite(
                Xr, yr; basis = wr, groups = gr, ntrees_variance = 2, weights = wr,
                ntrees = 5, nsave = 10, nburn = 5, nchains = 2, ngfr = 1, seed = 3
            ),
            bart_composite(
                Xr, Int.(yr .> 0); groups = gr, outcome = ProbitOutcome(), ntrees = 5,
                nsave = 10, nburn = 5, seed = 4
            ),
            bart_composite(
                Xr, yr; ntrees_variance = 2, sample_leaf_scale = true, ntrees = 5,
                nsave = 10, nburn = 5, seed = 5
            ),
        ]
        for fit in fits
            io = IOBuffer()
            save_fit(io, fit)
            loaded = load_fit(seekstart(io))
            @test loaded isa CompositeFit
            for name in fieldnames(CompositeFit)
                name in (:data, :trees, :variance_trees) && continue
                @test isequal(getfield(loaded, name), getfield(fit, name))
            end
            @test fitted(loaded) == fitted(fit)
            document = BART._fit_document(fit)
            @test document["version"] == BART._FIT_FORMAT_VERSION
            # A reader of version 5 does not know the type: the record names
            # its version.
            older = deepcopy(document)
            older["version"] = 5
            @test_throws ArgumentError BART._fit_from_document(older)
            pd = partial_dependence(fit, 1; ngrid = 3)
            @test length(pd.mean) == 3 && size(pd.draws) == (fit.nsave, fit.nchains, 3)
            diagnostics = convergence_diagnostics(fit)
            want = fit.outcome === :gaussian ? ["sigma", "mean_f"] : ["mean_f"]
            fit.leaf_variance === nothing || push!(want, "leaf_scale")
            @test diagnostics.parameters == want
            @test_throws ArgumentError varcount(fit)
            @test_throws ArgumentError variable_inclusion(fit)
            @test_throws ArgumentError acceptance_rates(fit)
            @test_throws BART.NotImplementedError resume(fit)
        end
        # New rows only for a fit without per-row inputs.
        @test length(partial_dependence(fits[3], 1; ngrid = 2, X = Xr[1:10, :]).mean) == 2
        @test_throws ArgumentError partial_dependence(fits[1], 1; ngrid = 2, X = Xr[1:10, :])
        # A seeded multi-chain run does not depend on the number of threads.
        code = """
        using BayesianAdditiveRegressionTrees, SHA
        X = reshape(collect(0.005:0.01:0.995), 100, 1); g = repeat(1:4, 25)
        y = sin.(6 .* vec(X)) .+ [-1.0, -0.3, 0.3, 1.0][g]
        f = bart_composite(X, y; groups = g, ntrees_variance = 2, ntrees = 5, nsave = 10,
            nburn = 5, nchains = 3, seed = 9)
        print(bytes2hex(sha256(reinterpret(UInt8, vcat(vec(f.effects), vec(f.sigma),
            fitted(f))))))
        """
        project = Base.active_project()
        digests = map((1, 2)) do threads
            cmd = addenv(
                `$(Base.julia_cmd()) --project=$project -e $code`,
                "JULIA_NUM_THREADS" => string(threads)
            )
            read(cmd, String)
        end
        @test digests[1] == digests[2] && length(digests[1]) == 64
    end
end
