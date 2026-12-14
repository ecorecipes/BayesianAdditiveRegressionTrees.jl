# The heteroskedastic XBCF (backlog gap 22 item 4, decision 0021 item 4,
# src/bcf.jl): `bcf(...; ntrees_variance, ntrees_variance_tau)`, the noise
# variance sigma2 exp(g(x_i) + z_i h(v_i)) / omega_i with a variance forest g
# on the prognostic covariates and a treated variance forest h on the
# treatment covariates of the treated rows. The exact model of the approved
# specification, not XBART's engine; validation rests on the analytic and
# exhaustive tests alone (no screen against XBART, whose chain targets a
# different model).
#
# Checks, in the order of CLAUDE.md:
#
# - closed-form conditionals: for every leaf of both forests, in a chain
#   state with weights and adaptive coding, the rate the sampler's inputs
#   give equals the model's, and log prior plus log likelihood minus the log
#   of the stated inverse-gamma density is the same at every value; with one
#   root-only tree per forest (a scalar arm factor exp(h)), the draws of the
#   sampler's own block against that gamma conditional, with a negative
#   control (the rate without the other forest);
# - the tree moves by exhaustive enumeration: the exact posterior over the
#   trees of h given g, and of g given h, against the frequencies of the
#   sampler's blocks, also after grow-from-root warm-start sweeps (penalty
#   and subsample), each with a negative control (the posterior that ignores
#   the other forest);
# - a Geweke joint-distribution test of the whole sweep (prior on tree sizes,
#   precision leaves, sigma2 and the coding), with a negative control (a
#   regeneration that ignores h);
# - recovery of a variance that depends on the arm and on x, which the single
#   variance forest cannot represent; determinism, threads 1 and 2, fit
#   format 11, the verbs and the refusals.
#
# Seeds are fixed and were not selected. Thresholds: 5 Monte Carlo standard
# errors, with a separate bound on each standard error. Uses helpers of
# test_leaf_scale.jl (ls_*), sampler_test_support.jl and tree_reference.jl.

using Statistics: mean, var, std

const BH_Z = 5.0
const BH_LOGGAMMA = BayesianAdditiveRegressionTrees.loggamma

# The tiny problem of the Geweke test and the closed forms: six rows, one
# covariate, three treated rows.
const BH_X = reshape(collect(0.0:5.0), 6, 1)
const BH_T = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
const BH_Y = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
const BH_W = [1.0, 2.0, 0.5, 1.5, 1.0, 0.8]

function bh_chain(X, Z, y, rng; kw...)
    prep = BART._bcf_prepare(
        X, Z, y; propensity = nothing, ntrees_mu = 1,
        ntrees_tau = 1, max_depth_mu = 2, max_depth_tau = 2, seed = 1, kw...
    )
    mu, tau = prep.make_samplers(rng)
    return prep, BART._bcf_new_chain(prep, mu, tau)
end

bh_mu_fit(ch) = [Float64(ch.mu.target[i] - ch.mu.residual[i]) for i in eachindex(ch.offset)]

# The values of every tree of a variance ensemble at its rows, by tree.
function bh_tree_values(ve)
    n = length(ve.g)
    out = zeros(n, length(ve.trees))
    for (t, state) in enumerate(ve.trees), leaf in BART.leaves(state.tree)
        for i in BART._node_rows(state, leaf)
            out[i, t] = state.tree.value[leaf]
        end
    end
    return out
end

# log InvGamma(theta; a, rate b).
bh_log_invgamma(theta, a, b) = a * log(b) - BH_LOGGAMMA(a) - (a + 1) * log(theta) - b / theta

# Batch means of the tree of a one-tree ensemble over the enumerated trees.
function bh_tree_frequencies(step!, ve, index, ntrees; batches = 40, len = 5_000)
    means = zeros(ntrees, batches)
    for b in 1:batches, _ in 1:len
        step!()
        means[index[tree_key(ve.trees[1].tree)], b] += 1 / len
    end
    m = vec(sum(means; dims = 2)) ./ batches
    se = [sqrt(sum(abs2, means[s, :] .- m[s]) / (batches - 1) / batches) for s in eachindex(m)]
    return m, se
end

# The exact posterior over the trees of one variance tree with leaf prior
# exp(leaf) ~ InvGamma(a, b) and s_i = r_i^2 times the known precision over
# sigma2, on the rows of `support`.
function bh_exact_posterior(support, s, a, b)
    leaf_ll(rows) = (
        S = sum(s[i] for i in rows; init = 0.0);
        a * log(b) - BH_LOGGAMMA(a) + BH_LOGGAMMA(a + length(rows) / 2) -
            (a + length(rows) / 2) * log(b + S / 2)
    )
    function tree_ll(tree, rows)
        tree === nothing && return leaf_ll(rows)
        variable, k, left, right = tree
        lrows, rrows = TreeReference.split_rows(support, rows, variable, k)
        return tree_ll(left, lrows) + tree_ll(right, rrows)
    end
    trees = TreeReference.enumerate_trees(support)
    rows = collect(axes(support.X, 1))
    return TreeReference.posterior(
        [log(p) for (_, p) in trees],
        [tree_ll(t, rows) for (t, _) in trees]
    ).probabilities
end

function bh_compare(label, m, se, exact; control = nothing)
    z = abs.(m .- exact) ./ max.(se, 1.0e-12)
    worst = maximum(z[exact .> 1.0e-3])
    @test worst < BH_Z
    @test all(m[exact .<= 1.0e-3] .< 5.0e-3)
    @test maximum(se) < 0.01
    if control !== nothing
        @test maximum(abs.(m .- control) ./ max.(se, 1.0e-12)) > 4 * BH_Z
    end
    get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
        println("  ", label, ": worst |z| = ", round(worst; digits = 2))
    return worst
end

@testset "bcf: the heteroskedastic XBCF, a treated variance forest (gap 22 item 4)" begin
    @testset "closed-form conditionals of the precision leaves" begin
        prep, ch = bh_chain(
            BH_X, BH_T, BH_Y, StableRNG(41); adaptive_coding = true,
            weights = BH_W, ntrees_variance = 2, variance_min_leaf_n = 1,
            variance_max_depth = 2, ntrees_variance_tau = 2, variance_min_leaf_n_tau = 1,
            variance_max_depth_tau = 2, variance_shape_tau = 2.5, variance_scale_tau = 1.5
        )
        @test prep.vtau.rows == [2, 3, 5] && ch.vtau.rows == [2, 3, 5]
        for _ in 1:60
            BART._bcf_sweep!(ch)
        end
        ve, vt, mu = ch.ve, ch.vtau, ch.mu
        sigma2 = Float64(mu.sigma2)
        r = Float64.(mu.residual)
        # Independently of the sampler's buffers: the trees' values, the
        # supplied precisions, the arms.
        G = bh_tree_values(ve)
        Hsub = bh_tree_values(vt.ve)
        g = vec(sum(G; dims = 2))
        h = zeros(6)
        h[[2, 3, 5]] .= vec(sum(Hsub; dims = 2))
        @test ve.g ≈ g rtol = 1.0e-12
        @test ch.lambda ≈ BH_W .* exp.(-g .- BH_T .* h) rtol = 1.0e-12
        @test Float64.(mu.workspace.weights) ≈ ch.lambda rtol = 1.0e-12
        # The forest g given h: the known precisions omega exp(-z h).
        w = BART._bcf_common_variance_inputs!(ch)
        @test w ≈ BH_W .* exp.(-BH_T .* h) rtol = 1.0e-12
        thetas = (0.2, 0.7, 1.0, 2.3, 6.0)
        a, b = prep.vshape, prep.vscale
        for (t, state) in enumerate(ve.trees), leaf in BART.leaves(state.tree)
            rows = collect(BART._node_rows(state, leaf))
            gminus = g .- G[:, t]
            # The sampler's s_i (as _variance_sweep! forms it from its inputs).
            s = [w[i] * (r[i]^2 * exp(-gminus[i]) / sigma2) for i in rows]
            shape, rate = a + length(rows) / 2, b + sum(s) / 2
            want = b + sum(
                BH_W[i] * r[i]^2 * exp(-(gminus[i] + BH_T[i] * h[i])) / sigma2
                    for i in rows
            ) / 2
            @test rate ≈ want rtol = 1.0e-12
            loglik(theta) = sum(
                -0.5 * log(
                    2pi * sigma2 * exp(gminus[i] + BH_T[i] * h[i]) *
                        theta / BH_W[i]
                ) -
                    BH_W[i] * r[i]^2 /
                    (2 * sigma2 * exp(gminus[i] + BH_T[i] * h[i]) * theta)
                    for i in rows
            )
            values = [
                bh_log_invgamma(x, a, b) + loglik(x) - bh_log_invgamma(x, shape, rate)
                    for x in thetas
            ]
            @test maximum(abs.(values .- values[1])) < 1.0e-10 * max(1.0, abs(values[1]))
        end
        # The forest h given g, on the treated rows with omega exp(-g).
        rt, wt = BART._bcf_treated_variance_inputs!(ch)
        @test rt == r[[2, 3, 5]]
        @test wt ≈ BH_W[[2, 3, 5]] .* exp.(-g[[2, 3, 5]]) rtol = 1.0e-12
        ah, bh = prep.vtau.shape, prep.vtau.scale
        @test (ah, bh) == (2.5, 1.5)
        hsum = vec(sum(Hsub; dims = 2))
        for (t, state) in enumerate(vt.ve.trees), leaf in BART.leaves(state.tree)
            ks = collect(BART._node_rows(state, leaf))
            rows = vt.rows[ks]
            hminus = hsum .- Hsub[:, t]
            s = [wt[k] * (rt[k]^2 * exp(-hminus[k]) / sigma2) for k in ks]
            shape, rate = ah + length(ks) / 2, bh + sum(s) / 2
            want = bh + sum(
                BH_W[i] * r[i]^2 * exp(-(g[i] + hminus[k])) / sigma2
                    for (k, i) in zip(ks, rows)
            ) / 2
            @test rate ≈ want rtol = 1.0e-12
            loglik(theta) = sum(
                -0.5 * log(
                    2pi * sigma2 * exp(g[i] + hminus[k]) * theta /
                        BH_W[i]
                ) -
                    BH_W[i] * r[i]^2 / (2 * sigma2 * exp(g[i] + hminus[k]) * theta)
                    for (k, i) in zip(ks, rows)
            )
            values = [
                bh_log_invgamma(x, ah, bh) + loglik(x) - bh_log_invgamma(x, shape, rate)
                    for x in thetas
            ]
            @test maximum(abs.(values .- values[1])) < 1.0e-10 * max(1.0, abs(values[1]))
        end
    end

    @testset "the scalar arm factor: draws of the blocks against their gamma conditionals" begin
        # One root-only tree per forest: exp(-g) is a common precision factor
        # and exp(-h) a factor of the treated rows' precision.
        prep, ch = bh_chain(
            BH_X, BH_T, BH_Y, StableRNG(43); weights = BH_W,
            ntrees_variance = 1, variance_max_depth = 0, ntrees_variance_tau = 1,
            variance_max_depth_tau = 0, variance_shape_tau = 3.0, variance_scale_tau = 2.0
        )
        for _ in 1:20
            BART._bcf_sweep!(ch)
        end
        mu, vt = ch.mu, ch.vtau
        sigma2 = Float64(mu.sigma2)
        r = Float64.(mu.residual)
        treated = [2, 3, 5]
        ndraws = 20_000
        # h given g, with g set to an arbitrary known vector (the block reads it).
        gknown = [0.4, -1.2, 0.9, 0.0, 1.6, -0.3]
        ch.ve.g .= gknown
        draws = [
            (
                BART._bcf_treated_variance_step!(ch, sigma2, false);
                exp(-vt.ve.trees[1].tree.value[1])
            ) for _ in 1:ndraws
        ]
        shape = 3.0 + 3 / 2
        rate = 2.0 + sum(BH_W[i] * r[i]^2 * exp(-gknown[i]) for i in treated) / (2 * sigma2)
        wrong = 2.0 + sum(BH_W[i] * r[i]^2 for i in treated) / (2 * sigma2)
        m, s = mean(draws), sqrt(var(draws) / ndraws)
        @test s < 0.02 * shape / rate
        @test abs(m - shape / rate) / s < BH_Z
        @test abs(var(draws) - shape / rate^2) / (shape / rate^2) < 0.05
        @test abs(m - shape / wrong) / s > 4 * BH_Z
        # g given h, with h set to an arbitrary known vector (and g back to
        # its own root-only tree).
        ch.ve.g .= bh_tree_values(ch.ve)[:, 1]
        hknown = [0.8, -0.6, 1.1]
        vt.ve.g .= hknown
        h = zeros(6)
        h[treated] .= hknown
        a, b = prep.vshape, prep.vscale
        draws = [
            (
                BART._bcf_common_variance_step!(ch, sigma2, false);
                exp(-ch.ve.trees[1].tree.value[1])
            ) for _ in 1:ndraws
        ]
        shape = a + 6 / 2
        rate = b + sum(BH_W[i] * r[i]^2 * exp(-BH_T[i] * h[i]) for i in 1:6) / (2 * sigma2)
        wrong = b + sum(BH_W[i] * r[i]^2 for i in 1:6) / (2 * sigma2)
        m, s = mean(draws), sqrt(var(draws) / ndraws)
        @test s < 0.02 * shape / rate
        @test abs(m - shape / rate) / s < BH_Z
        @test abs(var(draws) - shape / rate^2) / (shape / rate^2) < 0.05
        @test abs(m - shape / wrong) / s > 4 * BH_Z
    end

    @testset "exact posterior over the trees of h given g and of g given h" begin
        # Twelve rows, x in 0:3 three times each; eight treated rows.
        X = reshape(Float64.(repeat(0:3; inner = 3)), 12, 1)
        T = repeat([0.0, 1.0, 1.0], 4)
        y = collect(range(-1.0, 1.0; length = 12))
        w = [1.0, 0.5, 2.0, 1.0, 1.5, 0.8, 1.2, 1.0, 0.6, 2.0, 1.0, 1.3]
        r = [0.3, 0.1, -0.2, -0.4, 0.15, -0.1, 1.2, 1.6, -1.4, -0.9, 2.1, -1.8]
        kw = (
            weights = w, ntrees_variance = 1, variance_min_leaf_n = 1,
            variance_max_depth = 2, ntrees_variance_tau = 1, variance_min_leaf_n_tau = 1,
            variance_max_depth_tau = 2, variance_shape_tau = 2.0, variance_scale_tau = 1.5,
            variance_shape = 2.5, variance_scale = 1.0,
        )
        treated = findall(==(1.0), T)
        gknown = [0.5, -0.8, 1.0, 0.0, 1.5, -1.0, 0.7, -0.2, 0.3, 1.2, -0.6, 0.1]
        hknown = [1.4, -1.0, 0.2, 0.9, -0.7, 1.1, -0.4, 0.6]
        for (which, seed) in ((:treated, 51), (:common, 52))
            prep, ch = bh_chain(X, T, y, StableRNG(seed); kw...)
            ch.mu.residual .= r
            sigma2 = 0.6
            mu, vt = ch.mu, ch.vtau
            if which === :treated
                ch.ve.g .= gknown
                support = TreeReference.Support(
                    X[treated, :], deepcopy(ch.tau.data.cutpoints),
                    0.95, 2.0, 2, 1, ones(1)
                )
                s = [w[i] * r[i]^2 * exp(-gknown[i]) / sigma2 for i in treated]
                s_control = [w[i] * r[i]^2 / sigma2 for i in treated]
                a, b = prep.vtau.shape, prep.vtau.scale
                ve = vt.ve
                step! = () -> BART._bcf_treated_variance_step!(ch, sigma2, false)
                gfr! = () -> BART._bcf_treated_variance_step!(ch, sigma2, true)
            else
                vt.ve.g .= hknown
                h = zeros(12)
                h[treated] .= hknown
                support = TreeReference.Support(
                    X, deepcopy(ch.mu.data.cutpoints), 0.95, 2.0,
                    2, 1, ones(1)
                )
                s = [w[i] * r[i]^2 * exp(-T[i] * h[i]) / sigma2 for i in 1:12]
                s_control = [w[i] * r[i]^2 / sigma2 for i in 1:12]
                a, b = prep.vshape, prep.vscale
                ve = ch.ve
                step! = () -> BART._bcf_common_variance_step!(ch, sigma2, false)
                gfr! = () -> BART._bcf_common_variance_step!(ch, sigma2, true)
            end
            trees = TreeReference.enumerate_trees(support)
            exact = bh_exact_posterior(support, s, a, b)
            control = bh_exact_posterior(support, s_control, a, b)
            @test count(>(0.02), exact) >= 4
            index = Dict(TreeReference.key(t) => k for (k, (t, _)) in enumerate(trees))
            for _ in 1:1_000
                step!()
            end
            m, se = bh_tree_frequencies(step!, ve, index, length(trees); len = 20_000)
            bh_compare(
                "treated variance forest, $which, exact posterior", m, se, exact;
                control = control
            )
            # Exact sweeps started by grow-from-root sweeps (no other burn-in),
            # in a chain with warm-start sweeps, a penalty and a subsample.
            prep2, ch2 = bh_chain(
                X, T, y, StableRNG(seed + 10); kw..., ngfr = 1,
                variance_nosplit_penalty = 2.0, variance_nosplit_penalty_tau = 3.0,
                variance_num_features_subsample = 1, variance_num_features_subsample_tau = 1
            )
            @test ch2.opts.var_ws.base.log_nosplit == log(2.0)
            @test ch2.vtau.ws.base.log_nosplit == log(3.0) && ch2.vtau.subsample == 1
            ch2.mu.residual .= r
            if which === :treated
                ch2.ve.g .= gknown
                ve2 = ch2.vtau.ve
                step2! = () -> BART._bcf_treated_variance_step!(ch2, sigma2, false)
                gfr2! = () -> BART._bcf_treated_variance_step!(ch2, sigma2, true)
            else
                ch2.vtau.ve.g .= hknown
                ve2 = ch2.ve
                step2! = () -> BART._bcf_common_variance_step!(ch2, sigma2, false)
                gfr2! = () -> BART._bcf_common_variance_step!(ch2, sigma2, true)
            end
            for _ in 1:10
                gfr2!()
            end
            m2, se2 = bh_tree_frequencies(step2!, ve2, index, length(trees); len = 20_000)
            bh_compare("treated variance forest, $which, after grow-from-root", m2, se2, exact)
        end
    end

    @testset "Geweke: the whole sweep with both variance forests" begin
        kw = (
            adaptive_coding = true, weights = BH_W, ntrees_variance = 1,
            variance_min_leaf_n = 1, variance_max_depth = 2, ntrees_variance_tau = 1,
            variance_min_leaf_n_tau = 1, variance_max_depth_tau = 2,
        )
        for control in (false, true)
            prep, ch = bh_chain(BH_X, BH_T, BH_Y, StableRNG(61); kw...)
            mu, tau, ve, vt = ch.mu, ch.tau, ch.ve, ch.vtau
            rng = StableRNG(62)
            transform = mu.data.transform
            nu, lambda = mu.model.nu, mu.model.lambda
            a, b = prep.vshape, prep.vscale
            ah, bh = prep.vtau.shape, prep.vtau.scale
            Xt = BH_X[vt.rows, :]
            exact = vcat(
                ls_leaf_count_prior(BH_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                ls_leaf_count_prior(BH_X, tau.data.cutpoints, 0.25, 3.0, 2, 4),
                ls_leaf_count_prior(BH_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                ls_leaf_count_prior(Xt, tau.data.cutpoints, 0.95, 2.0, 2, 4),
                ls_precision_moments(nu / 2, nu * lambda / 2),
                [1.0, 0.5, 1.0, a / b, a * (a + 1) / b^2, ah / bh, ah * (ah + 1) / bh^2]
            )
            function regenerate!()
                f = bh_mu_fit(ch)
                h = zeros(6)
                h[vt.rows] .= vt.ve.g
                for i in 1:6
                    lv = ve.g[i] + (control ? 0.0 : BH_T[i] * h[i])
                    sd = sqrt(Float64(mu.sigma2) * exp(lv) / BH_W[i])
                    ch.ystar[i] = f[i] + ch.tau_fit[i] + sd * randn(rng)
                end
                set_response!(
                    mu, Float64(transform.offset) .+
                        Float64(transform.scale) .* ch.ystar
                )
            end
            leaf_mean(f, tree) = (
                ls = collect(BART.leaves(tree));
                sum(f(tree.value[l]) for l in ls) / length(ls)
            )
            function step!()
                BART._bcf_sweep!(ch)
                regenerate!()
                return vcat(
                    ls_indicators(ls_leafcount(mu.trees[1].tree), 4),
                    ls_indicators(ls_leafcount(tau.trees[1].tree), 4),
                    ls_indicators(ls_leafcount(ve.trees[1].tree), 4),
                    ls_indicators(ls_leafcount(vt.ve.trees[1].tree), 4),
                    [
                        1 / mu.sigma2, 1 / mu.sigma2^2, ch.coding[1]^2 / 0.5, ch.coding[2] > 0,
                        ch.coding[2]^2 / 0.5,
                        leaf_mean(x -> exp(-x), ve.trees[1].tree),
                        leaf_mean(x -> exp(-2x), ve.trees[1].tree),
                        leaf_mean(x -> exp(-x), vt.ve.trees[1].tree),
                        leaf_mean(x -> exp(-2x), vt.ve.trees[1].tree),
                    ]
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = ls_batch_means(step!, length(exact))
            zmax, bounded = ls_worst(
                estimate, mcse, exact, 0.05 .* max.(1.0, abs.(exact));
                nprob = 16
            )
            if control
                ls_report("bcf Geweke, treated variance forest ignored (negative control)", zmax)
                @test zmax > 3 * BH_Z
            else
                ls_report("bcf Geweke, both variance forests", zmax)
                @test zmax < BH_Z
                @test bounded
            end
        end
    end

    @testset "recovery of a variance that depends on the arm" begin
        n = 600
        X = reshape([(i - 0.5) / n for i in 1:n], n, 1)
        z = repeat([0.0, 1.0], n ÷ 2)
        sd = [t == 1.0 ? 0.2 + 0.8 * x : 0.2 for (x, t) in zip(vec(X), z)]
        rng = StableRNG(71)
        y = sin.(3 .* vec(X)) .+ z .* (1 .+ vec(X)) .+ sd .* randn(rng, n)
        common = (
            propensity = nothing, ntrees_mu = 20, ntrees_tau = 10, ntrees_variance = 10,
            nsave = 300, nburn = 300, seed = 2,
        )
        two = bcf(X, z, y; common..., ntrees_variance_tau = 10)
        one = bcf(X, z, y; common...)
        rows = [0.1; 0.9; 0.1; 0.9;;]
        arms = [0.0, 0.0, 1.0, 1.0]
        truth = [0.04, 0.04, 0.28^2, 0.92^2]
        v2 = vec(mean(conditional_variance(two, rows, arms; propensity = nothing); dims = 2))
        v1 = vec(mean(conditional_variance(one, rows, arms; propensity = nothing); dims = 2))
        @test v1 == vec(mean(conditional_variance(one, rows; propensity = nothing); dims = 2))
        @test all(abs.(log.(v2 ./ truth)) .< log(1.5))
        # The single forest cannot tell the arms apart: at x = 0.9 it puts
        # the same variance on both, far above the control arm's.
        @test v1[2] == v1[4] && v1[2] > 3 * truth[2]
        @test abs(mean(ate(two)) - 1.5) < 0.1
        # The predictive spread follows the arm.
        pp = posterior_predictive(
            two, [0.9; 0.9;;], [0.0, 1.0]; propensity = nothing,
            rng = StableRNG(1)
        )
        @test std(vec(pp[:, :, 2])) > 2 * std(vec(pp[:, :, 1]))
        # The potential outcomes use each arm's variance.
        po = potential_outcomes(two; rho = 0.0, rng = StableRNG(2))
        hi = findall(x -> x > 0.8, vec(X))
        c_hi = intersect(hi, findall(==(0.0), z))
        @test var(po.y1[c_hi, :] .- mean(po.y1[c_hi, :]; dims = 2)) >
            3 * var(
            po.y0[intersect(hi, findall(==(1.0), z)), :] .-
                mean(po.y0[intersect(hi, findall(==(1.0), z)), :]; dims = 2)
        )
    end

    @testset "determinism, threads, fit format 11 and the verbs" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        y = vec(X) .+ z .+ (0.1 .+ 0.3 .* z) .* cos.(1:40)
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        run(; kw...) = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 3, ntrees_tau = 2,
            ntrees_variance = 2, nsave = 6, nburn = 4, nchains = 2, seed = 9, kw...
        )
        a = run(;
            ntrees_variance_tau = 2, ngfr = 2, variance_nosplit_penalty = 2.0,
            variance_nosplit_penalty_tau = 3.0, variance_num_features_subsample_tau = 1
        )
        @test same(
            a, run(;
                ntrees_variance_tau = 2, ngfr = 2, variance_nosplit_penalty = 2.0,
                variance_nosplit_penalty_tau = 3.0, variance_num_features_subsample_tau = 1
            )
        )
        @test length(a.variance_tau_trees) == 12 && length(a.variance_tau_trees[1]) == 2
        @test a.variance_tau_prior == (2 / 1.5^2 + 0.5, 2 / 1.5^2)
        @test (a.variance_nosplit_penalty, a.variance_nosplit_penalty_tau) == (2.0, 3.0)
        # Without the new options the draws are those of a fit made without
        # them.
        plain = run()
        @test same(plain, run(; ntrees_variance_tau = 0, variance_nosplit_penalty = 1.0))
        @test plain.variance_tau_trees === nothing && plain.variance_tau_prior === nothing
        @test conditional_variance(plain, X, z; propensity = nothing) ==
            conditional_variance(plain, X; propensity = nothing)
        # Round trip, and a record of version 10 reads without the new fields.
        back = BART._fit_from_document(BART._fit_document(a))
        @test same(back, a)
        @test conditional_variance(back, X, z; propensity = nothing) ==
            conditional_variance(a, X, z; propensity = nothing)
        @test BART._fit_document(a)["version"] == 16
        added = first.(BART._FIELDS_ADDED_V11["BCFFit"])
        @test all(
            name -> name in added, [
                "variance_tau_trees", "variance_tau_prior",
                "variance_nosplit_penalty", "variance_nosplit_penalty_tau",
            ]
        )
        old = deepcopy(BART._fit_document(plain))
        old["version"] = 10
        BART._strip_added_fields!(old["fit"], 10)
        @test !haskey(old["fit"]["fields"], "variance_tau_trees")
        upgraded = BART._fit_from_document(old)
        @test upgraded.variance_tau_trees === nothing && upgraded.variance_nosplit_penalty == 1.0
        # The variance at the training rows: the treated forest on treated
        # rows only.
        v = conditional_variance(a, X, z; propensity = nothing)
        v0 = conditional_variance(a, X, zeros(40); propensity = nothing)
        @test v[z .== 0.0, :] == v0[z .== 0.0, :]
        d = 3
        for i in (2, 4)
            g = BART._hetero_sum(a.variance_trees[d], a.mu_data.bins, i)
            h = BART._hetero_sum(a.variance_tau_trees[d], a.tau_data.bins, i)
            @test v[i, d] ≈ vec(a.sigma)[d]^2 * exp(g + h) rtol = 1.0e-12
        end
        @test size(
            posterior_predictive(
                a, X[1:2, :], [0.0, 1.0]; propensity = nothing,
                rng = StableRNG(3)
            )
        ) == (6, 2, 2)
        @test size(potential_outcomes(a; rho = 0.5, rng = StableRNG(4)).ite) == (40, 12)
        # A seeded multi-chain run does not depend on the number of threads.
        code = """
        using BayesianAdditiveRegressionTrees, SHA
        X = reshape(collect(range(0.0, 1.0; length = 60)), 60, 1); z = repeat([0.0, 1.0], 30)
        y = sin.(3 .* vec(X)) .+ z .+ (0.1 .+ 0.4 .* z .* vec(X)) .* cos.(1:60)
        f = bcf(X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 2,
            ntrees_variance = 2, ntrees_variance_tau = 2, ngfr = 1, nsave = 8, nburn = 4,
            nchains = 3, seed = 11)
        v = conditional_variance(f, X, z; propensity = nothing)
        print(bytes2hex(sha256(reinterpret(UInt8, vcat(vec(f.sigma), vec(v), fitted(f))))))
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

    @testset "refusals" begin
        X = reshape(collect(range(0.0, 1.0; length = 30)), 30, 1)
        z = repeat([0.0, 1.0], 15)
        y = vec(X) .+ z
        base = (
            propensity = nothing, ntrees_mu = 2, ntrees_tau = 2, nsave = 2, nburn = 0,
            seed = 1,
        )
        het = (; base..., ntrees_variance = 2)
        NIE = BART.NotImplementedError
        @test_throws NIE bcf(X, z, y; base..., ntrees_variance_tau = 2)
        @test_throws NIE bcf(X, hcat(z, reverse(z)), y; het..., ntrees_variance_tau = 2)
        @test_throws NIE bcf(
            X, z, y .> 1; base..., outcome = ProbitOutcome(),
            ntrees_variance_tau = 2
        )
        @test_throws ArgumentError bcf(X, 2 .* z, y; het..., ntrees_variance_tau = 2)
        # No treated row: refused as a treatment that never varies.
        @test_throws "never varies" bcf(X, zeros(30), y; het..., ntrees_variance_tau = 2)
        @test_throws ArgumentError bcf(X, z, y; het..., ntrees_variance_tau = -1)
        @test_throws ArgumentError bcf(X, z, y; het..., variance_shape_tau = 2.0)
        @test_throws ArgumentError bcf(X, z, y; het..., variance_scale_tau = 2.0)
        @test_throws ArgumentError bcf(
            X, z, y; het..., ntrees_variance_tau = 2,
            variance_shape_tau = -1.0
        )
        @test_throws ArgumentError bcf(
            X, z, y; het..., ntrees_variance_tau = 2,
            variance_calibration_tau = 0.0
        )
        @test_throws ArgumentError bcf(
            X, z, y; het..., ntrees_variance_tau = 2,
            variance_num_features_subsample_tau = 1
        )
        @test_throws ArgumentError bcf(
            X, z, y; het..., ngfr = 1,
            variance_num_features_subsample_tau = 1
        )
        @test_throws ArgumentError bcf(
            X, z, y; het..., ntrees_variance_tau = 2, ngfr = 1,
            variance_num_features_subsample_tau = 2
        )
        @test_throws ArgumentError bcf(
            X, z, y; het..., ntrees_variance_tau = 2,
            variance_nosplit_penalty_tau = 2.0
        )
        @test_throws ArgumentError bcf(
            X, z, y; het..., ngfr = 1,
            variance_nosplit_penalty_tau = 2.0
        )
        @test_throws ArgumentError bcf(X, z, y; het..., variance_nosplit_penalty = 2.0)
        @test_throws ArgumentError bcf(
            X, z, y; base..., ngfr = 1,
            variance_nosplit_penalty = 2.0
        )
        @test_throws ArgumentError bcf(
            X, z, y; het..., ngfr = 1,
            variance_nosplit_penalty = 0.0
        )
        # The verbs.
        fit = bcf(X, z, y; het..., ntrees_variance_tau = 2)
        plain = bcf(X, z, y; base...)
        @test_throws ArgumentError conditional_variance(fit, X; propensity = nothing)
        @test_throws ArgumentError conditional_variance(fit, X, 2 .* z; propensity = nothing)
        @test_throws ArgumentError conditional_variance(fit, X, z[1:29]; propensity = nothing)
        @test_throws ArgumentError conditional_variance(plain, X, z; propensity = nothing)
        @test_throws ArgumentError predict(fit, X, 2 .* z; propensity = nothing)
        @test_throws ArgumentError conditional_variance(fit, X, z; propensity = fill(0.5, 30))
    end
end
