# Backlog gap 22: XBART's options on the package's grow-from-root machinery
# and models (derivations in design note provenance/xbart-gfr-options):
#
# 1. the no-split multiplier `nosplit_penalty` (He, Yalov and Hahn 2019,
#    section 3.1 and its footnote; He and Hahn 2023, section 2.1.1);
# 2. adaptive treatment coding in `bcf` (`b0`, `b1`; Krantsevich, He and
#    Hahn 2023, section 3.1, after Hahn, Murray and Carvalho 2020,
#    section 5.3).
# 3. one noise variance per arm in `bcf` (`arm_variances`; the same section);
# 4. local Gaussian-process extrapolation (`predict_gp`; Wang, He and Hahn
#    2024, sections 3.1 to 3.3).
#
# The authority is the mathematics, computed here without the package's
# sampler:
#
# - the option weights of every node of every tree of small supports against
#   the reference recursion with "no split" multiplied by kappa, to 1e-12;
# - with the likelihood switched off, the closed form of the grown tree's
#   distribution, a node splitting with probability p / (p + kappa (1 - p)),
#   against the frequencies of 40,000 grown trees, within 5 binomial
#   standard errors (each bounded), and a negative control: the same
#   frequencies are far from the tree prior (kappa = 1);
# - the exact chain after a penalized warm start: the one-tree posterior of a
#   four-row problem (EnsembleReference), batch means within 5 standard
#   errors;
# - adaptive coding: the exact joint posterior of one prognostic and one
#   treatment tree with b0, b1 integrated by Gauss-Hermite quadrature against
#   their N(0, 1/2) prior and the noise variance by Simpson's rule, against
#   40 chains, cold and after a penalized warm start, within 5 standard
#   errors, with the posterior means of v, b0^2 and b1^2; and a negative
#   control: the posterior with the coding fixed at (-1/2, 1/2) is far from
#   the frequencies;
# - variances by arm: the exact joint posterior with both variances
#   integrated on a two-dimensional Simpson grid, cold and after a warm
#   start, with E[v0] and E[v1]; negative control: the one-variance posterior;
# - Gaussian-process extrapolation: equation 12 against the precision-matrix
#   route of the joint normal, the limits of the kernel, the subsample's
#   uniformity, interior rows equal to `predict` with no variate drawn, and
#   the mean and variance of 4,000 extrapolated draws of a one-tree fit
#   against equation 12 computed here;
# - composition: defaults bit for bit, fingerprints, fit format 6, refusals.
#
# Seeds are fixed and were not selected.

using LinearAlgebra: Symmetric, SymTridiagonal, eigen, I, cholesky, logdet, dot, diag
using Statistics: mean, std, var

const XO_Z = 5.0

# The reference options at a node with "no split" multiplied by `kappa`;
# `leaf_ll(rows)` is the log integrated likelihood of a leaf (zero without the
# likelihood). Weights relative to the node's own likelihood.
function xo_options(s, rows, depth, kappa, leaf_ll)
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

# The closed form without the likelihood: every node with a legal rule splits
# with probability p' = p / (p + kappa (1 - p)) and then takes a rule by the
# prior's rule mass.
function xo_penalized_prior(
        s, @nospecialize(tree), kappa;
        rows = TreeReference.all_rows(s), depth = 0
    )
    isempty(TreeReference.legal(s, rows, depth)) && return tree === nothing ? 1.0 : 0.0
    p = TreeReference.node_split(s, rows, depth)
    q = p / (p + kappa * (1 - p))
    tree === nothing && return 1 - q
    v, k, left, right = tree
    l, r = TreeReference.split_rows(s, rows, v, k)
    return q * TreeReference.rule_mass(s, rows, depth, v, k) *
        xo_penalized_prior(s, left, kappa; rows = l, depth = depth + 1) *
        xo_penalized_prior(s, right, kappa; rows = r, depth = depth + 1)
end

function xo_support(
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

const XO_CASES = [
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
]

# The weighted Gaussian leaf likelihood: row i has variance v / w[i].
function xo_leaf(r, w, rows, v, tau2)
    isempty(rows) && return 0.0
    W = sum(w[i] for i in rows)
    S = sum(w[i] * r[i] for i in rows)
    Q = sum(w[i] * r[i]^2 for i in rows)
    return -length(rows) / 2 * log(2pi * v) + sum(log(w[i]) for i in rows) / 2 -
        log1p(W * tau2 / v) / 2 - (Q - tau2 * S^2 / (v + W * tau2)) / (2v)
end

# Gauss-Hermite nodes and weights for the weight exp(-x^2) (Golub-Welsch).
function xo_gauss_hermite(n)
    J = SymTridiagonal(zeros(n), [sqrt(k / 2) for k in 1:(n - 1)])
    F = eigen(J)
    return F.values, sqrt(pi) .* F.vectors[1, :] .^ 2
end

function xo_logpdf(r, C)
    F = cholesky(Symmetric(C))
    q = F.L \ r
    return -length(r) / 2 * log(2pi) - logdet(F) / 2 - dot(q, q) / 2
end

# The n x leaves design of a reference tree.
function xo_design(support, tree)
    n = size(support.X, 1)
    leaf = Vector{Int}(undef, n)
    count = Ref(0)
    function walk(t, rows)
        if t === nothing
            count[] += 1
            leaf[rows] .= count[]
            return
        end
        variable, k, left, right = t
        l, r = TreeReference.split_rows(support, rows, variable, k)
        walk(left, l)
        return walk(right, r)
    end
    walk(tree, collect(1:n))
    D = zeros(n, count[])
    for i in 1:n
        D[i, leaf[i]] = 1.0
    end
    return D
end

@testset "XBART options (backlog gap 22)" begin
    BART = BayesianAdditiveRegressionTrees
    v, tau2 = 0.3, 0.2

    @testset "no-split multiplier: option weights at a node against the reference" begin
        for case in XO_CASES, kappa in (0.25, 1.0, 7.5), prior_only in (false, true)
            g = xo_support(case.X, case.cutpoints; case.kw...)
            n = size(case.X, 1)
            w = ones(n)
            leaf_ll = prior_only ? (rows -> 0.0) : (rows -> xo_leaf(case.r, w, rows, v, tau2))
            ws = BART._GFRWorkspace(g.data; nosplit_penalty = kappa)
            for (tree, _) in TreeReference.enumerate_trees(g.support)
                state = TreeState(m2_to_tree(tree), g.data, g.prior)
                for node in BART._node_ids(state.tree)
                    (state.tree.used[node] && state.splittable[node]) || continue
                    count = BART._gfr_candidates!(
                        ws, state, g.data, g.prior, node, case.r,
                        Float64[], v, tau2, prior_only
                    )
                    got = Dict(
                        (Int(ws.candidate_variable[k]), Int(ws.candidate_cutpoint[k])) =>
                            ws.candidate_logweight[k] for k in 1:count
                    )
                    rows = sort(collect(BART._node_rows(state, node)))
                    options = xo_options(
                        g.support, rows, Int(state.tree.depth[node]), kappa,
                        leaf_ll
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
        # The kernels of the other leaf models share the workspace: the
        # basis kernel's "no split" weight moves by exactly log(kappa).
        g = xo_support(XO_CASES[1].X, XO_CASES[1].cutpoints)
        W = reshape([0.5, 1.0, 1.5, 2.0], 4, 1)
        kernel = BART._GFRBasisKernel(W, XO_CASES[1].r, Float64[], v, fill(4.0, 1, 1), log(0.25))
        state = TreeState(g.data, g.prior)
        base = BART._GFRKernelWorkspace(g.data, BART._gfr_nstats(kernel))
        pen = BART._GFRKernelWorkspace(g.data, BART._gfr_nstats(kernel); nosplit_penalty = 3.0)
        c1 = BART._gfr_kernel_candidates!(base, state, g.data, g.prior, 1, kernel)
        c2 = BART._gfr_kernel_candidates!(pen, state, g.data, g.prior, 1, kernel)
        @test c1 == c2
        @test pen.base.candidate_logweight[1] ≈ base.base.candidate_logweight[1] + log(3.0)
        @test pen.base.candidate_logweight[2:c2] == base.base.candidate_logweight[2:c1]
        # With kappa = 1 the weights are those of a workspace without one,
        # bit for bit.
        one = BART._GFRWorkspace(g.data; nosplit_penalty = 1.0)
        plain = BART._GFRWorkspace(g.data)
        BART._gfr_candidates!(
            one, state, g.data, g.prior, 1, XO_CASES[1].r, Float64[], v,
            tau2, false
        )
        BART._gfr_candidates!(
            plain, state, g.data, g.prior, 1, XO_CASES[1].r, Float64[], v,
            tau2, false
        )
        @test one.candidate_logweight == plain.candidate_logweight
    end

    @testset "no-split multiplier: grown trees against the closed form" begin
        worst = 0.0
        seed = 20261130
        ndraws = 40_000
        for case in XO_CASES, kappa in (0.25, 4.0)
            seed += 1
            g = xo_support(case.X, case.cutpoints; case.kw...)
            trees = TreeReference.enumerate_trees(g.support)
            index = Dict(TreeReference.key(t) => k for (k, (t, _)) in enumerate(trees))
            want = [xo_penalized_prior(g.support, t, kappa) for (t, _) in trees]
            @test isapprox(sum(want), 1.0; atol = 1.0e-12)
            counts = zeros(Int, length(trees))
            ws = BART._GFRWorkspace(g.data; nosplit_penalty = kappa)
            rng = BART.Xoshiro(seed)
            n = size(case.X, 1)
            for _ in 1:ndraws
                state = BART._gfr_tree(
                    rng, g.data, g.prior, zeros(n), Float64[], 1.0, 1.0,
                    true, ws
                )
                counts[index[tree_key(state.tree)]] += 1
            end
            frequency = counts ./ ndraws
            for k in eachindex(want)
                se = sqrt(want[k] * (1 - want[k]) / ndraws)
                if want[k] == 0
                    @test frequency[k] == 0
                    continue
                end
                @test se <= 0.0026
                z = abs(frequency[k] - want[k]) / se
                worst = max(worst, z)
                @test z <= XO_Z
            end
            # Negative control: the tree prior itself (kappa = 1) is far from
            # these frequencies.
            prior = [p for (_, p) in trees]
            control = maximum(
                abs(frequency[k] - prior[k]) /
                    sqrt(max(prior[k] * (1 - prior[k]), 1.0e-12) / ndraws)
                    for k in eachindex(prior)
            )
            @test control > 20
        end
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  no-split multiplier, grown trees: worst |z| = ",
            round(worst; digits = 2)
        )
    end

    @testset "no-split multiplier: the exact chain after a penalized warm start" begin
        x4 = reshape([0.0, 1.0, 2.0, 3.0], 4, 1)
        y4 = [1.0, 2.6, 3.1, 5.0]
        sampler = BARTSampler(x4, y4; ntrees = 1, k = 1.0, sigest = 0.8, seed = 72)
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
        grow_from_root!(sampler, 10; nosplit_penalty = 0.05)
        @test sampler.nsweeps == 10
        @test validate_sampler(sampler)
        nbatches, length_batch = 60, 20_000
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
            @test z <= XO_Z
        end
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  exact chain after a penalized warm start: worst |z| = ",
            round(worst; digits = 2)
        )
    end

    @testset "bart(...; nosplit_penalty): transition, format and refusals" begin
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        y = sin.(3 .* vec(X))
        run(; kw...) = bart(X, y; ntrees = 6, nburn = 3, nsave = 4, seed = 21, kw...)
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        warm = run(; ngfr = 2)
        # A multiplier of one is the run without it, bit for bit, with the
        # same transition fingerprint and format.
        unit = run(; ngfr = 2, nosplit_penalty = 1.0)
        @test unit == warm
        @test unit.transition_fingerprint == warm.transition_fingerprint
        @test JSON.parse(BART._canonical_string(unit.transition))["format"] ==
            "bart-transition/2"
        penalized = run(; ngfr = 2, nosplit_penalty = 4.0)
        @test penalized.transition.nosplit_penalty == 4.0
        @test penalized.transition_fingerprint != warm.transition_fingerprint
        parsed = JSON.parse(BART._canonical_string(penalized.transition))
        @test parsed["format"] == "bart-transition/6"
        @test parsed["nosplit_penalty"] == 4.0 && parsed["num_features_subsample"] === nothing
        @test collect(keys(parsed))[findfirst(==("ngfr"), collect(keys(parsed))) + 2] ==
            "nosplit_penalty"
        @test penalized == run(; ngfr = 2, nosplit_penalty = 4.0)
        both = run(; ngfr = 2, nosplit_penalty = 0.5, num_features_subsample = 1)
        @test JSON.parse(BART._canonical_string(both.transition))["num_features_subsample"] == 1
        # The chain is the embeddable sampler warmed up with the multiplier.
        sampler = BARTSampler(X, y; ntrees = 6, seed = 21, chain = 1)
        grow_from_root!(sampler, 2; nosplit_penalty = 4.0)
        sample!(sampler, 3)
        sigmas = Float64[]
        for _ in 1:4
            sample!(sampler, 1)
            push!(sigmas, sigma_to_original(sampler.data.transform, sqrt(sampler.sigma2)))
        end
        @test vec(sigma(penalized)) ≈ sigmas
        # Kept grow-from-root draws use the multiplier as well.
        kept = run(; ngfr = 2, nosplit_penalty = 4.0, keep_gfr = true)
        @test sigma(kept) == sigma(penalized)
        # Saved and loaded; a record of version 5 loads with a multiplier of
        # one, and one that already holds the field is damaged.
        @test BART._fit_from_document(BART._fit_document(penalized)) == penalized
        document = BART._fit_document(warm)
        @test document["version"] == BART._FIT_FORMAT_VERSION
        old = deepcopy(document)
        old["version"] = 5
        @test occursin(
            "older than version 6 has the field", sprint(
                showerror, try
                    BART._fit_from_document(deepcopy(old))
                catch err
                    err
                end
            )
        )
        BART._strip_added_fields!(old["fit"], 5)
        @test BART._fit_from_document(old) == warm
        # The fields of version 6 exist and are new in it.
        @test BART._FIELDS_ADDED[3] == (6 => BART._FIELDS_ADDED_V6)
        for (type, list) in BART._FIELDS_ADDED_V6
            T = getfield(BART, Symbol(type))
            @test all(name -> Symbol(first(name)) in fieldnames(T), list)
            for earlier in (BART._FIELDS_ADDED_V4, BART._FIELDS_ADDED_V5)
                old_names = Set(first.(get(earlier, type, Pair{String, Function}[])))
                @test isempty(intersect(old_names, Set(first.(list))))
            end
        end
        # Refusals: without grow-from-root sweeps, non-positive or
        # non-finite values, and in resume.
        @test_throws ArgumentError run(; nosplit_penalty = 2.0)
        @test_throws ArgumentError run(; ngfr = 1, nosplit_penalty = 0.0)
        @test_throws ArgumentError run(; ngfr = 1, nosplit_penalty = -1.0)
        @test_throws ArgumentError run(; ngfr = 1, nosplit_penalty = Inf)
        @test_throws ArgumentError run(; ngfr = 1, nosplit_penalty = true)
        @test_throws ArgumentError TransitionConfig(;
            seed = 1, initial_sigma2 = 1.0,
            nosplit_penalty = 2.0
        )
        @test_throws ArgumentError grow_from_root!(
            BARTSampler(X, y; ntrees = 2, seed = 1), 1;
            nosplit_penalty = 0.0
        )
        @test_throws ArgumentError resume(warm; nsave = 2, seed = 99, nosplit_penalty = 2.0)
        # The basis sampler takes the multiplier.
        s = BasisSampler(X, y, ones(40); ntrees = 3, seed = 5)
        grow_from_root!(s, 2; nosplit_penalty = 0.5)
        @test all(validate_state(t, s.data, s.prior) for t in s.trees)
        @test_throws ArgumentError grow_from_root!(s, 1; nosplit_penalty = NaN)
    end

    @testset "adaptive coding: exact joint posterior with b0 and b1" begin
        X = reshape(collect(0.0:6.0), 7, 1)
        z = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        y = [0.1, 0.9, 0.7, -0.2, 1.6, 0.4, 1.9]
        kw = (;
            propensity = nothing, ntrees_mu = 1, ntrees_tau = 1, max_depth_mu = 1,
            max_depth_tau = 1, adaptive_coding = true,
        )
        data = BARTData(X, y)
        ystar = Float64.(data.y)
        model = BARTSampler(X, y; ntrees = 1, seed = 0).model
        nu, lambda = model.nu, model.lambda
        t_mu = 0.25 / (2.0^2 * 1)
        t_tau = 0.25 / (2.0^2 * 1)
        s_mu = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.95, 2.0, 1,
            1, ones(1)
        )
        s_tau = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.25, 3.0, 1,
            1, ones(1)
        )
        trees_mu = TreeReference.enumerate_trees(s_mu)
        trees_tau = TreeReference.enumerate_trees(s_tau)
        nm, nt = length(trees_mu), length(trees_tau)
        # Simpson's rule in u = log v; Gauss-Hermite in b0 and b1, whose
        # N(0, 1/2) prior is the weight exp(-b^2) / sqrt(pi).
        intervals = 2000
        u = collect(range(-25.0, 15.0; length = intervals + 1))
        h = u[2] - u[1]
        simpson = [
            i == 1 || i == intervals + 1 ? 1.0 : (iseven(i) ? 4.0 : 2.0)
                for i in 1:(intervals + 1)
        ] .* (h / 3)
        a, b = nu / 2, nu * lambda / 2
        log_prior_v = a * log(b) - BART.loggamma(a) .- a .* u .- b ./ exp.(u)
        nodes, gh = xo_gauss_hermite(64)
        gh ./= sqrt(pi)
        vgrid = exp.(u)
        # For one tree pair and one coding: log of the integral over v, and
        # the posterior mean of v given them. The covariance v I + K has
        # K = t_mu D D' + t_tau E E' with E = diag(b_z) D_tau; with
        # K = U diag(d) U' the density is a sum over eigenvalues.
        function integrate_v(K)
            F = eigen(Symmetric(K))
            w2 = (F.vectors' * ystar) .^ 2
            d = max.(F.values, 0.0)
            lw = similar(u)
            for g in eachindex(u)
                total = 0.0
                for k in eachindex(d)
                    total += log(2pi * (vgrid[g] + d[k])) + w2[k] / (vgrid[g] + d[k])
                end
                lw[g] = log_prior_v[g] - total / 2
            end
            top = maximum(lw)
            dens = exp.(lw .- top) .* simpson
            mass = sum(dens)
            return top + log(mass), sum(dens .* vgrid) / mass
        end
        # One tree pair: the log of its marginal likelihood with b0, b1 and v
        # integrated, and the posterior means of v, b0^2 and b1^2 given it.
        function pair_terms(Dm, Dt, nodes, gh)
            terms = Float64[]
            stats = Vector{NTuple{3, Float64}}()
            for (k0, b0) in enumerate(nodes), (k1, b1) in enumerate(nodes)
                E = [z[r] == 1.0 ? b1 : b0 for r in 1:7] .* Dt
                lv, ev = integrate_v(t_mu .* (Dm * Dm') .+ t_tau .* (E * E'))
                push!(terms, log(gh[k0]) + log(gh[k1]) + lv)
                push!(stats, (ev, b0^2, b1^2))
            end
            top = maximum(terms)
            weights = exp.(terms .- top)
            mass = sum(weights)
            return top + log(mass),
                [sum(weights[k] * stats[k][q] for k in eachindex(weights)) / mass for q in 1:3]
        end
        logpost = zeros(nm, nt)
        moments = zeros(nm, nt, 3)        # E[v], E[b0^2], E[b1^2] given the pair
        fixed = zeros(nm, nt)             # the coding fixed at (-1/2, 1/2)
        for (i, (tm, pm)) in enumerate(trees_mu), (j, (tt, pt)) in enumerate(trees_tau)
            Dm = xo_design(s_mu, tm)
            Dt = xo_design(s_tau, tt)
            lm, mom = pair_terms(Dm, Dt, nodes, gh)
            logpost[i, j] = log(pm) + log(pt) + lm
            moments[i, j, :] .= mom
            E = (z .- 0.5) .* Dt
            fixed[i, j] = log(pm) + log(pt) +
                first(integrate_v(t_mu .* (Dm * Dm') .+ t_tau .* (E * E')))
        end
        exact = exp.(logpost .- maximum(logpost))
        exact ./= sum(exact)
        want_moments = [sum(exact .* moments[:, :, q]) for q in 1:3]
        @test count(>(0.02), exact) >= 4
        fixed = exp.(fixed .- maximum(fixed))
        fixed ./= sum(fixed)
        # The quadrature has converged: 128 nodes per coding give the same
        # marginal and moments as 64 to far below the Monte Carlo resolution
        # (on the pair of split trees; the relative error of 48 nodes is
        # about 1e-5, of 64 about 3e-6).
        n128, g128 = xo_gauss_hermite(128)
        g128 ./= sqrt(pi)
        Dm = xo_design(s_mu, trees_mu[end][1])
        Dt = xo_design(s_tau, trees_tau[end][1])
        l64, m64 = pair_terms(Dm, Dt, nodes, gh)
        l128, m128 = pair_terms(Dm, Dt, n128, g128)
        @test abs(l64 - l128) < 1.0e-5
        @test maximum(abs.(m64 .- m128) ./ m128) < 1.0e-5
        index_mu = Dict(TreeReference.key(t) => i for (i, (t, _)) in enumerate(trees_mu))
        index_tau = Dict(TreeReference.key(t) => i for (i, (t, _)) in enumerate(trees_tau))
        want = vec(exact)
        chains = 40
        for (label, extra, base_seed) in (
                ("cold", (; nburn = 500), 3900),
                (
                    "after a penalized warm start",
                    (; nburn = 0, ngfr = 5, nosplit_penalty_mu = 3.0, nosplit_penalty_tau = 0.3),
                    4900,
                ),
            )
            freq = zeros(nm * nt, chains)
            means = zeros(chains, 3)
            for c in 1:chains
                fit = bcf(X, z, y; kw..., extra..., nsave = 20_000, seed = base_seed + c)
                @test fit.adaptive_coding
                scale = Float64(fit.mu_data.transform.scale)
                for d in 1:fit.nsave
                    i = index_mu[tree_key(fit.mu_trees[d][1])]
                    j = index_tau[tree_key(fit.tau_trees[d][1])]
                    freq[(j - 1) * nm + i, c] += 1 / fit.nsave
                end
                means[c, 1] = mean((fit.sigma ./ scale) .^ 2)
                means[c, 2] = mean(fit.b0 .^ 2)
                means[c, 3] = mean(fit.b1 .^ 2)
            end
            got = vec(mean(freq; dims = 2))
            se = vec(std(freq; dims = 2)) ./ sqrt(chains)
            zscores = abs.(got .- want) ./ max.(se, 1.0e-12)
            @test maximum(zscores[want .> 1.0e-3]) < XO_Z
            @test all(got[want .<= 1.0e-3] .< 5.0e-3)
            @test maximum(se) < 0.01
            zm = zeros(3)
            for q in 1:3
                se_q = std(means[:, q]) / sqrt(chains)
                zm[q] = abs(mean(means[:, q]) - want_moments[q]) / se_q
                @test zm[q] < XO_Z
                @test se_q < 0.05 * want_moments[q]
            end
            get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
                println(
                "  bcf adaptive coding, $label: worst |z| = ",
                round(maximum(zscores[want .> 1.0e-3]); digits = 2), ", largest se = ",
                round(maximum(se); digits = 4), ", |z| of E[v], E[b0^2], E[b1^2] = ",
                round.(zm; digits = 2)
            )
            # Negative control: with the coding fixed at (-1/2, 1/2) the
            # posterior is a different one, far from these frequencies.
            label == "cold" &&
                @test maximum(abs.(got .- vec(fixed)) ./ max.(se, 1.0e-12)) > 20
        end
    end

    @testset "variances by arm: exact joint posterior with sigma_0 and sigma_1" begin
        X = reshape(collect(0.0:6.0), 7, 1)
        z = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        # The treated rows are far more spread than the control rows.
        y = [0.1, 0.3, 2.2, -0.2, 0.5, 0.4, 2.6]
        kw = (;
            propensity = nothing, ntrees_mu = 1, ntrees_tau = 1, max_depth_mu = 1,
            max_depth_tau = 1, arm_variances = true,
        )
        data = BARTData(X, y)
        ystar = Float64.(data.y)
        model = BARTSampler(X, y; ntrees = 1, seed = 0).model
        nu, lambda = model.nu, model.lambda
        t_mu = 0.25 / (2.0^2 * 1)
        t_tau = 0.25 / (2.0^2 * 1)
        s_mu = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.95, 2.0, 1,
            1, ones(1)
        )
        s_tau = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.25, 3.0, 1,
            1, ones(1)
        )
        trees_mu = TreeReference.enumerate_trees(s_mu)
        trees_tau = TreeReference.enumerate_trees(s_tau)
        nm, nt = length(trees_mu), length(trees_tau)
        a, b = nu / 2, nu * lambda / 2
        # Simpson's rule in (u0, u1) = (log v0, log v1), each variance with
        # its InverseGamma(nu/2, nu lambda/2) prior; the density of y* is the
        # dense normal N(0, diag(v_{z_i}) + K).
        function grid(intervals)
            u = collect(range(-16.0, 9.0; length = intervals + 1))
            h = u[2] - u[1]
            w = [
                i == 1 || i == intervals + 1 ? 1.0 : (iseven(i) ? 4.0 : 2.0)
                    for i in 1:(intervals + 1)
            ] .* (h / 3)
            return u, w, a * log(b) - BART.loggamma(a) .- a .* u .- b ./ exp.(u)
        end
        function integrate_arms(K, u, w, lp)
            G = length(u)
            lw = zeros(G, G)
            C = similar(K)
            for g1 in 1:G, g0 in 1:G
                v0, v1 = exp(u[g0]), exp(u[g1])
                C .= K
                for r in 1:7
                    C[r, r] += z[r] == 1.0 ? v1 : v0
                end
                lw[g0, g1] = lp[g0] + lp[g1] + xo_logpdf(ystar, C)
            end
            top = maximum(lw)
            dens = exp.(lw .- top) .* (w * w')
            mass = sum(dens)
            e0 = sum(dens .* exp.(u)) / mass
            e1 = sum(dens .* exp.(u)') / mass
            return top + log(mass), e0, e1
        end
        u, w, lp = grid(200)
        logpost = zeros(nm, nt)
        moments = zeros(nm, nt, 2)
        common = zeros(nm, nt)            # one variance for both arms
        for (i, (tm, pm)) in enumerate(trees_mu), (j, (tt, pt)) in enumerate(trees_tau)
            Dm = xo_design(s_mu, tm)
            E = z .* xo_design(s_tau, tt)
            K = t_mu .* (Dm * Dm') .+ t_tau .* (E * E')
            lm, e0, e1 = integrate_arms(K, u, w, lp)
            logpost[i, j] = log(pm) + log(pt) + lm
            moments[i, j, 1] = e0
            moments[i, j, 2] = e1
            lc = [lp[g] + xo_logpdf(ystar, exp(u[g]) * I + K) for g in eachindex(u)]
            top = maximum(lc)
            common[i, j] = log(pm) + log(pt) + top + log(sum(exp.(lc .- top) .* w))
        end
        exact = exp.(logpost .- maximum(logpost))
        exact ./= sum(exact)
        want_moments = [sum(exact .* moments[:, :, q]) for q in 1:2]
        common = exp.(common .- maximum(common))
        common ./= sum(common)
        @test count(>(0.02), exact) >= 4
        # The grid has converged: 300 intervals per axis agree with 200 on the
        # pair of split trees far below the Monte Carlo resolution.
        Dm = xo_design(s_mu, trees_mu[end][1])
        E = z .* xo_design(s_tau, trees_tau[end][1])
        K = t_mu .* (Dm * Dm') .+ t_tau .* (E * E')
        c200 = integrate_arms(K, u, w, lp)
        c300 = integrate_arms(K, grid(300)...)
        @test abs(c200[1] - c300[1]) < 1.0e-6
        @test abs(c200[2] - c300[2]) / c300[2] < 1.0e-5 && abs(c200[3] - c300[3]) / c300[3] < 1.0e-5
        index_mu = Dict(TreeReference.key(t) => i for (i, (t, _)) in enumerate(trees_mu))
        index_tau = Dict(TreeReference.key(t) => i for (i, (t, _)) in enumerate(trees_tau))
        want = vec(exact)
        chains = 40
        for (label, extra, base_seed) in (
                ("cold", (; nburn = 500), 5900),
                ("after a warm start", (; nburn = 0, ngfr = 5), 6900),
            )
            freq = zeros(nm * nt, chains)
            means = zeros(chains, 2)
            for c in 1:chains
                fit = bcf(X, z, y; kw..., extra..., nsave = 20_000, seed = base_seed + c)
                @test fit.arm_variances
                scale = Float64(fit.mu_data.transform.scale)
                for d in 1:fit.nsave
                    i = index_mu[tree_key(fit.mu_trees[d][1])]
                    j = index_tau[tree_key(fit.tau_trees[d][1])]
                    freq[(j - 1) * nm + i, c] += 1 / fit.nsave
                end
                means[c, 1] = mean((fit.sigma ./ scale) .^ 2)
                means[c, 2] = mean((fit.sigma1 ./ scale) .^ 2)
            end
            got = vec(mean(freq; dims = 2))
            se = vec(std(freq; dims = 2)) ./ sqrt(chains)
            zscores = abs.(got .- want) ./ max.(se, 1.0e-12)
            @test maximum(zscores[want .> 1.0e-3]) < XO_Z
            @test all(got[want .<= 1.0e-3] .< 5.0e-3)
            @test maximum(se) < 0.01
            zm = zeros(2)
            for q in 1:2
                se_q = std(means[:, q]) / sqrt(chains)
                zm[q] = abs(mean(means[:, q]) - want_moments[q]) / se_q
                @test zm[q] < XO_Z
                @test se_q < 0.05 * want_moments[q]
            end
            get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
                println(
                "  bcf variances by arm, $label: worst |z| = ",
                round(maximum(zscores[want .> 1.0e-3]); digits = 2), ", largest se = ",
                round(maximum(se); digits = 4), ", |z| of E[v0], E[v1] = ",
                round.(zm; digits = 2)
            )
            # Negative control: the posterior with one common variance is far
            # from these frequencies.
            label == "cold" &&
                @test maximum(abs.(got .- vec(common)) ./ max.(se, 1.0e-12)) > 20
        end
    end

    @testset "adaptive coding: fits, verbs, format 6 and refusals" begin
        X = reshape(collect(0.005:0.01:0.995), 100, 1)
        z = repeat([0.0, 1.0], 50)
        y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.1 .* cos.(97 .* (1:100))
        run(; kw...) = bcf(
            X, z, y; propensity = fill(0.5, 100), ntrees_mu = 10,
            ntrees_tau = 5, nsave = 150, nburn = 150, seed = 7, kw...
        )
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        plain = run()
        @test !plain.adaptive_coding && plain.b0 === nothing && plain.b1 === nothing
        @test plain.nosplit_penalty_mu == plain.nosplit_penalty_tau == 1.0
        # Defaults are bit for bit: unit multipliers change nothing.
        @test same(plain, run(; adaptive_coding = false))
        warm = run(; ngfr = 2)
        @test same(warm, run(; ngfr = 2, nosplit_penalty_mu = 1.0, nosplit_penalty_tau = 1.0))
        @test !same(warm, run(; ngfr = 2, nosplit_penalty_mu = 5.0))
        fit = run(; adaptive_coding = true)
        @test fit.adaptive_coding && size(fit.b0) == size(fit.b1) == (150, 1)
        @test same(fit, run(; adaptive_coding = true))
        # The effect is (b1 - b0) tau~(x), and it recovers the heterogeneity.
        effect = vec(mean(cate(fit, [0.1; 0.9;;]); dims = 2))
        @test 0.7 < effect[1] < effect[2] < 2.3
        bins = BART.bin_predictors(fit.tau_data, [0.3;;])
        scale = Float64(fit.tau_data.transform.scale)
        manual = [
            scale * (fit.b1[d] - fit.b0[d]) * BART._bcf_tau(fit, d, bins, 1)
                for d in 1:150
        ]
        @test cate(fit, [0.3;;])[1, :] ≈ manual
        # predict: mu + b_z tau~; the treated minus the control prediction is
        # the CATE draw by draw.
        Xn = [0.3; 0.3;;]
        D = predict(fit, Xn, [0.0, 1.0]; propensity = [0.5, 0.5], draws = true)
        @test vec(D[:, 1, 2] .- D[:, 1, 1]) ≈ manual
        @test length(fitted(fit)) == 100
        @test size(
            posterior_predictive(
                fit, Xn, [0.0, 1.0]; propensity = [0.5, 0.5],
                rng = StableRNG(1)
            )
        ) == (150, 1, 2)
        @test haskey(Dict(BART._scalar_functionals(fit)), "b0")
        @test same(BART._fit_from_document(BART._fit_document(fit)), fit)
        # A record of version 5 loads as a fit without adaptive coding.
        document = BART._fit_document(plain)
        old = deepcopy(document)
        old["version"] = 5
        BART._strip_added_fields!(old["fit"], 5)
        @test !haskey(old["fit"]["fields"], "adaptive_coding") &&
            !haskey(old["fit"]["fields"], "arm_variances")
        @test same(BART._fit_from_document(old), plain)
        # With grow-from-root sweeps and multipliers.
        both = run(;
            adaptive_coding = true, ngfr = 3, nosplit_penalty_mu = 2.0,
            nosplit_penalty_tau = 0.5
        )
        @test both.nosplit_penalty_mu == 2.0 && both.nosplit_penalty_tau == 0.5
        @test same(BART._fit_from_document(BART._fit_document(both)), both)
        # Variances by arm, alone and with adaptive coding and a warm start.
        @test !plain.arm_variances && plain.sigma1 === nothing
        arms = run(; arm_variances = true)
        @test arms.arm_variances && size(arms.sigma1) == (150, 1)
        @test same(arms, run(; arm_variances = true))
        @test same(BART._fit_from_document(BART._fit_document(arms)), arms)
        @test haskey(Dict(BART._scalar_functionals(arms)), "sigma1")
        # The predictive noise of each row is its arm's.
        pp = posterior_predictive(
            arms, [0.3; 0.3;;], [0.0, 1.0]; propensity = [0.5, 0.5],
            rng = StableRNG(2)
        )
        mean_draws = predict(
            arms, [0.3; 0.3;;], [0.0, 1.0]; propensity = [0.5, 0.5],
            draws = true
        )
        noise = StableRNG(2)
        manual = similar(mean_draws)
        for row in 1:2, d in 1:150
            sd = row == 2 ? arms.sigma1[d, 1] : arms.sigma[d, 1]
            manual[d, 1, row] = mean_draws[d, 1, row] + sd * randn(noise)
        end
        @test pp ≈ manual
        all3 = run(;
            arm_variances = true, adaptive_coding = true, ngfr = 2,
            nosplit_penalty_tau = 2.0
        )
        @test all3.arm_variances && all3.adaptive_coding
        @test same(BART._fit_from_document(BART._fit_document(all3)), all3)
        @test_throws ArgumentError bcf(
            X, X[:, 1], y; propensity = nothing, ntrees_mu = 2,
            ntrees_tau = 2, nsave = 2, nburn = 0, arm_variances = true, seed = 1
        )
        @test_throws ArgumentError run(; arm_variances = :yes)
        # Refusals.
        @test_throws ArgumentError bcf(
            X, X[:, 1], y; propensity = nothing, ntrees_mu = 2,
            ntrees_tau = 2, nsave = 2, nburn = 0, adaptive_coding = true, seed = 1
        )
        @test_throws ArgumentError run(; adaptive_coding = 1)
        @test_throws ArgumentError predict(fit, Xn, [0.0, 0.5]; propensity = [0.5, 0.5])
        @test_throws ArgumentError run(; nosplit_penalty_mu = 2.0)
        @test_throws ArgumentError run(; ngfr = 1, nosplit_penalty_tau = 0.0)
    end

    @testset "Gaussian-process extrapolation: the leaf conditional" begin
        # Equation 12 against the precision-matrix route: with Q the inverse
        # of the joint covariance of (r_te, r_tr), the conditional covariance
        # is inv(Q_te,te) and the mean mu - inv(Q_te,te) Q_te,tr (r_tr - mu).
        rng = StableRNG(11)
        Xtr = randn(rng, 6, 3)
        Xte = 2 .+ randn(rng, 3, 3)
        r = randn(rng, 6)
        mu, tau, theta, noise = 0.3, 0.7, 0.1, 0.05
        active = [1, 3]
        delta = [maximum(Xtr[:, v]) - minimum(Xtr[:, v]) for v in active]
        kern(a, b) = tau * exp(
            -theta * sum(
                (a[v] - b[v])^2 / (2 * delta[k]^2)
                    for (k, v) in enumerate(active)
            )
        )
        Xall = vcat(Xte, Xtr)
        J = [kern(Xall[i, :], Xall[j, :]) for i in 1:9, j in 1:9]
        J[4:9, 4:9] .+= noise .* Matrix(I, 6, 6)
        Q = inv(J)
        cov_want = inv(Q[1:3, 1:3])
        mean_want = mu .- cov_want * (Q[1:3, 4:9] * (r .- mu))
        mean, cov = BART._gp_conditional(Xtr, r, Xte, mu, active, delta, tau, theta, noise)
        @test isapprox(mean, mean_want; rtol = 1.0e-10)
        @test isapprox(cov, cov_want; rtol = 1.0e-9)
        # No active variable: a constant kernel, the shrunk leaf mean.
        mean0, cov0 = BART._gp_conditional(Xtr, r, Xte, mu, Int[], Float64[], tau, theta, noise)
        w = tau / (noise + 6 * tau)
        @test all(isapprox.(mean0, mu + w * sum(r .- mu); rtol = 1.0e-12))
        @test all(isapprox.(cov0, tau - 6 * tau * w; rtol = 1.0e-10))
        # A variable of zero range separates distinct values completely.
        @test BART._gp_kernel([1.0, 2.0], [1.0, 2.5], [2], [0.0], tau, theta) == 0.0
        @test BART._gp_kernel([1.0, 2.0], [3.0, 2.0], [2], [0.0], tau, theta) == tau
        # The subsample is uniform without replacement and sorted.
        picks = zeros(Int, 10)
        for _ in 1:20_000
            chosen = BART._gp_subsample(rng, collect(1:10), 3)
            @test issorted(chosen) && allunique(chosen)
            picks[chosen] .+= 1
        end
        se = sqrt(20_000 * 0.3 * 0.7)
        @test maximum(abs.(picks .- 6000) ./ se) < XO_Z
    end

    @testset "Gaussian-process extrapolation: predict_gp" begin
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        y = sin.(2 .* vec(X)) .+ 0.1 .* cos.(37 .* (1:40))
        fit = bart(X, y; ntrees = 5, nburn = 100, nsave = 15, nchains = 2, seed = 3)
        # Rows inside every leaf's range are predicted as by predict, and
        # draw no random number.
        rng = StableRNG(4)
        before = copy(rng)
        inside = predict_gp(fit, X, X[[1, 7, 40], :]; draws = true, rng = rng)
        @test isapprox(inside, predict(fit, X[[1, 7, 40], :]; draws = true); rtol = 1.0e-11)
        @test rand(rng) == rand(before)
        # Exterior rows: reproducible with the same generator.
        Xn = [-0.5; 2.5; 3.0;;]
        a = predict_gp(fit, X, Xn; draws = true, rng = StableRNG(5))
        @test a == predict_gp(fit, X, Xn; draws = true, rng = StableRNG(5))
        @test a != predict_gp(fit, X, Xn; draws = true, rng = StableRNG(6))
        @test size(a) == (15, 2, 3)
        @test predict_gp(fit, X, Xn; rng = StableRNG(5)) ≈ vec(sum(a; dims = (1, 2))) ./ 30
        # A leaf cap below the leaf sizes subsamples its rows.
        small = predict_gp(fit, X, Xn; draws = true, max_leaf_train = 3, rng = StableRNG(5))
        @test size(small) == size(a) && all(isfinite, small)

        # The distribution of the extrapolated draws of a one-tree fit (one
        # draw) against equation 12 computed here: 4,000 replications.
        one = bart(X, y; ntrees = 1, nburn = 300, nsave = 1, seed = 8)
        tree = retained_trees(one)[1]
        scale = Float64(one.data.transform.scale)
        ystar = Float64.(one.data.y)
        tau = sum(abs2, ystar .- sum(ystar) / 40) / 39
        noise = (one.sigma[1, 1] / scale)^2
        leaf_tr = [leaf_node(tree, one.data.bins, i) for i in 1:40]
        bins_n = bin_predictors(one.data, Xn)
        leaf_te = [leaf_node(tree, bins_n, i) for i in 1:3]
        want_mean = zeros(3)
        want_var = zeros(3)
        for leaf in unique(leaf_te)
            te = findall(==(leaf), leaf_te)
            tr = findall(==(leaf), leaf_tr)
            lo, hi = extrema(X[tr, 1])
            # The path splits on the only predictor exactly when the tree has
            # a split; every test row here is outside the range.
            @test all(Xn[i, 1] < lo || Xn[i, 1] > hi for i in te)
            active = tree.nleaves > 1 ? [1] : Int[]
            mu = Float64(tree.value[leaf])
            Xall = vcat(Xn[te, :], X[tr, :])
            nn = length(te) + length(tr)
            kern(a, b) = tau * exp(
                -0.1 * sum(
                    (a[1] - b[1])^2 / (2 * (hi - lo)^2)
                        for _ in active; init = 0.0
                )
            )
            Jm = [kern(Xall[i, :], Xall[j, :]) for i in 1:nn, j in 1:nn]
            k = length(te)
            Jm[(k + 1):end, (k + 1):end] .+= noise .* Matrix(I, length(tr), length(tr))
            Qm = inv(Jm)
            C = inv(Qm[1:k, 1:k])
            want_mean[te] .= scale .* (mu .- C * (Qm[1:k, (k + 1):end] * (ystar[tr] .- mu))) .+
                one.data.transform.offset
            want_var[te] .= scale^2 .* diag(C)
        end
        R = 4000
        sims = zeros(R, 3)
        g = StableRNG(9)
        for k in 1:R
            sims[k, :] .= vec(predict_gp(one, X, Xn; draws = true, rng = g))
        end
        for i in 1:3
            m = mean(sims[:, i])
            v = var(sims[:, i])
            @test abs(m - want_mean[i]) / sqrt(want_var[i] / R) < XO_Z
            @test abs(v - want_var[i]) / (want_var[i] * sqrt(2 / (R - 1))) < XO_Z
        end

        # Refusals.
        @test_throws ArgumentError predict_gp(fit, X[1:39, :], Xn)
        @test_throws ArgumentError predict_gp(fit, reverse(X; dims = 1), Xn)
        @test_throws ArgumentError predict_gp(fit, X, [NaN;;])
        @test_throws ArgumentError predict_gp(fit, X, hcat(Xn, Xn))
        @test_throws ArgumentError predict_gp(fit, X, Xn; theta = 0.0)
        @test_throws ArgumentError predict_gp(fit, X, Xn; max_leaf_train = 0)
        @test_throws ArgumentError predict_gp(
            bart(
                X, y; ntrees = 2, nburn = 2, nsave = 2,
                seed = 1, retain = :fitted
            ), X, Xn
        )
        @test_throws BART.NotImplementedError predict_gp(
            bart(
                X, y .> 0; ntrees = 2, nburn = 2,
                nsave = 2, seed = 1, outcome = ProbitOutcome()
            ), X, Xn
        )
        @test_throws BART.NotImplementedError predict_gp(
            bart(
                X, y; ntrees = 2, nburn = 2,
                nsave = 2, seed = 1, weights = fill(2.0, 40)
            ), X, Xn
        )
        @test_throws BART.NotImplementedError predict_gp(
            bart(
                X, y; ntrees = 2, nburn = 2,
                nsave = 2, seed = 1, offset = zeros(40)
            ), X, Xn
        )
    end
end
