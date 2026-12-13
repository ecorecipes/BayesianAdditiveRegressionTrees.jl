# Backlog gap 7: bartz's options on the package's bartz ports. For the
# fixed-depth model (src/fixeddepth.jl, src/fixeddepth_split.jl): fixed split
# weights, the Dirichlet sparse prior (with `min_leaf_n = 0`, where the tree
# prior's normalizing constant is one), known observation weights and a
# sampled leaf variance; for the multivariate model (src/fixeddepth_mv.jl):
# known observation weights. Checks:
#
# - the update of the Dirichlet split probabilities given fixed trees against
#   its exact conditional, in closed form, with two negative controls: the
#   conjugate update that ignores the nodes lacking a variable (bartz's
#   `augment = False`) and bartz's normalization over the predictors that
#   have a cutpoint, both rejected by the same test;
# - the chain against exact posteriors of small problems (enumerated tree
#   supports, the noise variance integrated, or the leaf variance integrated
#   with the noise variance fixed): weights, fixed split weights,
#   `min_leaf_n = 0`, the Dirichlet prior with a fixed concentration (its
#   probabilities integrated in closed form) and a sampled leaf variance,
#   each with a negative control where it is informative;
# - Geweke joint-distribution tests with every new conditional on at once
#   (weights, leaf variance, Dirichlet split probabilities and their
#   concentration, noise variance), with a negative control (the data drawn
#   without the weights);
# - the multivariate model with weights against its exact posterior and in a
#   Geweke test;
# - defaults unchanged, unit weights bit for bit, refusals.
#
# Thresholds: batch means with |z| <= 5 and a bound on every standard error,
# as in test_fixed_depth.jl. Seeds are fixed and were not selected.

using StableRNGs: StableRNG
using LinearAlgebra
using LinearAlgebra: Symmetric, cholesky, logdet, Diagonal, diag

const FDO_Z = 5.0

fdo_node_key!(key, s, t) = begin
    ninternal = size(s.cut, 1)
    for node in 1:ninternal
        c = s.cut[node, t]
        key[node] = c
        key[ninternal + node] = c == 0 ? 0 : s.var[node, t]
    end
    key
end

function fdo_reference_key(tree, ninternal)
    key = zeros(Int32, 2 * ninternal)
    function walk(subtree, node)
        subtree === nothing && return
        v, k, left, right = subtree
        key[node] = k
        key[ninternal + node] = v
        walk(left, 2node)
        return walk(right, 2node + 1)
    end
    walk(tree, 1)
    return key
end

function fdo_forest(s, probe_bins, q)
    ninternal = size(s.cut, 1)
    f = 0.0
    for t in axes(s.cut, 2)
        node = 1
        while node <= ninternal && s.cut[node, t] != 0
            node = 2node + (probe_bins[q, s.var[node, t]] >= s.cut[node, t])
        end
        f += s.leaf[node, t]
    end
    return f
end

# Batch means of the tree indicators (one tree), f at the probes and the
# columns of `extra(s)`; `before!(s)` runs before every sweep.
function fdo_batches(
        s, tree_index, probe_bins; batches = 50, batch_length = 10_000,
        before! = s -> nothing, extra = s -> Float64[]
    )
    ninternal = size(s.cut, 1)
    nprobes = size(probe_bins, 1)
    ntrees_enumerated = length(tree_index)
    nextra = length(extra(s))
    out = zeros(batches, ntrees_enumerated + nprobes + nextra)
    key = zeros(Int32, 2 * ninternal)
    for b in 1:batches, _ in 1:batch_length
        before!(s)
        sample!(s, 1)
        out[b, tree_index[fdo_node_key!(key, s, 1)]] += 1
        for q in 1:nprobes
            out[b, ntrees_enumerated + q] += fdo_forest(s, probe_bins, q)
        end
        out[b, (ntrees_enumerated + nprobes + 1):end] .+= extra(s)
    end
    return out ./ batch_length
end

# |z| of every column with a target; the standard error of each must be
# below 5 % of its scale. Returns the worst |z|.
function fdo_check(batches, targets, scales; label = "")
    estimate, mcse = m3_batch_summary(batches)
    worst = 0.0
    for j in eachindex(targets)
        isnan(targets[j]) && continue
        @test mcse[j] < 0.05 * scales[j]
        if mcse[j] == 0
            @test abs(targets[j]) < 1.0e-4
            continue
        end
        z = abs(estimate[j] - targets[j]) / mcse[j]
        worst = max(worst, z)
        z <= FDO_Z || println(
            stderr, "  fixed-depth options $label: column $j estimate ",
            estimate[j], " target ", targets[j], " mcse ", mcse[j]
        )
        @test z <= FDO_Z
    end
    return worst
end

# The worst |z| against targets that must be rejected (a negative control).
function fdo_worst_z(batches, targets)
    estimate, mcse = m3_batch_summary(batches)
    return maximum(
        abs(estimate[j] - targets[j]) / mcse[j]
            for j in eachindex(targets) if !isnan(targets[j]) && mcse[j] > 0
    )
end

# For a reference tree on the two-predictor support `grid` (uniform weights),
# the number of internal nodes splitting on each predictor at which both
# predictors have a cutpoint left. Under split probabilities `(s1, s2)` the
# tree's prior is `product_mass * 2^(a1 + a2) * s1^a1 * s2^a2` (each such node
# has rule mass `s_v / K` instead of `1 / (2K)`; a node with one eligible
# predictor has `1 / K` under both).
function fdo_dirichlet_exponents(grid, tree)
    a = [0, 0]
    function walk(subtree, path)
        subtree === nothing && return
        v, k, left, right = subtree
        vars = unique(first.(GridTreeReference.eligible(grid, path)))
        length(vars) == 2 && (a[v] += 1)
        walk(left, vcat(path, [(v, k, true)]))
        return walk(right, vcat(path, [(v, k, false)]))
    end
    walk(tree, [])
    return a
end

logbeta(a, b) = BART.loggamma(a) + BART.loggamma(b) - BART.loggamma(a + b)

# Gauss-Legendre nodes and weights on [-1, 1] (Golub-Welsch).
function fdo_gauss_legendre(n)
    J = zeros(n, n)
    for i in 1:(n - 1)
        b = i / sqrt(4i^2 - 1)
        J[i, i + 1] = J[i + 1, i] = b
    end
    F = LinearAlgebra.eigen(Symmetric(J))
    return F.values, 2 .* F.vectors[1, :] .^ 2
end

# Exact posterior of a one-tree multivariate problem with fixed precisions
# and row precision weights `w`: vec of the K x n targets has covariance
# diag(1 ./ w) ⊗ P⁻¹ + B B' ⊗ Λ⁻¹ (masked entries marginalized out).
# Returns tree probabilities and E[f | y] (K x probes).
function fdo_mv_exact(trees, masses, cuts, x, probes, R, P, Lambda, w; observed)
    K, n = size(R)
    Se, Smu = inv(P), inv(Lambda)
    nq = length(probes)
    obs = findall(vec(observed))
    v = vec(R)[obs]
    logpost = Float64[]
    means = Matrix{Float64}[]
    for (tree, mass) in zip(trees, masses)
        rows, L = mvfd_memberships(tree, cuts, x)
        prows, _ = mvfd_memberships(tree, cuts, probes)
        B = [rows[i] == l ? 1.0 : 0.0 for i in 1:n, l in 1:L]
        Cq = [prows[q] == l ? 1.0 : 0.0 for q in 1:nq, l in 1:L]
        C = kron(Matrix(Diagonal(1 ./ w)), Se) + kron(B * B', Smu)
        CfY = kron(Cq * B', Smu)
        C = C[obs, obs]
        CfY = CfY[:, obs]
        F = cholesky(Symmetric(C))
        push!(logpost, log(mass) - 0.5 * (logdet(F) + v' * (F \ v)))
        push!(means, reshape(CfY * (F \ v), K, nq))
    end
    p = exp.(logpost .- maximum(logpost))
    p ./= sum(p)
    return (probabilities = p, mean = sum(p .* means))
end

# Batch means of the tree indicators (one tree) and of f at the probes.
function fdo_mv_batches(s, tree_index, probe_bins; batches = 50, batch_length = 4_000)
    K = size(s.leaf, 1)
    nq = size(probe_bins, 1)
    ntrees_enumerated = length(tree_index)
    out = zeros(batches, ntrees_enumerated + K * nq)
    key = zeros(Int32, 2 * size(s.cut, 1))
    for b in 1:batches, _ in 1:batch_length
        sample!(s, 1)
        out[b, tree_index[mvfd_sampler_key!(key, s, 1)]] += 1
        for q in 1:nq
            f = mvfd_forest_at(s, probe_bins, q)
            for j in 1:K
                out[b, ntrees_enumerated + (q - 1) * K + j] += f[j]
            end
        end
    end
    return out ./ batch_length
end

# The support of P2 (two predictors) under the grid prior.
function fdo_support(X, cuts, alpha, beta, max_depth, min_leaf_n; weights = ones(size(X, 2)))
    grid = GridTreeReference.Support(
        Matrix{Float64}(X), cuts, alpha, beta, max_depth,
        min_leaf_n, weights, false, 0, 1.0
    )
    routing = TreeReference.Support(
        Matrix{Float64}(X), cuts, alpha, beta, max_depth,
        min_leaf_n, weights
    )
    return grid, routing, GridTreeReference.enumerate_trees(grid)
end

# Exact posterior of a one-tree problem (noise variance integrated) from
# enumerated (tree, mass) pairs, with precision weights.
function fdo_reference(routing, enumerated, ystar, tau2, nu, lambda, probes; weights)
    trees = first.(enumerated)
    functionals = state -> [
        M5EnsembleReference.probe_functional(
            routing, trees, state,
            probes[q, :], tau2, 1
        ) for q in axes(probes, 1)
    ]
    return M5EnsembleReference.posterior(
        routing, ystar, 1, tau2, nu, lambda;
        weights = weights, functionals = functionals, enumerated = enumerated
    )
end

# Exact posterior of a one-tree problem with the noise variance fixed at `v`
# and the leaf variance `tau2 ~ InverseGamma(a, b)` integrated by Simpson's
# rule in log tau2: tree probabilities, E[f | y] at the probes, E[tau2 | y]
# and E[1 / tau2 | y].
function fdo_leaf_scale_reference(
        routing, enumerated, ystar, v, a, b, probes;
        intervals = 2000, lower = -25.0, upper = 8.0
    )
    n = length(ystar)
    u = range(lower, upper; length = intervals + 1)
    quadrature = EnsembleReference.simpson_weights(intervals + 1) .* (step(u) / 3)
    tau2 = exp.(u)
    # Density of log tau2: IG(a, b) density times the Jacobian tau2.
    log_prior = a * log(b) - BART.loggamma(a) .- a .* u .- b ./ tau2
    trees = first.(enumerated)
    masses = last.(enumerated)
    nq = size(probes, 1)
    logw = zeros(length(trees), length(u))
    fmean = zeros(length(trees), nq, length(u))
    for (j, tree) in enumerate(trees)
        rows = [EnsembleReference.leaf_path(routing, tree, routing.X[i, :]) for i in 1:n]
        K = [Float64(rows[i] == rows[l]) for i in 1:n, l in 1:n]
        cq = [
            Float64(EnsembleReference.leaf_path(routing, tree, probes[q, :]) == rows[i])
                for q in 1:nq, i in 1:n
        ]
        for (g, t2) in enumerate(tau2)
            C = Symmetric(v .* Matrix(Diagonal(ones(n))) .+ t2 .* K)
            F = cholesky(C)
            alpha_vec = F \ ystar
            logw[j, g] = log(masses[j]) + log_prior[g] -
                0.5 * (logdet(F) + ystar' * alpha_vec)
            fmean[j, :, g] = t2 .* (cq * alpha_vec)
        end
    end
    density = exp.(logw .- maximum(logw)) .* quadrature'
    Z = sum(density)
    probabilities = vec(sum(density; dims = 2)) ./ Z
    probe_mean = [sum(density .* fmean[:, q, :]) / Z for q in 1:nq]
    return (
        probabilities = probabilities, probe_mean = probe_mean,
        mean_tau2 = sum(density .* tau2') / Z, mean_inv_tau2 = sum(density ./ tau2') / Z,
    )
end

const FDO_P2 = M4Tiny.P2

@testset "Fixed-depth model: bartz's options (backlog gap 7)" begin
    X, y, probes = FDO_P2.X, FDO_P2.y, FDO_P2.probes
    k, sigest = FDO_P2.k, FDO_P2.sigest
    alpha, beta, nu = 0.5, 2.0, 3.0
    base = (;
        ntrees = 1, k = k, sigest = sigest, alpha = alpha, beta = beta, nu = nu,
        max_depth = 2,
    )
    tau2 = 0.25 / k^2

    @testset "defaults, unit weights and refusals" begin
        Xr = rand(StableRNG(1), 80, 3)
        yr = sin.(3 .* Xr[:, 1]) .+ 0.2 .* randn(StableRNG(2), 80)
        plain = bart_fixed_depth(
            Xr, yr; max_depth = 3, ntrees = 5, nburn = 10, nsave = 10,
            seed = 3
        )
        @test plain.split_probabilities === nothing && plain.concentration === nothing
        @test plain.weights === nothing && plain.weight_convention === :none
        @test plain.leaf_variance === nothing
        @test plain.model.split_prior == UniformSplitPrior()
        unit = bart_fixed_depth(
            Xr, yr; max_depth = 3, ntrees = 5, nburn = 10, nsave = 10,
            seed = 3, weights = ones(80)
        )
        @test unit.leaf == plain.leaf && unit.sigma == plain.sigma && unit.cut == plain.cut
        @test unit.weight_convention === :precision
        @test model_fingerprint(unit.model) != model_fingerprint(plain.model)
        # FixedSplitPrior with equal weights is the uniform prior, through the
        # weighted draw: a different random stream, the same model otherwise.
        @test_throws BART.NotImplementedError bart_fixed_depth(
            Xr, yr; nburn = 1, nsave = 1,
            split_prior = DirichletSplitPrior()
        )
        @test occursin(
            "min_leaf_n = 0", sprint(
                showerror, try
                    bart_fixed_depth(Xr, yr; nburn = 1, nsave = 1, split_prior = DirichletSplitPrior())
                catch err
                    err
                end
            )
        )
        @test_throws BART.NotImplementedError FixedDepthSampler(
            Xr, yr; min_leaf_n = 0,
            split_prior = DirichletSplitPrior(), seed = 1, device = :something, weights = ones(80)
        )
        # The pointer-based sampler keeps refusing an empty-leaf support.
        @test_throws BART.NotImplementedError bart(
            Xr, yr; min_leaf_n = 0,
            constraint_policy = :globally_conditioned_prior, nburn = 1, nsave = 1
        )
        @test_throws BART.NotImplementedError bart(
            Xr, yr; min_leaf_n = 0, nburn = 1,
            nsave = 1
        )
        @test_throws ArgumentError bart_fixed_depth(
            Xr, yr; weights = ones(79), nburn = 1,
            nsave = 1
        )
        @test_throws ArgumentError bart_fixed_depth(
            Xr, yr; sample_leaf_scale = 3, nburn = 1,
            nsave = 1
        )
        @test_throws ArgumentError bart_fixed_depth(
            Xr, yr; split_prior = FixedSplitPrior([1.0]),
            nburn = 1, nsave = 1
        )
        # A predictor of weight zero is never split on.
        zero = bart_fixed_depth(
            Xr, yr; max_depth = 3, ntrees = 10, nburn = 20, nsave = 20,
            seed = 4, split_prior = FixedSplitPrior([1.0, 0.0, 2.0])
        )
        @test !any(zero.var[zero.cut .!= 0] .== 2)
        @test any(zero.var[zero.cut .!= 0] .== 3)
        # Records of the options.
        sparse = bart_fixed_depth(
            Xr, yr; max_depth = 3, ntrees = 5, nburn = 10, nsave = 10,
            nchains = 2, seed = 5, min_leaf_n = 0,
            split_prior = DirichletSplitPrior(; groups = [1, 1, 2]), sample_leaf_scale = true,
            weights = fill(2.0, 80), weight_convention = :sd_multiplier
        )
        @test size(sparse.split_probabilities) == (10, 2, 2)
        @test all(x -> isapprox(x, 1.0; atol = 1.0e-12), sum(sparse.split_probabilities; dims = 3))
        @test size(sparse.concentration) == (10, 2) && all(>(0), sparse.concentration)
        @test size(sparse.leaf_variance) == (10, 2) && all(>(0), sparse.leaf_variance)
        @test sparse.weights == fill(2.0, 80) && sparse.weight_convention === :sd_multiplier
        @test sparse.model.leaf_variance_prior === :inverse_gamma
        @test sparse.model.split_prior isa DirichletSplitPrior && sparse.model.min_leaf_n == 0
        # The same seed reproduces the run, and a saved fit loads as itself.
        again = bart_fixed_depth(
            Xr, yr; max_depth = 3, ntrees = 5, nburn = 10, nsave = 10,
            nchains = 2, seed = 5, min_leaf_n = 0,
            split_prior = DirichletSplitPrior(; groups = [1, 1, 2]), sample_leaf_scale = true,
            weights = fill(2.0, 80), weight_convention = :sd_multiplier
        )
        @test again.leaf == sparse.leaf && again.split_probabilities == sparse.split_probabilities
        @test again.leaf_variance == sparse.leaf_variance
        loaded = BART._fit_from_document(BART._fit_document(sparse))
        @test model_fingerprint(loaded.model) == model_fingerprint(sparse.model)
        for name in fieldnames(FixedDepthFit)
            name in (:data, :model) && continue
            @test isequal(getfield(loaded, name), getfield(sparse, name))
        end
        @test predict(loaded, Xr) == predict(sparse, Xr)
        # A record of version 4 is read as a fit without the options.
        document = BART._fit_document(plain)
        @test document["version"] == BART._FIT_FORMAT_VERSION
        old = deepcopy(document)
        old["version"] = 4
        BART._strip_added_fields!(old["fit"], 4)
        @test !haskey(old["fit"]["fields"], "leaf_variance")
        previous = BART._fit_from_document(old)
        @test previous.weight_convention === :none && previous.split_probabilities === nothing
        @test predict(previous, Xr) == predict(plain, Xr)
        damaged = deepcopy(document)
        damaged["version"] = 4
        @test occursin(
            "older than version 5",
            sprint(
                showerror, try
                    BART._fit_from_document(damaged)
                catch err
                    err
                end
            )
        )
    end

    @testset "Dirichlet split probabilities given the trees: exact conditional" begin
        # Three predictors, the third constant (no cutpoint, so blocked at
        # every node). Tree 1: root on x2 (its only cutpoint), left child on
        # x1, where x2 is used up; tree 2: root on x1 (second cutpoint), left
        # child on x1 (first cutpoint). Blocked sets: {3}, {2, 3}, {3}, {3}.
        X3 = hcat(FDO_P2.X, ones(size(FDO_P2.X, 1)))
        function fixed_trees(prior)
            s = FixedDepthSampler(
                X3, FDO_P2.y; max_depth = 2, ntrees = 2, min_leaf_n = 0,
                split_prior = prior, seed = 11
            )
            @test s.ncuts == Int32[2, 1, 0]
            s.var[1, 1] = 2; s.cut[1, 1] = 1; s.var[2, 1] = 1; s.cut[2, 1] = 1
            s.var[1, 2] = 1; s.cut[1, 2] = 2; s.var[2, 2] = 1; s.cut[2, 2] = 1
            return s
        end
        rng = StableRNG(12)
        function run_updates(s; batches = 50, batch_length = 4_000)
            G = length(s.split.state.log_s)
            out = zeros(batches, G)
            for b in 1:batches, _ in 1:batch_length
                BART._fd_update_split!(rng, s)
                out[b, :] .+= exp.(s.split.state.log_s)
            end
            return out ./ batch_length
        end
        # Singletons, concentration 3 (alpha / G = 1). With s3 = t,
        # s1 = (1 - t) u, s2 = (1 - t)(1 - u), the conditional
        # s1^3 s2 / ((s1 + s2)^3 s1) times the Jacobian (1 - t) is
        # u^2 (1 - u) (1 - t): u ~ Beta(3, 2), t ~ Beta(1, 2) independent.
        s = fixed_trees(DirichletSplitPrior(; concentration = 3.0))
        batches = run_updates(s)
        exact = [(2 / 3) * (3 / 5), (2 / 3) * (2 / 5), 1 / 3]
        worst = fdo_check(batches, exact, fill(0.2, 3); label = "split conditional")
        @test s.split.state.counts == [3, 1, 0]
        # Negative controls. The conjugate update Dir(1 + c) = Dir(4, 2, 1)
        # (bartz with augment = False), and bartz's normalization over the
        # predictors with a cutpoint, whose conditional drops the factor of
        # x3 (u ~ Beta(3, 2), t ~ Beta(1, 6)), are both rejected.
        @test fdo_worst_z(batches, [4 / 7, 2 / 7, 1 / 7]) > 20
        @test fdo_worst_z(batches, [(6 / 7) * (3 / 5), (6 / 7) * (2 / 5), 1 / 7]) > 20
        # Groups [1, 1, 2] with concentration 2: every node's rule mass is
        # w_v / e_u = 1 or 1/2 whatever s, so the conditional is the prior
        # Dir(1, 1) (E s1 = 1/2), not the conjugate Dir(5, 1) (E s1 = 5/6).
        g = fixed_trees(DirichletSplitPrior(; concentration = 2.0, groups = [1, 1, 2]))
        gbatches = run_updates(g)
        worst = max(
            worst, fdo_check(
                gbatches, [0.5, 0.5], fill(0.2, 2);
                label = "grouped split conditional"
            )
        )
        @test fdo_worst_z(gbatches, [5 / 6, 1 / 6]) > 20
        REFERENCE_MODE.progress &&
            println(stderr, "  fixed-depth split conditional: worst |z| = ", worst)
    end

    @testset "Poisson and binomial variates" begin
        rng = StableRNG(13)
        for mu in (0.3, 7.5, 40.0, 2_500.0, 1.0e7)
            draws = [BART._fd_poisson(rng, mu) for _ in 1:20_000]
            mo = m3_moments(draws)
            @test abs(mo.mean - mu) <= 5 * mo.mean_se
            @test abs(mo.variance - mu) <= 5 * mo.variance_se
            @test all(d -> d == round(d) && d >= 0, draws)
        end
        @test BART._fd_poisson(rng, 0.0) == 0.0
        @test_throws BART.NumericalStateError BART._fd_poisson(rng, NaN)
        draws = [BART._fd_binomial(rng, 1_000.0, 0.3) for _ in 1:20_000]
        mo = m3_moments(draws)
        @test abs(mo.mean - 300) <= 5 * mo.mean_se && abs(mo.variance - 210) <= 5 * mo.variance_se
    end

    @testset "the chain against exact posteriors" begin
        s0 = FixedDepthSampler(X, y; base..., seed = 0)
        cuts = deepcopy(s0.data.cutpoints)
        ystar = M4Tiny.transformed(y).ystar
        lambda = s0.model.lambda
        ninternal = size(s0.cut, 1)
        probe_bins = bin_predictors(s0.data, probes)
        nq = size(probes, 1)
        worst = 0.0
        sigma_extra = s -> [Float64(s.sigma2), 1 / Float64(s.sigma2)]
        function standard_targets(reference)
            return vcat(
                reference.probabilities, reference.functional_mean,
                reference.mean_v, reference.mean_precision
            )
        end
        run_case = function (
                name, options, enumerated, targets; seeds = 1:2,
                extra = sigma_extra, negative = nothing,
            )
            trees = first.(enumerated)
            index = Dict(fdo_reference_key(tree, ninternal) => i for (i, tree) in enumerate(trees))
            ntrees_enumerated = length(trees)
            scales = [
                j <= ntrees_enumerated ? 0.2 : max(abs(targets[j]), sqrt(tau2))
                    for j in eachindex(targets)
            ]
            @testset "$name" begin
                for seed in seeds
                    s = FixedDepthSampler(X, y; base..., options..., seed = seed)
                    sample!(s, 2_000)
                    batches = fdo_batches(s, index, probe_bins; extra = extra)
                    @test BART._fd_check(s) < 1.0e-12
                    worst = max(worst, fdo_check(batches, targets, scales; label = name))
                    negative === nothing || @test fdo_worst_z(batches, negative) > 10
                end
            end
        end

        # Precision weights (and standard-deviation multipliers).
        grid, routing, enumerated = fdo_support(X, cuts, alpha, beta, 2, 1)
        w = [0.4 + 0.15 * (i % 7) for i in eachindex(y)]
        for convention in (:precision, :sd_multiplier)
            precision = convention === :precision ? w : 1 ./ w .^ 2
            reference = fdo_reference(
                routing, enumerated, ystar, tau2, nu, lambda, probes;
                weights = precision
            )
            unweighted = fdo_reference(
                routing, enumerated, ystar, tau2, nu, lambda, probes;
                weights = ones(length(y))
            )
            run_case(
                "weights, $convention", (; weights = w, weight_convention = convention),
                enumerated, standard_targets(reference);
                negative = standard_targets(unweighted)
            )
        end

        # Fixed split weights: x2 three times as likely as x1.
        sw = [1.0, 3.0]
        grid, routing, enumerated = fdo_support(X, cuts, alpha, beta, 2, 1; weights = sw)
        reference = fdo_reference(
            routing, enumerated, ystar, tau2, nu, lambda, probes;
            weights = ones(length(y))
        )
        _, _, uniform_enumerated = fdo_support(X, cuts, alpha, beta, 2, 1)
        uniform = fdo_reference(
            routing, uniform_enumerated, ystar, tau2, nu, lambda, probes;
            weights = ones(length(y))
        )
        run_case(
            "fixed split weights [1, 3]", (; split_prior = FixedSplitPrior(sw)),
            enumerated, standard_targets(reference); negative = standard_targets(uniform)
        )

        # Empty leaves allowed (min_leaf_n = 0): the grid prior itself.
        grid0, routing0, enumerated0 = fdo_support(X, cuts, alpha, beta, 2, 0)
        @test length(enumerated0) > length(uniform_enumerated)
        reference0 = fdo_reference(
            routing0, enumerated0, ystar, tau2, nu, lambda, probes;
            weights = ones(length(y))
        )
        run_case(
            "min_leaf_n = 0", (; min_leaf_n = 0), enumerated0,
            standard_targets(reference0)
        )

        # The Dirichlet prior, concentration 2 (s ~ Dir(1, 1)), min_leaf_n = 0:
        # every tree's prior mass integrated over s in closed form
        # (fdo_dirichlet_exponents), and E[s1 | y] = sum_T p(T | y) (1 + a1) /
        # (2 + a1 + a2).
        exps = [fdo_dirichlet_exponents(grid0, tree) for tree in first.(enumerated0)]
        integrated = [
            (tree, mass * 2.0^(e[1] + e[2]) * exp(logbeta(1 + e[1], 1 + e[2])))
                for ((tree, mass), e) in zip(enumerated0, exps)
        ]
        dreference = fdo_reference(
            routing0, integrated, ystar, tau2, nu, lambda, probes;
            weights = ones(length(y))
        )
        es1 = sum(
            p * (1 + e[1]) / (2 + e[1] + e[2])
                for (p, e) in zip(dreference.probabilities, exps)
        )
        dtargets = vcat(standard_targets(dreference), es1)
        # Negative control: the conjugate update's target replaces the
        # integrated masses by those of a fixed s = (1/2, 1/2); the tree
        # probabilities alone are compared.
        run_case(
            "Dirichlet split prior (concentration 2), min_leaf_n = 0",
            (; min_leaf_n = 0, split_prior = DirichletSplitPrior(; concentration = 2.0)),
            integrated, dtargets;
            extra = s -> [
                Float64(s.sigma2), 1 / Float64(s.sigma2),
                exp(s.split.state.log_s[1]),
            ]
        )
        @test 0.3 < es1 < 0.7

        # A sampled leaf variance, the noise variance fixed: tau2 integrated.
        v0 = 0.5
        a_leaf = 1.5
        b_leaf = a_leaf * tau2
        grid, routing, enumerated = fdo_support(X, cuts, alpha, beta, 2, 1)
        lref = fdo_leaf_scale_reference(routing, enumerated, ystar, v0, a_leaf, b_leaf, probes)
        # StochTree's halved hyperparameters, IG(a/2, b/2): a negative control.
        halved = fdo_leaf_scale_reference(
            routing, enumerated, ystar, v0, a_leaf / 2,
            b_leaf / 2, probes
        )
        ltargets = vcat(lref.probabilities, lref.probe_mean, lref.mean_tau2, lref.mean_inv_tau2)
        lnegative = vcat(
            fill(NaN, length(enumerated) + nq), halved.mean_tau2,
            halved.mean_inv_tau2
        )
        @test sum(lref.probabilities) ≈ 1
        trees = first.(enumerated)
        index = Dict(fdo_reference_key(tree, ninternal) => i for (i, tree) in enumerate(trees))
        lscales = vcat(
            fill(0.2, length(trees)), fill(sqrt(tau2) + maximum(abs, ystar), nq),
            lref.mean_tau2, lref.mean_inv_tau2
        )
        @testset "sampled leaf variance (noise variance fixed)" begin
            for seed in 1:2
                s = FixedDepthSampler(
                    X, y; base..., sample_sigma2 = false, initial_sigma2 = v0,
                    sample_leaf_scale = InverseGammaLeafScale(; shape = a_leaf), seed = seed
                )
                @test s.leaf_prior == (a_leaf, b_leaf)
                sample!(s, 2_000)
                batches = fdo_batches(
                    s, index, probe_bins;
                    extra = s -> [s.leaf_variance, 1 / s.leaf_variance]
                )
                worst = max(worst, fdo_check(batches, ltargets, lscales; label = "leaf scale"))
                @test fdo_worst_z(batches, lnegative) > 10
            end
        end
        REFERENCE_MODE.progress &&
            println(stderr, "  fixed-depth options, exact posteriors: worst |z| = ", worst)
    end

    @testset "Geweke joint-distribution test: every new conditional at once" begin
        # Prior and data are drawn alternately with the sampler's sweeps: the
        # chain's marginals must be the prior's. Weights, a sampled leaf
        # variance, the Dirichlet prior with its concentration sampled, the
        # noise variance sampled, min_leaf_n = 0, two predictors.
        w = [0.4 + 0.15 * (i % 7) for i in eachindex(y)]
        a_leaf = 4.0
        options = (;
            base..., max_depth = 2, min_leaf_n = 0, weights = w,
            split_prior = DirichletSplitPrior(), sample_leaf_scale =
                InverseGammaLeafScale(; shape = a_leaf),
        )
        s0 = FixedDepthSampler(X, y; options..., seed = 0)
        cuts = deepcopy(s0.data.cutpoints)
        grid0, routing0, enumerated0 = fdo_support(X, cuts, alpha, beta, 2, 0)
        trees = first.(enumerated0)
        exps = [fdo_dirichlet_exponents(grid0, tree) for tree in trees]
        # The prior of a tree: s ~ Dir(c, c) with c = alpha / 2, and
        # lambda = alpha / (alpha + 2) ~ Beta(1/2, 1); lambda = u^2 removes the
        # endpoint singularity (density 2 u * lambda^(-1/2) / B(1/2, 1) = 1).
        nodes, weights_gl = fdo_gauss_legendre(200)
        uu = (nodes .+ 1) ./ 2
        wu = weights_gl ./ 2
        prior_tree = zeros(length(trees))
        for (u, wq) in zip(uu, wu)
            lam = u^2
            alpha_d = 2 * lam / (1 - lam)
            c = alpha_d / 2
            for (j, ((tree, mass), e)) in enumerate(zip(enumerated0, exps))
                prior_tree[j] += wq * mass * 2.0^(e[1] + e[2]) *
                    exp(logbeta(c + e[1], c + e[2]) - logbeta(c, c))
            end
        end
        @test isapprox(sum(prior_tree), 1.0; atol = 1.0e-6)
        b_leaf = s0.leaf_prior[2]
        prior_tau2 = b_leaf / (a_leaf - 1)
        prior_precision = 1 / s0.model.lambda   # E[1 / sigma2]
        ninternal = size(s0.cut, 1)
        index = Dict(fdo_reference_key(tree, ninternal) => i for (i, tree) in enumerate(trees))
        probe_bins = bin_predictors(s0.data, probes[1:2, :])
        targets = vcat(
            prior_tree, zeros(2), prior_tau2, a_leaf / b_leaf, prior_precision,
            0.5, 1 / 3
        )
        scales = vcat(
            fill(0.2, length(trees)), fill(sqrt(prior_tau2), 2), prior_tau2,
            a_leaf / b_leaf, prior_precision, 0.5, 1 / 3
        )
        extra = s -> [
            s.leaf_variance, 1 / s.leaf_variance, 1 / Float64(s.sigma2),
            exp(s.split.state.log_s[1]),
            s.split.state.concentration / (s.split.state.concentration + 2),
        ]
        worst = 0.0
        for (seed, use_weights) in ((1, true), (2, true), (3, false))
            s = FixedDepthSampler(X, y; options..., seed = seed)
            data_rng = StableRNG(200 + seed)
            omega = Float64.(s.precision)
            draw_data! = function (s)
                # y* = forest + e, e_i ~ N(0, sigma2 / omega_i); the control
                # (use_weights = false) draws e_i ~ N(0, sigma2).
                f = Float64.(s.engine.y) .- Float64.(s.engine.residual)
                e = sqrt(Float64(s.sigma2)) .* randn(data_rng, length(f))
                use_weights && (e ./= sqrt.(omega))
                s.engine.y .= f .+ e
                s.data.y .= s.engine.y      # read by `_fd_check`
                BART._fd_refresh!(s.engine, s)
                return nothing
            end
            for _ in 1:2_000
                draw_data!(s)
                sample!(s, 1)
            end
            batches = fdo_batches(
                s, index, probe_bins; batch_length = 4_000,
                before! = draw_data!, extra = extra
            )
            @test BART._fd_check(s) < 1.0e-10
            if use_weights
                worst = max(worst, fdo_check(batches, targets, scales; label = "Geweke"))
            else
                # Negative control: data drawn without the weights.
                @test fdo_worst_z(batches, targets) > 10
            end
        end
        REFERENCE_MODE.progress &&
            println(stderr, "  fixed-depth options, Geweke: worst |z| = ", worst)
    end
end

@testset "Multivariate fixed-depth model: observation weights (backlog gap 7)" begin
    x = [0.05, 0.2, 0.35, 0.5, 0.7, 0.9]
    X = reshape(x, :, 1)
    R = [-0.5 -0.3 0.1 0.4 0.6 0.2; 0.3 0.4 -0.1 -0.2 -0.3 -0.5]
    P = inv([0.6 0.2; 0.2 0.5])
    Lambda = inv([0.5 -0.2; -0.2 0.4])
    probes = [0.1, 0.6, 0.95]
    w = [0.5, 1.5, 0.8, 2.0, 1.0, 0.6]
    @testset "defaults, unit weights, refusals and records" begin
        Y = permutedims(R)
        f0 = bart_multivariate(X, Y; max_depth = 2, ntrees = 3, nburn = 10, nsave = 10, seed = 1)
        f1 = bart_multivariate(
            X, Y; max_depth = 2, ntrees = 3, nburn = 10, nsave = 10, seed = 1,
            weights = ones(6)
        )
        @test f1.leaf == f0.leaf && f1.error_precision == f0.error_precision
        @test f0.weights === nothing && f0.weight_convention === :none
        @test f1.weight_convention === :precision
        # A binary component with weights (decision 0021 item 5a; bartz's
        # probit with error scales) is test/test_fixed_depth_mv_scales.jl.
        @test bart_multivariate(
            X, hcat(Y[:, 1], [0, 1, 0, 1, 1, 0]);
            outcome_types = [:continuous, :binary], weights = w, nburn = 1, nsave = 1,
            seed = 1
        ).weights == w
        @test_throws ArgumentError bart_multivariate(X, Y; weights = w[1:5], nburn = 1, nsave = 1)
        fw = bart_multivariate(
            X, Y; max_depth = 2, ntrees = 3, nburn = 10, nsave = 10, seed = 1,
            weights = w, weight_convention = :sd_multiplier
        )
        @test fw.weights == w && fw.weight_convention === :sd_multiplier
        loaded = BART._fit_from_document(BART._fit_document(fw))
        @test loaded.weights == fw.weights && loaded.leaf == fw.leaf
        old = BART._fit_document(fw)
        old["version"] = 4
        BART._strip_added_fields!(old["fit"], 4)
        @test BART._fit_from_document(old).weights === nothing
    end

    @testset "weighted error-precision conditionals in closed form" begin
        # Given the trees, the conditional of P with row precisions omega_i
        # (design note specs/observation-weights-models-amendment-1): dense
        # Wishart(df + n_obs, (rate + sum omega_i r_i r_i')^-1) over the rows
        # observed (no mask, whole rows masked); with an entry mask, P is
        # diagonal and P_jj ~ Gamma(df_marg / 2 + n_j / 2, rate_jj / 2 +
        # sum_{i obs} omega_i r_ij^2 / 2), n_j the observed entries of j (rows
        # are counted, not weighted). The draw is replayed from a copy of the
        # chain's generator with the parameters computed here from the
        # residuals, so the comparison is exact.
        Y = permutedims(R)
        for (name, mask, convention) in (
                ("dense, no mask", nothing, :precision),
                ("dense, whole rows masked", Bool[0, 1, 0, 0, 1, 0], :sd_multiplier),
                ("diagonal, entries masked", Bool[0 0; 1 0; 0 0; 0 0; 0 1; 1 0], :precision),
            )
            @testset "$name" begin
                s = MultivariateSampler(
                    X, Y; seed = 7, ntrees = 2, max_depth = 2,
                    sigma_scale = [0.8, 1.2], sigma_df = 4.0, missing = mask, weights = w,
                    weight_convention = convention
                )
                sample!(s, 5)
                @test BART._mv_check(s) < 1.0e-12
                omega = convention === :precision ? w : 1 ./ w .^ 2
                @test Float64.(s.precision) == omega
                observed = mask === nothing ? trues(2, 6) :
                    mask isa AbstractVector ? repeat(permutedims(.!mask), 2, 1) :
                    permutedims(.!mask)
                r = Float64.(s.residual)
                pr = s.priors
                rng = copy(s.rng)
                if mask isa AbstractMatrix
                    @test pr.error_mode !== :dense
                    expected = zeros(2)
                    for j in 1:2
                        obs = findall(observed[j, :])
                        shape = pr.error_marginal_df / 2 + length(obs) / 2
                        rate = pr.error_rate[j, j] / 2 + sum(omega[obs] .* r[j, obs] .^ 2) / 2
                        expected[j] = BART._rand_gamma(rng, shape) / rate
                    end
                    BART._mv_step_error_precision!(s)
                    @test isapprox(
                        diag(Float64.(s.error_precision)), expected;
                        atol = 1.0e-11, rtol = 1.0e-11
                    )
                    @test Float64(s.error_precision[1, 2]) == 0.0
                else
                    @test pr.error_mode === :dense
                    rows = findall(observed[1, :])
                    S = sum(omega[i] .* (r[:, i] * r[:, i]') for i in rows)
                    expected = BART._mv_rand_wishart(
                        rng, pr.error_df + length(rows),
                        pr.error_rate + S
                    )
                    BART._mv_step_error_precision!(s)
                    @test isapprox(
                        Float64.(s.error_precision), expected; atol = 1.0e-11,
                        rtol = 1.0e-11
                    )
                end
                # Negative control: the unweighted scatter gives another draw.
                rng = copy(s.rng)
                if mask isa AbstractMatrix
                    obs = findall(observed[1, :])
                    shape = pr.error_marginal_df / 2 + length(obs) / 2
                    s2 = copy(s.residual)
                    plain = BART._rand_gamma(copy(rng), shape) /
                        (pr.error_rate[1, 1] / 2 + sum(Float64.(s2[1, obs]) .^ 2) / 2)
                    BART._mv_step_error_precision!(s)
                    @test !isapprox(Float64(s.error_precision[1, 1]), plain; rtol = 1.0e-6)
                else
                    rows = findall(observed[1, :])
                    S = sum(r[:, i] * r[:, i]' for i in rows)
                    plain = BART._mv_rand_wishart(
                        rng, pr.error_df + length(rows),
                        pr.error_rate + S
                    )
                    BART._mv_step_error_precision!(s)
                    @test !isapprox(Float64.(s.error_precision), plain; rtol = 1.0e-6)
                end
            end
        end
    end

    @testset "the chain against exact posteriors (precisions fixed)" begin
        # vec of the targets has covariance diag(1 / omega) ⊗ P⁻¹ + B B' ⊗ Λ⁻¹;
        # mvfd_exact with the rows scaled: row i of R / sqrt(omega_i) under
        # P omega_i is not the same model, so the reference is written here.
        worst = 0.0
        for (name, D, mask, Pm) in (
                ("one tree, max_depth = 2, weights", 2, nothing, P),
                (
                    "one tree, max_depth = 2, weights and entries masked", 2,
                    Bool[0 0; 1 0; 0 0; 0 0; 0 1; 1 0], Matrix(Diagonal(diag(P))),
                ),
                (
                    "one tree, max_depth = 2, weights and whole rows masked", 2,
                    Bool[0, 0, 1, 0, 0, 1], P,
                ),
            )
            @testset "$name" begin
                observed = mask === nothing ? trues(2, 6) :
                    mask isa AbstractVector ? repeat(permutedims(.!mask), 2, 1) :
                    permutedims(.!mask)
                Y = permutedims(R)
                mask === nothing || (Y[permutedims(.!observed)] .= NaN)
                options = (;
                    ntrees = 1, max_depth = D, alpha = 0.6, beta = 1.0,
                    offset = 0.0, leaf_precision = Lambda, error_precision = Pm,
                    sample_error_precision = false, missing = mask, weights = w,
                )
                s0 = MultivariateSampler(X, Y; seed = 0, options...)
                cuts = deepcopy(s0.data.cutpoints)
                trees, masses = mvfd_support(X, cuts, 0.6, 1.0, D)
                exact = fdo_mv_exact(
                    trees, masses, cuts, x, probes, R, Pm, Lambda, w;
                    observed = observed
                )
                unweighted = fdo_mv_exact(
                    trees, masses, cuts, x, probes, R, Pm, Lambda,
                    ones(6); observed = observed
                )
                targets = vcat(exact.probabilities, vec(exact.mean))
                negative = vcat(unweighted.probabilities, vec(unweighted.mean))
                scales = vcat(fill(0.2, length(trees)), fill(1.0, length(exact.mean)))
                index = mvfd_index(trees, size(s0.cut, 1))
                probe_bins = bin_predictors(s0.data, reshape(probes, :, 1))
                for seed in 1:2
                    s = MultivariateSampler(X, Y; seed = seed, options...)
                    sample!(s, 1_000)
                    batches = fdo_mv_batches(s, index, probe_bins)
                    @test BART._mv_check(s) < 1.0e-12
                    worst = max(worst, fdo_check(batches, targets, scales; label = name))
                    @test fdo_worst_z(batches, negative) > 10
                end
            end
        end
        REFERENCE_MODE.progress &&
            println(stderr, "  multivariate weights, exact posteriors: worst |z| = ", worst)
    end

    @testset "Geweke joint-distribution test (Wishart error and leaf precisions)" begin
        K = 2
        Y0 = hcat([0.0, 1, 0, 1, 1, 0], [1.0, 0, 0, 1, 0, 1])
        options = (;
            ntrees = 2, max_depth = 1, alpha = 0.6, beta = 1.0, offset = [0.3, -0.2],
            tau_num = [1.0, 1.5], k = 1.0, sigma_mu_df = 9.0, sigma_scale = [0.8, 1.2],
            sigma_df = 4.0, weights = w,
        )
        s0 = MultivariateSampler(X, Y0; seed = 0, options...)
        pr = s0.priors
        cuts = deepcopy(s0.data.cutpoints)
        trees, masses = mvfd_support(X, cuts, 0.6, 1.0, 1)
        single = masses ./ sum(masses)
        states = vec(collect(Iterators.product(eachindex(trees), eachindex(trees))))
        stateprob = mvfd_state_probabilities(
            states, [prod(single[collect(st)]) for st in states],
            length(trees)
        )
        EP = pr.error_df .* inv(pr.error_rate)
        EL = pr.leaf_df .* inv(pr.leaf_rate)
        targets = vcat(stateprob, [EP[1, 1], EP[1, 2], EP[2, 2], EL[1, 1]])
        scales = vcat(fill(0.2, length(stateprob)), fill(maximum(diag(EP)), 3), EL[1, 1])
        index = mvfd_index(trees, size(s0.cut, 1))
        worst = 0.0
        for (seed, use_weights) in ((1, true), (2, true), (3, false))
            s = MultivariateSampler(X, Y0; seed = seed, options...)
            data_rng = StableRNG(300 + seed)
            omega = Float64.(s.precision)
            draw_data! = function (s)
                forest = s.target .- s.residual
                U = cholesky(Symmetric(Float64.(s.error_precision))).U
                e = U \ randn(data_rng, K, size(forest, 2))
                use_weights && (e ./= sqrt.(omega'))
                s.target .= forest .+ e
                s.y .= s.target
                BART._mv_refresh!(s)
                return nothing
            end
            for _ in 1:2_000
                draw_data!(s)
                sample!(s, 1)
            end
            nstates = length(stateprob)
            batches = zeros(50, nstates + 4)
            key = zeros(Int32, 2 * size(s.cut, 1))
            for b in 1:50, _ in 1:4_000
                draw_data!(s)
                sample!(s, 1)
                state = 0
                for t in 2:-1:1
                    state = state * length(trees) + (index[mvfd_sampler_key!(key, s, t)] - 1)
                end
                batches[b, state + 1] += 1
                batches[b, nstates + 1] += s.error_precision[1, 1]
                batches[b, nstates + 2] += s.error_precision[1, 2]
                batches[b, nstates + 3] += s.error_precision[2, 2]
                batches[b, nstates + 4] += s.leaf_precision[1, 1]
            end
            batches ./= 4_000
            @test BART._mv_check(s) < 1.0e-10
            if use_weights
                worst = max(worst, fdo_check(batches, targets, scales; label = "mv Geweke"))
            else
                @test fdo_worst_z(batches, targets) > 10
            end
        end
        REFERENCE_MODE.progress &&
            println(stderr, "  multivariate weights, Geweke: worst |z| = ", worst)
    end
end
