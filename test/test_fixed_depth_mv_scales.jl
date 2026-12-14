# Decision 0021 item 5a: the multivariate model's error scales, ported from
# bartz 0.14.0 (src/fixeddepth_mv.jl): one weight per entry (bartz's
# `error_scale` of shape `(k, n)`), with a dense error precision (the `K x K`
# leaf totals of bartz's `_mv_het` kernels) or a diagonal one, and weights
# with binary components (the latent error scaled, bartz's `step_z`).
#
# - Deterministic fixtures against bartz in float64
#   (test/fixtures/bartz-0.14.0-error-scales/error_scales.json, written by
#   test/reference/adapters/bartz_error_scales.py), compared at
#   `atol = rtol = 1e-11`: the reciprocal error scales and their totals
#   (`compute_scale_related_attrs`); the split of a node (Cholesky factors,
#   log-determinants, scores, means, leaf draws given their normal variates,
#   log likelihood ratio).
# - The conditionals of the error precision and of the latent variables in
#   closed form: the chain's draw replayed from a copy of its generator.
# - The chain against exact posteriors of small problems (one tree, fixed
#   precisions), with a negative control (the unweighted posterior).
# - Geweke joint-distribution tests with the precisions sampled, a binary
#   component and per-entry weights, with a negative control.
# - Unit weights bit for bit, refusals, records.
#
# Uses the helpers of test_fixed_depth_mv.jl and test_fixed_depth_options.jl.
# Thresholds: batch means with |z| <= 5 and a bound on every standard error.
# Seeds are fixed and were not selected.

using StableRNGs: StableRNG
using LinearAlgebra: Symmetric, cholesky, logdet, Diagonal, diag

const MVS_FIXTURE = joinpath(
    _TESTDIR, "fixtures", "bartz-0.14.0-error-scales",
    "error_scales.json"
)

mvs_mat(x) = Matrix{Float64}(permutedims(reduce(hcat, [Float64.(r) for r in x])))
mvs_arr3(x) = [
    Float64(x[a][b][q]) for a in eachindex(x), b in eachindex(x[1]),
        q in eachindex(x[1][1])
]

# Exact posterior of a one-tree problem with fixed precisions and one weight
# per entry: row i of the K x n targets has noise covariance (D_i P D_i)^-1,
# D_i = diag(sqrt.(omega[:, i])); vec of the targets has covariance
# blockdiag_i((D_i P D_i)^-1) + B B' ⊗ Λ⁻¹ (masked entries marginalized out).
function mvs_exact(trees, masses, cuts, x, probes, R, P, Lambda, omega; observed)
    K, n = size(R)
    Smu = inv(Lambda)
    noise = zeros(K * n, K * n)
    for i in 1:n
        D = Diagonal(sqrt.(omega[:, i]))
        block = (i - 1) * K .+ (1:K)
        noise[block, block] = inv(Symmetric(D * P * D))
    end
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
        C = noise + kron(B * B', Smu)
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

@testset "Multivariate fixed-depth model: error scales (decision 0021 item 5a)" begin
    @testset "fixtures against bartz 0.14.0 (float64, 1e-11)" begin
        fixture = JSON.parsefile(MVS_FIXTURE)
        @test fixture["bartz_version"] == "0.14.0"
        close(a, b) = isapprox(a, b; atol = 1.0e-11, rtol = 1.0e-11)
        # The reciprocal error scales (zero at masked entries) and their totals.
        for case in fixture["scales"]
            K, n = case["k"], case["n"]
            s = mvs_mat(case["error_scale"])             # K x n
            kind = case["mask_kind"]
            mask = kind == "none" ? nothing :
                kind == "rows" ? Bool.(case["missing"]) : permutedims(mvs_mat(case["missing"]) .!= 0)
            masked = BART._mv_mask(mask, n, K)
            mode = kind == "entries" ? :diagonal : :dense
            w = BART._mv_weighting(
                Float64, permutedims(s), :sd_multiplier,
                fill(:continuous, K), mode, masked, K, n
            )
            d = mvs_mat(case["inv_sdev"])
            observed = masked === nothing ? trues(K, n) : masked[2]
            if mode === :dense
                @test w.mode === :het
                @test close(w.entry_invsd, d)
                C = sum(w.entry_invsd[:, i] * w.entry_invsd[:, i]' for i in 1:n)
                @test close(C, mvs_mat(case["prec_total"]))
            else
                # A diagonal precision keeps the precisions `1 / s^2`; bartz's
                # `d^2` and their totals.
                @test w.mode === :entries
                @test close(w.entry_precision .* observed, d .^ 2)
                @test close(
                    [
                        sum(w.entry_precision[j, i] for i in 1:n if observed[j, i])
                            for j in 1:K
                    ], diag(mvs_mat(case["prec_total"]))
                )
            end
            counts = case["n_non_missing"]
            @test (counts isa AbstractVector ? counts : fill(counts, K)) ==
                [count(view(observed, j, :)) for j in 1:K]
        end
        # The split of a node with per-component scales and a dense P.
        worst = 0.0
        for case in fixture["leaves"]
            K, nl, nr = case["k"], case["nl"], case["nr"]
            P = mvs_mat(case["P"])
            Lambda = mvs_mat(case["Lambda"])
            r = mvs_mat(case["residual"])
            d = 1 ./ mvs_mat(case["error_scale"])
            old = Float64.(case["old_leaf"])
            z = mvs_mat(case["z"])
            sides = (1:nl, (nl + 1):(nl + nr))
            Cs = [zeros(K, K) for _ in 1:3]
            Rs = [zeros(K, K) for _ in 1:3]
            for q in 1:2, i in sides[q], b in 1:K, a in 1:K
                Cs[q][a, b] += d[a, i] * d[b, i]
                Rs[q][a, b] += (d[a, i] * d[b, i]) * r[b, i]
            end
            for q in 1:2, b in 1:K, a in 1:K
                Rs[q][a, b] += Cs[q][a, b] * old[b]
            end
            Cs[3] .= Cs[1] .+ Cs[2]
            Rs[3] .= Rs[1] .+ Rs[2]
            scratch = BART._MVScratch{Float64}(K)
            Lp = zeros(K, K)
            BART._mv_chol_gersh!(Lp, Lambda, scratch.work)
            logdet_prior = BART._mv_logdet_from_chol(Lp)
            Ls = ntuple(_ -> zeros(K, K), 3)
            bs = ntuple(_ -> zeros(K), 3)
            llr = BART._mv_het_log_likelihood_ratio(
                Tuple(Rs), Tuple(Cs), P, Lambda,
                logdet_prior, Ls, bs, zeros(K), scratch
            )
            prec = mvs_arr3(case["prec_total"])
            chol = mvs_arr3(case["chol"])
            score = mvs_mat(case["score"])
            mean = mvs_mat(case["mean"])
            leaf = mvs_mat(case["leaf"])
            for q in 1:3
                @test close(Cs[q], prec[:, :, q])
                @test close(Ls[q], chol[:, :, q])
                @test close(
                    BART._mv_het_leaf_terms!(zeros(K, K), Cs[q], P, Lambda, scratch),
                    Float64(case["logdet"][q])
                )
                @test close(bs[q], score[:, q])
                value = zeros(K)
                b = copy(bs[q])
                BART._mv_het_leaf_value!(value, Ls[q], b, z[:, q])
                @test close(b, mean[:, q])
                @test close(value, leaf[:, q])
                worst = max(worst, maximum(abs, value .- leaf[:, q]))
            end
            @test close(llr, Float64(case["log_likelihood_ratio"]))
            worst = max(worst, abs(llr - case["log_likelihood_ratio"]))
        end
        REFERENCE_MODE.progress &&
            println(stderr, "  error scales against bartz: worst absolute difference ", worst)
    end

    x = [0.05, 0.2, 0.35, 0.5, 0.7, 0.9]
    X = reshape(x, :, 1)
    R = [-0.5 -0.3 0.1 0.4 0.6 0.2; 0.3 0.4 -0.1 -0.2 -0.3 -0.5]
    P = inv([0.6 0.2; 0.2 0.5])
    Lambda = inv([0.5 -0.2; -0.2 0.4])
    probes = [0.1, 0.6, 0.95]
    W = [0.5 1.4; 1.5 0.7; 0.8 2.0; 2.0 0.4; 1.0 1.0; 0.6 1.8]   # n x K, one per entry

    @testset "unit weights, modes, refusals and records" begin
        Y = permutedims(R)
        f0 = bart_multivariate(X, Y; max_depth = 2, ntrees = 3, nburn = 10, nsave = 10, seed = 1)
        f1 = bart_multivariate(
            X, Y; max_depth = 2, ntrees = 3, nburn = 10, nsave = 10, seed = 1,
            weights = ones(6, 2)
        )
        @test f1.leaf == f0.leaf && f1.error_precision == f0.error_precision
        @test f1.weights == ones(6, 2) && f0.device == "host"
        @test MultivariateSampler(X, Y; weights = W, seed = 1).weight_mode === :het
        @test MultivariateSampler(
            X, Y; weights = W, missing = Bool[0 0; 1 0; 0 0; 0 0; 0 1; 1 0],
            seed = 1
        ).weight_mode === :entries
        Yb = hcat(Y[:, 1], [0, 1, 0, 1, 1, 0])
        @test MultivariateSampler(
            X, Yb; outcome_types = [:continuous, :binary], weights = W,
            seed = 1
        ).weight_mode === :entries
        @test MultivariateSampler(
            X, Yb; outcome_types = [:continuous, :binary],
            weights = W[:, 1], seed = 1
        ).weight_mode === :rows
        @test_throws ArgumentError bart_multivariate(X, Y; weights = W[1:5, :], nburn = 1, nsave = 1)
        @test_throws ArgumentError bart_multivariate(
            X, Y; weights = hcat(W[:, 1], -W[:, 2]),
            nburn = 1, nsave = 1
        )
        @test_throws ArgumentError bart_multivariate(
            X, Y; weights = fill(NaN, 6, 2),
            nburn = 1, nsave = 1
        )
        fw = bart_multivariate(
            X, Y; max_depth = 2, ntrees = 3, nburn = 10, nsave = 10, seed = 1,
            weights = W, weight_convention = :sd_multiplier
        )
        @test fw.weights == W && fw.weight_convention === :sd_multiplier
        loaded = BART._fit_from_document(BART._fit_document(fw))
        @test loaded.weights == fw.weights && loaded.leaf == fw.leaf && loaded.device == "host"
        # Fit format 11: a record of format 10 reads with device "host".
        old = BART._fit_document(f0)
        @test old["version"] == BART._FIT_FORMAT_VERSION == 16
        @test Dict(BART._FIELDS_ADDED)[11] == BART._FIELDS_ADDED_V11
        @test first.(BART._FIELDS_ADDED_V11["MultivariateFit"]) == ["device"]
        old["version"] = 10
        # A record of version 10 that holds the field is damaged.
        @test_throws ArgumentError BART._fit_from_document(deepcopy(old))
        BART._strip_added_fields!(old["fit"], 10)
        @test !haskey(old["fit"]["fields"], "device")
        @test BART._fit_from_document(old).device == "host"
    end

    @testset "error-precision and latent conditionals in closed form" begin
        # Given the trees: dense P with one weight per entry,
        # Wishart(df + n_obs, (rate + sum (d_i ∘ r_i)(d_i ∘ r_i)')^-1), d = sqrt(omega);
        # diagonal P, Gamma(df_m / 2 + n_j / 2, rate_jj / 2 + sum omega_ij r_ij^2 / 2).
        # The draw is replayed from a copy of the chain's generator.
        Y = permutedims(R)
        for (name, mask, convention) in (
                ("dense, no mask", nothing, :precision),
                ("dense, whole rows masked", Bool[0, 1, 0, 0, 1, 0], :sd_multiplier),
                ("diagonal, entries masked", Bool[0 0; 1 0; 0 0; 0 0; 0 1; 1 0], :precision),
            )
            @testset "$name" begin
                s = MultivariateSampler(
                    X, Y; seed = 7, ntrees = 2, max_depth = 2,
                    sigma_scale = [0.8, 1.2], sigma_df = 4.0, missing = mask, weights = W,
                    weight_convention = convention
                )
                sample!(s, 5)
                @test BART._mv_check(s) < 1.0e-12
                omega = permutedims(convention === :precision ? W : 1 ./ W .^ 2)
                observed = mask === nothing ? trues(2, 6) :
                    mask isa AbstractVector ? repeat(permutedims(.!mask), 2, 1) :
                    permutedims(.!mask)
                r = Float64.(s.residual)
                pr = s.priors
                rng = copy(s.rng)
                if mask isa AbstractMatrix
                    @test s.weight_mode === :entries
                    expected = zeros(2)
                    for j in 1:2
                        obs = findall(observed[j, :])
                        shape = pr.error_marginal_df / 2 + length(obs) / 2
                        rate = pr.error_rate[j, j] / 2 + sum(omega[j, obs] .* r[j, obs] .^ 2) / 2
                        expected[j] = BART._rand_gamma(rng, shape) / rate
                    end
                    BART._mv_step_error_precision!(s)
                    @test isapprox(
                        diag(Float64.(s.error_precision)), expected;
                        atol = 1.0e-11, rtol = 1.0e-11
                    )
                else
                    @test s.weight_mode === :het
                    rows = findall(observed[1, :])
                    S = sum(
                        (sqrt.(omega[:, i]) .* r[:, i]) * (sqrt.(omega[:, i]) .* r[:, i])'
                            for i in rows
                    )
                    expected = BART._mv_rand_wishart(
                        rng, pr.error_df + length(rows),
                        pr.error_rate + S
                    )
                    BART._mv_step_error_precision!(s)
                    @test isapprox(
                        Float64.(s.error_precision), expected; atol = 1.0e-11,
                        rtol = 1.0e-11
                    )
                    # Negative control: the scatter with one weight per row
                    # (the first component's) gives another draw.
                    rng = copy(s.rng)
                    S1 = sum(omega[1, i] .* (r[:, i] * r[:, i]') for i in rows)
                    other = BART._mv_rand_wishart(
                        rng, pr.error_df + length(rows),
                        pr.error_rate + S1
                    )
                    BART._mv_step_error_precision!(s)
                    @test !isapprox(Float64.(s.error_precision), other; rtol = 1.0e-6)
                end
            end
        end
        # The latent variable of a binary entry with weight omega: N(f, 1 / omega)
        # truncated by its label, i.e. sd * (the standardized draw at f / sd).
        Yb = hcat(Y[:, 1], [0, 1, 0, 1, 1, 0])
        for (weights, convention) in ((W, :precision), (W[:, 2], :sd_multiplier))
            s = MultivariateSampler(
                X, Yb; outcome_types = [:continuous, :binary], seed = 3,
                ntrees = 2, max_depth = 2, weights = weights, weight_convention = convention
            )
            sample!(s, 4)
            f = Float64.(s.target[2, :]) .- Float64.(s.residual[2, :])
            sd = [
                convention === :precision ? 1 / sqrt(weights[i, 2]) : weights[i]
                    for i in 1:6
            ]
            rng = copy(s.rng)
            expected = [
                sd[i] * BART._draw_probit_latent(rng, Yb[i, 2] == 1, f[i] / sd[i])
                    for i in 1:6
            ]
            BART._mv_step_latent!(s)
            @test isapprox(Float64.(s.target[2, :]), expected; atol = 1.0e-12, rtol = 1.0e-12)
            @test all((s.target[2, :] .> 0) .== (Yb[:, 2] .== 1))
            @test BART._mv_check(s) < 1.0e-12
        end
    end

    @testset "the chain against exact posteriors (precisions fixed)" begin
        worst = 0.0
        for (name, D, mask, Pm) in (
                (
                    "one tree, depth 2, a weight per entry, dense P", 2,
                    nothing, P,
                ),
                (
                    "one tree, depth 2, a weight per entry, whole rows masked", 2,
                    Bool[0, 0, 1, 0, 0, 1], P,
                ),
                (
                    "one tree, depth 2, a weight per entry, entries masked (diagonal P)", 2,
                    Bool[0 0; 1 0; 0 0; 0 0; 0 1; 1 0], Matrix(Diagonal(diag(P))),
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
                    sample_error_precision = false, missing = mask, weights = W,
                )
                s0 = MultivariateSampler(X, Y; seed = 0, options...)
                cuts = deepcopy(s0.data.cutpoints)
                trees, masses = mvfd_support(X, cuts, 0.6, 1.0, D)
                omega = permutedims(W)
                exact = mvs_exact(
                    trees, masses, cuts, x, probes, R, Pm, Lambda, omega;
                    observed = observed
                )
                rowwise = mvs_exact(
                    trees, masses, cuts, x, probes, R, Pm, Lambda,
                    repeat(omega[1:1, :], 2, 1); observed = observed
                )
                targets = vcat(exact.probabilities, vec(exact.mean))
                negative = vcat(rowwise.probabilities, vec(rowwise.mean))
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
            println(stderr, "  multivariate error scales, exact posteriors: worst |z| = ", worst)
    end

    @testset "Geweke joint-distribution tests (precisions sampled)" begin
        K = 2
        Y0 = hcat([0.0, 1, 0, 1, 1, 0], [1.0, 0, 0, 1, 0, 1])
        cases = (
            (
                name = "continuous pair, a weight per entry, Wishart P and Λ",
                kinds = [:continuous, :continuous], weights = W, m = 2, D = 1,
            ),
            (
                name = "continuous + binary, a weight per entry, diagonal P",
                kinds = [:continuous, :binary], weights = W, m = 1, D = 2,
            ),
            (
                name = "continuous + binary, a weight per row (sd multipliers)",
                kinds = [:continuous, :binary], weights = W[:, 2], m = 1, D = 2,
                convention = :sd_multiplier,
            ),
        )
        worst = 0.0
        for case in cases
            @testset "$(case.name)" begin
                convention = get(case, :convention, :precision)
                continuous = case.kinds .=== :continuous
                options = (;
                    outcome_types = case.kinds, ntrees = case.m, max_depth = case.D,
                    alpha = 0.6, beta = 1.0, offset = [0.3, -0.2], tau_num = [1.0, 1.5],
                    k = 1.0, sigma_mu_df = 9.0, sigma_scale = [0.8, 1.2], sigma_df = 4.0,
                    weights = case.weights, weight_convention = convention,
                )
                s0 = MultivariateSampler(X, Y0; seed = 0, options...)
                pr = s0.priors
                # The reciprocal error scale of every entry (K x n).
                raw = case.weights isa AbstractVector ? repeat(case.weights', K, 1) :
                    permutedims(case.weights)
                dscale = convention === :precision ? sqrt.(raw) : 1 ./ raw
                cuts = deepcopy(s0.data.cutpoints)
                trees, masses = mvfd_support(X, cuts, 0.6, 1.0, case.D)
                single = masses ./ sum(masses)
                states = vec(collect(Iterators.product(ntuple(_ -> eachindex(trees), case.m)...)))
                stateprob = mvfd_state_probabilities(
                    states,
                    [prod(single[collect(st)]) for st in states], length(trees)
                )
                EL = pr.leaf_df .* inv(pr.leaf_rate)
                targets = vcat(stateprob, [EL[1, 1], EL[1, 2], EL[2, 2]])
                scales = vcat(fill(0.2, length(stateprob)), fill(maximum(diag(EL)), 3))
                if pr.error_mode === :dense
                    EP = pr.error_df .* inv(pr.error_rate)
                    append!(targets, [EP[1, 1], EP[1, 2], EP[2, 2]])
                    append!(scales, fill(maximum(diag(EP)), 3))
                else
                    push!(targets, pr.error_marginal_df / pr.error_rate[1, 1])
                    push!(scales, targets[end])
                end
                index = mvfd_index(trees, size(s0.cut, 1))
                runs = ((1, true), (2, true))
                case.kinds[2] === :continuous && (runs = (runs..., (3, false)))
                for (seed, use_weights) in runs
                    s = MultivariateSampler(X, Y0; seed = seed, options...)
                    data_rng = StableRNG(400 + seed)
                    draw_data! = function (s)
                        forest = s.target .- s.residual
                        U = cholesky(Symmetric(Float64.(s.error_precision))).U
                        e = U \ randn(data_rng, K, size(forest, 2))
                        use_weights && (e ./= dscale)
                        target = forest .+ e
                        for j in 1:K, i in axes(target, 2)
                            s.target[j, i] = target[j, i]
                            s.y[j, i] = continuous[j] ? target[j, i] :
                                (target[j, i] > 0 ? 1.0 : 0.0)
                        end
                        BART._mv_refresh!(s)
                        return nothing
                    end
                    for _ in 1:2_000
                        draw_data!(s)
                        sample!(s, 1)
                    end
                    nstates = length(stateprob)
                    batches = zeros(50, length(targets))
                    key = zeros(Int32, 2 * size(s.cut, 1))
                    for b in 1:50, _ in 1:4_000
                        draw_data!(s)
                        sample!(s, 1)
                        state = 0
                        for t in case.m:-1:1
                            state = state * length(trees) +
                                (index[mvfd_sampler_key!(key, s, t)] - 1)
                        end
                        batches[b, state + 1] += 1
                        batches[b, nstates + 1] += s.leaf_precision[1, 1]
                        batches[b, nstates + 2] += s.leaf_precision[1, 2]
                        batches[b, nstates + 3] += s.leaf_precision[2, 2]
                        if pr.error_mode === :dense
                            batches[b, nstates + 4] += s.error_precision[1, 1]
                            batches[b, nstates + 5] += s.error_precision[1, 2]
                            batches[b, nstates + 6] += s.error_precision[2, 2]
                        else
                            batches[b, nstates + 4] += s.error_precision[1, 1]
                        end
                    end
                    batches ./= 4_000
                    @test BART._mv_check(s) < 1.0e-10
                    if use_weights
                        worst = max(
                            worst, fdo_check(
                                batches, targets, scales;
                                label = case.name
                            )
                        )
                    else
                        @test fdo_worst_z(batches, targets) > 10
                    end
                end
            end
        end
        REFERENCE_MODE.progress &&
            println(stderr, "  multivariate error scales, Geweke: worst |z| = ", worst)
    end
end
