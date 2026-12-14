# The four branches merged into fit format 5 (backlog gaps 7, 10, 11 and 12)
# with each other: one fit format 5 and its upgrade from every older version,
# the transition formats 4 and 5, `resume` on parents made with the other
# branches' options, and the shared verbs on the new fit variants.

using MCMCChains: Chains
using MCMCDiagnosticTools: MCMCDiagnosticTools

@testset "Fit format 5: the four branches together" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

    X = hcat(collect(0.0:0.05:1.95), repeat([0.0, 1.0], 20))
    n = size(X, 1)
    y = X[:, 1] .+ X[:, 2] .+ 0.05 .* sin.(7 .* (1:n))
    basis = collect(1.0:n)
    groups = repeat(["a", "b"], 20)
    run = (nburn = 6, nsave = 10, nchains = 2)

    @testset "one list of version-5 fields, one upgrade, one strip" begin
        added = Dict(t => Set(first.(l)) for (t, l) in BART._FIELDS_ADDED_V5)
        @test added["TransitionConfig"] == Set(
            [
                "parent_transition_sha256",
                "initial_state_sha256", "num_features_subsample",
            ]
        )
        @test added["BARTFit"] == Set(["final_state"])
        @test added["ParticleGibbsFit"] ==
            Set(["noutputs", "separate_trees", "tuning_batch", "split_proposal"])
        @test added["FixedDepthFit"] == Set(
            [
                "split_probabilities", "concentration",
                "weights", "weight_convention", "leaf_variance",
            ]
        )
        @test added["MultivariateFit"] == Set(["weights", "weight_convention"])
        for name in ("BasisFit", "RandomEffectsFit", "CloglogFit")
            @test added[name] == Set(["ngfr", "num_features_subsample"])
        end
        @test added["HeteroskedasticFit"] ==
            Set(["ngfr", "num_features_subsample", "variance_num_features_subsample"])
        @test added["BCFFit"] ==
            Set(["ngfr", "num_features_subsample_mu", "num_features_subsample_tau"])
        # Every listed field exists in its type, and no field is listed twice
        # across versions 4 and 5.
        for (version, table) in BART._FIELDS_ADDED, (type, list) in table
            T = getfield(BART, Symbol(type))
            @test all(name -> Symbol(first(name)) in fieldnames(T), list)
        end
        for (type, list) in BART._FIELDS_ADDED_V5
            v4 = Set(first.(get(BART._FIELDS_ADDED_V4, type, Pair{String, Function}[])))
            @test isempty(intersect(v4, Set(first.(list))))
        end
        # Version 6 (backlog gaps 4, 22 and 9) adds the type CompositeFit and
        # its own list after these, and version 7 (gap 10, subset split rules
        # in particle Gibbs), version 8 (gap 20, bartBMA) and version 9 (the
        # six branches of wave 4), version 10 (gap 24, DART's augment) and
        # version 11 (decision 0021: the rest of BCF, linear leaves in particle
        # Gibbs, nosplit_penalty in the gap 11 models, the multivariate
        # model's device, the heteroskedastic XBCF), version 12 (the
        # translation move of bcf's treatment intercept), version 13 (the
        # bound on the soft-tree proposals), version 14 (bcf's ridge
        # translation with random slopes on the treatment), version 15
        # (bcf's level translation and coding moves) and version 16 (the level
        # translation of bart_random_effects and bart_composite, and detection
        # by the column span) one more each.
        @test BART._FIT_FORMAT_VERSION == 16
        @test first.(BART._FIELDS_ADDED) == (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
        # Version 11 is one format for every item of decision 0021: the union
        # of the fields and of the types each item added, pinned here once.
        @test Dict(t => first.(l) for (t, l) in BART._FIELDS_ADDED_V11) == Dict(
            "BCFFit" => [
                "outcome", "latent_offset", "treatment_columns", "tau0",
                "tau0_prior_variance", "rfx_effects", "rfx_group_variance", "rfx_labels",
                "rfx_groups", "rfx_basis", "variance_trees", "variance_prior",
                "variance_tau_trees", "variance_tau_prior", "variance_nosplit_penalty",
                "variance_nosplit_penalty_tau", "min_arm_n",
            ],
            "ParticleGibbsFit" => ["leaf_coefficients"],
            "BasisFit" => ["nosplit_penalty"], "RandomEffectsFit" => ["nosplit_penalty"],
            "CloglogFit" => ["nosplit_penalty"],
            "HeteroskedasticFit" => ["nosplit_penalty", "variance_nosplit_penalty"],
            "MultivariateFit" => ["device"]
        )
        @test BART._TYPES_ADDED_V11 == ("_PGLinearEnsemble", "LogLinearMultinomialFit", "LogLinearCountFit")
        for (type, list) in BART._FIELDS_ADDED_V11
            T = getfield(BART, Symbol(type))
            @test all(name -> Symbol(first(name)) in fieldnames(T), list)
        end
        @test all(name -> isdefined(BART, Symbol(name)), BART._TYPES_ADDED_V11)
        # Version 12 adds one field and no type; its default depends on the
        # record (the struct's node).
        @test Dict(t => first.(l) for (t, l) in BART._FIELDS_ADDED_V12) ==
            Dict("BCFFit" => ["tau0_update"])
        @test all(
            name -> Symbol(first(name)) in fieldnames(BCFFit),
            BART._FIELDS_ADDED_V12["BCFFit"]
        )
        # Version 13 adds the bound on the soft-tree proposals and its events,
        # and no type; the default of the events depends on the record (the
        # number of chains of the struct's node).
        @test Dict(t => first.(l) for (t, l) in BART._FIELDS_ADDED_V13) == Dict(
            "SoftFit" => ["proposal_max_leaves", "proposal_cap_events"],
            "SoftVaryingFit" => ["proposal_max_leaves"],
            "SoftPartialLinearFit" => ["proposal_max_leaves"],
            "_SoftEnsembleDraws" => ["proposal_cap_events"]
        )
        for (type, list) in BART._FIELDS_ADDED_V13
            T = getfield(BART, Symbol(type))
            @test all(name -> Symbol(first(name)) in fieldnames(T), list)
        end
        # Version 14 adds one field of a BCFFit (the ridge translation with
        # random slopes on the treatment) and no type; its default is :none.
        @test Dict(t => first.(l) for (t, l) in BART._FIELDS_ADDED_V14) ==
            Dict("BCFFit" => ["rfx_translation"])
        @test all(
            name -> Symbol(first(name)) in fieldnames(BCFFit),
            BART._FIELDS_ADDED_V14["BCFFit"]
        )
        # Version 15 adds two fields of a BCFFit (the level translation and
        # the coding update) and no type; the default of the coding update
        # depends on the record (its adaptive_coding).
        @test Dict(t => first.(l) for (t, l) in BART._FIELDS_ADDED_V15) ==
            Dict("BCFFit" => ["level_translation", "coding_update"])
        @test all(
            name -> Symbol(first(name)) in fieldnames(BCFFit),
            BART._FIELDS_ADDED_V15["BCFFit"]
        )
        # Version 16 adds the level translation of the random effects to a
        # RandomEffectsFit and a CompositeFit, and the scale move of their
        # working parameter to those and a BCFFit (design note
        # specs/rfx-scale-move), and no type; every default is :none.
        @test Dict(t => first.(l) for (t, l) in BART._FIELDS_ADDED_V16) ==
            Dict(
            "RandomEffectsFit" => ["level_translation", "rfx_scale_move"],
            "CompositeFit" => ["rfx_translation", "rfx_scale_move"],
            "BCFFit" => ["rfx_scale_move"]
        )
        @test all(
            name -> Symbol(first(name)) in fieldnames(RandomEffectsFit),
            BART._FIELDS_ADDED_V16["RandomEffectsFit"]
        )
        @test all(
            name -> Symbol(first(name)) in fieldnames(CompositeFit),
            BART._FIELDS_ADDED_V16["CompositeFit"]
        )
        @test all(
            name -> Symbol(first(name)) in fieldnames(BCFFit),
            BART._FIELDS_ADDED_V16["BCFFit"]
        )
    end

    # A fit of each type with the new options set where it has them; each is
    # written, read back, and read as a record of every older version.
    fits = (
        resumed = resume(
            bart(
                X, y; ntrees = 4, seed = 1, ngfr = 2, num_features_subsample = 1,
                run...
            ); seed = 2
        ),
        subsampled = bart(
            X, y; ntrees = 4, seed = 3, ngfr = 2, num_features_subsample = 1,
            run...
        ),
        basis = bart_basis(
            X, y .* basis, basis; ntrees = 3, seed = 4, ngfr = 2,
            num_features_subsample = 1, run...
        ),
        random_effects = bart_random_effects(
            X, y, groups; ntrees = 3, seed = 5, ngfr = 2,
            num_features_subsample = 1, run...
        ),
        heteroskedastic = bart_heteroskedastic(
            X, y; ntrees = 3, ntrees_variance = 2,
            seed = 6, ngfr = 2, num_features_subsample = 1,
            variance_num_features_subsample = 1, run...
        ),
        cloglog = bart_cloglog(
            X, Int.(y .> 1); ntrees = 3, seed = 7, ngfr = 2,
            num_features_subsample = 1, run...
        ),
        bcf = bcf(
            X, repeat([0.0, 1.0], 20), y; propensity = nothing, ntrees_mu = 3,
            ntrees_tau = 2, seed = 8, ngfr = 2, num_features_subsample_mu = 1,
            num_features_subsample_tau = 1, run...
        ),
        fixed_depth = bart_fixed_depth(
            X, y; max_depth = 2, ntrees = 4, seed = 9,
            min_leaf_n = 0, split_prior = DirichletSplitPrior(), sample_leaf_scale = true,
            weights = fill(2.0, n), weight_convention = :sd_multiplier, run...
        ),
        multivariate = bart_multivariate(
            X, hcat(y, -y); max_depth = 2, ntrees = 3,
            seed = 10, weights = fill(0.5, n), run...
        ),
        particle_gibbs = bart_particle_gibbs(
            X, M -> -sum(abs2, hcat(y, -y) .- M);
            leaf_sd = 1.0, ntrees = 2, noutputs = 2, seed = 11, run...
        ),
    )

    @testset "a format-5 record round-trips; an older one with its fields is damaged: $name" for
        name in keys(fits)
        fit = fits[name]
        document = BART._fit_document(fit)
        @test document["version"] == BART._FIT_FORMAT_VERSION
        loaded = BART._fit_from_document(deepcopy(document))
        @test isequal(BART._fit_document(loaded)["fit"], document["fit"])
        for version in (2, 3, 4)
            older = deepcopy(document)
            older["version"] = version
            @test occursin(
                "older than version", message_of(
                    () ->
                    BART._fit_from_document(older)
                )
            )
        end
    end

    # The same types without the options: a record of every older version
    # they can be written in loads with each version-5 field at its empty
    # value and the recorded fingerprints.
    plain = (
        bart = bart(X, y; ntrees = 4, seed = 1, run...),
        basis = bart_basis(X, y .* basis, basis; ntrees = 3, seed = 4, run...),
        random_effects = bart_random_effects(X, y, groups; ntrees = 3, seed = 5, run...),
        heteroskedastic = bart_heteroskedastic(
            X, y; ntrees = 3, ntrees_variance = 2,
            seed = 6, run...
        ),
        cloglog = bart_cloglog(X, Int.(y .> 1); ntrees = 3, seed = 7, run...),
        bcf = bcf(
            X, repeat([0.0, 1.0], 20), y; propensity = nothing, ntrees_mu = 3,
            ntrees_tau = 2, seed = 8, run...
        ),
        fixed_depth = bart_fixed_depth(X, y; max_depth = 2, ntrees = 4, seed = 9, run...),
        multivariate = bart_multivariate(
            X, hcat(y, -y); max_depth = 2, ntrees = 3,
            seed = 10, run...
        ),
        particle_gibbs = bart_particle_gibbs(
            X, mu -> -sum(abs2, y .- mu); leaf_sd = 1.0,
            ntrees = 2, seed = 11, run...
        ),
    )
    @testset "versions 1 to 4 load with the version-5 fields empty: $name" for
        name in keys(plain)
        fit = plain[name]
        document = BART._fit_document(fit)
        expected_fit = fit isa BARTFit ? BART._without_final_state(fit) : fit
        for version in (fit isa BARTFit ? (1, 2, 3, 4) : (3, 4))
            older = deepcopy(document)
            older["version"] = version
            version == 1 &&
                delete!(older["fit"]["fields"]["transition"]["fields"], "ngfr")
            BART._strip_added_fields!(older["fit"], version)
            previous = BART._fit_from_document(older)
            # A fixed-depth record of version 3 did not keep its move counts.
            expected = BART._fit_document(expected_fit)["fit"]
            version == 3 && fit isa FixedDepthFit &&
                (expected["fields"]["move_counts"] = BART._node("nothing"))
            # A record older than version 16 did not run the level
            # translation of the random effects nor the scale move of their
            # working parameter: `:none`.
            if fit isa RandomEffectsFit
                expected["fields"]["level_translation"] = BART._node("symbol", "v" => "none")
                expected["fields"]["rfx_scale_move"] = BART._node("symbol", "v" => "none")
            end
            @test isequal(BART._fit_document(previous)["fit"], expected)
            for (type, list) in BART._FIELDS_ADDED_V5
                nameof(typeof(previous)) == Symbol(type) || continue
                for (field, value) in list
                    @test isequal(
                        getfield(previous, Symbol(field)),
                        BART._decode_node(value())
                    )
                end
            end
        end
    end

    @testset "transition formats 4 and 5 never combine" begin
        parent = bart(X, y; ntrees = 4, seed = 1, ngfr = 2, num_features_subsample = 1, run...)
        @test JSON.parse(BART._canonical_string(parent.transition))["format"] ==
            "bart-transition/5"
        more = fits.resumed
        canonical = JSON.parse(BART._canonical_string(more.transition))
        @test canonical["format"] == "bart-transition/4"
        @test canonical["ngfr"] == 0 && !haskey(canonical, "num_features_subsample")
        @test more.transition.parent_transition_sha256 == parent.transition_fingerprint
        @test more.transition.num_features_subsample === nothing
        # The kernel continued is the exact one: the resumed run's transition
        # has the parent's move weights, and its model is the parent's.
        @test more.model_fingerprint == parent.model_fingerprint
        # A resumed run cannot take grow-from-root sweeps or a subsample.
        for (key, value) in ((:num_features_subsample, 1), (:ngfr, 2))
            @test occursin(
                "$key cannot be passed to resume",
                message_of(() -> resume(parent; seed = 2, (key => value,)...))
            )
        end
        @test_throws ArgumentError TransitionConfig(;
            seed = 1, initial_sigma2 = 1.0,
            initialization = :resumed, parent_transition_sha256 = "a"^64,
            initial_state_sha256 = "b"^64, ngfr = 1, num_features_subsample = 1
        )
        # Resuming a resumed fit chains the parents.
        twice = resume(more; seed = 3)
        @test twice.transition.parent_transition_sha256 == more.transition_fingerprint
    end

    @testset "resume refuses the other fit types explicitly" begin
        for name in (
                :basis, :random_effects, :heteroskedastic, :cloglog, :bcf,
                :fixed_depth, :multivariate, :particle_gibbs,
            )
            fit = fits[name]
            @test_throws BART.NotImplementedError resume(fit; seed = 99)
            @test occursin(string(nameof(typeof(fit))), message_of(() -> resume(fit; seed = 99)))
        end
    end

    @testset "keep_burnin is refused by the newly warm-started models" begin
        # Gap 11 gives these models `ngfr` but not `keep_burnin` (nor
        # `keep_gfr`); passing it is an error naming the keyword, not ignored.
        calls = (
            () -> bart_basis(
                X, y .* basis, basis; ntrees = 3, seed = 4, ngfr = 2,
                keep_burnin = true, run...
            ),
            () -> bart_random_effects(
                X, y, groups; ntrees = 3, seed = 5, ngfr = 2,
                keep_burnin = true, run...
            ),
            () -> bart_heteroskedastic(
                X, y; ntrees = 3, ntrees_variance = 2, seed = 6,
                ngfr = 2, keep_burnin = true, run...
            ),
            () -> bart_cloglog(
                X, Int.(y .> 1); ntrees = 3, seed = 7, ngfr = 2,
                keep_burnin = true, run...
            ),
            () -> bcf(
                X, repeat([0.0, 1.0], 20), y; propensity = nothing, ntrees_mu = 3,
                ntrees_tau = 2, seed = 8, ngfr = 2, keep_burnin = true, run...
            ),
        )
        for call in calls
            @test occursin("keep_burnin", message_of(call))
        end
    end

    as4(a) = ndims(a) == 3 ? reshape(a, size(a)..., 1) : a
    @testset "shared verbs on the new variants: $name" for name in
        (
            :fixed_depth, :multivariate,
            :particle_gibbs,
        )
        fit = fits[name]
        K = name === :fixed_depth ? 1 : 2
        grid = [0.3, 1.6]
        pd = partial_dependence(fit, 1; grid = grid)
        for (g, v) in enumerate(grid)
            Xg = copy(X)
            Xg[:, 1] .= v
            D = as4(predict(fit, Xg; draws = true))
            S, C = size(D, 1), size(D, 2)
            expected = [sum(D[s, c, :, k]) / n for s in 1:S, c in 1:C, k in 1:K]
            if K == 1
                @test pd.draws[:, :, g] ≈ expected[:, :, 1] rtol = 1.0e-12
            else
                @test pd.draws[:, :, g, :] ≈ expected rtol = 1.0e-12
            end
        end
        pd2 = partial_dependence(fit, (1, 2); grid = (grid, [0.0, 1.0]))
        @test size(pd2.mean) == (K == 1 ? (2, 2) : (2, 2, K))
        counts = varcount(fit)
        @test size(counts) == (10, 2, 2)
        @test variable_inclusion(fit).counts == counts
        diagnostics = convergence_diagnostics(fit)
        functionals = BART._scalar_functionals(fit)
        @test diagnostics.parameters == first.(functionals)
        for (j, (_, draws)) in enumerate(functionals)
            samples = reshape(draws, size(draws)..., 1)
            @test isequal(diagnostics.rhat[j], only(MCMCDiagnosticTools.rhat(samples)))
        end
        chains = Chains(fit)
        @test names(chains, :parameters) == Symbol.(diagnostics.parameters)
        for (j, (_, draws)) in enumerate(functionals)
            @test Array(chains.value[:, j, :]) == draws
        end
        @test keys(acceptance_rates(fit)) != ()
    end

    @testset "shared verbs: multi-output particle Gibbs counts each tree once" begin
        for separate in (false, true)
            fit = bart_particle_gibbs(
                X, M -> -sum(abs2, hcat(y, -y) .- M); leaf_sd = 1.0,
                ntrees = 2, noutputs = 2, separate_trees = separate, seed = 12, run...
            )
            nsave = length(fit.forests) ÷ fit.nchains
            per_draw = separate ? 4 : 2
            @test [sum(varcount(fit)[d, c, :]) for d in 1:nsave, c in 1:2] ==
                [
                sum(
                    length(collect(internal_nodes(t)))
                        for t in fit.forests[(c - 1) * nsave + d][1:per_draw]
                )
                    for d in 1:nsave, c in 1:2
            ]
            @test convergence_diagnostics(fit).parameters == ["mean_f[1]", "mean_f[2]"]
        end
    end

    @testset "shared verbs: the Dirichlet split probabilities of a fixed-depth fit" begin
        fit = fits.fixed_depth
        @test size(fit.split_probabilities) == (10, 2, 2)
        @test all(x -> isapprox(x, 1.0; atol = 1.0e-12), sum(fit.split_probabilities; dims = 3))
        # The weighted, sampled-leaf-scale fit has `sigma` among its
        # functionals, and its saved draws reproduce after a round trip.
        @test "sigma" in convergence_diagnostics(fit).parameters
        loaded = BART._fit_from_document(BART._fit_document(fit))
        @test isequal(convergence_diagnostics(loaded), convergence_diagnostics(fit))
        @test varcount(loaded) == varcount(fit)
    end
end
