@testset "Fingerprints" begin
    # Pinned bytes and digests. These must never change without a bump of the
    # "format" entry: a fingerprint recorded with a fit has to mean the same
    # thing in a later session and on another platform. The digests were also
    # checked once against `shasum -a 256` of the pinned strings.
    model_string =
        "{\"format\":\"bart-gaussian-model/1\"," *
        "\"model_id\":\"julia_mvp_local_legal_finite_grid\"," *
        "\"likelihood\":\"gaussian_identity\",\"routing\":\"hard_le_left_gt_right\"," *
        "\"m\":200,\"alpha\":0.95,\"beta\":2.0,\"k\":2.0,\"nu\":3.0,\"calibration_q\":0.9," *
        "\"response_transform\":\"training_range_half_unit\"," *
        "\"response_offset\":0.0,\"response_scale\":1.0," *
        "\"sigest_transformed\":0.25,\"lambda\":0.012," *
        "\"leaf_variance\":0.0003125,\"noise_shape\":1.5," *
        "\"noise_scale\":0.018000000000000002," *
        "\"cutpoints\":\"training_midpoints\"," *
        "\"cutpoints_sha256\":\"" * "0"^64 * "\"," *
        "\"features_sha256\":\"" * "f"^64 * "\"," *
        "\"variable_mass\":\"uniform_eligible_variables\"," *
        "\"cutpoint_mass\":\"uniform_eligible_cuts\"," *
        "\"labelled_rule_multiplicity\":\"retain_labelled_rules\"," *
        "\"min_leaf_n\":1,\"max_depth\":null," *
        "\"forced_terminal_policy\":\"no_legal_rule_or_max_depth\"," *
        "\"constraint_policy\":\"local_legal_rule_prior\"," *
        "\"missing_predictors\":\"reject\",\"categorical_predictors\":\"reject\"," *
        "\"weights\":\"none\",\"sparsity\":\"off\",\"leaf_model\":\"constant\"}"
    model_digest = "64a83fb9f34e7511e28f99236ac5bb371f78cf8347c379b64a29f3f756153516"

    transition_string =
        "{\"format\":\"bart-transition/1\",\"algorithm\":\"local_mh_gibbs\"," *
        "\"grow_weight\":0.5,\"prune_weight\":0.5,\"change_weight\":0.0,\"swap_weight\":0.0," *
        "\"unavailable_moves\":\"renormalize_available\"," *
        "\"grow_node_selection\":\"uniform_legal_grow_leaves\"," *
        "\"prune_node_selection\":\"uniform_cherry_parents\"," *
        "\"rule_proposal\":\"prior_rule_mass\",\"tree_update_order\":\"fixed_sequential\"," *
        "\"leaf_update\":\"conditional_after_structure_attempt\"," *
        "\"variance_update\":\"inverse_gamma_after_sweep\"," *
        "\"initialization\":\"root_only\",\"initial_sigma2\":0.0625,\"adaptation\":\"none\"," *
        "\"nburn\":1000,\"nsave\":1000,\"nthin\":1," *
        "\"save_schedule\":\"burn_then_thin_times_nsave\",\"nchains\":1," *
        "\"seed\":\"2026112701\"}"
    transition_digest = "9424b95195d9c2ef18d6985049bedc169829d4c410682c14f4626f9cefdcede9"

    model = reference_model()
    transition = reference_transition()

    @testset "pinned canonical bytes and digests" begin
        @test BART._canonical_string(model) == model_string
        @test model_fingerprint(model) == model_digest
        @test BART._canonical_string(transition) == transition_string
        @test transition_fingerprint(transition) == transition_digest
        # The digest is SHA-256 of exactly those bytes.
        @test model_fingerprint(model) == bytes2hex(sha256(model_string))
        @test transition_fingerprint(transition) == bytes2hex(sha256(transition_string))
        @test occursin(r"^[0-9a-f]{64}$", model_fingerprint(model))
        @test model_fingerprint(model) != transition_fingerprint(transition)
    end

    @testset "canonical strings are valid JSON in field order" begin
        parsed_model = JSON.parse(model_string)
        @test parsed_model["m"] == 200
        @test parsed_model["max_depth"] === nothing
        @test parsed_model["noise_scale"] == 3.0 * 0.012 / 2
        parsed_transition = JSON.parse(transition_string)
        @test parsed_transition["seed"] == "2026112701"
        # Every struct field is serialized; `ntrees` is written under the
        # benchmark kit's name `m`.
        model_keys = Set(keys(parsed_model))
        for f in fieldnames(GaussianModelConfig)
            @test (f === :ntrees ? "m" : String(f)) in model_keys
        end
        transition_keys = Set(keys(parsed_transition))
        for f in fieldnames(TransitionConfig)
            @test String(f) in transition_keys
        end
    end

    @testset "repeatable and independent of how a value is written" begin
        @test model_fingerprint(reference_model()) == model_digest
        @test model_fingerprint(reference_model(; alpha = 19 // 20)) == model_digest
        @test model_fingerprint(reference_model(; beta = 2, k = 2, nu = 3)) == model_digest
        @test model_fingerprint(reference_model(; beta = big"2.0")) == model_digest
        @test model_fingerprint(reference_model(; response_offset = -0.0)) == model_digest
        @test model_fingerprint(reference_model(; ntrees = Int32(200))) == model_digest
        @test model_fingerprint(reference_model(; lambda = 0.012f0)) != model_digest
        @test transition_fingerprint(reference_transition(; seed = UInt32(2026112701))) ==
              transition_digest
        @test transition_fingerprint(reference_transition(; initial_sigma2 = 1 // 16)) ==
              transition_digest
    end

    @testset "floats use the shortest round-trip form" begin
        s = BART._canonical_string(reference_model(;
            response_offset = 0.1 + 0.2, response_scale = 1e22, lambda = 1e-5))
        @test occursin("\"response_offset\":0.30000000000000004,", s)
        @test occursin("\"response_scale\":1.0e22,", s)
        @test occursin("\"lambda\":1.0e-5,", s)
        parsed = JSON.parse(s)
        @test parsed["response_offset"] === 0.1 + 0.2
        @test parsed["response_scale"] === 1e22
        @test parsed["lambda"] === 1e-5
    end

    @testset "strings are escaped" begin
        s = BART._canonical_string(reference_model(; model_id = "a\"b\\c\nd é"))
        @test occursin("\"model_id\":\"a\\\"b\\\\c\\u000ad é\"", s)
        @test JSON.parse(s)["model_id"] == "a\"b\\c\nd é"
    end

    @testset "every model field changes the model fingerprint" begin
        changes = (
            (; model_id = "another_model"),
            (; ntrees = 50),
            (; alpha = 0.5),
            (; beta = 1.0),
            (; k = 3.0),
            (; nu = 10.0),
            (; calibration_q = 0.75),
            (; response_offset = 1.5),
            (; response_scale = 2.0),
            (; sigest_transformed = 0.5),
            (; lambda = 0.02),
            (; cutpoints_sha256 = "1"^64),
            (; features_sha256 = "e"^64),
            (; min_leaf_n = 5),
            (; max_depth = 3),
            (; max_depth = 0),
        )
        digests = [model_fingerprint(reference_model(; kw...)) for kw in changes]
        @test all(!=(model_digest), digests)
        @test allunique(digests)
        # The smallest representable change is visible.
        @test model_fingerprint(reference_model(; alpha = nextfloat(0.95))) != model_digest

        # Every field is either varied above or an option with exactly one
        # supported value. A new field must join one of the two groups.
        varied = Set(Symbol(only(keys(kw))) for kw in changes)
        single_valued = Set(keys(BART._MODEL_OPTIONS))
        @test isempty(intersect(varied, single_valued))
        @test union(varied, single_valued) == Set(fieldnames(GaussianModelConfig))
    end

    @testset "model fingerprint does not see the transition" begin
        # It takes the model configuration alone, so no seed, initial state,
        # proposal weight or run length can reach it.
        @test length(methods(model_fingerprint)) == 1
        @test !hasmethod(model_fingerprint, Tuple{TransitionConfig})
        @test !hasmethod(model_fingerprint, Tuple{GaussianModelConfig,TransitionConfig})
        model_keys = Set(keys(JSON.parse(BART._canonical_string(model))))
        transition_keys = Set(keys(JSON.parse(BART._canonical_string(transition))))
        @test intersect(model_keys, transition_keys) == Set(["format"])
        for name in ("seed", "initial_sigma2", "initialization", "grow_weight", "prune_weight",
            "nburn", "nsave", "nthin", "nchains")
            @test !(name in model_keys)
            @test name in transition_keys
        end
    end

    @testset "every transition field changes the transition fingerprint" begin
        changes = (
            (; seed = 2026112702),
            (; seed = 0),
            (; initial_sigma2 = 0.125),
            (; grow_weight = 0.25),
            (; prune_weight = 0.25),
            (; nburn = 0),
            (; nsave = 500),
            (; nthin = 2),
            (; nchains = 4),
        )
        digests = [transition_fingerprint(reference_transition(; kw...)) for kw in changes]
        @test all(!=(transition_digest), digests)
        @test allunique(digests)
        # Weights enter as declared, not renormalized (documented).
        @test transition_fingerprint(reference_transition(; grow_weight = 1, prune_weight = 1)) !=
              transition_digest

        varied = Set(Symbol(only(keys(kw))) for kw in changes)
        single_valued = Set(keys(BART._TRANSITION_OPTIONS))
        must_be_zero = Set([:change_weight, :swap_weight])
        @test union(varied, single_valued, must_be_zero) == Set(fieldnames(TransitionConfig))
    end
end
