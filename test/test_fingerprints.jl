@testset "Fingerprints" begin
    # Pinned bytes and digests. These must never change without a bump of the
    # "format" entry: a fingerprint recorded with a fit has to mean the same
    # thing in a later session and on another platform. The digests were also
    # checked once against `shasum -a 256` of the pinned strings.
    model_string =
        "{\"format\":\"bart-gaussian-model/2\"," *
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
        "\"small_node_n\":0,\"small_node_split_factor\":1.0," *
        "\"missing_predictors\":\"reject\",\"categorical_predictors\":\"reject\"," *
        "\"weights\":\"none\",\"sparsity\":\"off\",\"leaf_model\":\"constant\"}"
    model_digest = "ce99ae4d978a7514aba82991212e28d442e60f9c336ee67e42bfde5d0b3d70b1"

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
        # Format 2 serializes every field but the two that format 3 adds
        # (M5), which appear only when a split prior or weights are given.
        # Format 4 (superset gap 18 and backlog gap 1) adds `offset_sha256` and
        # the three keys of a sampled leaf variance, which appear only with
        # per-row offsets or a sampled leaf variance.
        for f in fieldnames(GaussianModelConfig)
            f in (
                :split_prior, :weights_sha256, :offset_sha256, :leaf_variance_prior,
                :leaf_variance_shape, :leaf_variance_scale,
            ) && continue
            @test (f === :ntrees ? "m" : String(f)) in model_keys
        end
        v3 = JSON.parse(
            BART._canonical_string(
                reference_model(;
                    weights = :precision,
                    weights_sha256 = "a"^64
                )
            )
        )
        @test v3["format"] == "bart-gaussian-model/3"
        @test v3["weights_sha256"] == "a"^64 && v3["split_prior"] == "uniform"
        @test issubset(model_keys, Set(keys(v3)))
        @test !haskey(v3, "offset_sha256") && !haskey(v3, "leaf_variance_prior")
        # Format 4: one layout for offsets, a sampled leaf variance or both,
        # every key always present. The two features were developed apart, each
        # with its own `/4`, and merged into this layout before any release;
        # the two pins below were re-pinned then (CHANGELOG).
        leaf_keys = ",\"leaf_variance_prior\":\"fixed\",\"leaf_variance_shape\":null," *
            "\"leaf_variance_scale\":null}"
        with_offsets = reference_model(; offset_sha256 = "a"^64)
        v4 = JSON.parse(BART._canonical_string(with_offsets))
        @test v4["format"] == "bart-gaussian-model/4"
        @test v4["offset_sha256"] == "a"^64 && v4["weights_sha256"] === nothing
        @test v4["leaf_variance_prior"] == "fixed"
        @test issubset(Set(keys(v3)), Set(keys(v4)))
        @test endswith(
            BART._canonical_string(with_offsets),
            ",\"weights_sha256\":null,\"offset_sha256\":\"" * "a"^64 * "\"" * leaf_keys
        )
        @test model_fingerprint(with_offsets) ==
            "7b423eb330109b0f029e7640db67aee76a340ac49a6b84261ff6757469a18d77"
        sampled = reference_model(;
            leaf_variance_prior = :inverse_gamma,
            leaf_variance_shape = 1.5, leaf_variance_scale = 0.01
        )
        v4 = JSON.parse(BART._canonical_string(sampled))
        @test v4["format"] == "bart-gaussian-model/4"
        @test v4["leaf_variance_scale"] == 0.01 && v4["split_prior"] == "uniform"
        @test v4["offset_sha256"] === nothing
        @test issubset(Set(keys(v3)), Set(keys(v4)))
        both = reference_model(;
            offset_sha256 = "a"^64, leaf_variance_prior = :inverse_gamma,
            leaf_variance_shape = 1.5, leaf_variance_scale = 0.01
        )
        both_string = BART._canonical_string(both)
        @test Set(keys(JSON.parse(both_string))) == Set(keys(v4))
        @test endswith(
            both_string, ",\"weights_sha256\":null,\"offset_sha256\":\"" * "a"^64 *
                "\",\"leaf_variance_prior\":\"inverse_gamma\",\"leaf_variance_shape\":1.5," *
                "\"leaf_variance_scale\":0.01}"
        )
        @test length(unique(model_fingerprint.((with_offsets, sampled, both)))) == 3
        @test model_fingerprint(both) ==
            "187e4b473c3c82bb52027c007af7c21aa67d3015743e199b29052f5ae96952b8"
        transition_keys = Set(keys(parsed_transition))
        # Format 1 serializes every field but `ngfr`, which format 2 adds
        # (M10) and which appears only when it is positive.
        # Format 3 (superset gap 15) adds `initial_trees_sha256`, which
        # appears only for a supplied starting ensemble. Format 4 (gap 12)
        # adds `parent_transition_sha256` and `initial_state_sha256`, which
        # appear only for a resumed run, and format 5 (backlog gap 11)
        # `num_features_subsample`, only with a feature subsample; format 6
        # (backlog gap 22) `nosplit_penalty`, only when it is not one; and the
        # suffix `+row-block-1` (backlog gap 9) `row_block`, only when set.
        for f in fieldnames(TransitionConfig)
            f in (
                :ngfr, :initial_trees_sha256, :parent_transition_sha256,
                :initial_state_sha256, :num_features_subsample, :nosplit_penalty,
                :row_block, :sparse_augment,
            ) && continue
            @test String(f) in transition_keys
        end
    end

    @testset "warm-start runs: transition format 2 (M10)" begin
        # Pinned in M10 when the format was introduced; format 1 above is
        # unchanged.
        warm_string = replace(
            transition_string,
            "\"format\":\"bart-transition/1\"" => "\"format\":\"bart-transition/2\"",
            "\"adaptation\":\"none\"," =>
                "\"adaptation\":\"grow_from_root_warm_start\",\"ngfr\":5,"
        )
        warm_digest = "a0ed8e8d65c502094e9e15c358c57ecbb7783c473c584ba00277ce941146eae7"
        warm = reference_transition(; ngfr = 5)
        @test warm.adaptation === :grow_from_root_warm_start
        @test BART._canonical_string(warm) == warm_string
        @test transition_fingerprint(warm) == warm_digest
        @test transition_fingerprint(warm) == bytes2hex(sha256(warm_string))
        @test issubset(
            setdiff(
                Set(String.(fieldnames(TransitionConfig))),
                Set(
                    [
                        "initial_trees_sha256", "parent_transition_sha256",
                        "initial_state_sha256", "num_features_subsample", "nosplit_penalty", "row_block", "sparse_augment",
                    ]
                )
            ),
            Set(keys(JSON.parse(warm_string)))
        )
        @test transition_fingerprint(
            reference_transition(;
                ngfr = 5,
                adaptation = :grow_from_root_warm_start
            )
        ) == warm_digest
        @test transition_fingerprint(reference_transition(; ngfr = 0, adaptation = :none)) ==
            transition_digest
        @test_throws ArgumentError reference_transition(; ngfr = 5, adaptation = :none)
        @test_throws ArgumentError reference_transition(; adaptation = :grow_from_root_warm_start)
    end

    @testset "runs from a supplied ensemble: transition format 3 (superset gap 15)" begin
        # Pinned when the format was introduced; formats 1 and 2 above are
        # unchanged.
        start_string = replace(
            transition_string,
            "\"format\":\"bart-transition/1\"" => "\"format\":\"bart-transition/3\"",
            "\"initialization\":\"root_only\"," =>
                "\"initialization\":\"supplied_ensemble\",\"initial_trees_sha256\":\"" *
                "b"^64 * "\",",
            "\"adaptation\":\"none\"," => "\"adaptation\":\"none\",\"ngfr\":0,"
        )
        start = reference_transition(;
            initialization = :supplied_ensemble,
            initial_trees_sha256 = "b"^64
        )
        @test BART._canonical_string(start) == start_string
        @test transition_fingerprint(start) == bytes2hex(sha256(start_string))
        @test transition_fingerprint(start) ==
            "aadf6297e9a7bffef0d71c43f03163396b5a94348b2fdc4fc40df4424b4629a7"
        @test issubset(
            setdiff(
                Set(String.(fieldnames(TransitionConfig))),
                Set(
                    [
                        "parent_transition_sha256", "initial_state_sha256",
                        "num_features_subsample", "nosplit_penalty", "row_block", "sparse_augment",
                    ]
                )
            ),
            Set(keys(JSON.parse(start_string)))
        )
        @test transition_fingerprint(reference_transition(; initialization = :root_only)) ==
            transition_digest
        @test_throws ArgumentError reference_transition(; ngfr = -1)
    end

    @testset "runs resumed from a fit: transition format 4 (gap 12)" begin
        # Pinned when the format was introduced; formats 1 to 3 above are
        # unchanged. Developed as `bart-transition/resume-1` (pinned
        # `788b9685...` on an unmerged branch) and renamed into the numbered
        # series when the format-5 branches were merged.
        resumed_string = replace(
            transition_string,
            "\"format\":\"bart-transition/1\"" => "\"format\":\"bart-transition/4\"",
            "\"initialization\":\"root_only\"," =>
                "\"initialization\":\"resumed\",\"parent_transition_sha256\":\"" *
                "c"^64 * "\",\"initial_state_sha256\":\"" * "d"^64 * "\",",
            "\"adaptation\":\"none\"," => "\"adaptation\":\"none\",\"ngfr\":0,"
        )
        resumed = reference_transition(;
            initialization = :resumed,
            parent_transition_sha256 = "c"^64, initial_state_sha256 = "d"^64
        )
        @test BART._canonical_string(resumed) == resumed_string
        @test transition_fingerprint(resumed) == bytes2hex(sha256(resumed_string))
        @test transition_fingerprint(resumed) ==
            "f3f70a48a030e34994847c720765c3b0265e2fb104ca4b6d438264959098497e"
        @test issubset(
            setdiff(
                Set(String.(fieldnames(TransitionConfig))),
                Set(["initial_trees_sha256", "num_features_subsample", "nosplit_penalty", "row_block", "sparse_augment"])
            ),
            Set(keys(JSON.parse(resumed_string)))
        )
        # A resumed run refuses grow-from-root sweeps, so never meets format 5.
        @test_throws ArgumentError reference_transition(;
            initialization = :resumed,
            parent_transition_sha256 = "c"^64, initial_state_sha256 = "d"^64, ngfr = 1,
            num_features_subsample = 2
        )
    end

    @testset "grow-from-root feature subsample: transition format 5 (gap 11)" begin
        # Pinned when the format-5 branches were merged (developed as
        # `bart-transition/gfr-subsample-1`, never pinned); formats 1 to 4
        # are unchanged.
        subsample_string = replace(
            transition_string,
            "\"format\":\"bart-transition/1\"" => "\"format\":\"bart-transition/5\"",
            "\"adaptation\":\"none\"," =>
                "\"adaptation\":\"grow_from_root_warm_start\",\"ngfr\":5," *
                "\"num_features_subsample\":2,"
        )
        subsampled = reference_transition(; ngfr = 5, num_features_subsample = 2)
        @test BART._canonical_string(subsampled) == subsample_string
        @test transition_fingerprint(subsampled) == bytes2hex(sha256(subsample_string))
        @test transition_fingerprint(subsampled) ==
            "d5f6e7e542f94498c80f0ee9a3d4b76afec2ce4c3ad6ee64cea030ddd0213080"
        @test issubset(
            setdiff(
                Set(String.(fieldnames(TransitionConfig))),
                Set(
                    [
                        "initial_trees_sha256", "parent_transition_sha256",
                        "initial_state_sha256", "nosplit_penalty", "row_block", "sparse_augment",
                    ]
                )
            ),
            Set(keys(JSON.parse(subsample_string)))
        )
        # A subsample needs grow-from-root sweeps, which a supplied ensemble
        # refuses: formats 3 and 5 never combine either.
        @test_throws ArgumentError reference_transition(; num_features_subsample = 2)
        @test_throws ArgumentError reference_transition(;
            ngfr = 1, num_features_subsample = 2,
            initialization = :supplied_ensemble, initial_trees_sha256 = "b"^64
        )
    end

    @testset "no-split multiplier: transition format 6 (gap 22)" begin
        # Pinned when the format-6 branches were merged (gap 22 had pinned
        # the same keys under the provisional name `gfr-nosplit-1`, digest
        # 7cff4511...): the keys of format 2, then `num_features_subsample`
        # (null without one) and `nosplit_penalty` after `ngfr`. A multiplier
        # of one keeps format 2 (or 5 with a subsample) and its digest.
        nosplit_string = replace(
            transition_string,
            "\"format\":\"bart-transition/1\"" => "\"format\":\"bart-transition/6\"",
            "\"adaptation\":\"none\"," =>
                "\"adaptation\":\"grow_from_root_warm_start\",\"ngfr\":5," *
                "\"num_features_subsample\":null,\"nosplit_penalty\":2.0,"
        )
        penalized = reference_transition(; ngfr = 5, nosplit_penalty = 2.0)
        @test BART._canonical_string(penalized) == nosplit_string
        @test transition_fingerprint(penalized) ==
            "ebe07a54b18b9381031dae6fd258356d21f3a21bae8744d7288a3570bc1cc979"
        @test transition_fingerprint(penalized) == bytes2hex(sha256(nosplit_string))
        @test transition_fingerprint(reference_transition(; ngfr = 5, nosplit_penalty = 1.0)) ==
            transition_fingerprint(reference_transition(; ngfr = 5))
        # A subsample with a multiplier is format 6, without one format 5
        # (whose pinned digest above does not move).
        both = JSON.parse(
            BART._canonical_string(
                reference_transition(;
                    ngfr = 5,
                    num_features_subsample = 2, nosplit_penalty = 0.5
                )
            )
        )
        @test both["format"] == "bart-transition/6"
        @test both["num_features_subsample"] == 2 && both["nosplit_penalty"] == 0.5
        @test JSON.parse(
            BART._canonical_string(
                reference_transition(;
                    ngfr = 5,
                    num_features_subsample = 2, nosplit_penalty = 1.0
                )
            )
        )["format"] ==
            "bart-transition/5"
        @test_throws ArgumentError reference_transition(; nosplit_penalty = 2.0)
        # A supplied ensemble and a resumed run refuse grow-from-root sweeps,
        # so they never meet format 6.
        @test_throws ArgumentError reference_transition(;
            nosplit_penalty = 2.0,
            initialization = :supplied_ensemble, initial_trees_sha256 = "b"^64
        )
        @test_throws ArgumentError reference_transition(;
            nosplit_penalty = 2.0,
            initialization = :resumed, parent_transition_sha256 = "c"^64,
            initial_state_sha256 = "d"^64
        )
    end

    @testset "within-chain threading: the suffix +row-block-1 (gap 9)" begin
        # The format of the configuration without the option, marked, and the
        # block after the seed; every other format is unchanged.
        block_string = replace(
            transition_string,
            "\"format\":\"bart-transition/1\"" => "\"format\":\"bart-transition/1+row-block-1\""
        )
        block_string = block_string[1:(end - 1)] * ",\"row_block\":4096}"
        blocked = reference_transition(; row_block = 4096)
        @test BART._canonical_string(blocked) == block_string
        @test transition_fingerprint(blocked) == bytes2hex(sha256(block_string))
        @test transition_fingerprint(blocked) ==
            "6e4c5f2389c31988dd1e86a6c3cef5ef0420ead82ba4897a6daaf2ad40602bc3"
        @test Set(keys(JSON.parse(block_string))) ==
            union(Set(keys(JSON.parse(transition_string))), Set(["row_block"]))
        # It combines with every other format.
        for (kw, format) in (
                ((; ngfr = 5), "2"),
                ((; initialization = :supplied_ensemble, initial_trees_sha256 = "b"^64), "3"),
                (
                    (;
                        initialization = :resumed, parent_transition_sha256 = "c"^64,
                        initial_state_sha256 = "d"^64,
                    ), "4",
                ),
                ((; ngfr = 5, num_features_subsample = 2), "5"),
                ((; ngfr = 5, nosplit_penalty = 2.0), "6"),
                ((; ngfr = 5, num_features_subsample = 2, nosplit_penalty = 2.0), "6"),
            )
            plain = BART._canonical_string(reference_transition(; kw...))
            with = BART._canonical_string(reference_transition(; kw..., row_block = 64))
            @test with == replace(
                plain, "\"format\":\"bart-transition/$format\"" =>
                    "\"format\":\"bart-transition/$format+row-block-1\""
            )[1:(end - 1)] *
                ",\"row_block\":64}"
        end
        @test reference_transition(; row_block = nothing).row_block === nothing
        @test_throws ArgumentError reference_transition(; row_block = 0)
        # Every option of the four format-6 branches at once (gaps 9, 11 and
        # 22), pinned when they were merged.
        everything = reference_transition(;
            ngfr = 5, num_features_subsample = 2,
            nosplit_penalty = 2.0, row_block = 64
        )
        @test JSON.parse(BART._canonical_string(everything))["format"] ==
            "bart-transition/6+row-block-1"
        @test transition_fingerprint(everything) == "cbafa6166aa29c54a20f587d70be6166cd3a3df9d05b9ffaf77a98a9aa8dbaef"
    end

    @testset "data augmentation of the split prior: the suffix +sparse-augment-1 (gap 24)" begin
        # Pinned when the suffix was introduced: the format of the
        # configuration without the option, marked, and the key last (after
        # the row block's); every other format is unchanged.
        augment_string = replace(
            transition_string,
            "\"format\":\"bart-transition/1\"" =>
                "\"format\":\"bart-transition/1+sparse-augment-1\""
        )
        augment_string = augment_string[1:(end - 1)] * ",\"sparse_augment\":true}"
        augmented = reference_transition(; sparse_augment = true)
        @test BART._canonical_string(augmented) == augment_string
        @test transition_fingerprint(augmented) == bytes2hex(sha256(augment_string))
        @test transition_fingerprint(augmented) ==
            "3d33164eece0edcc4562c946b41b3e319db36b65f0c9ebf0188a0b29f2faa308"
        @test transition_fingerprint(reference_transition(; sparse_augment = false)) ==
            transition_digest
        for kw in (
                (; ngfr = 5), (; ngfr = 5, nosplit_penalty = 2.0),
                (;
                    initialization = :resumed, parent_transition_sha256 = "c"^64,
                    initial_state_sha256 = "d"^64,
                ), (; row_block = 64),
            )
            plain = BART._canonical_string(reference_transition(; kw...))
            format = JSON.parse(plain)["format"]
            with = BART._canonical_string(reference_transition(; kw..., sparse_augment = true))
            @test with == replace(
                plain, "\"format\":\"$format\"" =>
                    "\"format\":\"$format+sparse-augment-1\""
            )[1:(end - 1)] *
                ",\"sparse_augment\":true}"
        end
        everything = reference_transition(;
            ngfr = 5, num_features_subsample = 2,
            nosplit_penalty = 2.0, row_block = 64, sparse_augment = true
        )
        @test JSON.parse(BART._canonical_string(everything))["format"] ==
            "bart-transition/6+row-block-1+sparse-augment-1"
        @test transition_fingerprint(everything) ==
            "28ad967e5c130e606e3358429eff1cd7b803e4265bcde20b7a06f7b3b1e231e6"
        @test_throws ArgumentError reference_transition(; sparse_augment = nothing)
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
        s = BART._canonical_string(
            reference_model(;
                response_offset = 0.1 + 0.2, response_scale = 1.0e22, lambda = 1.0e-5
            )
        )
        @test occursin("\"response_offset\":0.30000000000000004,", s)
        @test occursin("\"response_scale\":1.0e22,", s)
        @test occursin("\"lambda\":1.0e-5,", s)
        parsed = JSON.parse(s)
        @test parsed["response_offset"] === 0.1 + 0.2
        @test parsed["response_scale"] === 1.0e22
        @test parsed["lambda"] === 1.0e-5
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
            # M5: the split prior and the digest of the weights.
            (; split_prior = DirichletSplitPrior(; groups = [1, 2], rho = 2.0)),
            (; split_prior = FixedSplitPrior([1.0, 2.0])),
            (; weights_sha256 = "1"^64, weights = :precision),
            (; weights_sha256 = "2"^64, weights = :precision),
            # Superset gap 18: the digest of per-row offsets.
            (; offset_sha256 = "1"^64),
            (; offset_sha256 = "2"^64),
            # Backlog gap 1: the hyperparameters of a sampled leaf variance.
            (;
                leaf_variance_shape = 1.5, leaf_variance_prior = :inverse_gamma,
                leaf_variance_scale = 0.01,
            ),
            (;
                leaf_variance_scale = 0.02, leaf_variance_prior = :inverse_gamma,
                leaf_variance_shape = 1.5,
            ),
            # Both together.
            (;
                offset_sha256 = "1"^64, leaf_variance_prior = :inverse_gamma,
                leaf_variance_shape = 1.5, leaf_variance_scale = 0.01,
            ),
        )
        digests = [model_fingerprint(reference_model(; kw...)) for kw in changes]
        @test all(!=(model_digest), digests)
        @test allunique(digests)
        # The smallest representable change is visible.
        @test model_fingerprint(reference_model(; alpha = nextfloat(0.95))) != model_digest

        # Every field is either varied above, an option checked against a
        # list of supported values, or one of the two small-node fields. The
        # last two, and the options that have more than one supported value
        # since M4 (`variable_mass`, `forced_terminal_policy`,
        # `constraint_policy`), can only be changed together, so their effect
        # on the fingerprint is checked in test_grid_policy.jl. A new field
        # must join one of the groups.
        # The first key of each change is the field it varies (the weights
        # digest needs its option set alongside).
        varied = Set(Symbol(first(keys(kw))) for kw in changes)
        options = Set(keys(BART._MODEL_OPTIONS))
        policy_fields = Set([:small_node_n, :small_node_split_factor])
        @test isempty(intersect(varied, options))
        @test union(varied, options, policy_fields) == Set(fieldnames(GaussianModelConfig))
    end

    @testset "model fingerprint does not see the transition" begin
        # It takes the model configuration alone, so no seed, initial state,
        # proposal weight or run length can reach it.
        @test length(methods(model_fingerprint)) == 1
        @test only(methods(model_fingerprint)).sig == Tuple{
            typeof(model_fingerprint),
            AbstractModelConfig,
        }
        @test !hasmethod(model_fingerprint, Tuple{TransitionConfig})
        @test !hasmethod(model_fingerprint, Tuple{GaussianModelConfig, TransitionConfig})
        model_keys = Set(keys(JSON.parse(BART._canonical_string(model))))
        transition_keys = Set(keys(JSON.parse(BART._canonical_string(transition))))
        @test intersect(model_keys, transition_keys) == Set(["format"])
        for name in (
                "seed", "initial_sigma2", "initialization", "grow_weight", "prune_weight",
                "nburn", "nsave", "nthin", "nchains",
            )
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
            (; change_weight = 0.25),
            (; swap_weight = 0.25),
            (; nburn = 0),
            (; nsave = 500),
            (; nthin = 2),
            (; nchains = 4),
            (; sparse_augment = true),
            (; ngfr = 1),
            (; initialization = :supplied_ensemble, initial_trees_sha256 = "c"^64),
            (;
                initialization = :resumed, parent_transition_sha256 = "c"^64,
                initial_state_sha256 = "c"^64,
            ),
            (; ngfr = 1, num_features_subsample = 2),
            (; ngfr = 1, nosplit_penalty = 2.0),
            (; row_block = 4096),
        )
        digests = [transition_fingerprint(reference_transition(; kw...)) for kw in changes]
        @test all(!=(transition_digest), digests)
        @test allunique(digests)
        # Weights enter as declared, not renormalized (documented).
        @test transition_fingerprint(reference_transition(; grow_weight = 1, prune_weight = 1)) !=
            transition_digest

        varied = Set(Symbol(first(keys(kw))) for kw in changes)
        push!(varied, :initial_trees_sha256, :parent_transition_sha256, :initial_state_sha256)
        @test transition_fingerprint(
            reference_transition(;
                initialization = :supplied_ensemble, initial_trees_sha256 = "d"^64
            )
        ) !=
            digests[end - 4]
        @test transition_fingerprint(
            reference_transition(;
                initialization = :resumed,
                parent_transition_sha256 = "d"^64, initial_state_sha256 = "c"^64
            )
        ) != digests[end - 3]
        @test transition_fingerprint(
            reference_transition(;
                initialization = :resumed,
                parent_transition_sha256 = "c"^64, initial_state_sha256 = "d"^64
            )
        ) != digests[end - 3]
        push!(varied, :num_features_subsample, :nosplit_penalty, :row_block)
        # `adaptation` follows from `ngfr`.
        single_valued = setdiff(Set(keys(BART._TRANSITION_OPTIONS)), Set([:adaptation]))
        push!(varied, :adaptation)
        @test union(varied, single_valued) == Set(fieldnames(TransitionConfig))
    end
end
