@testset "Validation" begin
    NotImplementedError = BART.NotImplementedError

    @testset "defaults follow AGENTS.md" begin
        c = reference_model()
        @test c.ntrees == 200
        @test c.alpha == 0.95
        @test c.beta == 2.0
        @test c.k == 2.0
        @test c.nu == 3.0
        @test c.calibration_q == 0.9
        @test c.min_leaf_n == 1
        @test c.max_depth === nothing
        @test c.likelihood === :gaussian_identity
        @test c.routing === :hard_le_left_gt_right
        @test BART._leaf_variance(c) == 0.25 / (2.0^2 * 200)
        @test BART._noise_shape(c) == 1.5
        @test BART._noise_scale(c) == 3.0 * 0.012 / 2

        t = reference_transition()
        @test (t.grow_weight, t.prune_weight, t.change_weight, t.swap_weight) ==
            (0.5, 0.5, 0.0, 0.0)
        @test t.algorithm === :local_mh_gibbs
        @test t.seed === UInt64(2026112701)
    end

    @testset "immutable and equal by value" begin
        @test !ismutabletype(GaussianModelConfig)
        @test !ismutabletype(TransitionConfig)
        @test reference_model() == reference_model()
        @test reference_transition() == reference_transition()
        # No positional constructor bypasses validation.
        @test length(methods(GaussianModelConfig)) == 1
        @test length(methods(TransitionConfig)) == 1
    end

    @testset "data-dependent fields have no default" begin
        @test_throws UndefKeywordError GaussianModelConfig()
        @test_throws UndefKeywordError TransitionConfig()
        @test_throws UndefKeywordError TransitionConfig(; seed = 1)
    end

    @testset "model: invalid values state what was received" begin
        @test_throws "ntrees must be an integer >= 1, got 0" reference_model(; ntrees = 0)
        @test_throws "ntrees must be an integer, got 200.0" reference_model(; ntrees = 200.0)
        @test_throws "alpha must satisfy 0 < alpha < 1, got 1.0" reference_model(; alpha = 1.0)
        @test_throws "alpha must satisfy 0 < alpha < 1, got 0" reference_model(; alpha = 0)
        @test_throws "alpha must be a real number, got true" reference_model(; alpha = true)
        @test_throws "beta must be nonnegative, got -0.5" reference_model(; beta = -0.5)
        @test_throws "k must be positive, got 0.0" reference_model(; k = 0.0)
        @test_throws "nu must be positive, got -3" reference_model(; nu = -3)
        @test_throws "nu must be finite, got Inf" reference_model(; nu = Inf)
        @test_throws "calibration_q must satisfy 0 < calibration_q < 1, got 1.2" reference_model(;
            calibration_q = 1.2
        )
        @test_throws "response_offset must be finite, got NaN" reference_model(;
            response_offset = NaN
        )
        @test_throws "response_scale must be positive, got 0.0" reference_model(;
            response_scale = 0.0
        )
        @test_throws "sigest_transformed must be positive, got -1.0" reference_model(;
            sigest_transformed = -1.0
        )
        @test_throws "lambda must be positive, got 0" reference_model(; lambda = 0)
        @test_throws "max_depth must be an integer >= 0, got -1" reference_model(; max_depth = -1)
        @test_throws "cutpoints_sha256 must be 64 lowercase hexadecimal characters, got \"abc\"" reference_model(;
            cutpoints_sha256 = "abc"
        )
        @test_throws "features_sha256 must be 64 lowercase hexadecimal characters" reference_model(;
            features_sha256 = "F"^64
        )
        @test_throws "features_sha256 must be a string, got 1" reference_model(;
            features_sha256 = 1
        )
        @test_throws "model_id must be a nonempty valid UTF-8 string, got \"\"" reference_model(;
            model_id = ""
        )
        @test_throws "positive finite leaf variance" reference_model(; k = 1.0e200)
        @test_throws "likelihood must be a Symbol, got \"gaussian_identity\"" reference_model(;
            likelihood = "gaussian_identity"
        )
        @test_throws "likelihood must be one of :gaussian_identity, :probit_bernoulli, :logit_bernoulli, got :gausian" reference_model(;
            likelihood = :gausian
        )

        for bad in (
                (; ntrees = 0), (; alpha = 1.0), (; beta = -0.5), (; k = 0.0), (; nu = Inf),
                (; response_scale = 0.0), (; lambda = 0), (; max_depth = -1),
                (; cutpoints_sha256 = "abc"), (; likelihood = :gausian), (; model_id = ""),
            )
            @test_throws ArgumentError reference_model(; bad...)
        end
    end

    @testset "model: planned options raise NotImplementedError" begin
        planned = (
            (; routing = :soft),
            (; cutpoints = :equally_spaced),
            (; variable_mass = :fixed_eligible_weights),
            (; cutpoint_mass = :explicit_profile),
            (; constraint_policy = :proposal_only_constraints),
            (; missing_predictors = :missing_in_attributes),
            (; categorical_predictors = :subset_rules),
            (; weights = :observation_weights),
            (; leaf_model = :linear_basis),
            (; min_leaf_n = 0),
        )
        for kw in planned
            @test_throws NotImplementedError reference_model(; kw...)
        end
        # M8: logit is implemented, as its own configuration type.
        @test_throws "a logit model a LogitModelConfig" reference_model(;
            likelihood = :logit_bernoulli
        )
        # M5: probit is implemented, as its own configuration type.
        @test_throws "a probit model is a ProbitModelConfig" reference_model(;
            likelihood = :probit_bernoulli
        )
        @test_throws "routing = :soft is not implemented; supported: :hard_le_left_gt_right" reference_model(;
            routing = :soft
        )
        @test_throws "min_leaf_n = 0 is not implemented; supported: integers >= 1" reference_model(;
            min_leaf_n = 0
        )
    end

    # Every option value listed as planned or supported behaves as listed, so
    # the tables cannot drift from the constructors.
    @testset "option tables are enforced" begin
        # Since M1 two options record how the data were prepared and have
        # more than one implemented value. Since M4 three more do: the
        # alternative tree-prior policies, which state the targets of the
        # classic engines. Every other option has one.
        multi_valued = (
            response_transform = (
                :training_range_half_unit, :constant_response_unit_scale,
                :supplied_affine,
            ),
            cutpoints = (
                :training_midpoints, :training_quantiles, :training_uniform,
                :supplied_grid,
            ),
            # M5: the preprocessing map of a table records these two; gap 6
            # adds the hot deck of `bart(...; missing_values = :hotdeck)`.
            missing_predictors = (
                :reject, :impute_train_fitted,
                :indicator_and_impute_train_fitted, :hotdeck_per_chain,
            ),
            categorical_predictors = (:reject, :one_hot_train_fitted),
            variable_mass = (:uniform_eligible_variables, :uniform_all_variables),
            forced_terminal_policy = (:no_legal_rule_or_max_depth, :no_grid_rule_or_max_depth),
            constraint_policy = (:local_legal_rule_prior, :globally_conditioned_prior),
            # M5 sampler core: probit (its own configuration type), known
            # observation weights, and the Dirichlet split prior.
            likelihood = (:gaussian_identity, :probit_bernoulli, :logit_bernoulli),
            weights = (:none, :precision, :sd_multiplier),
            sparsity = (:off, :dirichlet),
            # Backlog gap 1: a sampled leaf variance.
            leaf_variance_prior = (:fixed, :inverse_gamma),
        )
        # The three policy options must agree with one another, so a second
        # value is accepted only together with its companions.
        conditioned = (
            constraint_policy = :globally_conditioned_prior,
            forced_terminal_policy = :no_grid_rule_or_max_depth,
        )
        companions = (
            variable_mass = Dict(:uniform_all_variables => conditioned),
            forced_terminal_policy = Dict(:no_grid_rule_or_max_depth => conditioned),
            constraint_policy = Dict(:globally_conditioned_prior => conditioned),
            weights = Dict(
                :precision => (; weights_sha256 = "a"^64),
                :sd_multiplier => (; weights_sha256 = "a"^64)
            ),
            sparsity = Dict(
                :dirichlet => (;
                    split_prior = DirichletSplitPrior(;
                        groups = [1], rho = 1.0
                    ),
                )
            ),
            leaf_variance_prior = Dict(
                :inverse_gamma => (;
                    leaf_variance_shape = 1.5,
                    leaf_variance_scale = 0.01,
                )
            ),
        )
        for (name, (supported, planned)) in pairs(BART._MODEL_OPTIONS)
            if haskey(multi_valued, name)
                @test supported == getfield(multi_valued, name)
            else
                @test length(supported) == 1
            end
            # The first supported value is the default.
            @test getfield(reference_model(), name) === first(supported)
            for value in supported
                # A probit likelihood is a `ProbitModelConfig`, not a Gaussian one.
                # M8: likewise a logit likelihood is a `LogitModelConfig`.
                if name === :likelihood && value in (:probit_bernoulli, :logit_bernoulli)
                    @test_throws ArgumentError reference_model(; name => value)
                    continue
                end
                extra = haskey(companions, name) ? get(getfield(companions, name), value, (;)) : (;)
                @test getfield(reference_model(; extra..., name => value), name) === value
                # Without its companions the value is refused.
                isempty(extra) || @test_throws ArgumentError reference_model(; name => value)
            end
            for value in planned
                @test_throws NotImplementedError reference_model(; name => value)
            end
            @test_throws ArgumentError reference_model(; name => :no_such_option)
        end
        for (name, (supported, planned)) in pairs(BART._TRANSITION_OPTIONS)
            if name === :adaptation
                # M10: two values, each implied by `ngfr`.
                @test supported == (:none, :grow_from_root_warm_start)
                @test reference_transition(; adaptation = :none).adaptation === :none
                @test reference_transition(;
                    ngfr = 1,
                    adaptation = :grow_from_root_warm_start
                ).ngfr == 1
            elseif name === :initialization
                # Superset gap 15: a supplied starting ensemble, with its digest.
                # Gap 12: a run resumed from a fit, with its two digests.
                @test supported == (:root_only, :supplied_ensemble, :resumed)
                @test reference_transition(;
                    initialization = :resumed,
                    parent_transition_sha256 = "e"^64,
                    initial_state_sha256 = "f"^64
                ).initialization === :resumed
                @test reference_transition(; initialization = :root_only).initialization ===
                    :root_only
                @test reference_transition(;
                    initialization = :supplied_ensemble,
                    initial_trees_sha256 = "e"^64
                ).initialization === :supplied_ensemble
            else
                @test length(supported) == 1
                @test getfield(reference_transition(; name => only(supported)), name) ===
                    only(supported)
            end
            for value in planned
                @test_throws NotImplementedError reference_transition(; name => value)
            end
            @test_throws ArgumentError reference_transition(; name => :no_such_option)
        end
    end

    @testset "transition: invalid values state what was received" begin
        @test_throws "seed must satisfy 0 <= seed" reference_transition(; seed = -1)
        @test_throws "seed must be an integer, got 1.0" reference_transition(; seed = 1.0)
        @test_throws "seed must satisfy 0 <= seed" reference_transition(;
            seed = big(2)^64
        )
        @test reference_transition(; seed = typemax(UInt64)).seed === typemax(UInt64)
        @test_throws "initial_sigma2 must be positive, got 0.0" reference_transition(;
            initial_sigma2 = 0.0
        )
        @test_throws "grow_weight must be positive, got 0.0" reference_transition(;
            grow_weight = 0.0
        )
        @test_throws "prune_weight must be positive, got -1" reference_transition(;
            prune_weight = -1
        )
        @test_throws "change_weight must be nonnegative, got -0.1" reference_transition(;
            change_weight = -0.1
        )
        @test_throws "nburn must be an integer >= 0, got -1" reference_transition(; nburn = -1)
        @test_throws "nsave must be an integer >= 1, got 0" reference_transition(; nsave = 0)
        @test_throws "nthin must be an integer >= 1, got 0" reference_transition(; nthin = 0)
        @test_throws "nchains must be an integer >= 1, got 0" reference_transition(; nchains = 0)
        @test_throws "nthin * nsave must not overflow Int" reference_transition(;
            nsave = typemax(Int), nthin = 2
        )
        @test_throws "algorithm must be one of :local_mh_gibbs, got :gibbs" reference_transition(;
            algorithm = :gibbs
        )
        @test reference_transition(; nburn = 0).nburn == 0
    end

    @testset "transition: planned options raise NotImplementedError" begin
        # M5: change and swap moves are implemented.
        @test reference_transition(; change_weight = 0.1).change_weight == 0.1
        @test reference_transition(; swap_weight = 0.1).swap_weight == 0.1
        @test_throws NotImplementedError reference_transition(; algorithm = :particle_gibbs)
        @test_throws NotImplementedError reference_transition(;
            algorithm = :grow_from_root_approximate
        )
        # M10: the grow-from-root warm start is implemented and follows from
        # `ngfr`; stating it without sweeps is a contradiction.
        @test reference_transition(; ngfr = 2).adaptation === :grow_from_root_warm_start
        @test_throws ArgumentError reference_transition(;
            adaptation = :grow_from_root_warm_start
        )
        @test_throws "algorithm = :particle_gibbs is not implemented; supported: :local_mh_gibbs" reference_transition(;
            algorithm = :particle_gibbs
        )
    end

    @testset "NotImplementedError is public, not exported" begin
        @test NotImplementedError <: Exception
        @test !Base.isexported(BART, :NotImplementedError)
        @test Base.ispublic(BART, :NotImplementedError)
        err = NotImplementedError("routing", ":soft", ":hard_le_left_gt_right")
        @test sprint(showerror, err) ==
            "NotImplementedError: routing = :soft is not implemented; " *
            "supported: :hard_le_left_gt_right"
    end
end

# M10 superset audit: an unknown keyword forwarded to a sampler is refused by
# name, not by a `MethodError` from an internal function.
@testset "Forwarded keywords are refused by name" begin
    kw(m) = Set(Base.kwarg_decl(m))
    @test union(
        Set(BART._SAMPLER_KEYWORDS), Set(BART._INTERNAL_SAMPLER_KEYWORDS),
        Set(BART._THREADING_SAMPLER_KEYWORDS)
    ) == kw(only(methods(BART._sampler)))
    @test isempty(intersect(BART._SAMPLER_KEYWORDS, BART._INTERNAL_SAMPLER_KEYWORDS))
    @test isempty(intersect(BART._SAMPLER_KEYWORDS, BART._THREADING_SAMPLER_KEYWORDS))
    @test Set(BART._BASIS_SAMPLER_KEYWORDS) ==
        kw(only(methods(BART.BasisSampler, (AbstractMatrix, AbstractVector, Any))))

    X = reshape(collect(range(0.0, 1.0; length = 12)), 12, 1)
    y = X[:, 1] .+ 0.1 .* sin.(1:12)
    run = (; nburn = 1, nsave = 1, ntrees = 2, seed = 1)
    cases = [
        ("bart", "offset_test", () -> bart(X, y; offset_test = zeros(12), run...)),
        ("bart", "offset_sha256", () -> bart(X, y; offset_sha256 = "a"^64, run...)),
        (
            "bart", "interaction_constraints",
            () -> bart(X, y; interaction_constraints = [[1]], run...),
        ),
        # StochTree's name for what `bart` calls `sample_leaf_scale`.
        ("bart", "sample_sigma2_leaf", () -> bart(X, y; sample_sigma2_leaf = true, run...)),
        (
            "bart_basis", "outcome",
            () -> bart_basis(X, y, ones(12, 1); outcome = ProbitOutcome(), run...),
        ),
        (
            "bart_heteroskedastic", "basis",
            () -> bart_heteroskedastic(X, y; basis = ones(12, 1), run...),
        ),
    ]
    for (caller, key, call) in cases
        err = try
            call()
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("unsupported keyword $key = ", err.msg)
        @test occursin("for $caller;", err.msg)
    end
    # Keywords the sampler takes still pass through.
    @test bart(X, y; k = 2.5, run...) isa BARTFit
    @test bart_basis(X, y, ones(12, 1); k = 2.5, run...) isa BasisFit
    @test bart_heteroskedastic(X, y; k = 2.5, ntrees_variance = 2, run...) isa
        HeteroskedasticFit
end
