# Gap 12 of the feature-superset audit: resuming the chains of a fit
# (design note plan/resume-from-fit). A resumed run is a new run with its own
# seed that starts every chain at the final state its parent recorded, so
# the tests check (1) that the recorded final state is the chain's state
# after its last sweep, which a hand-driven sampler with the same seed
# reproduces; (2) that a resumed chain starts exactly at that state; (3)
# reproducibility, save and load in both codecs, the transition record and
# the refusals.

@testset "Resuming a fit" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end
    trees_of(sampler) = [state.tree for state in sampler.trees]
    trees_of(state::BART._ChainState) =
        [BART._tree_from_forest(state.trees, j) for j in 1:state.trees.ntrees]

    rng = StableRNG(2026113012)
    n = 36
    X = hcat(rand(rng, n), rand(rng, n), rand(rng, n))
    y = sin.(3 .* X[:, 1]) .+ X[:, 2] .+ 0.1 .* randn(rng, n)
    labels = Float64.(y .> sort(y)[n ÷ 2])
    Xnew = hcat(rand(rng, 4), rand(rng, 4), rand(rng, 4))
    w = 0.5 .+ rand(rng, n)
    o = 0.3 .* X[:, 3]
    sparse = DirichletSplitPrior()

    # Model options under which the hand-driven sampler and `bart` agree.
    cases = [
        ("Gaussian", y, (;)),
        (
            "Gaussian, weights, sampled leaf scale, Dirichlet",
            y, (weights = w, sample_leaf_scale = true, split_prior = sparse),
        ),
        ("probit", labels, (outcome = ProbitOutcome(),)),
        ("logit, Dirichlet", labels, (outcome = LogitOutcome(), split_prior = sparse)),
    ]
    run = (ntrees = 6, nburn = 15, nsave = 5, nthin = 2, nchains = 2, seed = 12)

    @testset "the final state is the state after the last sweep: $name" for
        (name, response, options) in cases
        fit = bart(X, response; run..., options...)
        @test length(fit.final_state) == 2
        for chain in 1:2
            sampler = BARTSampler(
                X, response; ntrees = 6, seed = 12, chain = chain,
                options...
            )
            sample!(sampler, 15 + 2 * 5)
            state = fit.final_state[chain]
            @test BART._ChainState(sampler) == state
            @test BART._ensemble_digest(trees_of(state)) ==
                BART._ensemble_digest(trees_of(sampler))
            @test state.sigma2 === sampler.sigma2 && state.tau2 === sampler.tau2
            @test state.log_s == (sampler.split.dirichlet ? sampler.split.log_s : Float64[])
        end
        # The last retained draw is that state too.
        @test BART._ensemble_digest(retained_trees(fit; chain = 2)) ==
            BART._ensemble_digest(trees_of(fit.final_state[2]))
    end

    @testset "a resumed chain starts at the saved state: $name" for
        (name, response, options) in cases
        fit = bart(X, response; run..., options...)
        samplers = BART._resume_samplers(fit, UInt64(99), 100)
        for chain in 1:2
            resumed = samplers[chain]
            @test resumed.nsweeps == 0 && resumed.chain == chain && resumed.seed == 99
            @test resumed.model === fit.model
            # Trees, leaf values, variances and split state, bit for bit.
            @test BART._ChainState(resumed) == fit.final_state[chain]
            @test validate_sampler(resumed)
            hand = BARTSampler(
                X, response; ntrees = 6, seed = 12, chain = chain,
                options...
            )
            sample!(hand, 25)
            @test resumed.sigma2 === hand.sigma2 && resumed.tau2 === hand.tau2
            @test resumed.split.log_weights == hand.split.log_weights
            @test resumed.split.concentration === hand.split.concentration
            # The fit of the ensemble at the training rows is the same function
            # (sums in another row order may differ in the last bits).
            @test fitted(resumed) ≈ fitted(hand) rtol = 1.0e-12 atol = 1.0e-14
            @test isequal(resumed.prior.log_weights, hand.prior.log_weights)
        end
        more = resume(fit; nsave = 4, seed = 99)
        @test more.model_fingerprint == fit.model_fingerprint
        @test size(more.nleaves) == (4, 2)
        @test more.final_state != fit.final_state
    end

    @testset "offsets, weights and leaf scales are inherited" begin
        fit = bart(X, y; offset = o, weights = w, sample_leaf_scale = true, run...)
        more = resume(fit; seed = 3)
        @test more.offset == fit.offset && more.weights == fit.weights
        @test more.weight_convention == fit.weight_convention
        @test more.model_fingerprint == fit.model_fingerprint
        @test size(leaf_scale(more)) == (5, 2)
        samplers = BART._resume_samplers(fit, UInt64(3), 100)
        @test all(BART._ChainState(samplers[c]) == fit.final_state[c] for c in 1:2)
        @test samplers[1].offsets == o && samplers[1].response == y
        # The fitted values include the offsets, as the parent's do.
        @test length(predict(more, Xnew; offset = zeros(4))) == 4
        @test fitted(more) ≈ fitted(fit) rtol = 0.2
    end

    @testset "reproducible, and the same after save and load" begin
        fit = bart(
            X, y; run..., split_prior = sparse, sample_leaf_scale = true,
            retain = (:trees, :fitted)
        )
        a = resume(fit; nsave = 6, seed = 7)
        @test a == resume(fit; nsave = 6, seed = 7)
        @test a != resume(fit; nsave = 6, seed = 8)
        @test predict(a, Xnew; draws = true) ==
            predict(resume(fit; nsave = 6, seed = 7), Xnew; draws = true)
        for format in (:binary, :json)
            io = IOBuffer()
            save_fit(io, fit; format = format)
            loaded = load_fit(seekstart(io))
            @test loaded == fit
            @test loaded.final_state == fit.final_state
            @test resume(loaded; nsave = 6, seed = 7) == a
            io = IOBuffer()
            save_fit(io, a; format = format)
            reloaded = load_fit(seekstart(io))
            @test reloaded == a && reloaded.transition == a.transition
            # A resumed fit resumes again.
            @test resume(reloaded; seed = 9) == resume(a; seed = 9)
        end
        @test BART._fit_document(a)["version"] == BART._FIT_FORMAT_VERSION
        # An unseeded resume records the seed it drew.
        unseeded = resume(fit; nsave = 2)
        @test unseeded == resume(fit; nsave = 2, seed = unseeded.transition.seed)
        @test resume(fit; nsave = 2, rng = StableRNG(1)) ==
            resume(fit; nsave = 2, rng = StableRNG(1))
    end

    @testset "the transition names the parent" begin
        fit = bart(X, y; run...)
        more = resume(fit; nsave = 3, nburn = 2, nthin = 1, seed = 5)
        t = more.transition
        @test t.initialization === :resumed && t.ngfr == 0 && t.seed == 5
        @test (t.nburn, t.nsave, t.nthin, t.nchains) == (2, 3, 1, 2)
        @test t.parent_transition_sha256 == fit.transition_fingerprint
        @test t.initial_state_sha256 == BART._chain_states_digest(fit.final_state)
        @test t.initial_sigma2 == Float64(fit.final_state[1].sigma2)
        @test more.transition_fingerprint == transition_fingerprint(t)
        @test more.transition_fingerprint != fit.transition_fingerprint
        canonical = JSON.parse(BART._canonical_string(t))
        @test canonical["format"] == "bart-transition/4"
        @test canonical["parent_transition_sha256"] == fit.transition_fingerprint
        @test canonical["ngfr"] == 0
        @test !haskey(canonical, "initial_trees_sha256")
        # The keys of format 2 and the two digests.
        warm = JSON.parse(
            BART._canonical_string(
                TransitionConfig(;
                    seed = 1,
                    initial_sigma2 = 1.0, ngfr = 2
                )
            )
        )
        @test Set(keys(canonical)) ==
            union(Set(keys(warm)), Set(["parent_transition_sha256", "initial_state_sha256"]))
        # A different starting state is a different run.
        other = bart(X, y; run..., seed = 13)
        @test resume(other; nsave = 3, nburn = 2, nthin = 1, seed = 5).transition.initial_state_sha256 !=
            t.initial_state_sha256
        # A lineage: the grandchild names the child.
        @test resume(more; seed = 6).transition.parent_transition_sha256 ==
            more.transition_fingerprint
        # The transitions of runs that are not resumed keep their formats.
        @test fit.transition.parent_transition_sha256 === nothing
        @test fit.transition.initial_state_sha256 === nothing
        @test transition_fingerprint(
            TransitionConfig(;
                seed = 2026112701,
                initial_sigma2 = 0.0625
            )
        ) ==
            "9424b95195d9c2ef18d6985049bedc169829d4c410682c14f4626f9cefdcede9"
        # The configuration checks its fields.
        digest = "a"^64
        @test occursin(
            "needs parent_transition_sha256",
            message_of(
                () -> TransitionConfig(;
                    seed = 1, initial_sigma2 = 1.0,
                    initialization = :resumed, parent_transition_sha256 = digest
                )
            )
        )
        @test occursin(
            "must be nothing",
            message_of(
                () -> TransitionConfig(;
                    seed = 1, initial_sigma2 = 1.0,
                    initial_state_sha256 = digest
                )
            )
        )
        @test occursin(
            "grow-from-root",
            message_of(
                () -> TransitionConfig(;
                    seed = 1, initial_sigma2 = 1.0, ngfr = 1,
                    initialization = :resumed, parent_transition_sha256 = digest,
                    initial_state_sha256 = digest
                )
            )
        )
        @test_throws ArgumentError TransitionConfig(;
            seed = 1, initial_sigma2 = 1.0,
            initialization = :resumed, parent_transition_sha256 = "x",
            initial_state_sha256 = digest
        )
    end

    @testset "composition with retention and kept burn-in" begin
        summary = bart(X, y; run..., retain = :summary)
        @test summary.forests === nothing && summary.final_state !== nothing
        more = resume(summary; seed = 4)
        @test more.retain == (:summary,)
        @test resume(summary; seed = 4, retain = :trees).forests !== nothing
        kept = resume(summary; seed = 4, nburn = 3, keep_burnin = true)
        @test warmup_draws(kept).phase == fill(:burnin, 3)
        @test kept.sigma == resume(summary; seed = 4, nburn = 3).sigma
        probed = bart(X, y; run..., retain = (:trees, :probes), probes = Xnew)
        again = resume(probed; seed = 4)
        @test again.probes == Xnew && size(again.probe_draws) == (5, 2, 4)
        @test resume(probed; seed = 4, retain = :trees).probes === nothing
        # A fit started from a supplied ensemble resumes like any other.
        start = bart(X, y; run..., initial_trees = retained_trees(bart(X, y; run...)))
        @test resume(start; seed = 4).transition.parent_transition_sha256 ==
            start.transition_fingerprint
    end

    @testset "refusals" begin
        fit = bart(X, y; ntrees = 4, nburn = 3, nsave = 3, seed = 21)
        for (key, value) in (
                (:ngfr, 2), (:keep_gfr, true),
                (:initial_trees, retained_trees(fit)),
            )
            err = try
                resume(fit; seed = 1, (key => value,)...)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("$key cannot be passed to resume", sprint(showerror, err))
        end
        for (key, value) in (
                (:ntrees, 5), (:nchains, 2), (:k, 3.0), (:offset, o),
                (:weights, w), (:sample_leaf_scale, true), (:grow_weight, 1.0),
            )
            @test occursin(
                "$key is fixed by the fit being resumed",
                message_of(() -> resume(fit; seed = 1, (key => value,)...))
            )
        end
        @test occursin(
            "does not take the keyword foo",
            message_of(() -> resume(fit; seed = 1, foo = 1))
        )
        @test occursin(
            "must differ from its parent's",
            message_of(() -> resume(fit; seed = 21))
        )
        @test occursin("nsave must be", message_of(() -> resume(fit; seed = 1, nsave = 0)))
        @test occursin(
            "keep_burnin", message_of(
                () -> resume(
                    fit; seed = 1,
                    keep_burnin = 1
                )
            )
        )
        @test occursin(
            "supply at most one of seed and rng",
            message_of(() -> resume(fit; seed = 1, rng = StableRNG(1)))
        )
        # A record older than fit format 5 has no final state.
        document = BART._fit_document(fit)
        old = deepcopy(document)
        old["version"] = 4
        BART._strip_added_fields!(old["fit"], 4)
        previous = BART._fit_from_document(old)
        @test previous.final_state === nothing
        @test previous == BART._without_final_state(fit)
        @test occursin(
            "older than fit format 5",
            message_of(() -> resume(previous; seed = 1))
        )
        # A damaged final state is rejected.
        damaged = deepcopy(document)
        states = damaged["fit"]["fields"]["final_state"]["items"]
        push!(states, deepcopy(states[1]))
        damaged["fit"]["fields"]["final_state"]["dims"] = [2]
        @test occursin(
            "final chain states",
            message_of(() -> BART._fit_from_document(damaged))
        )
        negative = deepcopy(document)
        negative["fit"]["fields"]["final_state"]["items"][1]["fields"]["sigma2"]["v"] = -1.0
        @test occursin(
            "final noise variance",
            message_of(() -> resume(BART._fit_from_document(negative); seed = 1))
        )
        # Other fit types do not record their final state.
        basis = bart_basis(X, y, ones(n, 1); ntrees = 3, nburn = 2, nsave = 2, seed = 1)
        @test_throws BART.NotImplementedError resume(basis; seed = 1)
        @test occursin("BasisFit", message_of(() -> resume(basis; seed = 1)))
        fixed_depth = bart_fixed_depth(X, y; ntrees = 3, nburn = 2, nsave = 2, seed = 1)
        @test_throws BART.NotImplementedError resume(fixed_depth; seed = 1)
        @test occursin("continues the chains of a fit", message_of(() -> resume(1.0)))
        # An accelerated failure-time fit, and its inner fit, whose chains also
        # impute the censored responses.
        times = 1.0 .+ rand(StableRNG(5), n)
        aft = bart_aft(times, Int.(1:n .> 6), X; ntrees = 3, nburn = 2, nsave = 2, seed = 1)
        @test_throws BART.NotImplementedError resume(aft; seed = 2)
        @test aft.fit.final_state === nothing
        @test occursin("bart_aft", message_of(() -> resume(aft.fit; seed = 2)))
        # `realized_model` is internal to resume.
        @test occursin(
            "internal to resume",
            message_of(() -> BARTSampler(X, y; realized_model = fit.model))
        )
        @test_throws ArgumentError bart(X, y; realized_model = fit.model, nsave = 1)
    end
end
