# The four branches merged into fit format 6 (backlog gaps 4, 9, 21/30 and
# 22) with each other: one fit format 6 and its upgrade from every older
# version, transition format 6 with the `+row-block-1` suffix, `resume` on a
# parent made with the new options, `bart_composite` with the options it does
# not implement, `predict_gp` on fits with a row block, and the shared verbs
# on `CompositeFit` and `StochTreeFit`.

using JSON: JSON
using SHA: sha256
using MCMCChains: Chains
using Random: Xoshiro
isdefined(Main, :row_threads_problem) || include(joinpath(_TESTDIR, "row_threads_support.jl"))

const FORMAT6_THREADS_SCRIPT = """
using BayesianAdditiveRegressionTrees, SHA
include(ARGS[1])
X, y = row_threads_problem()
fit = bart(X, y; ntrees = 8, nburn = 6, nsave = 8, nchains = 2, seed = 61, ngfr = 2,
    num_features_subsample = 2, nosplit_penalty = 3.0, row_block = 64,
    retain = (:trees, :fitted))
io = IOBuffer()
row_threads_write_fit!(io, fit)
print(Threads.nthreads(), " ", bytes2hex(sha256(take!(io))))
"""

@testset "Fit format 6: the four branches together" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end
    transition_format(t) = JSON.parse(BART._canonical_string(t))["format"]

    X = hcat(collect(0.0:0.05:1.95), repeat([0.0, 1.0], 20))
    n = size(X, 1)
    y = X[:, 1] .+ X[:, 2] .+ 0.05 .* sin.(7 .* (1:n))
    z = repeat([0.0, 1.0], 20)
    groups = repeat(["a", "b"], 20)
    run = (nburn = 6, nsave = 10, nchains = 2)

    @testset "one list of version-6 fields" begin
        added = Dict(t => Set(first.(l)) for (t, l) in BART._FIELDS_ADDED_V6)
        @test Set(keys(added)) == Set(["TransitionConfig", "BCFFit"])
        @test added["TransitionConfig"] == Set(["nosplit_penalty", "row_block"])
        @test added["BCFFit"] == Set(
            [
                "nosplit_penalty_mu", "nosplit_penalty_tau",
                "adaptive_coding", "b0", "b1", "arm_variances", "sigma1",
            ]
        )
        # Version 7 (gap 10, subset split rules in particle Gibbs) follows.
        @test BART._FIT_FORMAT_VERSION == 16
        @test BART._FIT_FORMAT_VERSIONS_READ == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
        for (type, list) in BART._FIELDS_ADDED_V6
            T = getfield(BART, Symbol(type))
            @test all(name -> Symbol(first(name)) in fieldnames(T), list)
            for older in (BART._FIELDS_ADDED_V4, BART._FIELDS_ADDED_V5)
                previous = Set(first.(get(older, type, Pair{String, Function}[])))
                @test isempty(intersect(previous, Set(first.(list))))
            end
        end
        # Gap 4 adds a type, not a field.
        @test !haskey(BART._FIELDS_ADDED_V6, "CompositeFit")
    end

    # A fit of each type with the new options set; each round-trips, and the
    # same record labelled with an older version is damaged.
    parent = bart(
        X, y; ntrees = 4, seed = 1, ngfr = 2, num_features_subsample = 1,
        nosplit_penalty = 2.0, row_block = 8, run...
    )
    fits = (
        everything = parent,
        resumed = resume(parent; nsave = 5, seed = 2),
        bcf = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, seed = 3,
            ngfr = 2, nosplit_penalty_mu = 2.0, nosplit_penalty_tau = 0.5,
            adaptive_coding = true, arm_variances = true, run...
        ),
        composite = bart_composite(
            X, y; groups = groups, ntrees = 3, ntrees_variance = 2,
            seed = 4, run...
        ),
    )

    @testset "a format-6 record round-trips; an older label is damaged: $name" for
        name in keys(fits)
        fit = fits[name]
        document = BART._fit_document(fit)
        @test document["version"] == BART._FIT_FORMAT_VERSION
        loaded = BART._fit_from_document(deepcopy(document))
        @test isequal(BART._fit_document(loaded)["fit"], document["fit"])
        path = tempname() * ".bartfit"
        save_fit(path, fit)
        @test isequal(BART._fit_document(load_fit(path))["fit"], document["fit"])
        rm(path; force = true)
        # Labelled 5, the first check to fail is that of version 6 (for the
        # composite with groups, its field of version 16, checked first); an
        # older label may fail first on a field of version 4 or 5.
        for version in (3, 4, 5)
            older = deepcopy(document)
            older["version"] = version
            message = message_of(() -> BART._fit_from_document(older))
            @test occursin("corrupt fit record", message)
            version == 5 &&
                @test occursin(fit isa CompositeFit ? "version 16" : "version 6", message)
        end
    end

    @testset "a version-5 record holding a CompositeFit is damaged" begin
        document = BART._fit_document(fits.composite)
        older = deepcopy(document)
        older["version"] = 5
        BART._strip_added_fields!(older["fit"], 5)
        @test occursin(
            "holds a CompositeFit, added in version 6",
            message_of(() -> BART._fit_from_document(older))
        )
    end

    # The same types without the options: a record of versions 1 to 5 loads
    # with every version-6 field empty and its recorded fingerprints.
    plain = (
        bart = bart(X, y; ntrees = 4, seed = 1, run...),
        warm = bart(X, y; ntrees = 4, seed = 1, ngfr = 2, run...),
        bcf = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, seed = 3,
            run...
        ),
    )
    @testset "versions 1 to 5 load with the version-6 fields empty: $name" for
        name in keys(plain)
        fit = plain[name]
        document = BART._fit_document(fit)
        versions = fit isa BARTFit ? (name === :warm ? (2, 3, 4, 5) : (1, 2, 3, 4, 5)) :
            (3, 4, 5)
        for version in versions
            older = deepcopy(document)
            older["version"] = version
            version == 1 &&
                delete!(older["fit"]["fields"]["transition"]["fields"], "ngfr")
            BART._strip_added_fields!(older["fit"], version)
            previous = BART._fit_from_document(older)
            expected = fit isa BARTFit && version < 5 ? BART._without_final_state(fit) : fit
            @test isequal(
                BART._fit_document(previous)["fit"],
                BART._fit_document(expected)["fit"]
            )
            if previous isa BARTFit
                @test previous.transition.nosplit_penalty == 1.0
                @test previous.transition.row_block === nothing
                @test transition_fingerprint(previous.transition) ==
                    fit.transition_fingerprint
            else
                @test previous.nosplit_penalty_mu == previous.nosplit_penalty_tau == 1.0
                @test !previous.adaptive_coding && !previous.arm_variances
                @test previous.b0 === previous.b1 === previous.sigma1 === nothing
            end
        end
    end

    @testset "the stored records of versions 1 and 3" begin
        for (dir, digest) in (
                (
                    "fit-format-v1",
                    "123420183177b5b17fdbd74a8925d36e092f3b60b77b064e9921f5c24a995b3a",
                ),
                (
                    "fit-format-v3",
                    "51acf14eba1865ed7889f7008a0f1691ef69cb6053e572de40279967b87b2637",
                ),
            )
            old = load_fit(joinpath(_TESTDIR, "fixtures", dir, "small.bart"))
            @test old.transition.nosplit_penalty == 1.0
            @test old.transition.row_block === nothing
            @test old.transition_fingerprint == digest
            @test transition_fingerprint(old.transition) == digest
            @test old.model_fingerprint ==
                "64c77b27d48dcebaedd23dbff645aebb2576918c933d6d0ad92f65489bdd116e"
        end
    end

    @testset "transition formats: one canonical string per configuration" begin
        f = (; kw...) -> transition_format(
            TransitionConfig(;
                seed = 1,
                initial_sigma2 = 1.0, kw...
            )
        )
        @test f() == "bart-transition/1"
        @test f(; ngfr = 2) == "bart-transition/2"
        @test f(; ngfr = 2, num_features_subsample = 1) == "bart-transition/5"
        @test f(; ngfr = 2, num_features_subsample = 1, nosplit_penalty = 1.0) ==
            "bart-transition/5"
        @test f(; ngfr = 2, nosplit_penalty = 2.0) == "bart-transition/6"
        @test f(; ngfr = 2, num_features_subsample = 1, nosplit_penalty = 2.0) ==
            "bart-transition/6"
        @test f(; row_block = 8) == "bart-transition/1+row-block-1"
        @test f(;
            ngfr = 2, num_features_subsample = 1, nosplit_penalty = 2.0,
            row_block = 8
        ) == "bart-transition/6+row-block-1"
        @test f(;
            initialization = :resumed, parent_transition_sha256 = "c"^64,
            initial_state_sha256 = "d"^64, row_block = 8
        ) == "bart-transition/4+row-block-1"
        @test f(;
            initialization = :supplied_ensemble, initial_trees_sha256 = "b"^64,
            row_block = 8
        ) == "bart-transition/3+row-block-1"
        # The configurations that cannot occur are refused.
        @test_throws ArgumentError TransitionConfig(;
            seed = 1, initial_sigma2 = 1.0,
            nosplit_penalty = 2.0
        )
        @test_throws ArgumentError TransitionConfig(;
            seed = 1, initial_sigma2 = 1.0,
            initialization = :resumed, parent_transition_sha256 = "c"^64,
            initial_state_sha256 = "d"^64, ngfr = 2, nosplit_penalty = 2.0
        )
        # The fits record what they ran.
        @test transition_format(fits.everything.transition) == "bart-transition/6+row-block-1"
        @test transition_format(fits.resumed.transition) == "bart-transition/4+row-block-1"
    end

    @testset "resume with a row block and a multiplier" begin
        child = fits.resumed
        @test child.transition.row_block == 8
        @test child.transition.nosplit_penalty == 1.0
        @test child.transition.ngfr == 0
        @test child.transition.parent_transition_sha256 == parent.transition_fingerprint
        @test child == resume(parent; nsave = 5, seed = 2)
        for (key, value) in ((:nosplit_penalty, 2.0), (:row_block, 16), (:ngfr, 1))
            message = message_of(() -> resume(parent; nsave = 5, seed = 2, key => value))
            @test occursin(String(key), message)
        end
        # A parent loaded from disk resumes the same way.
        path = tempname() * ".bartfit"
        save_fit(path, parent)
        @test resume(load_fit(path); nsave = 5, seed = 2) == child
        rm(path; force = true)
    end

    @testset "row_block with ngfr, a subsample and a multiplier" begin
        Xr, yr = row_threads_problem()
        common = (
            ntrees = 8, nburn = 6, nsave = 8, nchains = 2, seed = 61, ngfr = 2,
            num_features_subsample = 2, nosplit_penalty = 3.0, retain = (:trees, :fitted),
        )
        # A block of at least n rows is the serial sweep, warm start included.
        serial = bart(Xr, yr; common...)
        whole = bart(Xr, yr; common..., row_block = length(yr))
        @test whole.sigma == serial.sigma
        @test whole.fitted_draws == serial.fitted_draws
        @test whole.transition_fingerprint != serial.transition_fingerprint
        # The same draws for 1, 2 and 4 threads.
        support = joinpath(_TESTDIR, "row_threads_support.jl")
        project = Base.active_project()
        outputs = [
            read(`$(Base.julia_cmd()) --project=$project --threads=$threads
            --startup-file=no -e $FORMAT6_THREADS_SCRIPT $support`, String)
                for threads in (1, 2, 4)
        ]
        @test [parse(Int, first(split(o))) for o in outputs] == [1, 2, 4]
        digests = [last(split(o)) for o in outputs]
        @test digests[1] == digests[2] == digests[3]
        blocked = bart(Xr, yr; common..., row_block = 64)
        io = IOBuffer()
        row_threads_write_fit!(io, blocked)
        @test bytes2hex(sha256(take!(io))) == digests[1]
    end

    @testset "predict_gp on fits with a row block" begin
        Xr, yr = row_threads_problem(300)
        common = (ntrees = 6, nburn = 5, nsave = 6, seed = 71)
        Xnew = Xr[1:4, :] .+ 2.0
        serial = bart(Xr, yr; common...)
        whole = bart(Xr, yr; common..., row_block = length(yr))
        blocked = bart(Xr, yr; common..., row_block = 32)
        @test predict_gp(whole, Xr, Xnew; rng = Xoshiro(5)) ==
            predict_gp(serial, Xr, Xnew; rng = Xoshiro(5))
        gp = predict_gp(blocked, Xr, Xnew; rng = Xoshiro(5))
        @test all(isfinite, gp)
        @test gp == predict_gp(blocked, Xr, Xnew; rng = Xoshiro(5))
        path = tempname() * ".bartfit"
        save_fit(path, blocked)
        @test predict_gp(load_fit(path), Xr, Xnew; rng = Xoshiro(5)) == gp
        rm(path; force = true)
    end

    @testset "bart_composite refuses the options it does not implement" begin
        composite = (; kw...) -> bart_composite(
            X, y; ntrees = 3, seed = 1, nburn = 1,
            nsave = 1, kw...
        )
        for (key, value) in ((:row_block, 16), (:nosplit_penalty, 2.0))
            err = try
                composite(; ngfr = 1, key => value)
                nothing
            catch e
                e
            end
            @test err isa BART.NotImplementedError
            @test err.option == String(key)
        end
        for (key, value) in ((:adaptive_coding, true), (:arm_variances, true))
            @test_throws ArgumentError composite(; key => value)
            @test occursin(String(key), message_of(() -> composite(; key => value)))
        end
        # bcf takes no row block.
        @test occursin(
            "row_block", message_of(
                () -> bcf(
                    X, z, y; propensity = nothing,
                    ntrees_mu = 2, ntrees_tau = 2, seed = 1, nburn = 1, nsave = 1, row_block = 8
                )
            )
        )
    end

    @testset "shared verbs on a CompositeFit" begin
        fit = fits.composite
        @test size(partial_dependence(fit, 1; ngrid = 3).mean) == (3,)
        diagnostics = convergence_diagnostics(fit)
        @test diagnostics.parameters == first.(BART._scalar_functionals(fit))
        @test occursin("CompositeFit", message_of(() -> varcount(fit)))
        @test occursin("CompositeFit", message_of(() -> acceptance_rates(fit)))
        @test occursin("CompositeFit", message_of(() -> variable_inclusion(fit)))
        @test occursin("CompositeFit", message_of(() -> resume(fit; nsave = 1)))
    end

    @testset "shared verbs refuse a StochTreeFit by name" begin
        dir = joinpath(_TESTDIR, "fixtures", "stochtree-0.4.5-import")
        for case in ("bart_gaussian", "bcf_continuous")
            fit = load_stochtree(joinpath(dir, "$case.model.json"))
            for (verb, call) in (
                    ("partial_dependence", () -> partial_dependence(fit, 1)),
                    ("convergence_diagnostics", () -> convergence_diagnostics(fit)),
                    ("Chains", () -> Chains(fit)),
                    ("varcount", () -> varcount(fit)),
                    ("variable_inclusion", () -> variable_inclusion(fit)),
                    ("acceptance_rates", () -> acceptance_rates(fit)),
                )
                err = try
                    call()
                    nothing
                catch e
                    e
                end
                @test err isa ArgumentError
                @test occursin("$verb is not defined for a StochTreeFit", sprint(showerror, err))
            end
            @test_throws ArgumentError save_fit(tempname(), fit)
            @test_throws ArgumentError resume(fit; nsave = 1)
        end
    end
end
