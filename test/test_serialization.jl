# M5: the on-disk format of a fit (src/serialization.jl and the JSON
# extension). A round trip must give an equal fit whose predictions are
# bit-identical, in both codecs, for every retention policy, both float
# types, several chains and a table fit with a preprocessing map. A record
# of another version, or one whose contents do not match its fingerprints,
# must be rejected.

@testset "Serialization" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

    rng = StableRNG(11)
    n = 30
    x = rand(rng, n)
    g = rand(rng, ["a", "b", "c"], n)
    w = Union{Missing, Float64}[rand(rng) < 0.2 ? missing : rand(rng) for _ in 1:n]
    y = sin.(3 .* x) .+ (g .== "b")
    table = (x = x, g = g, w = w)
    X = hcat(x, rand(rng, n))
    probes = X[1:4, :]
    fits = [
        "matrix, trees" => bart(X, y; ntrees = 6, nburn = 10, nsave = 8, seed = 1),
        "two chains, all retained" => bart(
            X, y; ntrees = 6, nburn = 10, nsave = 8,
            nchains = 2, seed = 2, retain = (:trees, :fitted, :probes), probes = probes
        ),
        "summary only" => bart(
            X, y; ntrees = 4, nburn = 5, nsave = 5, seed = 3,
            retain = :summary
        ),
        "Float32, quantile grid" => bart(
            X, y; ntrees = 4, nburn = 5, nsave = 5, seed = 4,
            float_type = Float32, cutpoints = QuantileGrid(5)
        ),
        "table with preprocessing" => bart(
            table, y; missing_values = :indicator,
            unseen_levels = :other, ntrees = 6, nburn = 10, nsave = 8, seed = 5
        ),
    ]

    # Field by field with `isequal`, so that NaN fields (a probit model's
    # `sigest`) compare equal, and the compact forests by their arrays.
    function same_fit(a, b)
        typeof(a) == typeof(b) || return false
        # Distinct local names: a closure shares the test's own `x` and `y`.
        for name in fieldnames(typeof(a))
            left, right = getfield(a, name), getfield(b, name)
            if name === :forests
                (left === nothing) == (right === nothing) || return false
                left === nothing && continue
                length(left) == length(right) || return false
                all(BART._same_forest(u, v) for (u, v) in zip(left, right)) || return false
            elseif name === :data
                for field in fieldnames(typeof(left))
                    isequal(getfield(left, field), getfield(right, field)) || return false
                end
            else
                isequal(left, right) || return false
            end
        end
        return true
    end

    function roundtrip(fit, format)
        io = IOBuffer()
        save_fit(io, fit; format = format)
        bytes = take!(io)
        return load_fit(IOBuffer(bytes)), bytes
    end

    @testset "round trip: $name, $format" for (name, fit) in fits, format in (:binary, :json)
        loaded, bytes = roundtrip(fit, format)
        @test loaded == fit
        @test same_fit(loaded, fit)
        @test typeof(loaded) == typeof(fit)
        @test loaded.data.preprocessing == fit.data.preprocessing
        @test loaded.data.cutpoints == fit.data.cutpoints
        @test loaded.data.lower_endpoint_cutpoints == fit.data.lower_endpoint_cutpoints
        @test loaded.model_fingerprint == model_fingerprint(loaded.model)
        @test loaded.transition.seed == fit.transition.seed
        # Bit-identical floats.
        @test reinterpret(UInt8, vec(loaded.sigma)) == reinterpret(UInt8, vec(fit.sigma))
        @test isequal(loaded.fitted_sd, fit.fitted_sd)
        if :trees in fit.retain
            newX = name == "table with preprocessing" ?
                (x = [0.1, 0.9, 0.5], g = ["a", "zz", "c"], w = [missing, 0.3, 0.6]) :
                X[1:5, :] .+ 0.01
            @test predict(loaded, newX; draws = true) == predict(fit, newX; draws = true)
            @test credible_interval(loaded, newX) == credible_interval(fit, newX)
            @test posterior_predictive(loaded, newX; rng = StableRNG(1)) ==
                posterior_predictive(fit, newX; rng = StableRNG(1))
            first_variable = fit.data.preprocessing.variables[1].name
            @test partial_dependence(loaded, first_variable; grid = [0.5]).draws ==
                partial_dependence(fit, first_variable; grid = [0.5]).draws
        end
        @test variable_inclusion(loaded).counts == variable_inclusion(fit).counts
        # Writing is deterministic.
        @test roundtrip(fit, format)[2] == bytes
        # A second round trip changes nothing.
        @test roundtrip(loaded, format)[2] == bytes
    end

    @testset "files and format detection" begin
        fit = last(fits[1])
        mktempdir() do dir
            binary = joinpath(dir, "fit.bart")
            text = joinpath(dir, "fit.json")
            @test save_fit(binary, fit) == binary
            save_fit(text, fit; format = :json)
            @test read(binary)[1:8] == BART._BINARY_MAGIC
            @test startswith(read(text, String), "{")
            @test load_fit(binary) == fit
            @test load_fit(text) == fit
            document = JSON.parse(read(text, String))
            @test document["format"] == "BayesianAdditiveRegressionTrees.jl fit"
            @test document["version"] == BART._FIT_FORMAT_VERSION
        end
    end

    @testset "floats survive the JSON codec bit for bit" begin
        for x in (
                0.1, -0.0, 5.0e-324, prevfloat(1.0), 1.0e308, Inf, -Inf, NaN,
                reinterpret(Float64, 0x7ff8000000000123), 0.1f0, nextfloat(0.0f0),
                reinterpret(Float32, 0x7fc00123),
            )
            s = BART._json_float_string(x)
            y = BART._parse_float(typeof(x), s)
            @test reinterpret(Unsigned, y) == reinterpret(Unsigned, x)
        end
    end

    @testset "versions and damaged records" begin
        fit = last(fits[1])
        document = BART._fit_document(fit)
        @test BART._fit_from_document(document) == fit
        future = deepcopy(document)
        future["version"] = BART._FIT_FORMAT_VERSION + 1
        next = "unsupported fit format version $(BART._FIT_FORMAT_VERSION + 1)"
        @test occursin(
            next,
            message_of(() -> BART._fit_from_document(future))
        )
        # The version check also runs through both codecs.
        io = IOBuffer()
        write(io, BART._BINARY_MAGIC)
        BART._write_binary(io, future)
        @test occursin(
            next,
            message_of(() -> load_fit(seekstart(io)))
        )
        text = IOBuffer()
        BART._write_json_document(text, future)
        @test occursin(
            next,
            message_of(() -> load_fit(seekstart(text)))
        )
        # Version 1 (before M10) had no `ngfr` in the transition; such a record
        # is read as a run without warm-start sweeps, through both codecs.
        old = deepcopy(document)
        old["version"] = 1
        delete!(old["fit"]["fields"]["transition"]["fields"], "ngfr")
        BART._strip_added_fields!(old["fit"], 3)
        # A record older than version 5 has no final chain states (gap 12).
        unresumable = BART._without_final_state(fit)
        @test BART._fit_from_document(deepcopy(old)) == unresumable
        io1 = IOBuffer()
        write(io1, BART._BINARY_MAGIC)
        BART._write_binary(io1, old)
        @test load_fit(seekstart(io1)) == unresumable
        text1 = IOBuffer()
        BART._write_json_document(text1, old)
        @test load_fit(seekstart(text1)) == unresumable
        # A version 1 record that already has the field is damaged.
        bad = deepcopy(document)
        bad["version"] = 1
        @test occursin(
            "version 1 record has an ngfr field",
            message_of(() -> BART._fit_from_document(bad))
        )
        # Versions 1 to 3 have none of the fields added in version 4; a record
        # of such a version that holds one is damaged, and a version 4 record
        # without one is damaged too.
        for version in (1, 2, 3)
            older = deepcopy(document)
            older["version"] = version
            version == 1 && delete!(older["fit"]["fields"]["transition"]["fields"], "ngfr")
            @test occursin(
                "older than version 4 has the field",
                message_of(() -> BART._fit_from_document(deepcopy(older)))
            )
            BART._strip_added_fields!(older["fit"], 3)
            @test BART._fit_from_document(older) == unresumable
        end
        # Version 4 has none of the fields added in version 5 (gap 12).
        older = deepcopy(document)
        older["version"] = 4
        @test occursin(
            "older than version 5 has the field",
            message_of(() -> BART._fit_from_document(deepcopy(older)))
        )
        BART._strip_added_fields!(older["fit"], 4)
        @test !haskey(older["fit"]["fields"], "final_state")
        @test haskey(older["fit"]["fields"], "leaf_variance")
        @test BART._fit_from_document(older) == unresumable
        missing_field = deepcopy(document)
        delete!(missing_field["fit"]["fields"]["transition"]["fields"], "initial_trees_sha256")
        @test occursin(
            "corrupt fit record",
            message_of(() -> BART._fit_from_document(missing_field))
        )
        # A version 2 record without `ngfr` is damaged too.
        missing_field = deepcopy(document)
        delete!(missing_field["fit"]["fields"]["transition"]["fields"], "ngfr")
        @test occursin(
            "corrupt fit record",
            message_of(() -> BART._fit_from_document(missing_field))
        )
        other = deepcopy(document)
        other["format"] = "something else"
        @test occursin(
            "not a BayesianAdditiveRegressionTrees fit record",
            message_of(() -> BART._fit_from_document(other))
        )
        # An edited value no longer matches the fingerprint.
        edited = deepcopy(document)
        edited["fit"]["fields"]["model"]["fields"]["k"]["v"] = 3.0
        @test occursin(
            "does not match its fingerprint",
            message_of(() -> BART._fit_from_document(edited))
        )
        # An edited cutpoint no longer matches its digest.
        edited = deepcopy(document)
        cut = edited["fit"]["fields"]["data"]["fields"]["cutpoints"]["items"][1]
        cut["data"][1] += 0.001
        @test occursin(
            "cutpoints do not match their recorded digest",
            message_of(() -> BART._fit_from_document(edited))
        )
        # Truncated and foreign data.
        bytes = take!(
            let io = IOBuffer()
                save_fit(io, fit)
                io
            end
        )
        @test occursin(
            "corrupt fit record", message_of(
                () ->
                load_fit(IOBuffer(bytes[1:(end - 10)]))
            )
        )
        @test occursin(
            "trailing bytes", message_of(
                () ->
                load_fit(IOBuffer(vcat(bytes, UInt8[0])))
            )
        )
        @test occursin(
            "neither the binary marker nor", message_of(
                () ->
                load_fit(IOBuffer("hello"))
            )
        )
        @test occursin(
            "format must be one of", message_of(
                () ->
                save_fit(IOBuffer(), fit; format = :xml)
            )
        )
    end

    @testset "a probit fit (sampler-core strand)" begin
        binary = Float64.((x .> 0.5) .| (g .== "b"))
        probit = bart(
            (x = x, g = g), binary; outcome = ProbitOutcome(), ntrees = 6,
            nburn = 10, nsave = 8, nchains = 2, seed = 6
        )
        newX = (x = [0.2, 0.7], g = ["a", "b"])
        for format in (:binary, :json)
            loaded, _ = roundtrip(probit, format)
            @test same_fit(loaded, probit)
            @test predict(loaded, newX; draws = true) == predict(probit, newX; draws = true)
            @test partial_dependence(loaded, :g).draws == partial_dependence(probit, :g).draws
        end
    end

    @testset "a record written before M10 (format version 1)" begin
        # test/fixtures/fit-format-v1/small.bart was written by the package at
        # commit fb4b14e (before the `ngfr` field) with
        # bart(X, y; ntrees = 5, nburn = 10, nsave = 5, seed = 20261128,
        # sigest = 0.5) on the data below. It loads as a run without warm-start
        # sweeps, keeps its fingerprints, and equals the same fit made now (no
        # draw moved). `sigest` is supplied because the least-squares default
        # goes through LAPACK, whose last bits differ between platforms.
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        y = sin.(3 .* vec(X))
        old = load_fit(joinpath(_TESTDIR, "fixtures", "fit-format-v1", "small.bart"))
        @test old.transition.ngfr == 0
        @test old.transition_fingerprint ==
            "123420183177b5b17fdbd74a8925d36e092f3b60b77b064e9921f5c24a995b3a"
        @test old.model_fingerprint ==
            "64c77b27d48dcebaedd23dbff645aebb2576918c933d6d0ad92f65489bdd116e"
        @test old.final_state === nothing
        @test old == BART._without_final_state(
            bart(
                X, y; ntrees = 5, nburn = 10, nsave = 5,
                seed = 20261128, sigest = 0.5
            )
        )
        @test predict(old, [0.5;;]) == [0.9374356494726812]
    end

    @testset "records written before the superset gaps (format version 3)" begin
        # test/fixtures/fit-format-v3/ was written by the package at commit
        # d02c4a8 (before the fields of version 4) with the calls below. Each
        # record loads with those fields empty, keeps its fingerprints and
        # equals the same fit made now (no draw moved).
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        y = sin.(3 .* vec(X))
        dir = joinpath(_TESTDIR, "fixtures", "fit-format-v3")
        old = load_fit(joinpath(dir, "small.bart"))
        @test old.transition.initial_trees_sha256 === nothing
        @test old.transition.initialization === :root_only
        @test old.model_fingerprint ==
            "64c77b27d48dcebaedd23dbff645aebb2576918c933d6d0ad92f65489bdd116e"
        @test old.transition_fingerprint ==
            "51acf14eba1865ed7889f7008a0f1691ef69cb6053e572de40279967b87b2637"
        @test old == BART._without_final_state(
            bart(
                X, y; ntrees = 5, nburn = 10, nsave = 5,
                seed = 20261130, sigest = 0.5
            )
        )
        @test predict(old, [0.5;;]) == [0.853003594052753]
        Y = hcat(sin.(3 .* vec(X)), cos.(3 .* vec(X)))
        # The multivariate record gives `offset`, `sigma_scale` and `sigma_init`
        # explicitly: their defaults are means and variances of the response,
        # whose SIMD-blocked sums differ in the last bits between arm64 and
        # x86-64, so the refit would not be bit-identical across platforms.
        mv = load_fit(joinpath(dir, "multivariate.bart"))
        @test mv.missing === nothing
        @test predict(mv, [0.5;;]) == [0.8390478143218445 0.38759579694373447]
        @test predict(mv, X) == predict(
            bart_multivariate(
                X, Y; ntrees = 4, nburn = 5,
                nsave = 4, seed = 20261130, offset = [0.0, 0.0], sigma_scale = [0.5, 0.5],
                sigma_init = [0.5, 0.5]
            ), X
        )
    end
end
