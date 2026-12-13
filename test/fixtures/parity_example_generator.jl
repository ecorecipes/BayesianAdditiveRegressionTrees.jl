# Generator for the SYNTHETIC parity fixture set in test/fixtures/parity-example/.
#
# Nothing here comes from a BART engine or says anything about one. The
# "transition" below is a toy invented to exercise the fixture format: every
# kind of fixture, both array encodings, all three tolerance classes and the
# awkward floating-point values. Real fixture sets are produced by the
# reference engines at milestone M4 and are stored outside the git tree.
#
# The functions are also the consumer side of the example: the test suite
# includes this file, replays the toy from the stored fixtures and compares.
#
# To regenerate (from the repository root, in an environment that has JSON,
# for example the test environment through TestEnv.jl):
#
#     julia test/fixtures/parity_example_generator.jl test/fixtures/parity-example
#
# Output is deterministic: no clock, no random-number generator. The test
# suite regenerates the set into a temporary directory and requires the bytes
# to equal the checked-in files, so edit this script, not the files, and
# regenerate after any edit (the manifest records this script's SHA-256).

module ParityExampleToy

    isdefined(Main, :ParitySupport) || Base.include(Main, joinpath(@__DIR__, "..", "parity_support.jl"))
    using Main.ParitySupport: ParitySupport, State, Forest, Tree, Tape, object, to_json,
        encode_value, encode_blob, encode_state, encode_tape, encode_named, value_sha256, is_leaf,
        n_nodes
    using SHA

    const SCRIPT = "test/fixtures/parity_example_generator.jl"
    const GENERATED_AT = "2026-11-27T00:00:00Z"

    # ---- toy kernels ------------------------------------------------------------

    # Left-to-right sum: only additions, so identical bits are expected anywhere.
    function toy_sequential_sum(x::AbstractVector{Float64})
        total = 0.0
        for value in x
            total += value
        end
        return total
    end

    # One transcendental call: the class a real kernel of this shape declares is
    # "at most 1 ULP". The fixture's expected value is the correctly rounded one,
    # computed in extended precision, so that it does not depend on the machine;
    # the function under test is the ordinary double-precision logarithm.
    toy_log(x::Float64) = log(x)
    toy_log_correctly_rounded(x::Float64) = Float64(log(big(x)))

    # ---- toy transition ---------------------------------------------------------

    # One "sweep". For every leaf in node order, take a standard normal z, add
    # sqrt(sigma2) * z to the leaf and subtract it from the residuals of the
    # observations in that leaf. Then take a uniform u; if u < 0.5 the variance
    # is multiplied by 0.5 + u. Returns the new state, the number of draws used,
    # and the discrete and continuous by-products a step fixture records.
    function toy_sweep(state::State, tape::Tape, position::Int)
        forest = state.forests["toy"]
        tree = only(forest.trees)
        leaf_value = copy(tree.leaf_value)
        residuals = copy(state.residuals)
        leaf_of_observation = state.payload["leaf_of_observation"]
        sigma = sqrt(state.noise)
        function draw(kind)
            position += 1
            tape.vocabulary[tape.kind[position] + 1] == kind || error(
                "toy sweep wanted a $kind draw at position $position, the tape has " *
                    tape.vocabulary[tape.kind[position] + 1]
            )
            return tape.value[position]
        end
        for node in 0:(n_nodes(tree) - 1)
            is_leaf(tree, node) || continue
            delta = sigma * draw("standard_normal")
            leaf_value[1, node + 1] += delta
            for i in eachindex(residuals)
                leaf_of_observation[i] == node && (residuals[i] -= delta)
            end
        end
        u = draw("uniform")
        accepted = u < 0.5
        sigma2 = accepted ? state.noise * (0.5 + u) : state.noise
        new_tree = Tree(
            tree.parent, tree.left, tree.right, tree.split_feature, tree.split_value,
            leaf_value, tree.payload
        )
        new_state = State(
            Dict(
                "toy" => Forest(
                    forest.rule, forest.leaf_dimension, [new_tree],
                    forest.payload
                )
            ), residuals, state.residual_convention, state.noise_parameter,
            sigma2, state.payload
        )
        return (;
            state = new_state, position, accepted,
            residual_sum = toy_sequential_sum(residuals),
        )
    end

    function initial_state()
        tree = Tree(
            Int64[-1, 0, 0], Int64[1, -1, -1], Int64[2, -1, -1], Int64[0, -1, -1],
            [0.5, 0.0, 0.0], [0.0 -0.125 0.375], Dict{String, Any}()
        )
        return State(
            Dict("toy" => Forest("le_left", 1, [tree], Dict{String, Any}())),
            [0.1, -0.2, 0.3, 0.7], "toy residual: nothing is being modelled", "sigma2", 0.25,
            Dict{String, Any}("leaf_of_observation" => Int64[1, 1, 2, 2])
        )
    end

    # Hand-written numbers, not draws from any generator.
    function example_tape(n_sweeps::Int)
        normals = [0.25, -1.5, 0.75, 2.0, -0.3125, 1.1]
        uniforms = [0.3, 0.8, 0.45]
        value = Float64[]
        kind = Int64[]
        for sweep in 1:n_sweeps
            append!(value, (normals[2sweep - 1], normals[2sweep], uniforms[sweep]))
            append!(kind, (0, 0, 1))
        end
        return Tape(["standard_normal", "uniform"], kind, value, Dict{String, Any}())
    end

    # ---- writing the set ----------------------------------------------------------

    function _kernel_sum(root)
        awkward = [-0.0, 5.0e-324, -5.0e-324, 2.2250738585072014e-308, 0.1, 0.2, 0.3]
        blob_input = [1.0e16, 1.0, -1.0e16, 3.0]
        case(name, note, x, encoded) = object(
            "name" => name, "note" => note,
            "inputs" => object("x" => encoded),
            "expected" => object(
                "sum" => encode_value(toy_sequential_sum(x)),
                "n" => encode_value(Int64(length(x)))
            )
        )
        return object(
            "format" => ParitySupport.FORMAT, "kind" => "kernel",
            "id" => "toy-sequential-sum",
            "description" => "SYNTHETIC. Left-to-right sum of a vector; additions only.",
            "function" => "toy_sequential_sum",
            "cases" => Any[
                case("empty", "The empty sum is +0.0.", Float64[], encode_value(Float64[])),
                case(
                    "negative_zero", "A sum that starts at +0.0 cannot return -0.0.", [-0.0],
                    encode_value([-0.0])
                ),
                case(
                    "awkward", "Signed zero, the two smallest subnormals, the smallest normal, " *
                        "and decimals that are not exact in binary.", awkward,
                    encode_value(awkward)
                ),
                case(
                    "blob_input", "The same encoding with the input stored as a raw " *
                        "little-endian blob. Order matters: the result is 3.0, " *
                        "not 4.0.", blob_input,
                    encode_blob(root, "blobs/sum-input.f64le", blob_input)
                ),
            ]
        )
    end

    function _kernel_log()
        inputs = [0.5, 3.0, 10.0, 0.1, 1.0e-300]
        return object(
            "format" => ParitySupport.FORMAT, "kind" => "kernel",
            "id" => "toy-log",
            "description" => "SYNTHETIC. Natural logarithm: one transcendental call, so the " *
                "declared class is at most 1 ULP. Expected values are correctly " *
                "rounded.",
            "function" => "toy_log",
            "cases" => Any[
                object(
                    "name" => "x$(i)",
                    "inputs" => object("x" => encode_value(x)),
                    "expected" => object("log" => encode_value(toy_log_correctly_rounded(x)))
                )
                    for (i, x) in enumerate(inputs)
            ],
            "tolerances" => object("log" => object("class" => "ulp_1"))
        )
    end

    # Not a function of anything: shows how the values JSON cannot hold are
    # stored, including a NaN with a payload and a negative NaN.
    function _kernel_specials()
        specials = [
            Inf, -Inf, reinterpret(Float64, 0x7ff8000000000000),
            reinterpret(Float64, 0xfff8000000000001), reinterpret(Float64, 0x7ff0000000000001),
            -0.0, floatmax(Float64),
        ]
        singles = Float32[1.0f0, -0.0f0, 1.0f-45, Inf32, reinterpret(Float32, 0x7fc00001)]
        return object(
            "format" => ParitySupport.FORMAT, "kind" => "kernel",
            "id" => "toy-special-values",
            "description" => "SYNTHETIC. An identity map over values that need the bit encoding: " *
                "infinities, NaNs with payloads, negative zero, single precision, " *
                "and integers beyond 2^53.",
            "function" => "toy_identity",
            "cases" => Any[
                object(
                    "name" => "specials",
                    "inputs" => object(
                        "x" => encode_value(specials), "single" => encode_value(singles),
                        "big" => object("type" => "i64", "value" => "9007199254740993"),
                        "word" => encode_value(0xfedcba9876543210),
                        "flag" => encode_value(true), "label" => encode_value("grow")
                    ),
                    "expected" => object(
                        "x" => encode_value(specials),
                        "single" => encode_value(singles),
                        "big" => object("type" => "i64", "value" => "9007199254740993"),
                        "word" => encode_value(0xfedcba9876543210),
                        "flag" => encode_value(true), "label" => encode_value("grow")
                    )
                ),
            ],
            "tolerances" => object(
                "x" => object("class" => "exact_bits"),
                "single" => object("class" => "exact_bits")
            )
        )
    end

    function _step()
        state = initial_state()
        tape = example_tape(2)
        steps = Any[]
        position = 0
        for name in ("accepting_sweep", "rejecting_sweep")
            before = position
            result = toy_sweep(state, tape, position)
            used = (before + 1):result.position
            slice = Tape(tape.vocabulary, tape.kind[used], tape.value[used], Dict{String, Any}())
            push!(
                steps, object(
                    "name" => name,
                    "state_before" => encode_state(state),
                    "variates" => encode_tape(slice),
                    "expected" => object(
                        "state_after" => encode_state(result.state),
                        "variates_consumed" => length(used),
                        "decisions" => object("accepted" => encode_value(result.accepted)),
                        "quantities" => object("residual_sum" => encode_value(result.residual_sum))
                    )
                )
            )
            state, position = result.state, result.position
        end
        return object(
            "format" => ParitySupport.FORMAT, "kind" => "step", "id" => "toy-sweep-steps",
            "description" => "SYNTHETIC. Two single sweeps of the toy transition, each from a " *
                "saved state.",
            "transition" => "toy_sweep", "steps" => steps,
            "extensions" => object(
                "toy" => object(
                    "note" => "Shows where engine-specific material goes. A reader must know the " *
                        "key `toy` to load this file."
                )
            )
        )
    end

    function _trajectory()
        n_sweeps = 3
        state = initial_state()
        tape = example_tape(n_sweeps)
        position = 0
        consumed = Int64[]
        accepted = Int64[]
        sigma2 = Float64[]
        leaf_values = Matrix{Float64}(undef, 2, n_sweeps)
        hashes = String[]
        for sweep in 1:n_sweeps
            result = toy_sweep(state, tape, position)
            state, position = result.state, result.position
            push!(consumed, position)
            push!(accepted, result.accepted)
            push!(sigma2, state.noise)
            leaf_values[:, sweep] = only(state.forests["toy"].trees).leaf_value[1, 2:3]
            push!(hashes, value_sha256(state.residuals))
        end
        return object(
            "format" => ParitySupport.FORMAT, "kind" => "trajectory",
            "id" => "toy-sweep-trajectory",
            "description" => "SYNTHETIC. Three free-running sweeps of the toy transition.",
            "transition" => "toy_sweep", "n_sweeps" => n_sweeps,
            "initial_state" => encode_state(initial_state()),
            "variates" => encode_tape(tape),
            "sweeps" => object(
                "variates_consumed" => encode_value(consumed),
                "discrete" => object("accepted" => encode_value(accepted)),
                "continuous" => object(
                    "sigma2" => encode_value(sigma2),
                    "leaf_values" => encode_value(leaf_values)
                ),
                "hashes" => object(
                    "residuals" => object(
                        "definition" => "The residual vector after the sweep.",
                        "gate" => "reference_platform", "sha256" => Any[h for h in hashes]
                    )
                )
            ),
            "checkpoints" => Any[object("after_sweep" => n_sweeps, "state" => encode_state(state))],
            "tolerances" => object(
                "sweeps.sigma2" => object(
                    "class" => "ulp_budget", "budget" => 4,
                    "basis" => "Illustrative only: shows how a free-running budget is declared. " *
                        "The toy needs none."
                ),
                "sweeps.leaf_values" => object("class" => "ulp_1")
            )
        )
    end

    """
        generate(root)

    Write the synthetic set into the directory `root`, replacing what is there.
    """
    function generate(root::AbstractString)
        rm(root; recursive = true, force = true)
        mkpath(root)
        documents = [
            ("kernel/toy-sequential-sum.json", "kernel", _kernel_sum(root)),
            ("kernel/toy-log.json", "kernel", _kernel_log()),
            ("kernel/toy-special-values.json", "kernel", _kernel_specials()),
            ("step/toy-sweep-steps.json", "step", _step()),
            ("trajectory/toy-sweep-trajectory.json", "trajectory", _trajectory()),
        ]
        files = Any[]
        entry(path, role) = begin
            bytes = read(joinpath(root, split(path, '/')...))
            object(
                "path" => path, "role" => role, "bytes" => length(bytes),
                "sha256" => bytes2hex(sha256(bytes))
            )
        end
        for (path, role, document) in documents
            target = joinpath(root, split(path, '/')...)
            mkpath(dirname(target))
            write(target, to_json(document))
            push!(files, entry(path, role))
        end
        push!(files, entry("blobs/sum-input.f64le", "blob"))
        exact = object("class" => "exact_bits")
        manifest = object(
            "format" => ParitySupport.FORMAT, "kind" => "manifest",
            "set_id" => "parity-example", "synthetic" => true,
            "description" => "SYNTHETIC example of the parity fixture format. Produced by a toy " *
                "written for the purpose, not by any BART engine. It supports no " *
                "parity claim.",
            "generated_at" => GENERATED_AT,
            "engine" => object("id" => "synthetic", "version" => "1"),
            "profile" => object("id" => "synthetic-toy"),
            "reference_environment" => object("manifest_sha256" => nothing, "runner" => nothing),
            "generator" => object(
                "script" => SCRIPT,
                "sha256" => bytes2hex(open(sha256, @__FILE__))
            ),
            "platform" => object(
                "os" => "any", "arch" => "any", "libc" => nothing,
                "compiler" => nothing, "fp_contract" => "not_applicable",
                "note" => "The toy's expected values use only + - * sqrt and one correctly " *
                    "rounded logarithm, so they do not depend on the platform. A real " *
                    "set records the reference environment here."
            ),
            "variate_source" => object(
                "kind" => "tape",
                "detail" => "Hand-written numbers; no generator was involved."
            ),
            "fingerprints" => object(
                "model_fingerprint_sha256" => nothing,
                "transition_fingerprint_sha256" => nothing
            ),
            "tolerances" => object(
                "sum" => exact, "residuals" => exact, "noise" => exact,
                "forests.toy.split_value" => exact, "forests.toy.leaf_value" => exact,
                "quantities.residual_sum" => exact
            ),
            "files" => files
        )
        write(joinpath(root, "manifest.json"), to_json(manifest))
        return root
    end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia parity_example_generator.jl <output directory>")
    ParityExampleToy.generate(ARGS[1])
    println("wrote the synthetic parity example to ", ARGS[1])
end
