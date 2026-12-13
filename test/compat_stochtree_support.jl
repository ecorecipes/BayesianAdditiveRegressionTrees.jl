# Support for the StochTree parity tests (test_compat_stochtree_*.jl): loading
# the two checked-in fixture sets, moving states between the fixture format
# and the profile, and keeping the maximum ULP distance of every class of
# comparison so that the suite can report it.
#
# The fixtures are in test/fixtures/; they were produced by the real engine
# (test/reference/stochtree/) and the tests need no engine.

module CompatStochTreeSupport

using Test
using BayesianAdditiveRegressionTrees
using Main.ParitySupport: ParitySupport, decode_value, decode_state, decode_tape, compare_ulp,
    check_tolerance, tolerance_for, value_sha256
using Main.StochTreeFixtureLayout: StochTreeFixtureLayout, to_fixture_tree,
    from_fixture_tree, structure_words, value_words, OUTCOMES, EXTENSION, SET_TAPE, SET_SEED,
    RESIDUAL_CONVENTION, on_generating_platform

const C = BayesianAdditiveRegressionTrees.Compat
# The checked-in sets, unless BART_STOCHTREE_FIXTURES names a directory that
# holds the two sets (for example the larger ones a CI run produced).
const FIXTURES = get(ENV, "BART_STOCHTREE_FIXTURES", joinpath(@__DIR__, "fixtures"))

load_set(name) = ParitySupport.load_fixture_set(
    joinpath(FIXTURES, name);
    known_extensions = [EXTENSION]
)

"The math providers a comparison is repeated with, and their labels."
function computed_providers()
    providers = Pair{String, Any}["JuliaMath" => C.JuliaMath()]
    C.system_libm_available() && push!(providers, "SystemLibm" => C.SystemLibm())
    return providers
end

# ─── The record of maximum ULP distances ────────────────────────────────

mutable struct UlpRecord
    max_ulp::UInt64
    location::String
    comparisons::Int
    undefined::Int
end

"Class label => the worst distance seen and where."
const ULP_RECORDS = Dict{String, UlpRecord}()
const ULP_ORDER = String[]

"""
    track!(label, actual, expected, location)

Record the ULP distance between two floats or float arrays under a class
label and return the `UlpReport`.
"""
function track!(label::AbstractString, actual, expected, location::AbstractString)
    report = compare_ulp(actual, expected)
    record = get!(ULP_RECORDS, label) do
        push!(ULP_ORDER, label)
        UlpRecord(0, "", 0, 0)
    end
    record.comparisons += report.n
    record.undefined += report.n_undefined
    if report.max_ulp > record.max_ulp
        record.max_ulp = report.max_ulp
        record.location = report.max_index === nothing ? location :
            "$location at $(Tuple(report.max_index))"
    end
    return report
end

"Notes on whether free-running comparisons were bit-identical."
const IDENTITY_NOTES = String[]

function print_report(io::IO = stdout)
    println(io, "\nStochTree 0.4.5 parity: maximum ULP distance by class of comparison")
    for label in ULP_ORDER
        r = ULP_RECORDS[label]
        println(
            io, "  ", rpad(label, 58), lpad(string(Int128(r.max_ulp)), 6), " ULP over ",
            r.comparisons, " values", r.undefined == 0 ? "" : " ($(r.undefined) undefined)",
            r.max_ulp == 0 ? "" : "; worst: $(r.location)"
        )
    end
    foreach(note -> println(io, "  ", note), IDENTITY_NOTES)
    return nothing
end

# ─── Fixture values ──────────────────────────────────────────────────────

values_of(named, dir) = Dict{String, Any}(
    String(k) => decode_value(v; root = dir)
        for (k, v) in named
)

"The options of a fixture file's case, as a `StochTreeConfig`, with its data."
function case_of(set, fixture)
    ext = fixture["extensions"][EXTENSION]
    c = values_of(ext["config"], set.dir)
    config = C.StochTreeConfig(
        num_trees = c["num_trees"], alpha = c["alpha"],
        beta = c["beta"], min_samples_leaf = c["min_samples_leaf"], max_depth = c["max_depth"],
        standardize = c["standardize"], sample_sigma2_global = c["sample_sigma2_global"],
        sigma2_global_shape = c["sigma2_global_shape"],
        sigma2_global_scale = c["sigma2_global_scale"],
        sample_sigma2_leaf = c["sample_sigma2_leaf"],
        sigma2_leaf_shape = c["sigma2_leaf_shape"], variable_weights = c["variable_weights"]
    )
    X = decode_value(ext["X"]; root = set.dir)
    y = haskey(ext, "y") ? decode_value(ext["y"]; root = set.dir) : nothing
    return (;
        name = ext["case"], config, X, y, seed = c["seed"], num_mcmc = c["num_mcmc"],
        a_leaf = c["sigma2_leaf_shape"], b_leaf = c["sigma2_leaf_scale"],
        weights = c["variable_weights"],
    )
end

function replay_of(payload)
    return C.ReplayMath(
        payload["math_kind"], payload["math_x"], payload["math_y"],
        payload["math_value"]
    )
end

# ─── Trees and states ────────────────────────────────────────────────────

function import_tree(tree::ParitySupport.Tree)
    a = from_fixture_tree(tree)
    return C.stochtree_import_tree(
        C.StochTreeTreeArrays(
            a.deleted, a.parent, a.left, a.right,
            a.split_feature, a.threshold, a.leaf_value, a.node_begin, a.node_length, a.leaves,
            a.leaf_parents, a.deleted_stack, a.indices
        )
    )
end

export_tree(t) = to_fixture_tree(C.stochtree_export_tree(t))

"A tree's prediction per observation: the value of the leaf each one is in."
function tree_prediction(t)
    prediction = zeros(length(t.indices))
    for leaf in t.leaves
        for position in t.first[leaf]:(t.first[leaf] + t.count[leaf] - 1)
            prediction[t.indices[position]] = t.tree.value[leaf]
        end
    end
    return prediction
end

"The fixture-format state of a set of profile trees."
function fixture_state(
        trees, residual, sigma2, tau; forest_prediction = nothing,
        tree_index = nothing
    )
    payload = tree_index === nothing ? Dict{String, Any}() :
        Dict{String, Any}("tree_index" => Int64(tree_index))
    forest = ParitySupport.Forest(
        "le_left", 1,
        ParitySupport.Tree[export_tree(t) for t in trees], payload
    )
    state_payload = Dict{String, Any}("leaf_scale" => tau)
    forest_prediction === nothing ||
        (state_payload["forest_prediction"] = copy(forest_prediction))
    return ParitySupport.State(
        Dict("mean" => forest), copy(residual), RESIDUAL_CONVENTION,
        "sigma2", sigma2, state_payload
    )
end

fixture_state(state::C.StochTreeState) = fixture_state(
    state.trees, state.residual,
    state.sigma2, state.tau; forest_prediction = state.forest_prediction
)

"A profile state from a fixture state that holds the whole forest."
function profile_state(expected::ParitySupport.State, case)
    trees = C.StochTreeTree[import_tree(t) for t in expected.forests["mean"].trees]
    n = length(expected.residuals)
    predictions = isempty(trees) ? zeros(n, 0) : reduce(hcat, tree_prediction.(trees))
    return C.StochTreeState(
        case.X, copy(expected.residuals), trees, predictions,
        copy(expected.payload["forest_prediction"]), copy(case.weights), expected.noise,
        expected.payload["leaf_scale"]
    )
end

exported(state::C.StochTreeState) = [C.stochtree_export_tree(t) for t in state.trees]

"The StochTreeCalibration a state-level test needs: only the leaf-scale prior matters."
calibration_of(case) =
    C.StochTreeCalibration(0.0, 1.0, Float64[], 0.0, 1.0, 1.0, case.a_leaf, case.b_leaf)

end # module
