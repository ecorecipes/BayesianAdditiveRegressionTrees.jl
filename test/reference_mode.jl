# Environment switches for tests that need a live reference engine (R or
# Python), in the pattern GAM.jl uses for its R comparisons. See
# design note plan/testing-and-validation, "Running the tests".
#
#   BART_SKIP_REFERENCE=true     skip suites that need a live engine
#   BART_REQUIRE_REFERENCE=true  a missing, empty or skipped reference suite
#                                is an error
#   BART_REFERENCE_ONLY=true     run only the reference suites
#   BART_TEST_PROGRESS=true      print each test file before it runs

module ReferenceMode

function _flag(env, name::AbstractString)
    raw = get(env, name, "false")
    raw in ("true", "false") ||
        throw(ArgumentError("$name must be \"true\" or \"false\", got $(repr(raw))"))
    return raw == "true"
end

"""
    mode(env = ENV)

Read the four switches. `skip` and `required` are mutually exclusive, and
`only` together with `skip` would run nothing, so both combinations are
rejected.
"""
function mode(env = ENV)
    skip = _flag(env, "BART_SKIP_REFERENCE")
    required = _flag(env, "BART_REQUIRE_REFERENCE")
    only = _flag(env, "BART_REFERENCE_ONLY")
    progress = _flag(env, "BART_TEST_PROGRESS")
    (skip && required) && throw(
        ArgumentError(
            "BART_SKIP_REFERENCE=true and BART_REQUIRE_REFERENCE=true are mutually exclusive"
        )
    )
    (skip && only) && throw(
        ArgumentError(
            "BART_SKIP_REFERENCE=true and BART_REFERENCE_ONLY=true together would run no tests"
        )
    )
    return (; skip, required, only, progress)
end

"""
    check_coverage(mode, reference_files, completed)

In strict mode, throw unless at least one reference suite is registered and
every registered suite completed. Returns the number of completed suites.
"""
function check_coverage(mode, reference_files, completed)
    mode.required || return length(completed)
    isempty(reference_files) && error(
        "BART_REQUIRE_REFERENCE=true but no reference suite is registered in test/runtests.jl"
    )
    missing_suites = sort!(collect(setdiff(reference_files, completed)))
    isempty(missing_suites) || error(
        "BART_REQUIRE_REFERENCE=true but these reference suites did not complete: " *
            join(missing_suites, ", ")
    )
    return length(completed)
end

end # module
