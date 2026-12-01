# Contributing to BayesianAdditiveRegressionTrees.jl

Thanks for contributing. This note records the project's conventions so the
codebase stays consistent. The maintainer keeps the plan, design notes and
reviewed specifications the work follows outside the repository; ask for
the relevant page before starting a larger change.

## Licensing comes first

The package is MIT, and several reference BART implementations are GPL. Before
writing an algorithm, follow the project's clean-room policy:

- Code from a permissively licensed engine may be ported, with a file header
  naming the upstream project, commit and licence, a provenance record kept
  with the design notes, and an entry in `THIRD_PARTY_NOTICES.md`.
- An algorithm from a restricted engine is written from papers, manuals and a
  reviewed specification by someone who has not read that engine's source for
  the purpose. If you have read it, say so and write the specification
  instead of the implementation.
- Runtime dependencies must be permissively licensed, including the binaries
  they load. `Rmath` and `RCall` are not runtime dependencies.

## Code style

- **Formatting** is advisory: `.JuliaFormatter.toml` describes the style
  (default JuliaFormatter style, 4-space indent, ~100-column lines, no
  alignment). Format only the code you are already changing; avoid drive-by
  reformatting of untouched files.
- **Naming**: `snake_case` for functions and variables, `CamelCase` for
  types, a leading underscore for internal (unexported) helpers. Keyword
  names are spelled out (`ntrees`, `nburn`, `nsave`, `nthin`, `nchains`).
- **Unicode**: ASCII identifiers in the core (`alpha`, `beta`, `lambda`,
  `sigma2`); Greek only in docstring mathematics.
- **Exports**: nothing is exported before it is implemented and tested.
- **Docstrings**: every export gets a docstring with a signature line, a
  one-paragraph summary and an `# Example`. Add an `# Arguments` section when
  a function takes more than four keyword arguments, and a `# Returns`
  section when the return shape is not obvious from the summary.
- **Errors**: user-facing validation throws `ArgumentError` with a message
  that states what was received, e.g.
  `"alpha must satisfy 0 < alpha < 1, got 1.5"`. An option that the roadmap
  plans but the package does not implement throws the internal
  `NotImplementedError`, which also states what was received. Reserve bare
  `error()` for internal invariant failures. Nothing unsupported is accepted
  silently.
- **Comments** explain *why*, not *what*; cite the paper or specification
  behind any convention that is not obvious.

## Testing

- Run the suite with `julia --project=. -e 'using Pkg; Pkg.test()'`, or
  iterate on a single file via
  [TestEnv.jl](https://github.com/JuliaTesting/TestEnv.jl). Only the full
  `Pkg.test()` run counts as passing.
- The test layers run from analytic kernels to cross-engine equivalence.
  New numerical behaviour needs an analytic or exhaustive test before any comparison with a
  reference engine. Reverse proposals are computed independently in tests,
  not by negating the forward expression.
- Deterministic fixtures use `atol = rtol = 1e-11`. Statistical comparisons
  use predeclared functionals and margins.
- Tests that need a live R or Python engine will skip when
  `BART_SKIP_REFERENCE=true` (the default CI test job sets this). The strict
  reference job uses

  ```bash
  BART_REFERENCE_ONLY=true BART_REQUIRE_REFERENCE=true BART_TEST_PROGRESS=true \
    julia --project=. -e 'using Pkg; Pkg.test()'
  ```

  which makes a missing, empty or skipped reference suite an error.
  `BART_SKIP_REFERENCE=true` and `BART_REQUIRE_REFERENCE=true` are mutually
  exclusive. No reference suite exists yet, so the strict command currently
  fails by design.
- Files under `test/fixtures/bart-review/` are inputs retained as delivered
  and are not modified; add new fixtures as new versioned files.
- Behaviour changes must update `CHANGELOG.md`. A change to a fingerprint's
  canonical serialization must bump its `format` string.

## Documentation and vignettes

- Build the site with `julia --project=docs docs/make.jl` after touching a
  docstring. Doctests and cross-references are checked as errors.
- The site and the README document only what exists.
- Vignettes will be numbered Quarto documents with a companion script for the
  reference engine; see `vignettes/README.md`. Simulated data will come from
  a generator script with fixed seeds and is never edited by hand.

## Evidence

A feature is done when its tests, its parity or equivalence report, its
documentation and its provenance record all exist. Speed and memory claims
come only from a recorded benchmark run on stated hardware.

## Release preparation

Registration is a separate maintainer action; merging changes or dispatching
CI does not register the package or change its version.

1. Require a green CI run for the release commit, including the strict
   reference job. A successful workflow with skipped reference comparisons is
   not release evidence.
2. Prepare the chosen version in `Project.toml` and a new dated CHANGELOG
   section from `Unreleased`. Leave already released sections unchanged. Make
   the version change separately from workflow changes: GitHub restricts
   automated tagging of commits that modify workflow files.
3. Run the full `Pkg.test()` command and the documentation build.
4. Enable the [Registrator GitHub app](https://github.com/JuliaRegistries/Registrator.jl)
   on the repository and request registration on the approved release commit.
   Do not create a tag for an unapproved version.
5. After registration, `.github/workflows/TagBot.yml` creates the Git tag and
   GitHub release. It accepts only Registrator's `JuliaTagBot` notifications
   or an explicit maintainer workflow dispatch.

TagBot has narrowly scoped write permissions. Configure a write-enabled SSH
deploy key in `DOCUMENTER_KEY` if tag pushes should trigger the documentation
workflow; tags created using only `GITHUB_TOKEN` do not trigger other
workflows. No deploy key or registration is created by the repository
workflows.
