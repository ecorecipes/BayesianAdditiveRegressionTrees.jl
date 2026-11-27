# Changelog

Every behaviour change adds an entry here. Released sections are not edited.

## Unreleased

- **Package scaffold (roadmap M0).** Repository layout, MIT licence, CI
  (`test`, `docs`, and a manually dispatched `test-reference` job), TagBot,
  Documenter site skeleton, contributor and agent conventions, and an empty
  third-party notices register. Minimum Julia is 1.13.
- **Configuration types.** `GaussianModelConfig` describes one realized
  Gaussian posterior target and `TransitionConfig` one sampler run. Both are
  immutable and can only be built through a validating keyword constructor.
  Invalid values raise `ArgumentError` stating what was received; options
  that are planned but not implemented raise the internal
  `NotImplementedError`.
- **Fingerprints.** `model_fingerprint` and `transition_fingerprint` return
  the SHA-256 of a canonical one-line JSON serialization (fixed key order,
  shortest round-trip floats). Serialization formats are
  `bart-gaussian-model/1` and `bart-transition/1`; their bytes and digests
  are pinned in `test/test_fingerprints.jl`.
- **Contract tests.** The retained benchmark specification, output schema and
  Gaussian kernel fixtures are checked for syntax, shape and the recorded
  fixture hash, and the two canonical templates are checked field by field
  against the configuration types.
- **Parity fixture format and test support.** Format
  `bart-parity-fixture/1` for golden parity fixtures: a manifest and kernel,
  step and trajectory files, with every float stored as its IEEE-754 bit
  pattern beside a checked decimal mirror
  (`test/reference/parity-fixture.schema.json`,
  `lab/wiki/specs/parity-fixture-format.md`). Test support in
  `test/parity_support.jl` reads and validates a fixture set and provides
  `ulp_distance`, an array comparer that reports the maximum distance and
  where it occurs, and the three tolerance classes (exact bits, at most
  1 ULP, budgeted ULP). It is test code only: nothing is added to the
  package or exported, and no runtime dependency changes. The one fixture
  set in the repository, `test/fixtures/parity-example/`, is synthetic and
  comes from no engine.
- **Reference environment.** The reference engines are installed directly on
  a machine by `test/reference/setup.sh`, into the git-ignored directory
  `test/reference/.env/`: a project-local R library, a Python virtual
  environment and a Julia depot, with floating-point contraction off in
  source builds and nothing installed system-wide or into user-global
  locations. Versions and hashes live in `test/reference/pins.env`. The
  reference platform is the `ubuntu-24.04` x86-64 CI runner; the manifest
  (schema version 2) records the runner and toolchain, and its SHA-256
  identifies the environment. XBART (R, at commit `c2e3e3b6`), xbart 0.1.7
  (Python) and BART.jl (at commit `6aaaf428`) are now pinned and attempted by
  default as optional engines whose failure is recorded, not fatal.
- **CI.** The `test-reference` job runs on `ubuntu-24.04`, installs the
  reference environment through the composite action
  `.github/actions/reference-environment` and runs the strict reference
  suite in it. It is still dispatched manually and still fails by design,
  because no reference suite is registered. A new manual workflow,
  `reference-environment.yml`, installs the engines and uploads the manifest
  without running tests.
- **Training data (roadmap M1).** `BARTData` validates a predictor matrix and
  a response, converts them once to `Float64` or `Float32`, and holds the
  transformed response, the frozen cutpoint grid of each predictor and the
  predictors as bin indices in the smallest unsigned integer type that fits
  (`UInt8` up to 255 cutpoints per column). Cutpoints are midpoints of
  adjacent distinct training values, or the lower value where two are
  adjacent floating-point numbers; grids can also be supplied.
  `bin_predictors` bins new observations on the same grids. Zero rows,
  mismatched lengths, element types that allow `missing` or are not real, and
  nonfinite values raise `ArgumentError`. The grids and the feature layout
  have canonical SHA-256 digests (formats `bart-cutpoints/1` and
  `bart-features/1`, pinned in `test/test_data.jl`).
- **Response transform.** `ResponseTransform` with `transform_response`,
  `mean_to_original`, `sigma_to_original`, `variance_to_original`,
  `sigma_to_transformed` and `loglikelihood_to_original`. The default maps
  the training range to `[-0.5, 0.5]`; a constant response uses a recorded
  unit-scale fallback; a range that overflows is an error.
- **Prior calibration.** `leaf_scale`, `calibrate_lambda` (chi-squared
  quantile at `1 - q`, with a distribution-function check of its direction),
  `check_calibration`, which verifies that a configuration's `lambda` agrees
  with its `sigest_transformed`, `nu` and `calibration_q`, and
  `gaussian_model_config`, which builds a realized `GaussianModelConfig` from
  a `BARTData` and a supplied noise scale.
- **Gaussian leaf kernels.** `LeafSufficientStats` and
  `leaf_sufficient_stats` (compensated, allocation-free), the integrated leaf
  likelihood `leaf_log_marginal` with the independent slow form
  `leaf_log_marginal_reference`, `leaf_conditional` and
  `leaf_conditional_reference`, `draw_leaf_mean`,
  `noise_variance_conditional` and `draw_noise_variance` (the reciprocal of a
  gamma variate). A substantially negative sum of squares or a non-finite
  variance draw raises the internal `NumericalStateError`.
- **Configuration options.** `GaussianModelConfig` now accepts
  `response_transform = :constant_response_unit_scale` and `:supplied_affine`
  and `cutpoints = :supplied_grid`, the cases the data layer produces.
  Defaults, serialization format and existing fingerprints are unchanged.
- **Dependencies.** `SpecialFunctions` and the standard library `Random` are
  new runtime dependencies; `StableRNGs` and `LinearAlgebra` are new test
  dependencies.

Nothing in this version fits a model.
