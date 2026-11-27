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

Nothing in this version fits a model.
