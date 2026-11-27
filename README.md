# BayesianAdditiveRegressionTrees.jl

[![CI](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/actions/workflows/CI.yml)

An MIT-licensed Julia package for Bayesian additive regression trees (BART),
under construction.

## Status: milestone M2, nothing fits a model yet

The package is at M2 ("Trees, prior and local moves") of its
[roadmap](lab/wiki/plan/roadmap.md). There is **no sampler and no
prediction**, so it still cannot fit a model. A single tree can be proposed a
grow or a prune move at fixed variances; nothing draws leaf values, sweeps
over an ensemble or updates the noise variance. Do not use it for analysis.

What exists and is tested:

- `BARTData`: validated training data. It holds the transformed response,
  the frozen cutpoint grid of each predictor (midpoints of adjacent distinct
  training values, or grids you supply) and the predictors as bin indices, on
  which `x <= c` is decided by an integer comparison. Missing values,
  non-real element types and nonfinite values are errors.
- Prior calibration: `leaf_scale`, `calibrate_lambda`, `check_calibration`,
  and `gaussian_model_config`, which builds a fully realized
  `GaussianModelConfig` from a `BARTData` and a supplied noise scale.
- The closed-form kernels of the Gaussian constant-leaf model: sufficient
  statistics, the integrated leaf likelihood, the leaf conditional and the
  noise-variance conditional with their draws. Each has a slow reference
  form; the tests compare both forms with the supplied analytic fixtures, a
  dense-covariance calculation and a 512-bit calculation.
- `Tree` and `TreeState`: a binary tree stored as a pool of nodes, and the
  partition of the training rows it induces with the sufficient statistics
  of each leaf. `legal_rules` lists the split rules a node may take; every
  `(variable, cutpoint)` pair is counted as its own rule.
- `TreePrior`, `logprior` and `draw_tree`: the prior of one tree given the
  training design. A node with no legal rule, or at the maximum depth, is
  forced terminal.
- `structure_step!`: one grow or prune Metropolis-Hastings update of one
  tree at fixed variances, with `propose!`, `commit!` and `rollback!`
  underneath. Every proposal returns a `ProposalTrace` holding each term of
  the acceptance ratio separately. The tests enumerate small tree supports
  completely and check detailed balance for every pair of trees against an
  independently written kernel.

- `GaussianModelConfig`: a validated, immutable description of one realized
  Gaussian BART posterior target (likelihood, priors and their numeric
  calibration, tree support, frozen cutpoint grid).
- `TransitionConfig`: a validated, immutable description of one sampler run
  (kernel, proposal weights, initial state, schedule, seed).
- `model_fingerprint` and `transition_fingerprint`: SHA-256 digests of a
  canonical serialization of each. The model fingerprint identifies the
  posterior target and does not depend on the seed, the initial state, the
  proposal weights or the run length; the transition fingerprint does.
- Clear errors for everything else. An option the roadmap plans but the
  package does not implement (probit outcomes, soft routing, change and swap
  proposals, sparsity priors, categorical or missing predictors, observation
  weights) raises an error that states what was received.

```julia
using BayesianAdditiveRegressionTrees

model = GaussianModelConfig(; response_offset = 0.0, response_scale = 1.0,
    sigest_transformed = 0.25, lambda = 0.012,
    cutpoints_sha256 = "0"^64, features_sha256 = "f"^64)
model_fingerprint(model)
# "64a83fb9f34e7511e28f99236ac5bb371f78cf8347c379b64a29f3f756153516"

transition = TransitionConfig(; seed = 2026112701, initial_sigma2 = 0.0625)
transition_fingerprint(transition)
# "9424b95195d9c2ef18d6985049bedc169829d4c410682c14f4626f9cefdcede9"
```

## Aim

A registered package whose functionality covers the BART engines surveyed in
the [software review](lab/reviews/bart-review/BART-software-review.md), in
idiomatic Julia on permissively licensed dependencies. The order of work, and
the gate each milestone must pass, are in the roadmap. No speed or coverage
claim is made here until the corresponding milestone has produced the
evidence for it.

## Installation

Not registered. Julia 1.13 or later is required. From a clone:

```julia
using Pkg
Pkg.develop(path = "path/to/BayesianAdditiveRegressionTrees.jl")
```

## Scope and limitations

Not implemented, in roadmap order: trees, the tree prior and grow/prune
proposals (M2); the sampler, `fit` and `predict` (M3); the parity harness and
reference-engine adapters (M4); and everything after. The noise scale used
for calibration must be supplied; no estimate is derived from the data. The
`GaussianModelConfig` constructor stores `lambda` as given;
`check_calibration` verifies it against `sigest_transformed`, `nu` and
`calibration_q`.

## Repository layout

| Path | Contents |
| :---- | :---- |
| `src/`, `test/`, `docs/` | The package, its tests and its Documenter site |
| `benchmark/`, `vignettes/` | Placeholders; see the README in each |
| `lab/reviews/` | The software review and benchmark kit the plan is built on (read-only inputs) |
| `lab/wiki/` | Plans, designs, decisions and validation records |
| `lab/code/` | Git-ignored checkouts of reference engines |

See [CONTRIBUTING.md](CONTRIBUTING.md) for conventions and
[CLAUDE.md](CLAUDE.md) for the rules that agents working on the repository
follow, including the clean-room protocol.

## Licence

MIT; see [LICENSE](LICENSE). Notices for ported third-party code are kept in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); there is none yet.
