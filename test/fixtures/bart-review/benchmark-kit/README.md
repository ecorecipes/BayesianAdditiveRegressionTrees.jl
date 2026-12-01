# Julia BART benchmark kit: executable fixtures and specified adapter contract

**Delivery status (27 November 2026):** this kit specifies a benchmark and reference-output protocol. No Julia package, R/Python engine adapter, engine installation, BART sampling run or speed measurement has been executed. `benchmark-spec.json` has an empty `implemented_adapters` list. Planned adapters are requirements, not commands or supported flags.

The one existing executable is `make_kernel_fixtures.py`, supplied by the coordinating research task. It uses Python's standard library, constructs six integrated Gaussian leaf/conditional fixtures, independently checks their likelihoods with dense covariance Cholesky, and checks three detailed-balance flows for a bounded one-tree root/stump posterior. The existing `gaussian-kernel-fixtures.json` is retained unchanged. These mathematical checks were run by that task; they are not a Julia test, a BART sampler or a performance benchmark.

## Files and immediately executable commands

Run from this directory:

```bash
# Valid JSON only; not evidence of sampler correctness.
python3 -m json.tool benchmark-spec.json >/dev/null
python3 -m json.tool reference-output.schema.json >/dev/null
python3 -m json.tool gaussian-kernel-fixtures.json >/dev/null

# Regenerate to a new artifact; do not overwrite the retained fixture.
python3 make_kernel_fixtures.py --output /tmp/bart-kernel-fixtures-regenerated.json
cmp gaussian-kernel-fixtures.json /tmp/bart-kernel-fixtures-regenerated.json
```

The generator requires Python >=3.9. A future result can be validated with a JSON Schema Draft 2020-12 validator against `reference-output.schema.json`; the validator dependency and command must be pinned by the implementation that supplies it. There is no runnable benchmark CLI here. A future adapter must implement this protocol and then document its actual invocation; do not invent engine-specific flags from this README.

## What the specification fixes

`benchmark-spec.json` declares the artifact version, implemented versus planned adapters, workload intentions, repeated-seed labels, chains/burn-in/retention controls, algorithm regimes, output quantities, preprocessing requirements, timing boundaries and acceptance policy. Workloads currently have status `not_prepared`; the real matrix artifacts and split-index files have not been generated. Cached original archives are provenance checks, not prepared benchmark matrices.

For the exact Gaussian path, the realized model must contain a Gaussian identity likelihood, literal hard trees, a frozen finite cutpoint measure, response offset/scale, numeric leaf variance and numeric inverse-gamma prior parameters, tree split prior, node/legal-rule normalization, minimum leaf and depth support, variable-rule mass and an explicit constraints policy. `AGENTS.md` defines the MVP math. Use matched source-specific profiles rather than assuming its defaults equal dbarts/BART/BayesTree defaults.

A **model fingerprint** hashes the complete realized target and data design, excluding RNG seed, initialization, proposals and sampling length. A **transition fingerprint** additionally hashes the complete transition/schedule specification (including proposal masses and unavailable moves). Valid different kernels may share the model fingerprint and differ in transition fingerprint; they are different samplers for the same target. Changing the constrained rule prior, cutpoint measure, scale, link or likelihood changes the model fingerprint. A black-box adapter unable to identify target semantics returns `model_mismatch`/`unsupported_configuration`; it must not assert a matching fingerprint from only superficial parameter names.

## Future adapter protocol (normative, not implemented)

1. Accept a prepared workload manifest and fully realized model/transition settings. Check package identity, resolved dependencies, dimensions, dtypes, hashes, requested quantities and supported configuration. Return a structured rejection before sampling when unsupported.
2. Report capabilities from code that exists and has passed smoke/schema tests. Registration includes adapter source hash, engine release/commit, supported likelihoods, prior/support profiles, draw quantities, tree retention, diagnostics and timing/memory instrumentation. No capability flag is enabled merely because the reviewed upstream engine documents it.
3. Produce one JSON result per workload, regime and repetition seed, containing all independent chains. The top-level schema permits `ok`, `not_implemented`, `unsupported_configuration`, `model_mismatch`, `input_error`, `timeout`, `out_of_memory`, `numerical_error`, `diagnostics_failed` and `engine_error`. Rejections may omit realized model/data but must include status, engine identity, seed, error details and empty result arrays. Measured phases may be reported on failures; missing values are null with reasons, never zero stand-ins.
4. Normalize scalar-response draws to shape `[chain, draw, observation]` and scalar parameter draws to `[chain, draw]`. Preserve original chain identity and actual retained-draw count; do not concatenate chains and pretend they are one chain. Gaussian mean-function and outcome samples are in original response units; residual variance is original-response squared units. Binary latent means and probabilities use different named quantities and declared offset/link.
5. Return small fixed-probe arrays inline if requested. Large train/test/tree arrays may be referenced via relative artifact paths, format, SHA-256, shape, dtype, axis names and units. Use content-stable artifacts, never a moving URL as the only result. Parameter/functionals needed for diagnostics must be retained or reproducibly recomputable from trees.
6. Record tree proposals as attempts and acceptances, with unavailable/invalid attempts distinguished. A posterior mean or an engine return object is not sufficient evidence of mixing. A different valid kernel is permissible only with its own transition declaration.
7. Generate all diagnostics and metrics from the same retained draws and fixed test rows. Report interval levels and mean-function versus outcome intervals. An approximate method has regime `approximate_predictive`; do not use its apparent ESS as an exact-classic-posterior efficiency score.
8. Validate the JSON against the schema and add semantic checks: inline lengths equal shapes, chain seed counts equal chain counts, finite numeric arrays, probabilities in [0,1], exact hash format and matching manifests, positive variances, timing boundaries and actual draw counts. JSON Schema cannot by itself prove these cross-field relationships or the mathematical correctness of the sampler.

## Dataset preparation and source integrity

The top-level `datasets.csv` retains researched sources and checksums. Adult, Concrete and California archives were downloaded and hashed for endpoint/provenance verification, not parsed into a benchmark or sampled. YearPredictionMSD has **90 predictors plus the first-column year target, or 91 raw columns**. A partial read of the official ZIP confirmed that width on the first row; full source/member hashes, complete row count and all-row-width validation remain pending. The runner must validate these and preserve every feature before preparing a manifest—no forced truncation, dropped column or invented feature order. Scale runs remain gated on full artifact validation and canonical matrices.

Prepare `X_train`, `y_train`, `X_test`, `y_test`, feature order and original source row IDs once, outside engine adapters. Archive the exact source, member hashes, parser code revision, cleaning log, original/post-clean counts, target mapping, missing policy and train-fitted transformations. Hash canonical UTF-8 TSV with LF newlines, no index column, explicit ordered header, decimal numbers serialized using shortest round-trip Float64 representation, and canonical `NA` only before the explicit missing-data policy. Save and hash sorted split-index files; adapters consume these files rather than reproduce language-specific random permutations.

California Housing and Concrete need published fixed splits (80/20 intention; exact indices pending); use spatial-block sensitivity for California where appropriate. Adult uses supplied `adult.data`/`adult.test`, removes the test marker, strips label periods and handles raw `?` with a training-fitted explicit missing category; this is a **probit extension workload**, not a Gaussian target comparison. Document `fnlwgt`. YearPredictionMSD must preserve first 463,715 train and last 51,630 test rows and no-artist-overlap intent. Never download data during timed sampling.

Purpose-built Friedman 1 and p>>n fixtures are known-truth tests, not real measured-data performance. Save exact matrices/noise and generator revision rather than demand cross-language RNG equality. The tiny fixture has one tree, fixed noise/leaf variances, max depth one and forced terminal children. It is not the unrestricted BART prior. No Boston Housing benchmark is recommended.

## Matching and statistical gates

Before any exact-oracle comparison, sign off a matching checklist: data/hash, response transform, `m`, alpha/beta, numeric tau2, numeric IG shape/scale, frozen grids/order, variable/cutpoint measure, labelled-rule multiplicity, ancestor eligibility, min-leaf/max-depth and forced terminals, link/offset, missing/factor treatment, weights, structural and parameter updates, unavailable-move normalization, burn-in/thinning/actual draws and output scale. Auditing a target is separate from proving a transition valid.

Pass independent analytic kernels and exhaustive bounded support first. Use the retained fixture, independent dense covariance/high-precision calculations, transition row sums and detailed balance, conditional Normal/Gamma distribution checks, prior depth/rule/ensemble checks and multiple-seed bounded posterior frequencies. Follow `AGENTS.md` for likelihood and MH formulas.

For matched engines, predeclare functionals and practical margins. Compare mean differences with `SE_Delta=sqrt(MCSE_A^2+MCSE_B^2)` and use `abs(Delta)<=4*SE_Delta+margin` as a transparent **screen**, not proof or a standalone equivalence claim. Combined MCSE must be sufficiently smaller than the chosen margin; otherwise the result is inconclusive. Apply simultaneous/multiple-comparison control where appropriate. Check rank-normalized split R-hat, bulk/tail ESS and quantile MCSE across independent chains; suggested readiness values are R-hat <=1.01 and ESS >=400 for key functionals, not guarantees. Use repeated seeds and investigate systematic differences. Do not require individual draws or random streams to match.

Held-out reporting includes RMSE, MAE, log predictive density, predictive interval coverage/width and calibration; class probability log loss/Brier/calibration are primary for classification. Unknown true function coverage is not inferable from a real dataset. Use repeated known-truth DGPs for mean-function and noisy-outcome calibration. Specialist/approximate comparisons measure predictive quality at declared compute budgets, not classic-posterior equivalence.

## Timing, hardware and memory

Store dependency installation/download separately and outside model-run totals. Within a run, report nonoverlapping elapsed phases: process startup, ingestion, preprocessing, compilation/JIT, initialization, adaptation/GFR warm start, burn-in, hot retained sampling, prediction, diagnostics and serialization. If a backend compiles lazily during another phase and cannot isolate compilation, report null compilation with a reason and flag the containing phase as inclusive. `total_wall_s` is independently measured and may include orchestration overhead; do not force it equal the phase sum.

Cold = fresh process, with OS/disk caches explicitly uncontrolled unless a real flushing protocol exists. Hot = compilation and setup completed for that workload shape. Synchronize GPU operations at timing boundaries; record transfer as a submeasurement with its parent phase, not add it twice. Report CPU/GPU model, physical/logical cores, device count, RAM/device RAM, OS, Julia/R/Python/JAX/Java/compiler/BLAS versions, precision, chain threads, process count and BLAS threads. Match physical hardware for same-hardware claims and cap total concurrency.

Record peak RSS, measured managed allocation bytes/counts when supported, device memory peak and measurement methods; use null plus reason for unavailable instruments. Storage policies (fixed probes, full predictions, trees, summary only) are part of the workload. Report hot sampling wall time, CPU seconds where available, ESS/sec for individual predeclared functionals and MCSE at those costs. Do not aggregate thousands of correlated predicted values into an inflated “total ESS.” Predictive/approximate methods have their own cost-quality reports. No runtime forecast or cross-engine speed ranking is supplied by this kit.
