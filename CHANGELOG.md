# Changelog

Every behaviour change adds an entry here. Released sections are not edited.

## Unreleased

- **`bart_random_effects`, `bart_composite` and `bcf`: the scale move of the
  random effects' working parameter; fit format 16 gains the field
  `rfx_scale_move`** (design note specs/rfx-scale-move). The random effects
  are parameterized as `b_g = alpha .* xi_g`, and the likelihood sees
  `alpha` and `xi` only through `b`. With many rows per group the data pin
  every `b_g`, and the pair could move only slowly along the redundant
  direction `(kappa alpha_j, xi_j / kappa)`; the variance component `s`
  inherited that walk through its prior, so `alpha`, `s` and the recorded
  group variance `alpha^2 s` mixed slowly. Every sweep with groups now ends
  the random-effects block with two exact generalized Gibbs steps per
  column, over the scale group with its left-Haar measure: R-1 rescales
  `alpha_j` and `xi_j` with `s_j` held (`kappa^2` from a generalized
  inverse Gaussian, the package's exact sampler), then R-2 rescales them
  and `s_j` together (`kappa^2` from a gamma). Both leave every group
  effect, and so the likelihood, unchanged, so their conditionals involve
  only the priors; the target is unchanged. The draws of a column are
  checked before any column moves, so a refusal (a working parameter or all
  group parameters of a column at zero, or a draw that is not finite or not
  positive) raises `NumericalStateError` and leaves the state unchanged.
  Always on, no keyword (`_rfx_scale_move` is an internal switch of the
  tests, refused by the exported functions). **Draws change for** every
  `bart_random_effects` fit, every `bart_composite` fit with groups and
  every `bcf` fit with groups. **Draws are unchanged for** `bart_composite`
  and `bcf` without groups, and for StochTree's compatibility profile,
  which has no such move (it reproduces the engine's draws). Fit format 16
  is unpublished, so the field joins it, after the bcf ratio direction:
  `RandomEffectsFit.rfx_scale_move`, `CompositeFit.rfx_scale_move` and
  `BCFFit.rfx_scale_move` (`:composed`, R-1 then R-2; `:held`,
  `:with_variance` and `:none` only from the internal switch; `:none` in an
  older record and in a fit without random effects, which the loader
  requires). A format-16 record saved before this change lacks the field
  and must be saved again. No fingerprint changes.

- **`bcf` under adaptive coding: the slow mixing of `b0`, `b1` and the
  prognostic forest is documented, and a subspace form of the coding shift
  move is implemented behind an internal switch; fit format 16 gains two
  values of `coding_update`** (design note specs/bcf-ratio-direction).
  Under adaptive coding the data see `mu(x) + b0 tau~(x)` and
  `(b1 - b0) tau~(x)`, not how the first is split between the prognostic
  forest and `b0 tau~`, and `b0`, `b1` and the forest's level mix slowly
  (26 to 39 effective draws per 1,000 against more than 400 for the average
  treatment effect in benchmark report `bcf-ratio-direction-2026-12-09.md`).
  The causal forests page now says that these are not identified and why
  their diagnostics can look poor while those of `cate` and `ate` are good.
  The move that would cross that direction, B3, is the shift move (B2)
  with eight more columns that move the prognostic leaves along Krylov
  vectors of their conditional precision seeded by `Phi' Lambda T`; its
  directions depend only on the held state, so the Gaussian step is exact.
  It raised the effective draws per 1,000 of `b0` and the forest's level 3.2
  to 4.6 times at 0.62 of a sweep's cost, but its adoption rule (effective
  samples per second of `b0` and the forest's level at least doubled on both
  workloads) was not met (`b0` gained 1.94 times with 5 groups), so **`bcf`
  keeps B2 and its draws are unchanged**: every fit was compared field by
  field against the previous commit. B3 is reached only through the
  internal switch `_coding_update = :scale_subspace` (B1, then B3) or
  `:scale_subspace_composed` (V-S1, V-S2, then B3; a sampled treatment leaf
  scale only), the values a fit made with it records. Fit format 16 is
  unpublished, so these values join it, with no new format: the loader
  accepts `:scale_subspace` with adaptive coding and
  `:scale_subspace_composed` only with a sampled, not half-normal, treatment
  leaf scale; the other values keep their meaning. No fingerprint changes.

- **`bart_random_effects` and `bart_composite`: the level translation of
  the forest against the random effects; `bcf`: ridge directions detected
  by the column span of the random-effects basis; fit format 16** (design
  note specs/rfx-level-ridge-and-detection). When the random-effects basis
  reaches the constant on the training rows, only the sum of the forest's
  level and the effects' level is identified, and the two parts mixed
  slowly, so that `random_effects(fit)` (the effects themselves, not their
  differences) could be far from converged. Every sweep of `bart_random_effects`, and of `bart_composite`
  with groups, now ends with an exact Gibbs step along that ridge: every
  leaf of tree `t` moves by `w_t a c` (`w_t = (1/L_t)/H`), the effects by
  `-u c` with `W u = a` on every training row, and `c` is drawn from its
  conditional, which involves only the priors. With a leaf basis `Z` the
  directions are the combinations `Z a` in the span of `rfx_basis`. The
  directions are found exactly, in real arithmetic on the stored values,
  with no tolerance: by a whole column (an all-ones column, or for a leaf
  basis a column equal to one of `Z`), and otherwise by the column span,
  computed over the rationals with an error-free verification on every
  row (a complement computed in floating point from decimals, `1 .- x`,
  may not qualify). In `bcf` the same span detection adds, to the
  directions the exact-column rules already find (an all-ones column; a
  treatment column; under adaptive coding two of `1`, `z`, `1 - z`), the
  rest: each becomes one more column of the joint translation, and a level
  found this way gives the coding shift move its random-effects coordinate
  along it. Always on, no keyword; each move is exact, so the posteriors
  are unchanged. **Draws change for**: every `bart_random_effects` fit
  whose basis reaches the constant, **the default basis included** (an
  all-ones column, or combinations such as `[1 .- z  z]`); every
  `bart_composite` fit with groups and constant leaves whose `rfx_basis`
  reaches the constant (**the default random intercepts included**), and
  with a leaf basis when a combination of its columns is in the span of
  `rfx_basis`; `bcf` fits with groups whose basis spans more than its
  exact-column rules find, such as `[1 .- z  z]` (fixed or adaptive coding),
  `[1  2z]`, `[1  1 .- z]` with a fixed coding, `1 .+ z`, `z` or `1 .- z`
  under adaptive coding, `[1  z1 .+ z2]`, `[1 .- z1  z1]`. **Draws are
  unchanged for**: `bart_random_effects` with a basis that does not reach
  the constant (`[z]`, `[x]`); `bart_composite` without groups or whose
  bases share no direction; `bcf` without groups and with every basis whose
  directions the exact-column rules already span (the default, `[1 z]`,
  `[1 1-z]` adaptive, `[1 z1 z2]`, `[1 z1 z1]`), compared field by field
  against the previous commit. Fit format 16: `RandomEffectsFit.level_translation` and
  `CompositeFit.rfx_translation` (`:translation` for a whole-column
  direction, `:span` for one only the span finds, `:none`; `:none` in an
  older record), and the new value `:span` of `BCFFit.level_translation`
  and `BCFFit.rfx_translation`; the loader reruns the detection on the
  stored bases. StochTree's compatibility profile has no such move (it
  reproduces the engine's draws). No fingerprint changes.

- **`bart_particle_gibbs` with linear leaves: central mixed differences in
  the local Gaussian proposal, which requires a concave fitted curvature,
  and undefined particle weights are refused.** The proposal of a node's
  coefficients (`leaf_proposal = :local_gaussian`, the default) fitted the
  log likelihood's Hessian by central differences on the diagonal and
  one-sided ones off it (error O(h) off the diagonal), so a concave
  likelihood could give an indefinite `C = -H`. The proposal was used
  whenever `P = C + Sigma0^-1` was positive definite, and with `P` nearly
  singular its mean was far out (coefficients near 1,400 for the Poisson
  example of the docs), so every particle's log likelihood was -Inf and the
  update stopped with an `ArgumentError`; or the reference particle's log
  likelihood went from -Inf to a finite value, its log weight was +Inf, and
  the draw of an index among the particles returned 0, a `BoundsError` (the
  docs build on CI, 2026-12-06). On the development machine 51 of the
  seeds 1:100 of that example stopped within 400 sweeps; now none do. Two
  changes: (1) the proposal is the prior when `C` is not positive
  semidefinite (up to `sqrt(eps)` of the prior precision), the rule of
  constant leaves; (2) the mixed partials are now the four-point central
  rule `(f(+h_k, +h_l) - f(+h_k, -h_l) - f(-h_k, +h_l) + f(-h_k, -h_l)) /
  (4 h_k h_l)` with the diagonal's steps, so every entry of the fitted
  Hessian has error O(h^2) (still exact on a quadratic log likelihood); a
  node's fit costs `2d + 2d(d - 1)` likelihood evaluations instead of
  `2d + d(d - 1)/2` (the same for one basis column). Any proposal is exact,
  so the posterior is unchanged, and the fit format is unchanged. **Draws
  change**, in general, for a linear-leaf fit with two or more basis
  columns and the local Gaussian proposal; with one basis column or
  `leaf_proposal = :prior` change (2) does nothing, and draws change only
  from the first update that meets change (1). Separately, for constant leaves,
  subset rules and linear leaves, a log weight of NaN or +Inf is now a
  `NumericalStateError` naming the weights, and the draw of a particle
  index can no longer return 0; ordinary weights draw as before.

- **`bcf`: with adaptive coding and a sampled treatment leaf scale, the
  coding scale move is made twice (amendment 1 of design note
  specs/bcf-level-and-scale-moves).** After the coding's conditional draw,
  every sweep now runs the scale move with every treatment leaf and the leaf
  variance (as before), then the scale move on the part of the treatment
  forest the data see with the new leaf variance held, then the shift move.
  Each step is exact, so the posterior is unchanged; the two scale moves
  move different coordinates, and on the recorded workloads `b1 - b0` mixed
  more than ten times better than with the first alone. **Adaptive-coding
  fits with `sample_leaf_scale_tau = true` or an `InverseGammaLeafScale`
  change their draws** relative to the previous entry's implementation and
  record `BCFFit.coding_update = :scale_shift_composed`, a new value of the
  format-15 field (the format stays 15); a record with `:scale_shift` and a
  sampled scale still loads, and one claiming `:scale_shift_composed`
  without a sampled treatment scale is refused. Every other fit is bit for
  bit as before (twenty-one configurations compared).
- **`bcf`: the level translation with random intercepts, and the coding
  scale and shift moves under adaptive coding; fit format 15.** Three exact
  moves, always on, with no keyword (design note
  specs/bcf-level-and-scale-moves). (A) When `rfx_basis` has a column equal
  to one on every training row (the default basis, `rfx_basis = nothing`,
  does), only the sum of the prognostic forest's level and the random
  intercepts' mean is identified; every sweep (the grow-from-root sweeps
  too) now moves the two in opposite directions by an exact Gibbs step whose
  conditional involves only the priors, drawn jointly with the treatment
  intercept's and the random slopes' translations when those run. (B) Under
  adaptive coding (`adaptive_coding = true`, and so
  `sample_leaf_scale_tau = :half_normal`), only `(b1 - b0) tau~` is
  identified. After the coding's conditional draw every sweep now runs a
  scale move, `(b0, b1) -> c (b0, b1)` with the part of the treatment forest
  the data see divided by `c` (with a sampled treatment leaf scale, every
  leaf and the leaf variance scaled with it), `c^2` drawn exactly from its
  generalized inverse Gaussian (or gamma) conditional, and then a shift
  move, `(b0, b1) -> (b0 + e, b1 + e)` jointly with the prognostic forest's
  level and the random intercepts' mean, an exact Gaussian step with the
  data. The posterior is unchanged; the moves change how the chain explores
  the directions the data do not identify, so `random_effects(fit)`,
  `fit.b0`, `fit.b1`, `leaf_scale(fit, :tau)` and the stored prognostic and
  treatment trees mix along them, and `cate_gp` of an adaptive-coding fit
  changes draw for draw. **Fits whose draws change, from the first sweep:**
  every `bcf` fit with `groups` whose `rfx_basis` has an all-ones column
  (the default basis included), and every fit with adaptive coding
  (including `sample_leaf_scale_tau = :half_normal`). Every other fit (no
  `groups`, or a basis without an all-ones column, and no adaptive coding)
  is bit for bit as before (fourteen configurations compared at the parent
  commit, all fields). The move does not flip the sign of the coding: the
  docs now say that `b0`, `b1` and the treatment leaf scale are identified
  neither in sign nor in scale, that with random intercepts
  `random_effects(fit)` shares its overall level with the prognostic forest
  (compare centred effects), and that `cate_gp`'s kernel amplitude is in
  units of `tau~` under adaptive coding. Fit format 15 adds
  `BCFFit.level_translation` (`:translation` or `:none`) and
  `BCFFit.coding_update` (`:scale_shift`, `:conditional` or `:none`)
  (`_FIELDS_ADDED_V15`); a record of format 14 or earlier loads with
  `:none` and, with adaptive coding, `:conditional`; a record claiming the
  level translation without an all-ones column, or a coding update that
  does not match its `adaptive_coding`, is refused. The package's exact GIG
  sampler moved, unchanged, from src/loglinear_multinomial.jl to
  src/gig.jl (the log-linear multinomial model's draws are unchanged). No
  fingerprint changes.
- **`bcf` refuses a treatment that never varies.** A treatment vector (real,
  integer or logical, with or without adaptive coding, Gaussian or probit)
  that takes one value on every training row, or a column of a treatment
  matrix that does, now raises an `ArgumentError` naming the column and the
  value, because the treatment effect cannot be estimated from such data;
  before, the fit was accepted and returned a prior-driven effect. This
  includes a treatment-matrix column of ones, which the ridge-translation
  entry below described as a supported fit. Prediction at a constant
  treatment is unaffected, and every fit with a varying treatment is
  unchanged (same draws, same fit format).
- **`bcf`: the ridge translation with random slopes on the treatment; fit
  format 14.** When a column of `rfx_basis` equals a treatment column on
  every training row (for example `rfx_basis = [1 z]`, a random slope on
  the treatment), or, with adaptive coding, the basis holds two of the
  columns `1`, `z` and `1 - z`, only the sum of the treatment term and the
  random effects is identified. Every sweep (the grow-from-root sweeps too)
  now moves the treatment intercept (when sampled), the treatment forest's
  leaves and the group slopes together along that ridge by an exact Gibbs
  step whose conditional involves only the priors and the current scales; it
  replaces the intercept's own translation in those fits and runs with or
  without the intercept. The posterior is unchanged; `ate`, `cate` and
  `random_effects` lie on the ridge, so the move changes how their draws
  explore it. Fits with a matched basis change their draws from the first
  sweep. (A treatment-matrix column of ones with `groups` and the default
  basis, first listed here as a matched case, is now refused: see the
  constant-treatment entry above.) Every other fit (no `groups`, or a
  basis that matches no treatment column) is bit for bit as before
  (fourteen configurations compared at the parent commit). Detection is by
  exact equality of whole columns, without a tolerance. Fit format 14 adds
  `BCFFit.rfx_translation` (`:translation` or `:none`, `_FIELDS_ADDED_V14`);
  a record of format 13 or earlier loads with `:none`, and a record claiming
  `:translation` without random effects or without a matched column is
  refused. The `bcf` docstring and the manual now say that with random
  slopes on the treatment `cate` and `ate` are the effect for a group at the
  slopes' prior mean of zero, and that a counterfactual `predict` needs the
  random-effects basis evaluated at the counterfactual `Z`. No fingerprint
  changes.

- **Soft trees: the leaf precision of a tree with more than 64 leaves is
  factored by LAPACK.** The integrated likelihood of a soft tree factors its
  leaf precision matrix with the hand-written Cholesky factorization for at
  most 64 leaves, as before, and with LAPACK's `potrf` (lower triangle) above
  that. The change is for speed only: the model, the sampler and the
  posterior are unchanged, and the two factors agree to rounding. Fits whose
  trees and proposals never exceed 64 leaves (every fit at the default prior
  in practice) are bit for bit as before; fits with larger trees, which
  occur with `update_beta` or a prior near `beta = 0`, no longer reproduce
  earlier draws bit for bit. A failed factorization still raises
  `NumericalStateError`. The package does not change the BLAS thread count.
  No fingerprint or fit format changes.

- **Soft trees: a bound on the prior-redraw and tree-count-birth proposals;
  `beta = 0` refused with `alpha > 1/2`; new export `proposal_cap_events`;
  fit format 13.** `bart_soft`, `bart_soft_varying`,
  `bart_soft_partial_linear` and `SoftSampler` take
  `proposal_max_leaves` (default 256; `nothing` for no bound): the
  acceptance of a prior redraw is multiplied by `1{L(T) <= N} 1{L(T') <= N}`
  (`L` the number of leaves) and that of a tree-count birth or death by
  `1{L(t*) <= N}`, `t*` the tree created or removed. The factor is
  symmetric, so every step stays exact and the posterior is unchanged. A
  proposal is abandoned as soon as it passes `N` leaves, a redraw of a tree
  already larger is skipped, and each counts as a rejected proposal in
  `acceptance`. Without it, under `update_beta` (whose prior gives mass to
  `beta` near 0) the expected cost of a proposal is infinite, and a chain
  could stall on a single proposed tree of thousands of leaves or more. Fits in which the bound never acts are
  bit for bit as before (seven configurations compared at the parent
  commit); at the default prior it does not act in practice, and with
  `update_beta` it acts routinely. The new export `proposal_cap_events`
  gives its events per chain and per ensemble; a fit in which it acted
  warns once, and a `SoftSampler` on the first `sample!` call in which its
  counts rise. `beta = 0` is now refused with an `ArgumentError` naming the
  values when `alpha > 1/2` or `update_alpha = true` (also as the starting
  value under `update_beta`): the tree prior is then not proper, and such a
  fit did not terminate. `_soft_cholesky!` reaches a GC safepoint once per
  column, so a large factor no longer holds up the other threads' garbage
  collection (no change in the arithmetic). Fit format 13 adds
  `proposal_max_leaves` to `SoftFit`, `SoftVaryingFit` and
  `SoftPartialLinearFit` and `proposal_cap_events` to `SoftFit` and to each
  soft ensemble (`_FIELDS_ADDED_V13`); a record of format 12 or earlier
  loads with `nothing` and zero counts, one per chain. No fingerprint
  changes.

- **`bcf`: the translation move of the treatment intercept; fit format
  12.** With `treatment_intercept = true`, every sweep (the grow-from-root
  sweeps too) now follows the intercept's conditional draw by an exact
  translation along the ridge on which only `tau_0 + tau(x)` is identified:
  `tau_0 -> tau_0 + c` and every leaf of treatment tree `t` shifted by
  `-w_t c`, `w_t ∝ 1/L_t` (`L_t` its number of leaves), `c` drawn from its
  normal conditional, which involves only the priors. It leaves the
  posterior invariant and is always on; there is no keyword. Intercept fits
  therefore change their draws from the first sweep. Fits without the
  intercept are bit for bit as before. The fit records the update in a new
  field, `BCFFit.tau0_update`: `:translation` for a new fit with an
  intercept, `:none` without one. Fit format 12 adds that field
  (`_FIELDS_ADDED_V12`). A record of format 11 or earlier loads with
  `:conditional` (the conditional alone, the only update it had) if it holds
  an intercept and `:none` otherwise, and a record whose `tau0_update`
  contradicts its `tau0` is refused as corrupt. The default functions of
  `_FIELDS_ADDED` may now take the struct's node. No fingerprint changes.

- **StochTree 0.4.5 divergence `bcf_probit_latent_omits_tau0`.** The
  register of `Compat.StochTree(v"0.4.5")` gains an entry: with a probit
  outcome and a sampled treatment intercept, `bcf()` draws the latent
  variables without the intercept term, so its chain does not target the
  stated model (found by the screen of
  `test/reference/bcf-stochtree-manifest.json`). Not reproduced: the profile
  already refuses the intercept. No change to `bcf`.

- **The heteroskedastic XBCF (backlog gap 22 item 4, decision 0021 item
  4); fit format 11.** `bcf` gains a treated variance forest:
  with a binary treatment and a variance forest, `ntrees_variance_tau > 0`
  gives the noise variance `σ² exp(g(x) + z h(v))`, `h` a second log-linear
  forest on the treatment forest's covariates whose trees partition the
  treated rows (`variance_calibration_tau`, `variance_shape_tau`,
  `variance_scale_tau`, `variance_alpha_tau`, `variance_beta_tau`,
  `variance_min_leaf_n_tau`, `variance_max_depth_tau`,
  `variance_num_features_subsample_tau`, `variance_nosplit_penalty_tau`);
  `variance_nosplit_penalty` is new for the forest `g`. It is the exact
  model of XBART 1.1's variance-tree XBCF samplers with the package's
  priors (standardised `y`, the leaf prior and calibration of
  `bart_heteroskedastic` for both forests, separate keywords), each forest
  drawn from its exact conditional given the other; XBART's departures from
  those conditionals are recorded, not reproduced. New:
  `conditional_variance(fit::BCFFit, X, Z; propensity, x_moderate)`; the
  two-argument method refuses a fit with a treated forest, and
  `posterior_predictive`, `predictive_interval` and `potential_outcomes`
  use each arm's variance. Fit format 11 adds the `BCFFit` fields
  `variance_tau_trees`, `variance_tau_prior` (`nothing` without the
  forest), `variance_nosplit_penalty` and `variance_nosplit_penalty_tau`
  (1.0) to `_FIELDS_ADDED_V11`. Fits made without the new options are bit
  for bit as before; no pinned digest changes. Tested in
  `test/test_bcf_heteroskedastic.jl` by analytic and exhaustive checks only
  (closed-form leaf conditionals, the scalar arm factor's draws, exact
  posteriors over the trees of either forest given the other, also after
  grow-from-root sweeps, a Geweke test of the whole sweep, each with a
  failing negative control; recovery of an arm-dependent variance; threads
  1 and 2). No comparison with XBART has been run.
- **Decision 0021 merged into one fit format 11.** The five branches that
  each moved the format from 10 to 11 (the rest of BCF, linear leaves in
  particle Gibbs, `nosplit_penalty` in the gap 11 models, Murray's log-linear
  multinomial model, the multivariate model's error scales and device
  kernels) share one version 11: `_FIELDS_ADDED_V11` is the union of their
  fields (`BCFFit`'s twelve, and five more from the XBART items merged after (`variance_tau_trees`, `variance_tau_prior`, `variance_nosplit_penalty`, `variance_nosplit_penalty_tau`, `min_arm_n`), `ParticleGibbsFit.leaf_coefficients`,
  `nosplit_penalty` of `BasisFit`, `RandomEffectsFit`, `CloglogFit` and
  `HeteroskedasticFit` with the latter's `variance_nosplit_penalty`, and
  `MultivariateFit.device`) and `_TYPES_ADDED_V11` the union of their types
  (`_PGLinearEnsemble`, `LogLinearMultinomialFit`, and `LogLinearCountFit` from the count models merged after); the union is pinned once
  in `test/test_format5_interactions.jl`, and the tests that looked up a
  version's list by its position from the end now use its fixed index. The
  entries below describe each branch as it was written. No pinned digest
  changes. The multivariate manual and the README now report the bartz
  multivariate screen at its second amendment (`long2`): 21 of 21 functionals
  pass on the development Mac and on the reference runner (parity record
  *bartz-multivariate*), where they said it was inconclusive at 17 of 21.
- **XBCF-GP and the quantile hypercube (backlog gap 22 item 5, decision
  0021 item 4); fit format version 11.** Written from Wang, He and Hahn
  (2024), sections 3.3 and 4.2, and the approved specifications of the
  "95% quantile" hypercube and of XBCF-GP (the reference engines' source was
  not read by the implementer). `predict_gp` gains `hypercube = :quantile`
  (and `hypercube_level`, default 0.95): on each predictor the box of a leaf
  of `N` training rows runs between the order statistics of ranks `t + 1`
  and `N - t`, `t = floor(N / 40)`; the length scale is the box's width (the
  leaf's range when the width is zero) and the process is still fitted to all
  the leaf's rows. The range box stays the default, bit for bit. `bcf` gains
  `min_arm_n` (XBCF-GP's `Nmin`, off by default; binary treatment vector):
  a rule of a treatment tree is legal only if each child it realises keeps
  at least that many rows of each arm, part of the treatment trees' prior in
  the sampler's moves, in the grow-from-root sweeps and in `logprior`,
  `legal_rules` and `draw_tree` (the rule lives in the treatment sampler's
  `TreePrior`, internal, and is never written to a record: a `TreePrior`'s
  record is unchanged). New export `cate_gp(fit::BCFFit, Xtrain, Xnew; ...)`:
  draws of the CATE with the treatment forest extrapolated by local Gaussian
  processes outside each leaf's overlap box (the intersection of the treated
  and control quantile boxes), fitted to the leaf's training rows inside it
  with residuals divided by the arm's coding and noise `sigma_z^2 / (L b_z^2)`,
  `L` the trees of both forests; a leaf without overlap is drawn from the
  prior with every path predictor active; `theta = 0.1`,
  `tau = sigma-hat^2 / L_tau`, at most `max_leaf_train = 100` rows. Gaussian
  fits with one binary treatment, without weights, random effects or a
  variance forest; `tau` must be given with `arm_variances`. `BCFFit` gains
  `min_arm_n` (0 without the rule; added to `_FIELDS_ADDED_V11`, so a record
  of version 1 to 10 reads as 0). `bcf` fits without `min_arm_n` are
  unchanged. No comparison with the reference engines has been run. Tests in
  `test/test_xbcf_gp.jl`.
- **The rest of BCF (backlog gap 3, decision 0021 item 3); fit format
  version 11.** `bcf` gains a treatment intercept (`treatment_intercept`,
  `tau0_prior_variance`; `tau_0 ~ N(0, V0)` per treatment column, drawn from
  its normal conditional), probit BCF (`outcome = ProbitOutcome()`, Albert
  and Chib latents; the treatment forest's leaf variance from `delta_max`,
  StochTree's calibration, or from `k_tau`), several treatment columns (a
  treatment matrix `Z`, the treatment forest with a vector leaf; `cate`
  returns `nrows × q × ndraws` and `ate` `ndraws × q`), random effects
  (`groups`, `rfx_basis`, `rfx_shape`, `rfx_scale`, `working_variance`) and
  a log-linear variance forest (`ntrees_variance`, `variance_*`), each an
  exact conditional block of the sweep, composable with each other and with
  the earlier options except where an error says otherwise. New:
  `potential_outcomes(fit; rho)`, the joint posterior of both potential
  outcomes of the training rows under an assumed correlation `rho` of the
  two arms' errors (not identified by the data; an assumption-driven
  summary), and `conditional_variance` and `random_effects` methods for
  `BCFFit`. `predict`, `credible_interval`, `posterior_predictive` and
  `predictive_interval` take `groups` and `rfx_basis`; a probit fit predicts
  probabilities, draws 0/1 labels, and refuses `sigma` and
  `predictive_interval`. `k_tau`, `nu` and `calibration_q` now default to
  `nothing` (2.0, 3.0 and 0.9 for a Gaussian outcome) so that a probit fit
  can refuse them. Two calibrations are ported from StochTree 0.4.5 (MIT,
  `src/bcf_stochtree_defaults.jl`, listed in `THIRD_PARTY_NOTICES.md`):
  `delta_max` and the default prior variance of the intercept (the sample
  variance of `y`). Fit format 11 adds the `BCFFit` fields of
  `_FIELDS_ADDED_V11` (`outcome`, `latent_offset`, `treatment_columns`,
  `tau0`, `tau0_prior_variance`, `rfx_*`, `variance_trees`,
  `variance_prior`); a record of version 1 to 10 reads as a Gaussian fit of
  one treatment without them. The sweep was reorganised into a chain object
  (`_bcf_prepare`, `_bcf_new_chain`, `_bcf_sweep!`); fits made without the
  new options are bit for bit as before, and no fingerprint changes (a
  `BCFFit` has none). Tested in `test/test_bcf_complete.jl` (closed-form
  intercept conditional; Geweke tests of the Gaussian, probit and
  treatment-matrix sweeps with failing negative controls; the joint law of
  the imputed potential outcomes). No comparison with StochTree's `bcf()`
  for these options has been run.
- **Linear leaves in particle Gibbs (backlog gap 10, item 4; decision 0021);
  fit format version 11.** `bart_particle_gibbs(X, loglik; basis, ...)`
  gives every leaf a vector of coefficients on a basis the caller supplies
  (one row per row of `X`, the same for every tree): the sum of trees at row
  `i` is `sum_j basis[i, :]' * beta_j`. This is the package's own model, the
  leaf model of `bart_basis` with the caller's likelihood: each leaf's
  coefficients are `N(0, Sigma0)`, `Sigma0` given as `leaf_covariance` or as
  `leaf_sd` (then `leaf_sd^2 I`). A new node's coefficients are proposed
  from the prior or (default) from the prior times a Gaussian fitted to the
  log likelihood by finite differences, which for a Gaussian likelihood is
  `bart_basis`'s conjugate update; the proposal's density is in the
  particle weights, and the elliptical slice refresh acts on all the
  coefficients of the chosen tree. New keywords `basis`, `leaf_model`
  (`:constant` or `:linear_basis`) and `leaf_covariance`; new methods
  `predict(fit, X, basis; draws)` and `credible_interval(fit, X, basis)`.
  No parity with PyMC-BART's `response = "linear"` is claimed (its covariates
  and coefficient prior are not documented), and `leaf_model = :mix`
  (PyMC-BART's `"mix"`, undefined in its published material) raises an
  `ArgumentError`. With linear leaves several outputs, starting trees,
  `adapt_split_variables`, subset split rules and `submodel_importance` raise
  `NotImplementedError`, as do `basis` and `leaf_covariance` in
  `ParticleGibbsSampler` and `bart_prior`. Fit format 11 adds
  `ParticleGibbsFit.leaf_coefficients` (`_FIELDS_ADDED_V11`; `nothing` in a
  record of version 1 to 10) and the ensemble type `_PGLinearEnsemble`
  (`_TYPES_ADDED_V11`, which a record of version 1 to 10 cannot hold). Fits
  with constant leaves are unchanged, and no fingerprint changes.
- **XBART's no-split multiplier in the other grow-from-root models
  (decision 0021 item 5b, backlog gap 22 item 1); fit format version 11.**
  `bart_basis`, `bart_random_effects` and `bart_cloglog` take
  `nosplit_penalty`, and `bart_heteroskedastic` takes `nosplit_penalty` (mean
  ensemble) and `variance_nosplit_penalty` (variance ensemble): the
  multiplier `kappa` of the weight of "no split" in their grow-from-root
  warm-start sweeps (He, Yalov and Hahn 2019, section 3.1 and its footnote),
  as `bart` and `bcf` already had. It changes the warm start only; the exact
  sweeps that follow target the same posterior. A value other than one
  without `ngfr > 0`, or one that is not a positive finite number, raises an
  `ArgumentError` naming the value. With the default `1.0` every draw is bit
  for bit as before; no fingerprint changes (these fits have no transition
  configuration). Fit format 11 adds `BasisFit.nosplit_penalty`,
  `RandomEffectsFit.nosplit_penalty`, `CloglogFit.nosplit_penalty` and
  `HeteroskedasticFit.nosplit_penalty`, `variance_nosplit_penalty`
  (`_FIELDS_ADDED_V11`); a record of version 1 to 10 reads with `1.0`.
  `bart_composite` still refuses the keyword.
- **Murray's (2021) log-linear count regression BART (decision 0021);
  fit format version 11.** `bart_loglinear_count(X, y; family)` fits
  Poisson (`:poisson`), negative binomial (`:negbin`) and zero-inflated
  Poisson and negative binomial (`:zip`, `:zinb`) regression with mean
  `mu0 * t_i * f(x_i)`, `log f` a sum of `ntrees` trees, exposures `t_i`
  (`exposure`, or `offset = log(t)`) and a base rate `mu0` (default the
  pooled rate `sum(y) / sum(t)`, this package's choice), and returns a
  `LogLinearCountFit`. The excess-zero probability is
  `f0 / (f0 + f1)`, two forests of `ntrees_zero` trees. Every leaf has the
  multinomial model's calibrated symmetric prior (defaults `ntrees = 200`,
  `a0 = 2`, `ntrees_zero = 100`, `a0_zero = 3.5 / sqrt(2)`, from the paper);
  the dispersion has the beta prime prior `kappa_prior = (5, 3)` (the
  paper's example), read with the exponent `-(a + b)` that the paper's
  stated moments require. The sampler is the paper's (supplement S.1.3):
  `kappa` by a random walk on `log(kappa)` with the latent variables
  integrated out, then the zero-inflation indicators, the gamma and
  exponential latent variables, then every tree with its leaves integrated
  out. The random walk's scale is adapted during burn-in only (towards the
  paper's 0.23; the scheme is this package's) unless `kappa_step` fixes it.
  `predict` (`quantity = :mean`, `:count_mean` or `:excess_zero`; `exposure`
  or `offset`), `fitted`, `credible_interval`, `posterior_predictive`
  (integer counts), `predictive_interval`, `partial_dependence`,
  `convergence_diagnostics` and `Chains` (`mean_f` and `kappa`), `varcount`,
  `variable_inclusion`, `acceptance_rates` (with the dispersion step's rate)
  and `save_fit` take the fit. Fit format 11 adds the type to
  `_TYPES_ADDED_V11`. No fingerprint changes. Not offered: weights, hurdle
  models, a covariate-dependent dispersion and grow-from-root sweeps.
- **Murray's (2021) log-linear multinomial logistic BART (decision 0021,
  item 2); fit format version 11.** `bart_loglinear_multinomial(X, y)`
  (labels) or `bart_loglinear_multinomial(X, Y)` (an `n × K` count matrix)
  fits `P(j | x) = f_j(x) / sum_l f_l(x)` with `log f_j` a sum of `ntrees`
  trees per category, left unidentified as the paper recommends, and returns
  a `LogLinearMultinomialFit`. The leaf prior is the paper's symmetric
  conjugate mixture of a gamma and an inverse gamma, calibrated exactly
  (`trigamma(c) = a0^2 / ntrees`, `d = exp(digamma(c))`, default
  `a0 = 3.5 / sqrt(2)`, `ntrees = 100`). The sampler is the paper's: a
  gamma latent per row, then each tree by grow, prune, change and swap moves
  (weights 0.25, 0.25, 0.4, 0.1, this package's choice: the paper does not
  state them) with the leaves integrated out, then the leaves from their
  generalized inverse Gaussian and gamma mixture. `log K_nu` is computed by
  the trapezoidal rule on its integral representation and GIG variates by
  exact log-concave rejection, both the package's own. `predict`,
  `fitted`, `class_probabilities`, `credible_interval`,
  `posterior_predictive`, `partial_dependence`, `convergence_diagnostics`,
  `Chains`, `varcount`, `variable_inclusion` and `acceptance_rates` take the
  fit. Fit format 11 adds the fit type (`_TYPES_ADDED_V11`); a record of
  version 1 to 10 holding one is refused as damaged. No fingerprint changes.
  Not offered: weights and grow-from-root sweeps (the paper's count models
  are `bart_loglinear_count`, above).
- **The multivariate model's error scales and device kernels (decision 0021
  item 5a); fit format version 11.** Ported from bartz 0.14.0 (MIT).
  `bart_multivariate` and `MultivariateSampler` take `weights` as an
  `n x K` matrix, one weight per entry (bartz's `error_scale` of shape
  `(k, n)`): row `i` has error precision `D_i P D_i`, `D_i` the diagonal of
  the square roots of its precisions. With a dense `P` a leaf carries the
  `K x K` totals `sum d_a d_b` and `sum d_a d_b r_b` (bartz's `_mv_het`
  kernels); with a diagonal `P`, per-component totals. Weights (one per row
  or per entry) are now accepted with binary components, where they scale the
  latent error, `P(y = 1) = Phi(f sqrt(omega))` (bartz's `step_z` with error
  scales); they were refused before. `predict` and `posterior_predictive`
  describe the model at unit weight. Unit weights give the unweighted chain
  bit for bit, and every chain without these options is unchanged. The
  default priors still ignore the weights (bartz weights its default error
  scale; recorded divergence). `device` (a KernelAbstractions backend) runs
  the row passes as kernels, with the decisions, latent draws and precision
  updates on the host and a fixed reduction order, so a seed gives the same
  chain bit for bit on Metal (`Float32`) and on the CPU backend; the host
  loops sum in another order (in `Float64`, the same trees and leaves within
  `1e-10` in the tests). `predict` and `fitted` take `device` and equal the
  host bit for bit. A list of devices is refused (`NotImplementedError`).
  Fit format 11 adds `MultivariateFit.device` (`_FIELDS_ADDED_V11`; `"host"`
  in a record of version 1 to 10), and `MultivariateFit.weights` may be a
  matrix. No fingerprint changes. Tests: `test/test_fixed_depth_mv_scales.jl`
  (fixtures of bartz's functions run in float64, compared at `1e-11`;
  closed-form conditionals; exact posteriors; Geweke),
  `test/test_fixed_depth_mv_kernels.jl` and `test/gpu/test_metal.jl`.
- **Fixed-depth device lists: the reduction order is tested directly and
  multi-GPU runs are stated as untested (decision 0021 item 5d).** Tests
  only and documentation; no behaviour change. The suite now checks that
  each device's group totals are, bit for bit, the single-device totals of
  the same groups, that the host's Float64 fold is a left fold over the
  devices in list order and their groups in order, and that a seed alone
  reproduces a two-chain fit with a device list (run with 1 and 2 threads).
  The manual and the `FixedDepthSampler` docstring say that runs on several
  physical GPUs are untested (the lists in the tests are CPU-backend
  instances and Metal mixed with the CPU backend). No fit format or pinned
  digest changes.

- **DART's `augment`: latent counts above 2^52 are exact (decision 0020).**
  A node's count of failed split attempts that reaches 2^52 (an eligible
  weight below about 2^-52) is no longer carried as a logarithm and split
  over the groups by Poisson draws; it is drawn exactly as a `BigInt`. The
  count beyond 2^52 is a fresh geometric count (the exponential law is
  memoryless), drawn from its independent binary digits; its split over the
  groups is by successive binomials, each drawn by rejection from an
  envelope that the binomial's log-concavity makes valid, with exact
  comparisons against probabilities computed to at least 100 bits. The
  parts sum to the total, and a group's sum moves to `BigInt` once it would
  pass 2^53. Draws whose per-node counts stay below 2^52 and whose group
  sums stay at most 2^53 are bit for bit as before; no fingerprint and no
  fit format changes (the counts are not saved). The fixed-depth model's
  rule for large counts is unchanged.
- **DART's `augment` (backlog gap 24): Linero's data augmentation of the
  split probabilities; fit format version 10.** `DirichletSplitPrior(;
  augment = true)` replaces the independence Metropolis-Hastings update of
  `s` by Algorithm 1 of Linero (2018, supplement S.2). At every update it
  draws, at each internal node, a geometric number of failed split attempts
  with success probability the weight of the predictors that have a legal
  rule there. It assigns each failed attempt to a predictor without one, in
  proportion to its weight, and draws `s` from the Dirichlet given the
  actual splits plus these counts. The counts are redrawn at every update
  and never kept. Both updates leave the same exact conditional invariant,
  so the model fingerprint is unchanged. `TransitionConfig` gains
  `sparse_augment` (set by `bart`, `resume` and `bart_aft` from the prior),
  serialized only when true, with the suffix `+sparse-augment-1` on the
  transition format and the key last. Fit format 10 adds
  `DirichletSplitPrior.augment` and `TransitionConfig.sparse_augment`
  (`_FIELDS_ADDED_V10`); a record of version 1 to 9 reads with both `false`.
  `augment = true` is refused under the fixed-depth model, whose update is
  always a data augmentation. R BART's `augment = TRUE` (fixed, truncated
  counts added at every grow proposal and kept for the run) is a
  divergence, recorded and not reproduced; `omega` stays refused (decisions
  0019 and 0020). With `augment = false` every fit, draw and fingerprint is
  bit for bit as before.
- **`lab/` leaves the repository.** The wiki, specifications, software
  review, papers and engine checkouts under `lab/` are a local working
  folder of the maintainer and are no longer tracked (`.gitignore` ignores
  `lab/`). The review's benchmark kit and dataset catalogue, which the tests
  and the benchmark kit read, are byte-for-byte copies under
  `test/fixtures/bart-review/`. Docstrings, error messages, the docs, the
  README and the vignettes no longer point to `lab/` paths; code comments
  name a design note instead. No behaviour changes.
- **Benchmark reports in the repository (decision 0020).** The five reports
  whose numbers the README, the docs and the vignettes quote (baseline, M6
  gate and M9 GPU of 2026-11-28; within-chain threading and split-prior cost
  of 2026-11-30) are copied, numbers unchanged, to `benchmark/reports/` with
  an index, and the README, `docs/src/fixed_depth.md`,
  `docs/src/threading.md`, `benchmark/README.md` and vignettes 05, 15 and 16
  cite them by file. Home-directory paths in the checked-in profiler output
  under `benchmark/results/` are replaced by `<repo>/`. No behaviour
  changes.
- **Wave 4 merged into one fit format 9.** The six format-9 branches (bcf
  scales, SoftBart addendum, bartMachine, live updates and the hot deck,
  flexBART, sharded probit BART) share one `_FIELDS_ADDED_V9` and one rule
  refusing a record of version 1 to 8 that holds a type added in version 9
  (`SoftVaryingFit`, `SoftPartialLinearFit`, `ShardedFit` and the internal
  `_MIAForestImputation` and `_HotDeckRecord`), naming the type.
  `BARTSampler(...; missing_values)` and `bart_sharded(...; missing_values)`
  now raise `NotImplementedError` naming the option. The row-worker pool of
  `row_block` waits for its workers to start and compiles a kernel's worker
  method on the chain's task, so a sweep with workers allocates nothing on
  any thread even on a loaded machine (an intermittent failure of the
  zero-allocation test). No fingerprint or pinned draw changes.

- **`bcf`: where the propensity enters, separate covariates of the
  treatment forest, and the half-Cauchy and half-normal scales of Hahn,
  Murray and Carvalho (2020) (backlog gaps 3 and 1, from the approved bcf
  2.0.2 note); fit format version 9.** New keywords of `bcf`: `include_pi`
  (`:control`, the default with a propensity, `:moderate`, `:both`, `:none`),
  `x_moderate` (the treatment forest's covariate matrix),
  `sample_leaf_scale_mu = :half_cauchy` (the prognostic function `m f(x)`
  with `m ~ N(0, 1)` and leaf precision multiplier `delta ~ chi-squared(1)`,
  both drawn from their exact conditionals), `half_cauchy_update = :bcf`
  (bcf 2.0.2's update of `delta`, which does **not** sample the half-Cauchy
  model; offered only to reproduce bcf, decision 0020) and
  `sample_leaf_scale_tau = :half_normal` (the learned coding `b0, b1` with
  the leaf scale divided by the median of `|N(0, 1)|`; `adaptive_coding`
  then defaults to `true`). A logical treatment is accepted as 0/1.
  `cate(fit, X; propensity)` takes the propensity when the treatment forest
  uses it, and `predict`, `credible_interval`, `posterior_predictive` and
  `predictive_interval` take `x_moderate`. `BCFFit` gains
  `propensity_in_tau`, `separate_moderate`, `half_cauchy_update`,
  `mu_multiplier`, `mu_precision` and `half_normal_tau`
  (`_FIELDS_ADDED_V9`); a record of version 1 to 8 loads with the values of
  a fit made without the new options. Defaults are unchanged bit for bit and
  no fingerprint or pinned digest moves.

- **SoftBart's further options, its two formula models and an embeddable
  soft forest (backlog gap 8); fit format version 9.** `bart_soft` gains
  `weights`/`weight_convention` (Gaussian; unit weights reproduce the
  unweighted chain bit for bit), `temperature`, `update_alpha`,
  `update_beta` (tree-shape parameters with priors `U(0.5, 1)` and
  `N+(0, 2^2)`), `update_bandwidth_rate` (`Exponential(0.1)` hyperprior) and
  `update_ntrees`/`ntrees_probability` (an exact reversible-jump move on the
  number of trees for the count prior with halved mass at one tree, with the
  chain's weighted and tempered likelihood and the running fit refreshed;
  no rescaling Jacobian). New: `bart_soft_varying` (`SoftVaryingFit`,
  `varying_coefficients`, `predict(fit, X, z)`), `bart_soft_partial_linear`
  (`SoftPartialLinearFit`, `fit.coefficients`, `predict(fit, X, Z)`; the
  coefficient draw is tempered) and `SoftSampler` (`sample!`,
  `set_response!`, `set_weights!`, `fitted`, `predict`, `sigma`). A
  `SoftFit` has new fields (`tree_alpha`, `tree_beta`, `bandwidth_rate`,
  `ntrees`, `ntrees_probability`, `temperature`, `weights`,
  `weight_convention`; `_FIELDS_ADDED_V9`), filled with the values of a fit
  without the options when a record of version 1 to 8 is read; the two new
  fit types need version 9. A probit soft fit refuses weights and
  `temperature != 1`. No fingerprint or pinned draw changes; a default
  `bart_soft` chain is bit-identical to before. The derivation of the
  weighted conditionals is a draft awaiting review.

- **bartMachine's interaction constraints, mean and random-forest
  imputation and workflow functions on the MIA model (backlog gaps 13 and
  14); fit format version 9.** `bart_mia` takes `interaction_constraints`
  (vectors of model-matrix columns by number or name; bartMachine's path
  rule as part of the rule prior, so the moves keep exact ratios),
  `impute_mean` (training means at fit and prediction) and `impute_forest`
  with `forest_options` (copies `<name>_imp` from an rfImpute-style
  proximity imputer that uses the response at fit and a missForest-style
  chained imputer at prediction, on DecisionTree.jl, a new **weak
  dependency** loaded with `import DecisionTree`; the out-of-bag proximity
  normalisation is the package's own, so values do not match bartMachine
  draw for draw). `predict(::MIAFit, X; rng)` sets the prediction-time
  imputation generator (default: seeded from the fit). New exports:
  `inclusion_replicates` (`investigate_var_importance`),
  `permutation_selection_cv` (`var_selection_by_permute_cv`),
  `rmse_by_ntrees` (`rmse_by_num_trees`), `covariate_importance_test`
  (`cov_importance_test`, a covariate set permuted jointly as the paper
  does, null statistics computed like the observed one),
  `linearity_test`, `error_assumptions` (`check_bart_error_assumptions`,
  with Royston's Shapiro-Wilk test) and the MLJ model `MIARegressor`.
  `permutation_selection` and `interaction_detection` also take
  `interaction_constraints` (kept in every refit) and the imputation
  keywords. Divergences from bartMachine 1.4.2 are recorded in the parity
  report. **Fit format 9**: `_FIELDS_ADDED_V9` adds
  `MIAFit.interaction_constraints` and the MIA design's `means` and
  `forest` (a new type `_MIAForestImputation`), `nothing` in records of
  versions 1 to 8; no fingerprint or pinned draw changes.

- **Replacing a predictor, the response or the offsets in a live sampler
  (backlog gap 16).** New: `set_predictor!(sampler_or_samplers, x; column,
  mode = :reject, update_cutpoints = false)`, dbarts 0.9-34's `setPredictor`
  and `updatePredictorPerObservationJointly`: `:reject` installs only if every
  tree stays in the support of the tree prior, `:force` collapses subtrees
  with a child below `min_leaf_n` rows into their occupancy-weighted mean,
  `:partial` installs row by row in a random order drawn from the first
  sampler's own stream; several samplers are matched by feature name and
  decided together; `update_cutpoints` rebuilds `UniformGrid` grids with
  their count fixed (other grids refused). Updates are atomic. `set_response!`
  and `set_offset!` take `update_scale = false` (with `true`, dbarts'
  `setResponse`/`setOffset(updateScale = TRUE)`: the response transform is
  refitted, `sigma` and `lambda` held in original units); `set_offset!`
  also takes a number. `BARTSampler`'s `data` and `model` fields are no
  longer `const`. No fingerprint or pinned draw changes.
- **The hot deck inside `bart` (backlog gap 6); fit format version 9.**
  New: `bart(X, y; missing_values = :hotdeck)` for a matrix with `missing`
  or `NaN` entries, in R BART's order: grids from each column's observed
  values, the default `sigest` from the complete rows, then a hot-deck
  imputation per chain from a stream of its own, fixed while the chain
  samples; probes equal to `X` share it, other probes are imputed from their
  own rows. The model records `missing_predictors = :hotdeck_per_chain` (a
  new value; existing fingerprints are unchanged), and `fit.imputation`
  holds the imputed values; `resume`, `warmup_draws`, `tree_nodes`,
  `leaf_membership`, `projection_weights` and `partial_dependence` use each
  chain's own completed rows. `predict` refuses missing values (R BART routes
  them right; recorded as a divergence). Without any missing value the fit
  is the plain one, bit for bit. **Fit format 9**: `_FIELDS_ADDED_V9` adds
  `BARTFit.imputation` (`nothing` in records of version 1 to 8).
- **Observation-weights specification:** the closing section of
  `observation-weights-models.md` now reads as its signed-off amendment 1
  describes (`bart_fixed_depth` and `bart_multivariate` take weights on the
  host). No code change.

- **flexBART's sparse Dirichlet prior, probit and logit outcomes and
  variance ensemble in `bart_flex` (backlog gap 5); fit format version 9.**
  New keywords: `sparse` (off by default; flexBART's default is on),
  `sparse_a`, `sparse_b` (the `Beta(0.5, 1)` prior on `eta / (1 + eta)`, one
  `theta` and `eta` per ensemble, updated where flexBART updates them, with an
  exact correction because the package's variable law is normalised over the
  predictors that have a rule); `outcome = ProbitOutcome()` (Albert-Chib) or
  `LogitOutcome()` (exact Pólya-Gamma augmentation, not flexBART's
  approximate Laplace scheme), with flexBART's default leaf priors, and
  `predict` returning probabilities for one or several ensembles;
  `variance_ensemble` (names or `:all`), a heteroskedastic model with
  `log σ²(x)` a sum of trees, sampled exactly by a joint structure-and-leaf
  step with Laplace proposals, with `conditional_variance(::FlexFit, X)`
  and heteroskedastic `posterior_predictive`. *Behaviour change*:
  `leaf_mean`, `nu` and `calibration_q` now default to `nothing` (0, 3 and
  0.9 for the homoskedastic Gaussian model, as before); `nu`,
  `calibration_q` and `sigest` are refused for binary and heteroskedastic
  models, `sparse = true` with `nest_variables = true` is refused, a binary
  response with one label is refused unless `leaf_mean` is given, and
  `sigma(fit)` of a binary or heteroskedastic fit is an error (its `sigma`
  field holds `NaN`). A homoskedastic Gaussian fit without the sparse prior
  draws the same values as before. **Fit format 9**: `_FIELDS_ADDED_V9` adds
  to `FlexFit` `outcome` (`:gaussian` in records of versions 1 to 8),
  `variance_ensemble` (empty), `sparse` (`false`), `sparse_a`, `sparse_b`
  (0.5, 1), and the empty arrays `split_probabilities`, `concentration`,
  `sigma_fitted_mean` and `probe_sigma`. No pinned digest moved. flexBART's
  departures (the lost term restriction of its several-ensemble
  heteroskedastic sparse update, its inert sparse prior under `nest_v`, the
  crash of its heteroskedastic fits under `nest_v`, the permanent exclusion
  of an underflowed coordinate, the slope ensembles' variance defaults) are
  recorded as divergences, not copied.

- **R BART's `rs.pbart`, `stratrs` and `srstepwise` (backlog gap 31); fit
  format version 9.** New: `bart_sharded(X, y; nshards, shards, outcome,
  cutpoints, ...)` returning a `ShardedFit`, divide-and-combine probit BART
  (`rs.pbart`): stratified shards, one probit `bart` fit per shard on one
  full-data cutpoint grid with a common offset, and equal-weight pooling of
  the shard draws (`predict`, `predict_latent`, `fitted` from each row's own
  shard; the chain summaries refuse a `ShardedFit` and point to `fit.fits`).
  The pooled draws are documented as the mixture of the shard posteriors, not
  the full-data posterior. `stratified_shards(y, nshards; bands)` (`stratrs`)
  deals each stratum (distinct values, or quantile bands) round the shards
  from a random start. `survival_regression(X, times, status; distribution)`
  returning a `SurvivalRegressionFit`: maximum likelihood for `survreg`'s
  accelerated failure time models (Weibull, exponential, Rayleigh, log-normal,
  log-logistic and the untransformed laws) with right censoring.
  `stepwise_survival(X, times, status; enter, stay, distribution)` returning
  a `StepwiseSelection`: classical forward-backward selection with two-sided
  Wald tests that always terminates. Recorded divergences from the engine,
  not copied: `stratrs` sending a stratum of one row to shard 2 and its
  `P > 0` collapsing to two strata, `rs.pbart`'s offset 0 default (offered as
  `ProbitOutcome(offset = 0)`) and constant-column cutpoint; `srstepwise`'s
  rank-based (column-order dependent) choices, one-sided tests, misaligned
  removal p-values, its errors with one selected variable or one candidate,
  and its endless cycles. **Fit format 9**: adds the fit type `ShardedFit`
  (a record of versions 1 to 8 holding one is damaged); `_FIELDS_ADDED_V9`
  is empty for this change. No fingerprint or pinned digest moved.

- **bartBMA's calibration of lambda corrected; probit, exact and Gibbs
  intervals for f(x), treatment effects, the spike-and-tree prior and three
  search options (backlog gap 20); fit format version 8.** *Behaviour
  change*: `bart_bma` now calibrates `lambda` as bartBMA 1.0 does
  (specification addendum 1): `sigma_hat^2 q / nu` with `q` the lower-tail
  `calibration_q` quantile of a non-central chi-squared distribution with
  non-centrality 1. The previous value (the central calibration the approved
  page described) was about 1/14 of the engine's at the defaults, so every
  score, weight, prediction and interval of a default `bart_bma` fit changes;
  `calibration = :central` gives the old value. New: `outcome =
  ProbitOutcome()` (fixed latents `±3.1`, `predict` returns probabilities,
  `predict_latent`); `credible_interval(::BMAFit)` (previously refused) and
  `predictive_interval`/`predict` with `method = :exact` or `:gibbs` (the
  post-hoc Gibbs sampler with bartBMA's new-initial-value start and the exact
  full conditional of the noise variance; `nburn`, `nsave`, `seed`, `rng`);
  `cate(::BMAFit, X)` and `ate(::BMAFit, X; rows)` (exact individual and
  sample-average treatment effects, CATT and CATNT through `rows`);
  `tree_prior = :spike_and_tree` (a proper version of bartBMA's prior;
  `spike_hyperprior`, `spike_p`, `spike_a`, `spike_b`, `spike_poisson`);
  `rebuild_rules`, `carry_shorter`, `less_greedy`. `alpha` and `beta` now
  default to `nothing` (0.95 and 2 under the default prior). Refused with an
  error naming what was received: keywords of the prior or method not in
  use, a probit offset, probit intervals and treatment effects. **Fit format
  8**: `_FIELDS_ADDED_V8` adds `BMAFit.calibration` (`:central` in records of
  versions 1 to 7, which is what they used), `outcome`, `tree_prior`,
  `spike` and `ystar` (`nothing`; such a fit refuses the Gibbs sampler). No
  pinned digest moved (no `BMAFit` is pinned).

- **DART's `omega` is refused (decision 0019, item 5).** R BART 2.9.x accepts
  `omega` for its sparse prior but it has no effect there, so the package
  does not take it. Passing `omega` to `DirichletSplitPrior`, `BARTSampler`,
  `bart` (any outcome), `bart_multinomial`, `bart_survival`,
  `bart_competing_risks`, `bart_recurrent`, `bart_aft`,
  `gaussian_model_config`, `probit_model_config` or `logit_model_config`
  (and the models that share their sampler or keyword check, such as
  `bart_heteroskedastic` and `bart_random_effects`) raises an `ArgumentError`
  naming the value and stating the reason; before, it was a generic
  unsupported-keyword error or a `MethodError`. Any other unknown keyword of
  `DirichletSplitPrior` is now an `ArgumentError` naming it (was a
  `MethodError`). No format change.
- **Fixed-depth sampler with its rows split across several devices (backlog
  gap 21, second half; bartz's `num_data_devices`).** `device` of
  `FixedDepthSampler` and `bart_fixed_depth` (and of `predict`/`fitted` of a
  `FixedDepthFit`) accepts a vector or tuple of KernelAbstractions backends.
  The kernel's work groups are divided into contiguous blocks, one per
  device; each device sums its rows by leaf and the host adds the group
  totals in the single-device order, so a seed gives the chain of one device
  bit for bit (checked on up to four CPU-backend instances, and on Metal
  mixed with the CPU backend). An empty list, an element that is not a
  KernelAbstractions backend (including `nothing`), and a list longer than
  the number of work groups (one per 4096 rows) are refused with an
  `ArgumentError` naming what was received; weights with a list are refused
  as with one device. No fit or transition format change: `fit.device`, an
  existing string, names the backends. No pinned digest moved.
- **Subset split rules in particle Gibbs (backlog gap 10, item 3); fit
  format version 7.** `bart_particle_gibbs(X, loglik; categorical, ...)`, or
  `X` given as a table, grows trees whose rules split a categorical
  predictor by a subset of its levels (PyMC-BART's `SubsetSplitRule`), with
  the rule prior of `bart_flex` and its keywords (`ordered`,
  `missing_level`, `adjacency`, `graph_cut`, `nest_variables`, `nest_option`,
  `nest_levels`, `alpha`, `beta`, `cutpoints`). The result is a
  `ParticleGibbsFit` whose `predict`, `credible_interval`,
  `submodel_importance`, `varcount`, `variable_inclusion`,
  `partial_dependence` (rows passed as `X`), `convergence_diagnostics`,
  `acceptance_rates`, `save_fit` and `load_fit` handle the new trees. Refused
  with an error naming what was received: several outputs,
  `separate_trees`, `adapt_split_variables`, the cutpoint prior's
  `max_depth`, `min_leaf_n`, `variable_weights`, `feature_names` and
  starting `trees`, the subset keywords with a matrix and no `categorical`,
  and subset rules in `ParticleGibbsSampler` and `bart_prior` (Turing's
  `PGBART`). **Fit format 7**: `_FIELDS_ADDED_V7` adds
  `ParticleGibbsFit.subset_forests` (`nothing` in records of versions 1 to
  6), and the fit's `ensemble` may be a `_PGSubsetEnsemble`; a record older
  than 7 that holds either is refused as damaged. No fingerprint, canonical
  string or pinned digest changes, and cutpoint fits draw as before. Also
  fixed: in `bart_particle_gibbs` with `adapt_split_variables = true` and
  chains on threads, each chain's split-proposal weights were assigned to a
  variable shared by the chains' tasks (the function's `weights` keyword);
  it is now local to the chain.

- **One fit format 6 and transition format 6 for backlog gaps 4, 9 and 22
  (merge before release).** The branches of gaps 4 (`bart_composite`), 22
  (XBART's options) and 9 (`row_block`) each bumped the fit format to 6; they
  were merged into one version 6 whose `_FIELDS_ADDED_V6` is the union of
  their lists (`TransitionConfig`: `nosplit_penalty`, `row_block`;
  `BCFFit`: `nosplit_penalty_mu`, `nosplit_penalty_tau`, `adaptive_coding`,
  `b0`, `b1`, `arm_variances`, `sigma1`) together with gap 4's new type: a
  record of versions 1 to 5 loads with every new field empty, and one that
  holds a new field or a `CompositeFit` is refused as damaged. Gap 22's
  provisional transition format `bart-transition/gfr-nosplit-1` is numbered
  **`bart-transition/6`** (same keys); a subsample without a multiplier stays
  in format 5. Gap 9's `+row-block-1` stays a suffix that combines with every
  numbered format 1 to 6 (for example `bart-transition/6+row-block-1`).
  Pins: the gap 22 pin `7cff4511...` (format `gfr-nosplit-1`) is replaced by
  `ebe07a54...` (format 6, the same configuration), because the format
  string is part of the canonical string; a new pin `cbafa616...` records
  `ngfr`, a subsample, a multiplier and a row block at once
  (`bart-transition/6+row-block-1`). Gap 9's pin `6e4c5f23...` and every pin
  on `main` are unchanged.

- **`bart_composite` and `CompositeFit` (backlog gap 4, StochTree's composed
  `bart()`); fit format version 6.** One model composing a mean forest
  (constant leaves, or leaf regression on `basis`), additive random effects
  (`groups`, `rfx_basis`) and a variance forest (`ntrees_variance`), with a
  Gaussian or probit outcome; random effects under probit are new. Probit
  with a variance forest, a leaf basis or weights, other outcomes and a model
  without a mean forest are refused with `NotImplementedError`. With a
  component switched off the draws are those of `bart`, `bart_basis`,
  `bart_random_effects` or `bart_heteroskedastic`, bit for bit; those entry
  points are unchanged. The readers are methods of `predict`, `fitted`,
  `random_effects`, `conditional_variance`, `basis_coefficients`, `sigma`,
  `leaf_scale`, `credible_interval`, `posterior_predictive`,
  `predictive_interval` and the shared verbs. Fit format **6**: the new fit
  type; `_FIELDS_ADDED_V6` is empty for this gap (no field of an existing
  type changes), and a record of an older version that holds a
  `CompositeFit` is refused. No fingerprint or canonical string is added and
  no pinned digest moves. The API choice is the draft decision 0018 in the
  wiki.

- **XBART's options (backlog gap 22).** `grow_from_root!`, `bart` and `bcf`
  take a no-split multiplier (`nosplit_penalty`; `nosplit_penalty_mu`,
  `nosplit_penalty_tau` in `bcf`) that multiplies the weight of "no split"
  in the grow-from-root sweeps (He, Yalov and Hahn 2019, section 3.1); it
  changes the warm start only. `bcf(...; adaptive_coding = true)` learns
  the coding `b0, b1 ~ N(0, 1/2)` of a binary treatment by an exact Gibbs
  step and `bcf(...; arm_variances = true)` one noise variance per arm
  (Krantsevich, He and Hahn 2023, section 3.1). New export `predict_gp`:
  the local Gaussian-process extrapolation of Wang, He and Hahn (2024) for
  Gaussian `BARTFit`s. **Fit format 6**: `_FIELDS_ADDED_V6` adds
  `TransitionConfig.nosplit_penalty` (1.0 in older records) and
  `BCFFit.nosplit_penalty_mu`, `nosplit_penalty_tau` (1.0),
  `adaptive_coding`, `arm_variances` (false), `b0`, `b1`, `sigma1`
  (nothing); records of versions 1 to 5 load, and one older than 6 that
  holds one of them is refused as damaged. **New transition format
  `bart-transition/6`** for a run whose multiplier is not one (the keys of
  format 2, then `num_features_subsample`, null when absent, and
  `nosplit_penalty`, after `ngfr`; named `gfr-nosplit-1` on the branch and
  numbered at the merge, entry above). Every configuration with the multiplier at one keeps its
  format and digest; no pinned digest moved, and every default is bit for
  bit unchanged.

- **Within-chain threading: `bart(...; row_block)` and
  `BARTSampler(...; row_block)` (backlog gap 9).** With a positive integer
  `B` the row work of each tree's update (the add-back and leaf statistics,
  the partition of a grow, the merge of a prune, the legal range of the
  drawn variable, the subtraction of the new fit) is shared among a pool of
  worker tasks in blocks of `B` rows of a node. The partition, the merge,
  the range and the subtraction give the serial results bit for bit; the
  leaf statistics of a node of more than `B` rows are summed block by block
  and the block sums added in block order, so the draws depend on `B` and
  not on the number of threads (checked at 1, 2 and 4 threads). The default
  `row_block = nothing` runs the serial sweep as before: no pinned digest
  moved. **Transition format:** a configuration with the option is written
  with the key `row_block` after `seed` and the suffix `+row-block-1` on the
  format it would otherwise have (`bart-transition/1+row-block-1` and so
  on), pinned at `6e4c5f23...` for the reference transition with
  `row_block = 4096`; every other configuration keeps its format and
  digest. **Fit format 6:** `_FIELDS_ADDED_V6` adds
  `TransitionConfig.row_block`, `nothing` in a record of versions 1 to 5.
  `resume` inherits the parent's block; the models built on the sampler
  refuse the keyword.

- **One fit format 5 and numbered transition formats 4 and 5 for backlog
  gaps 7, 10, 11 and 12 (merge before release).** The four branches were
  developed in parallel from fit format 4 and each bumped it to 5 with its
  own `_FIELDS_ADDED_V5`. Version 5 was never released, so there is one
  version 5 whose field list is the union of the four (`src/serialization.jl`):
  `TransitionConfig.parent_transition_sha256`, `initial_state_sha256` and
  `num_features_subsample`; `BARTFit.final_state`; `ngfr` and
  `num_features_subsample` in `BasisFit`, `RandomEffectsFit` and
  `CloglogFit`, with `variance_num_features_subsample` in
  `HeteroskedasticFit`; `ngfr`, `num_features_subsample_mu` and
  `num_features_subsample_tau` in `BCFFit`; `noutputs`, `separate_trees`,
  `tuning_batch` and `split_proposal` in `ParticleGibbsFit`;
  `split_probabilities`, `concentration`, `weights`, `weight_convention` and
  `leaf_variance` in `FixedDepthFit`; `weights` and `weight_convention` in
  `MultivariateFit`. Records of versions 1 to 4 load with every one of them
  empty; a record older than version 5 that holds one is refused as damaged.
  The branches' upgrade and strip helpers are one implementation:
  `_FIELDS_ADDED` lists each version's fields, `_upgrade_added!` supplies
  them, and the tests' `_strip_added_fields!(node, version)` deletes those
  added after `version` (replacing `_strip_v4_fields!` and
  `_strip_v5_fields!`). The two suffix-named transition formats join the
  numbered series: `bart-transition/resume-1` (a resumed run) is now
  **`bart-transition/4`** and `bart-transition/gfr-subsample-1` (a
  grow-from-root feature subsample) **`bart-transition/5`**. The two never
  combine, nor either with format 3: a resumed run and a supplied ensemble
  refuse grow-from-root sweeps, which a subsample requires. The resumed
  pin introduced on the gap-12 branch moves from `788b9685...` to
  `f3f70a48...` with the rename; format 5 is pinned at `d5f6e7e5...`. No
  pin on `main` moved. `resume` now names `num_features_subsample` among
  the refused keywords; a parent made with grow-from-root sweeps and a
  subsample resumes with `ngfr = 0` and no subsample.

- **`resume(fit::BARTFit; nsave, nburn = 0, nthin, seed, rng, retain, probes,
  keep_burnin, check_every)` (superset gap 12, StochTree's
  `previous_model_json`).** Continues the chains of a fit, in memory or
  loaded: a new run with its own seed (a seed equal to the parent's is
  refused) whose chain `c` starts at the final state of the parent's chain
  `c` and runs the parent's model and kernel. Every `BARTFit` now records that state
  in a new field `final_state` (trees and leaf values, `sigma2`, `tau2`, the
  Dirichlet split state), whatever `retain` says. **Fit format version 5**
  (`_FIELDS_ADDED_V5`, `src/serialization.jl`) adds `BARTFit.final_state`
  and `TransitionConfig.parent_transition_sha256` and
  `initial_state_sha256`; a record of versions 1 to 4 is read with all
  three `nothing` and its fingerprints unchanged, and cannot be resumed.
  A resumed run has `initialization = :resumed` and the new canonical
  transition format **`bart-transition/4`** (developed as `bart-transition/resume-1`, renamed at the format-5 merge) (the keys of
  `bart-transition/2` and the two digests after `initialization`); every
  other transition keeps its format and digest, and no pin moves. Other fit
  types raise `NotImplementedError`. Tests comparing a fresh `BARTFit` with
  a record older than version 5 now compare it without its final state
  (`_without_final_state`), since such records do not hold one.

- **Grow-from-root warm starts in the M7 models, and feature subsampling
  (backlog gap 11).** `ngfr` in `bart_basis` (and `grow_from_root!` on a
  `BasisSampler`), `bcf`, `bart_random_effects`, `bart_heteroskedastic` and
  `bart_cloglog`, each with the split weights of its own leaf prior and
  likelihood; `num_features_subsample` (StochTree's option) in `bart`,
  `grow_from_root!` and those models (`num_features_subsample_mu` and
  `_tau` in `bcf`, `variance_num_features_subsample` in
  `bart_heteroskedastic`). A sampled leaf scale with `ngfr > 0` is refused,
  as in `bart`. **Fit format version 5** adds, in `_FIELDS_ADDED_V5`
  (`src/serialization.jl`): `TransitionConfig.num_features_subsample`;
  `ngfr` and `num_features_subsample` in `BasisFit`, `RandomEffectsFit` and
  `CloglogFit`, with `variance_num_features_subsample` in
  `HeteroskedasticFit`; `ngfr`, `num_features_subsample_mu` and
  `num_features_subsample_tau` in `BCFFit`. A record of versions 1 to 4 is
  read as a fit without warm-start sweeps (`ngfr = 0`, no subsample); one
  that holds a version-5 field is refused as damaged. **Transition format
  `bart-transition/5`** (developed as `bart-transition/gfr-subsample-1`, renamed at the format-5 merge): the keys of `bart-transition/2` with
  `num_features_subsample` after `ngfr`, used only when a subsample is set;
  every other configuration keeps its format and digest, and no pin moves.
  With `ngfr = 0` (the default) every model draws exactly what it drew
  before.

- **PyMC-BART's particle-Gibbs extensions (backlog gap 10).**
  `submodel_importance(fit::ParticleGibbsFit; method = :vi | :backward |
  :backward_vi, fixed, samples, level, output)` ranks predictors and scores
  nested submodels by the squared correlation of their predictions with the
  full model's (PyMC-BART's `compute_variable_importance`). The submodels are
  not refitted: their predictions come from Friedman's partial-dependence
  traversal of the posterior trees, which reproduces PyMC-BART 0.13.1's
  submodel predictions to 1e-11. The draws it compares are seeded by
  default (`seed = 1`). `ParticleGibbsSampler` and `bart_particle_gibbs`
  take `noutputs` and `separate_trees`: several outputs with shared trees
  (one value per output in each leaf) or with each output's own trees; the
  likelihood then receives an `n × noutputs` matrix. `bart_particle_gibbs`
  takes `batch = (burn-in, sampling)` and `adapt_split_variables`. The
  adaptation is a split-variable proposal adapted during burn-in, with its
  prior-to-proposal ratio in the particle weights, so the target is
  unchanged. PyMC-BART's uncorrected adaptation is not offered. **Fit format
  version 5** adds `ParticleGibbsFit.noutputs`, `separate_trees`,
  `tuning_batch` and `split_proposal` (`_FIELDS_ADDED_V5`). A record of
  versions 1 to 4 is read with one output and no options. Default runs are
  unchanged bit for bit. Linear and mixed leaves are not offered, because
  PyMC-BART's documentation does not state the leaf model. Subset split
  rules in particle Gibbs are not yet implemented.

- **bartz's options on the fixed-depth and multivariate models (backlog gap
  7).** `FixedDepthSampler` and `bart_fixed_depth` take `split_prior`
  (`FixedSplitPrior`; `DirichletSplitPrior` with `min_leaf_n = 0`, updated
  by bartz's exact data augmentation), `min_leaf_n = 0` (empty leaves, under
  the globally conditioned prior only), `weights` with `weight_convention`
  (host loops only; refused with a `device`) and `sample_leaf_scale`.
  `MultivariateSampler` and `bart_multivariate` take `weights` (one per row,
  continuous components). Defaults are unchanged bit for bit; unit weights
  give the unweighted chain. A `GaussianModelConfig` now accepts
  `min_leaf_n = 0`, and a `DirichletSplitPrior`, with
  `constraint_policy = :globally_conditioned_prior` when `min_leaf_n = 0`;
  the pointer-based samplers still refuse both (through `TreePrior`). **Fit
  format version 5** adds `_FIELDS_ADDED_V5` (`src/serialization.jl`):
  `FixedDepthFit.split_probabilities`, `concentration`, `weights`,
  `weight_convention` and `leaf_variance`, and `MultivariateFit.weights` and
  `weight_convention`; a record of version 4 or older is read with them
  empty (`nothing`, and `:none` for the convention). No canonical model or
  transition format changed; no pinned digest moved.

- **One fit format 4 and one `bart-gaussian-model/4` for the shared verbs,
  the superset gaps and the sampled leaf scales (merge before release).**
  The three were developed in parallel, and each bumped the fit format from
  3 to 4 with its own fields; two of them introduced a
  `bart-gaussian-model/4` with different keys. Neither was released, so they
  are merged into one version of each. **Fit format version 4** adds, in one
  list (`_FIELDS_ADDED_V4`, `src/serialization.jl`):
  `FixedDepthFit.move_counts`; `TransitionConfig.initial_trees_sha256`;
  `GaussianModelConfig.offset_sha256`; the leaf-variance prior
  (`leaf_variance_prior`, `leaf_variance_shape`, `leaf_variance_scale`) of
  `GaussianModelConfig`, `ProbitModelConfig` and `LogitModelConfig`;
  `BARTFit.offset`, `BARTFit.warmup` and `BARTFit.leaf_variance`;
  `BasisFit.leaf_variance`; `BCFFit.mu_leaf_prior`, `tau_leaf_prior`,
  `mu_leaf_variance` and `tau_leaf_variance`; `MultivariateFit.missing`. A
  record of versions 1 to 3 is read with each of them empty (`nothing`, and
  `:fixed` for the leaf-variance prior), which reproduces its fingerprints
  (`test/fixtures/fit-format-v3/` still loads with its recorded ones); such
  a record that holds any of them is refused as damaged.
  **`bart-gaussian-model/4`** is one layout: the keys of format 3 followed
  by `offset_sha256`, `leaf_variance_prior`, `leaf_variance_shape` and
  `leaf_variance_scale`, all four always present, used when a model has
  per-row offsets, a sampled leaf variance or both. A model with neither
  keeps format 2 or 3 and its digest; no pin of a released configuration
  moves. Two pins added by the unmerged branches move, because the layout
  they pinned no longer exists: the offset model of `test_fingerprints.jl`
  (`3f7d6d53...` to `7b423eb3...`, now with the three leaf-variance keys at
  `:fixed`) and the sampled-leaf-scale model of `test_leaf_scale.jl`
  (`8fd2310c...` to `4d477669...`, now with `offset_sha256: null`). A pin
  for both options together is added (`187e4b47...`). `bart-probit-model/2`,
  `bart-logit-model/2` (sampled leaf scale only; per-row offsets are refused
  for binary outcomes) and `bart-transition/3` (supplied starting ensemble
  only) had no collision and are unchanged. Combinations: `bart(...; offset,
  sample_leaf_scale)` is the chain of `y - offset` draw for draw;
  `keep_burnin` with a sampled leaf scale keeps its draws too
  (`warmup_draws(fit).leaf_variance`); `partial_dependence` of a fit with
  offsets describes its tree ensemble without them, for one variable, two
  variables and supplied rows alike (before, the two-variable and supplied-
  row forms raised the missing-offset error); `convergence_diagnostics` and
  `Chains` of a `BasisFit` or `BCFFit` include a sampled leaf scale
  (`leaf_scale`, `mu_leaf_scale`, `tau_leaf_scale`); `tree_deviance` refuses
  a sampled leaf scale with `NotImplementedError` (its deviance has no term
  for the leaf-variance prior). Tests: `test/test_feature_interactions.jl`.

- **Shared summarising verbs for every fit type and two-variable partial
  dependence (superset-audit gaps 2 and 17).** `partial_dependence` (with
  ICE curves) for the basis, random-effects, heteroskedastic, BCF (of the
  CATE), cloglog, multinomial, fixed-depth, multivariate, soft, flex, MIA,
  BART-BMA (point prediction, no bands) and particle Gibbs fits, computed
  from the draws of `predict`; `partial_dependence(fit, (v1, v2))` on a
  product grid for every one of these and `BARTFit` (dbarts' `pd2bart`),
  with a heatmap recipe; an `X` keyword to average over rows other than the
  training rows. `convergence_diagnostics` and MCMCChains `Chains` for every
  MCMC fit, on `sigma`, the mean of the regression function over the
  training rows (`mean_f`) and, for BCF, the ATE. `varcount` and
  `variable_inclusion` for the fixed-depth, multivariate and particle Gibbs
  fits (`varcount` also for soft and flex fits); `acceptance_rates` for the
  fixed-depth, multivariate, particle Gibbs, soft and flex fits. A verb that
  is not defined for a fit type (for example `credible_interval(::BMAFit)`,
  any verb on a time-to-event fit other than through its `BARTFit`) raises
  an `ArgumentError` saying why, not a `MethodError`.
  `partial_dependence(::BARTFit)` gains `X` and a default `ngrid = nothing`
  (20 for one variable). **Fit format version 4:** a `FixedDepthFit` gains
  the field `move_counts` (grow and prune moves per chain after burn-in); a
  version 3 record of one is read with `move_counts = nothing`. No sampling
  changes: no fingerprint or pinned draw moves.

- **Masked responses in the multivariate model (superset gap 25).**
  `bart_multivariate(...; missing)` and `MultivariateSampler(...; missing)`,
  ported from bartz 0.14.0: a Bool vector masks whole rows, an `n × K` Bool
  matrix masks single entries (and makes the error precision diagonal, as
  bartz's `DiagWishart`; a dense `error_precision` is then refused). Masked
  values may be anything, including `NaN`; the default offset, leaf scale and
  error variance are computed from the observed entries. `MultivariateFit`
  gains the field `missing` (`nothing` without a mask and in records of
  format versions 1 to 3). A mask with no masked entry gives the unmasked fit
  bit for bit.

- **Posterior predictive draws for cloglog, multinomial and multivariate
  fits (superset gap 19).** `posterior_predictive(::CloglogFit, X)` and
  `posterior_predictive(::MultinomialFit, X)` return category labels drawn
  from each retained draw's class probabilities; `posterior_predictive(
  ::MultivariateFit, X)` returns `(nsave, nchains, nrows, K)` outcome vectors
  drawn jointly from `N_K(mean, P^-1)`, binary components thresholded from
  their latents.

- **`tree_deviance` (superset gap 26).** BART.jl's posterior tree deviance
  (`ptd`, commit `6aaaf428`, MIT) for Gaussian `BARTFit`s: minus twice the
  log marginal likelihood with the leaf values integrated out, plus the log
  tree prior and the log noise prior, per retained draw. Adapted to hard
  trees, observation weights and the package's priors; BART.jl's probit
  variant is not ported (its likelihood term ignores the response), and a
  Dirichlet split prior is refused. Notice in `THIRD_PARTY_NOTICES.md`.

- **Fiedler-vector cuts and prior tree draws in `bart_flex` (superset gaps
  23 and 29).** `graph_cut = :fiedler` and `:spanning_tree_fiedler` (before:
  `NotImplementedError`) cut a connected network by the sign of the Fiedler
  vector of the induced graph or of a uniform spanning tree; the vector is
  drawn uniformly on the unit sphere of its eigenspace, the package's own
  convention where flexBART's is not established, so the cut law does not
  depend on the eigen-solver. `flex_prior_draws(X; ndraws, ...)` draws trees
  from `bart_flex`'s tree prior and returns leaf, singleton and empty-leaf
  counts, leaf sizes, rule counts and the co-clustering kernel (flexBART's
  `rflexBART`).

- **`bart(...; keep_gfr, keep_burnin)` and `warmup_draws` (superset gap 28).**
  StochTree's options: a draw is also kept after each grow-from-root and
  each burn-in sweep (the noise standard deviation, the tree statistics, and
  the trees and training-row draws when retained), apart from the `nsave`
  retained draws, which, like the chain, are unchanged. `warmup_draws(fit[,
  Xnew])` reads them. `BARTFit` gains the field `warmup` (`nothing` unless
  requested, and in records of format versions 1 to 3). Off by default.

- **`bart_aft(...; tau_numerator)` (superset gap 27).** R BART `abart`'s
  `tau.num`, from the approved survival specification: the leaf standard
  deviation becomes `tau_numerator / (k sqrt(ntrees))` in log-time units
  (the log times are scaled by `2 tau_numerator` instead of their range; the
  noise prior is unchanged). The default is unchanged.

- **`bart(...; offset)` for Gaussian fits (superset gap 18).** Known per-row
  offsets, `y_i = offset_i + c + s f(x_i) + e_i`, with the semantics of
  `set_offset!`: the response transform and the default `sigest` are
  calibrated on `y - offset`, and the chain is the chain of `y - offset`
  draw for draw. The fitted values include the offsets; `predict`,
  `predict!`, `posterior_predictive(!)`, `credible_interval` and
  `predictive_interval` of a `BARTFit` take `offset` (required for a fit made
  with offsets, refused for a binary fit). `BARTFit` gains the field
  `offset`, and `GaussianModelConfig` the field `offset_sha256` (canonical
  format `bart-gaussian-model/4` only when offsets are given, merged with
  the sampled leaf scale's `/4`, see the reconciliation entry above; every
  other configuration keeps its format and digest). Fit format 4 reads older
  records with both empty. `bart(...; offset)` no longer raises the
  forwarded-keyword `ArgumentError`. Refused: binary outcomes and
  `retain = :probes` with offsets.

- **Tree inspection and a supplied starting ensemble (superset gap 15).**
  New exports `retained_trees` (the ensemble of one retained draw as
  `Tree`s), `tree_nodes` (a node table of retained or live trees with the
  number of rows reaching each node), `leaf_membership` (the leaf each row
  falls in, per tree and draw) and `projection_weights` (a leaf
  co-membership kernel). `bart(...; initial_trees)` starts every chain from
  supplied trees. `TransitionConfig` gains the field `initial_trees_sha256`
  and the value `initialization = :supplied_ensemble`; such a run's canonical
  transition string has the new format `bart-transition/3`, and every other
  run keeps its format and digest, so no pinned digest or draw moves.
  **Fit format version 4:** fields added since version 3 are listed in
  `_FIELDS_ADDED_V4` (`src/serialization.jl`); a record of versions 1 to 3
  is read with them empty (`nothing`), which reproduces its fingerprints
  (`test/fixtures/fit-format-v3/` was written before the change).

- **Sampled leaf scales (backlog gap 1).** `bart`, `BARTSampler` (every
  outcome, and the models built on `bart`), `bart_basis`/`BasisSampler`
  (one basis column) and `bcf` (`sample_leaf_scale_mu`,
  `sample_leaf_scale_tau`) take `sample_leaf_scale = true` or an
  `InverseGammaLeafScale(; shape = 1.5, scale = nothing)`: the leaf variance
  gets an inverse-gamma prior (by default with harmonic mean the fixed
  value) and is drawn at every sweep from its conjugate conditional
  (`leaf_variance_conditional`, `draw_leaf_variance`). Its draws are read
  with `leaf_scale(fit)` (`leaf_scale(fit, :mu)`/`(fit, :tau)` for `bcf`)
  and appear in `Chains(fit)` as `leaf_scale`. Off by default: every
  existing fit, digest and pinned draw is unchanged. `ngfr > 0`,
  `grow_from_root!`, `bart_random_effects`, `bart_heteroskedastic` and
  `bart_basis` with several columns refuse it with `NotImplementedError`.
  **Model fingerprint formats:** a configuration with
  `leaf_variance_prior = :inverse_gamma` is serialized as
  `bart-gaussian-model/4` (the keys of format 3 followed by
  `offset_sha256` and `leaf_variance_prior`, `leaf_variance_shape`,
  `leaf_variance_scale`, the layout shared with per-row offsets, see the
  reconciliation entry above),
  `bart-probit-model/2` or `bart-logit-model/2`; a fixed leaf variance
  keeps its format and digest. `GaussianModelConfig`, `ProbitModelConfig`
  and `LogitModelConfig` gain those three fields; `BARTFit` and `BasisFit`
  gain `leaf_variance`, `BCFFit` gains `mu_leaf_prior`, `tau_leaf_prior`,
  `mu_leaf_variance` and `tau_leaf_variance`. **Fit format version 4**:
  `load_fit` reads versions 1 to 4; a record of versions 1 to 3 is read as a
  fit with fixed leaf variances, which reproduces its recorded
  fingerprints.

- **Unknown keywords refused by name (M10 superset audit).** `bart`,
  `bart_basis` and `bart_heteroskedastic` check the keywords they forward to
  their sampler. An unknown one (for example `bart(...; offset)`,
  `bart(...; sample_leaf_scale)`, `bart_basis(...; outcome)` or
  `bart_heteroskedastic(...; basis)`) now raises an `ArgumentError` naming
  the keyword, its value and the accepted keywords, instead of a
  `MethodError` from an internal function. Accepted keywords and every fit
  are unchanged.

- **Uniform models (M11).** `nchains` (threaded, a seed alone reproduces a
  run, chain 1 equals the one-chain run of that seed) for `bart_basis`,
  `bart_random_effects`, `bart_heteroskedastic`, `bcf`, `bart_cloglog` and
  `bart_particle_gibbs`. Known observation weights (`weights`,
  `weight_convention`) for `BasisSampler`/`bart_basis`,
  `bart_random_effects`, `bart_heteroskedastic` and `bcf`. `predict(...;
  draws = true)`, `credible_interval`, `posterior_predictive` and
  `predictive_interval` for the basis, random-effects, heteroskedastic, BCF,
  fixed-depth, soft, flex and MIA fits; `credible_interval` for the
  cloglog, multinomial, multivariate and particle Gibbs fits; `sigma(::SoftFit)`.
  Breaking for unreleased code: `sigma` of `BasisFit`, `RandomEffectsFit` and
  `BCFFit`, and `HeteroskedasticFit.sigma2`, are now `nsave × nchains`
  matrices; those fits and `CloglogFit` and `ParticleGibbsFit` gain
  `nchains` (and the Gaussian ones `weights`, `weight_convention`) fields.
  **Fit format version 3:** `save_fit`/`load_fit` accept every fit type;
  versions 1 and 2 (a `BARTFit`) are still read, and a `BARTFit` is written
  with the layout of version 2. No fingerprint or pinned draw moves.

- **Shared verbs and the manual's API pages (M10).** `predict` on a
  `FlexFit` and on a `ParticleGibbsFit` now returns the posterior mean (a
  vector), and with `draws = true` the draws as an `(nsave, nchains, nrows)`
  array, like every other fit type; before, both returned a draws matrix.
  `fitted(::FlexFit)` is new. The API reference is split into an overview
  (with a table of which fit type has which verb), configuration, fitting,
  the sampler and trees; the compatibility-mode page into an overview and
  three reference pages; the navigation is grouped; a Vignettes page lists
  the vignettes. No page exceeds Documenter's size warning.

- **`bart(...; ngfr)`: grow-from-root warm start inside a fit (M10).** Each
  chain runs `ngfr` grow-from-root sweeps (`grow_from_root!`, approximate,
  never saved) before its `nburn` exact sweeps. `TransitionConfig` gains the
  field `ngfr`; `adaptation = :grow_from_root_warm_start` is now supported and
  follows from `ngfr > 0` (a contradicting value is an `ArgumentError`). The
  canonical transition string of a warm-started run has the new format
  `bart-transition/2` (an `ngfr` key after `adaptation`); every run without
  warm start keeps format `bart-transition/1` and its digest, so no pinned
  digest or draw moves. **Fit format version 2**: the saved transition
  carries `ngfr`. `load_fit` reads versions 1 and 2; a version 1 record is
  read as a run with `ngfr = 0`, which reproduces its recorded fingerprint
  (`test/fixtures/fit-format-v1/small.bart` was written before the change).

- **One naming scheme for the public API (M10,
  decision 0016).** Every model other than `bart`
  and `bcf` is fitted by `bart_<model>`, returns a `<Model>Fit` and, where it
  has one, is sampled by a `<Model>Sampler`. Nothing has been released, so the
  old names are removed without deprecations; entries below this one use the
  names that were current when they were written. Numerical results are
  unchanged: no fingerprint, pinned draw or fixture moves.

  | Before | After |
  | :---- | :---- |
  | `basis_bart` | `bart_basis` |
  | `BasisBARTFit` | `BasisFit` |
  | `BasisBARTSampler` | `BasisSampler` |
  | `soft_bart` | `bart_soft` |
  | `SoftBARTFit` | `SoftFit` |
  | `fixed_depth_bart` | `bart_fixed_depth` |
  | `fixed_depth_mvbart` | `bart_multivariate` |
  | `MultivariateFixedDepthFit` | `MultivariateFit` |
  | `MultivariateFixedDepthSampler` | `MultivariateSampler` |
  | `pg_bart` | `bart_particle_gibbs` |
  | `PGBARTFit` | `ParticleGibbsFit` |
  | `bma_variable_importance(fit)` (field `importance`) | `variable_inclusion(fit::BMAFit)` (field `pooled_proportion`) |
  | `inclusion_proportions(fit; type)` (field `proportions`) | `variable_inclusion(fit::MIAFit; unit)` (field `pooled_proportion`) |
  | `soft_bart(...; outcome = :gaussian / :probit)` | `bart_soft(...; outcome = GaussianOutcome() / ProbitOutcome())`; a `ProbitOutcome(; offset)` now sets the probit offset |

  `NotImplementedError` and `NumericalStateError` are declared `public`
  (not exported).

- **Particle Gibbs with any likelihood, and BART inside Turing (M9).** New
  exports `ParticleGibbsSampler`, `set_loglikelihood!`, `pg_bart`,
  `PGBARTFit`, `bart_prior` and `PGBART`, with methods of `sample!`,
  `fitted` and `predict`: a sum of trees whose likelihood is a function of
  the vector of the sum of trees supplied by the caller, sampled by
  conditional SMC over tree growth (Lakshminarayanan, Roy and Teh 2015) with
  importance-corrected leaf proposals and an elliptical slice refresh, exact
  for the stated prior. A new package extension on AbstractMCMC,
  Distributions and LogDensityProblems (weak dependencies) makes
  `bart_prior(X)` a distribution and `PGBART(prior)` an AbstractMCMC sampler
  that Turing composes in `Gibbs` through `externalsampler`. The Turing tests
  run in their own environment (`test/turing`; `BART_SKIP_TURING=true`
  skips them). The reference environment gains `setup_pymc_bart.sh`
  (PyMC-BART 0.13.1 in its own venv) and the reference suite
  `test_m9_pymc_bart_oracles.jl`. Pinned draws unchanged.
- **Multivariate and mixed outcomes on the fixed-depth model (M9).** New
  exports `MultivariateFixedDepthSampler`, `fixed_depth_mvbart`,
  `MultivariateFixedDepthFit`, `error_covariance` and `leaf_covariance`, with
  methods of `sample!`, `tree_depths`, `predict` and `fitted`: vector leaves
  for a response with several continuous or binary (probit) columns, a
  Wishart error precision (diagonal with mixed kinds), an optional Wishart
  leaf precision, and bartz's default priors; ported from bartz 0.14.0. The
  univariate fixed-depth sampler is unchanged (its proposal helpers now
  accept an abstract heap sampler); no existing draw, fingerprint or format
  changes. New reference suite `test/reference/test_bartz_multivariate_oracles.jl`
  (bartz environment). Vignette 22 with a bartz companion.
  `vignettes/generate_data.jl` runs again: three generator loops had lost
  their bodies in earlier merges.

- **Categorical subset rules, network and nested priors, missing level,
  varying coefficients (M9).** New exports `bart_flex`, `FlexFit` and
  `varying_coefficients`, with methods of `predict` and `sigma`: a Gaussian
  sum-of-trees model whose trees split unordered categorical predictors by
  subsets of their levels (uniformly, by spanning-tree cuts of a level
  graph, or with detected nesting), with an optional dedicated level for
  missing categorical values and one ensemble per modifier for
  varying-coefficient models; clean room from the approved flexBART 2.0.6
  specification. The new trees are their own type: `Tree`, the numeric
  rules, fingerprints and formats are unchanged, and the pinned draws are
  unchanged. The reference environment gains the optional R group
  `flexbart` (`WITH_FLEXBART`) and a macOS `FLIBS` fallback; the reference
  suite `test_m9_flexbart_oracles.jl` needs it.
- **bartMachine features (M9).** New exports `bart_mia`, `MIAFit`,
  `inclusion_proportions`, `interaction_counts`, `permutation_selection`,
  `PermutationSelection` and `interaction_detection`, with methods of
  `predict`, `fitted`, `sigma` and `acceptance_rates` for `MIAFit`: a
  separate model whose rules carry a direction for missing values
  (missingness incorporated in attributes), with optional missingness
  indicators, Gaussian or probit; permutation variable selection and
  interaction detection on its refits. Clean room from the approved
  bartMachine 1.4.2 specification. No existing draw, fingerprint or format
  changes. New reference suite `test/reference/test_bartmachine_oracles.jl`
  (needs a JDK; `test/reference/setup.sh` finds one).
- **BART-BMA (M9, approximate).** New exports `bart_bma`, `BMAFit` and
  `bma_variable_importance`, with `predict` and `predictive_interval`
  methods: the greedy model-averaging search of bartBMA 1.0, clean room from
  its approved specification. New reference suite
  `test/reference/test_bartbma_oracles.jl`.
- **Fixed-depth model and GPU backend (M9).** New exports `FixedDepthSampler`,
  `fixed_depth_bart` and `FixedDepthFit`, with methods of `sample!`,
  `fitted`, `tree_depths`, `predict` and `sigma`: a distinct model whose
  trees live in heap arrays with a hard maximum depth (part of the model's
  tree prior, the package's `:globally_conditioned_prior` with `max_depth`
  and `min_leaf_n`), sampled by a port of bartz 0.14.0 (MIT; notice in
  `THIRD_PARTY_NOTICES.md`). A new package extension on KernelAbstractions
  (weak dependency, compat 0.10) runs its row loops and prediction as
  kernels on any KernelAbstractions backend (`device = ...`); tested on
  Apple Metal in Float32, where the chain equals the CPU backend's bit for
  bit. `KernelAbstractions` joins the test dependencies; Metal tests run
  from `test/gpu/` on Apple Silicon only (`BART_REQUIRE_METAL`,
  `BART_SKIP_METAL`). The bartz reference suite needs
  `test/reference/setup_bartz.sh`. No existing draw, fingerprint or format
  changes; the pinned draws are unchanged.
- **Soft trees with learned bandwidths (M9).** New exports `soft_bart` and
  `SoftBARTFit`, with methods of `predict`, `fitted` and
  `posterior_inclusion_probabilities`: sums of soft decision trees (Linero
  and Yang 2018, the model of SoftBart) with a learned bandwidth per tree,
  the sparse Dirichlet split prior and a probit outcome, by a transition
  exact for the stated prior (where SoftBart 1.0.3's steps are not, the
  package does not copy them). No existing draw, fingerprint or format
  changes. The reference environment installs SoftBart 1.0.3 as an optional
  engine (`WITH_SOFTBART`); a new reference suite screens the two.
- **Grow-from-root warm start (M7).** New exported `grow_from_root!(sampler,
  nsweeps)`: grow-from-root (XBART) sweeps of a `BARTSampler` under the
  package's own tree prior, with histogram sufficient statistics, as an
  approximate warm start before the exact sweeps of `sample!`. `bart` does
  not take it yet. No existing draw, fingerprint or format changes; the
  pinned draws are unchanged.
- **StochTree profile: grow-from-root (M7).** `Compat.sample` takes
  `num_gfr` and `gfr = StochTreeGFRConfig(...)`: StochTree 0.4.5's
  grow-from-root sweeps, then MCMC from the last of them, as `bart()` runs
  them; bit-identical to the engine on a development machine (fixture set
  `test/fixtures/stochtree-0.4.5-gfr/`). `StochTreeChain` gained the fields
  `num_gfr` and `gfr_traces`, and its per-sweep records cover the
  grow-from-root sweeps first. `Compat.strict_exp` and `ReplayMath` records of
  kind 2 (`exp`). Five entries added to the divergence register.
  `test/reference/stochtree/run-engine.R` reads optional `num_gfr` and
  `cutpoint_grid_size` keys; `build-instrumented.sh` can build a second
  engine with a further patch (`STOCHTREE_INSTRUMENTED_OUT`,
  `STOCHTREE_EXTRA_PATCH`). Defaults of both are unchanged.
- **Leaf regression on a basis (M7).** New exports `BasisBARTSampler`,
  `basis_bart`, `BasisBARTFit` and `basis_coefficients`, with methods of
  `sample!`, `fitted`, `predict` and `sigma`: BART whose leaves hold
  coefficients on a caller-supplied basis, under the package's tree prior
  and noise prior. `bart` does not take a basis. No existing draw,
  fingerprint or format changes.
- **StochTree profile: leaf regression (M7).** `Compat.sample` takes `basis`
  (one or two columns) and `eigen_fma`; new `StochTreeLeafModel` types and
  kernels in `src/compat/stochtree/leaf_models.jl`; `StochTreeTree` gained a
  field `vectors` and `StochTreeState` a field `model` (the eight-argument
  constructor still builds constant leaves). Before an MCMC chain without
  grow-from-root sweeps `Compat.sample` now applies the engine's root reset
  of the residual (`stochtree_root_reset!`) for constant leaves too; the
  stored M4 fixtures are unchanged by it. Five entries added to the
  divergence register. New fixture set `test/fixtures/stochtree-0.4.5-m7/`,
  made from the unpatched engine by `test/reference/stochtree/m7/`.
- **Random effects (M7).** New exports `bart_random_effects`,
  `RandomEffectsFit` and `random_effects`, with methods of `fitted`,
  `predict` and `sigma`: BART with parameter-expanded normal random effects
  (intercepts, or slopes on a caller-supplied basis) as a Gibbs block around
  `BARTSampler` and `set_offset!`. `bart` does not take random effects. No
  existing draw, fingerprint or format changes.
- **Heteroskedastic BART (M7).** New exports `bart_heteroskedastic`,
  `HeteroskedasticFit` and `conditional_variance`, with methods of `fitted`,
  `predict` and `posterior_predictive`: a log-linear variance ensemble with
  conjugate inverse-gamma leaves beside the mean ensemble, which runs as a
  `BARTSampler` with precision weights. No existing draw, fingerprint or
  format changes.
- **StochTree profile: random effects and variance forests (M7).**
  `Compat.sample` takes `rfx = StochTreeRandomEffects(groups, basis)` and
  `variance = StochTreeVarianceForestConfig(m)` (with `variance_callback`):
  StochTree 0.4.5's additive random effects (one or two basis columns, MCMC
  and grow-from-root) and its variance forest (MCMC), bit-identical to the
  engine on a development machine (fixture set
  `test/fixtures/stochtree-0.4.5-m7-models/`). `StochTreeChain` gained
  fields for the random-effect samples and the conditional variances; its
  old constructor keeps its meaning. Seven entries added to the divergence
  register. `test/reference/stochtree/m7/build-m7-kernels.sh` takes the
  harness source as an optional second argument (default unchanged).
- **R BART superset (M8).** New outcome models, written clean-room from the
  approved specifications of BART 2.9.10: `LogitOutcome` (logit BART sampled
  exactly by Pólya-Gamma augmentation; model record `LogitModelConfig`,
  format `bart-logit-model/1`); `bart_multinomial` (sequential and
  one-against-rest categorical models); `bart_survival`, `survival_function`,
  `hazard_function` (discrete-time survival); `bart_competing_risks` and
  `cumulative_incidence`; `bart_recurrent` and `cumulative_intensity`;
  `bart_aft` (accelerated failure time with right censoring and the exact
  noise-variance conditional); `hotdeck_impute`. The likelihood
  `:logit_bernoulli` is now implemented rather than planned. Probit and logit
  share the binary layer; the draws of Gaussian and probit fits are
  unchanged (`test/test_pinned_draws.jl`). The equivalence screen against
  BART 2.9.10 is in `test/reference/m8-equivalence-manifest.json` and its
  summaries `test/reference/results/summary-m8-*.json`.
- **M8 follow-up.** `survival_expansion`, `bart_survival`,
  `survival_function` and `hazard_function` take `time_dependent = a => b`
  (BART's `ztimes` and `zdelta`): covariates that switch on during
  follow-up. `SurvivalFit` gained a field `time_dependent` (the
  three-argument constructor still works). New export `BARTClassifier`, a
  probabilistic MLJ model for binary (probit or logit) and multiclass
  targets in the MLJModelInterface extension. Fix: `bart_competing_risks`
  failed with a `MethodError` when its two component fits had different bin
  types (more than 255 cutpoints in one model only); `CompetingRisksFit` now
  has one type parameter per fit. The M8 manifest gained amendments 1 and 2
  (screens of `crisk.bart`, `crisk2.bart` and `recur.bart`). Vignettes 04
  (classification) and 12 (survival) with BART companions. No existing
  draw, fingerprint or format changes.

- **Performance (M6).** Faster sweeps and prediction with the same draws:
  for a given seed every draw, fit and prediction is bit-identical to
  before on the recording platform (`test/test_pinned_draws.jl` pins
  digests recorded before the changes). The leaf statistics carry their two
  compensated sums in one SIMD vector and the residual add-back is fused into
  their first pass; under `min_leaf_n = 1` the legal rules of a node are
  enumerated lazily (only the drawn variable's range is computed); the stable
  partition of a node's rows has no data-dependent branches; prediction
  visits one tree for a block of rows. A small workload runs at
  precompilation, so the first fit in a session compiles less (load time
  grows slightly). `predict!` now allocates two work
  vectors per call besides the bin matrix of a chunk. New benchmark scripts:
  `benchmark/profile.jl`, `benchmark/memory.jl`, `benchmark/jet_audit.jl`;
  the M6 gate plans `m6` and `m6-long` in `benchmark/workloads.json`.

- **Reference-engine kernels (M4 close-out).** The reference suite rebuilds the
  actual structure kernels of BART `wbart` (grows from single-split trees
  accepted with half the ratio) and of dbarts and BayesTree (change move without
  its proposal ratio; exact swap) from the approved specification addenda, and
  checks each engine against their exact stationary laws on the tiny problems
  at near-fixed noise variance (manifest section `kernel_stationary`;
  `run_equivalence.jl --suite kernels`). Oracle records write the acceptance
  rates of unattempted moves as `null`.
- **Benchmark kit (M6, apparatus only).** Dataset preparation with hashed
  manifests and saved splits (`benchmark/data/prepare.jl`), a runner writing one
  kit-schema record per run with per-phase wall and CPU time, allocations, peak
  RSS and ESS per second (`benchmark/run.jl`), a BenchmarkTools kernel
  micro-suite (`benchmark/benchmarks.jl`), and a StochTree 0.4.5 benchmark
  adapter. No speed claim.
- **Fix:** `==` on fits no longer reports a probit fit unequal to itself (its
  `sigest` is `NaN`).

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
  (`test/reference/parity-fixture.schema.json`). Test support in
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
- **Trees and routing (roadmap M2).** `Tree` stores a binary tree as a pool
  of nodes in parallel arrays with `Int32` ids and a free list; a rule is a
  predictor index and a cutpoint index. `grow!` and `prune!` edit it without
  allocating once capacity is reserved (`sizehint!`). `leaves`,
  `internal_nodes` and `cherries` iterate node ids, `tree_key` gives a
  canonical description of shape and rules, and `validate_tree` checks the
  invariants. `leaf_node` and `leaf_nodes` route training rows or new rows
  on bin indices; `leaf_node_reference` routes raw values with `x <= c`.
- **Observation partitions and legal rules.** `TreeState` holds a tree with
  the training rows of each node as a contiguous range, the sufficient
  statistics of each leaf (`refresh_leaf_stats!`) and whether each node has
  a legal rule. `legal_rules` enumerates the legal labelled
  `(variable, cutpoint)` rules of a node under `min_leaf_n`, `max_depth` and
  the variable weights, without deduplicating rules that split the rows
  identically; `legal_rules_reference` is the slow form.
  `validate_state` compares a state with a full routing of every row.
- **Tree prior.** `TreePrior` (alpha, beta, maximum depth, minimum leaf
  size, variable weights), `split_probability`, `node_split_probability`
  (zero for a node that is forced terminal), `rule_log_prior` (variable by
  weight among those with a legal rule, then uniform over that variable's
  legal cutpoints), `logprior` for a whole tree and `draw_tree` to simulate
  from the prior.
- **Grow and prune proposals.** `GrowPruneProposal` holds the move weights,
  renormalized over the moves available in each tree
  (`move_probabilities`). `propose!`, `propose_grow!` and `propose_prune!`
  return a `ProposalTrace` with the forward and reverse proposal
  probabilities, each factor of the prior ratio, the change in integrated
  log likelihood and the log acceptance ratio as separate fields. A proposal
  is pending in a `ProposalWorkspace` until `commit!` or `rollback!`; a
  rejection changes nothing. `structure_step!` performs one
  Metropolis-Hastings update of one tree at fixed variances. A state with no
  available move is a self-loop, and a NaN acceptance ratio raises
  `NumericalStateError`. There is still no sampler: leaf values are not
  drawn and no ensemble is updated.

- **Gaussian sampler (roadmap M3).** `bart(X, y; ...)` fits the Gaussian
  constant-leaf model by a backfitting Markov chain and returns a `BARTFit`.
  One sweep updates every tree in fixed order (partial residual, one grow or
  prune Metropolis-Hastings step with the leaf values integrated out, a draw
  of every leaf value from its conditional after an acceptance, a rejection
  and a self-loop alike) and then draws the noise variance from its
  inverse-gamma conditional given the residual sum of squares of the sampled
  ensemble. `nburn` sweeps are discarded and `nthin * nsave` follow, the
  state saved after every `nthin`-th. `nchains` chains run on threads; chain
  `c` uses a stream that depends on `(seed, c)` only, so a seed reproduces a
  run for any number of threads. Without `seed` or `rng` a seed is drawn from
  the default generator and recorded.
- **Mutable sampler.** `BARTSampler` holds one chain (trees, cached residual,
  noise variance, random stream) and `sample!(sampler, n)` advances it;
  advancing twice equals advancing once by the total. `validate_sampler`
  checks every tree and the residual cache against full recomputations; the
  cache is also checked, and refreshed, every `check_every` sweeps (default
  100), and a disagreement beyond the rounding bound raises
  `NumericalStateError`. `prior_only = true` switches the likelihood off for
  prior simulation.
- **Noise calibration default.** `noise_scale_estimate(X, y)` returns the
  residual standard deviation of a least-squares fit computed on the rank of
  the centred design (column-pivoted QR). It falls back to the sample standard
  deviation of `y` when no residual degree of freedom is left or the residual
  is zero, and raises an error for a constant `y`. `bart` and
  `BARTSampler(X, y)` use it when `sigest` is not supplied; the value and the
  route taken (`:supplied`, `:ols`, `:sample_sd_no_residual_df`,
  `:sample_sd_zero_residual`) are recorded in the fit. `gaussian_model_config`
  is unchanged and still requires a supplied scale.
- **Retention.** `retain = :trees` (default; compact trees of predictor
  index, cutpoint index and leaf values), `:fitted` (draws at the training
  rows), `:probes` (draws at the rows of `probes`), a tuple of these, or
  `:summary`. Every fit keeps the draws of the noise standard deviation, the
  posterior mean and standard deviation at the training rows and the tree
  statistics. A fit without trees raises an `ArgumentError` on prediction at
  new points.
- **Prediction.** `predict(fit, Xnew)` (posterior mean), `predict(fit, Xnew;
  draws = true)` (array of size `(nsave, nchains, nrows)`), `predict!`,
  `posterior_predictive` and `posterior_predictive!` (outcome draws),
  `credible_interval` (for the regression function), `predictive_interval`
  (for a new observation) and `sigma`, all in original response units and
  processed in chunks. New rows are binned on the frozen grids; a value equal
  to a cutpoint goes left and nothing is clamped outside the training range.
- **StatsAPI.** Methods of `predict`, `predict!`, `fitted`, `residuals`,
  `response` and `nobs` for `BARTFit`, re-exported, and
  `StatsAPI.fit(BARTFit, X, y; ...)`. The name `fit` is not exported.
- **Diagnostics.** `move_counts` (proposals and acceptances by move type,
  steps with no available move, and steps where one move type was
  unavailable), `acceptance_rates`, `tree_sizes`, `tree_depths` and
  `varcount`.
- **Documentation and vignette.** New pages Getting Started, The BART Model
  and an API page for fitting and prediction. `vignettes/` now holds the
  Quarto project, `generate_data.jl` and the first vignette,
  `01_introduction` (Friedman data), with its checked-in GFM render and a
  dbarts companion in `R/`.
- **Dependencies.** `StatsAPI` and the standard library `LinearAlgebra` are
  new runtime dependencies.
- **Tests.** `BART_TEST_LONG=true` extends the Friedman sanity check from 3
  seeds to 20.
- Fingerprint formats and the pinned digests are unchanged.
- **Compatibility mode (roadmap M4, experimental).** A new unexported
  submodule, `BayesianAdditiveRegressionTrees.Compat`, holds reference
  profiles: reimplementations of another engine's transition that can be
  compared with that engine bit for bit. It provides variate sources
  (`RNGSource`, `TapeSource`, `RecordingSource`, `StochTreeGenerator`),
  strict arithmetic (`JuliaMath`, `SystemLibm`, `ReplayMath`) and the first
  profile, `Compat.StochTree(v"0.4.5")`: StochTree's Gaussian BART by pure
  MCMC, run with `Compat.sample`. The profile is ported from StochTree (MIT;
  see `THIRD_PARTY_NOTICES.md`) and reproduces that engine's defects, which
  `Compat.divergences` lists. Nothing is exported, `bart` is unchanged, and
  the profile is not reachable through it.
- **Golden fixtures from StochTree 0.4.5.** `test/fixtures/` holds two sets
  written by an instrumented build of the engine
  (`test/reference/stochtree/`), and `test/test_compat_*.jl` compare the
  profile with them at kernel, single-transition and whole-run level. The
  checked-in sets were generated on a development machine (macOS arm64); the
  manual workflow `parity-fixtures` generates and checks them on the pinned
  reference runner and has not been run yet.
- **Documentation.** A page "Compatibility Mode", marked experimental.
- **Alternative tree-prior policies (roadmap M4).** `TreePrior`,
  `GaussianModelConfig`, `BARTSampler` and `bart` accept three options that
  state the tree priors classic reference engines target, so that a matched
  comparison can be made. The defaults are unchanged and remain the
  package's own model. `constraint_policy = :globally_conditioned_prior`
  takes the eligible rules of a node from the cutpoint grid and the node's
  ancestors alone and restricts the prior to trees whose leaves each hold at
  least `min_leaf_n` training rows; `variable_mass = :uniform_all_variables`
  gives every predictor that has a cutpoint the same mass at every node;
  `small_node_n` with `small_node_split_factor` scales the split probability
  of nodes holding few rows. `forced_terminal_policy` gains
  `:no_grid_rule_or_max_depth`, which follows the constraint policy, and
  `model_id` can be passed to the fitting functions. Under the conditioned
  policy `logprior` returns an unnormalized log mass and `draw_tree` raises
  `NotImplementedError`. `ProposalTrace.log_prior_ratio` is `-Inf` for a
  proposal that leaves the support.
- **Model fingerprint format `bart-gaussian-model/2`.** The canonical
  serialization gains `small_node_n` and `small_node_split_factor`, so every
  model fingerprint changes; the pinned digest in `test/test_fingerprints.jl`
  was replaced with the format. `constraint_policy = :globally_conditioned_prior`
  no longer raises `NotImplementedError`. The transition format is unchanged.
- **Classic-engine oracles (roadmap M4).** Black-box adapters for dbarts
  0.9-34, BART 2.9.10 `wbart` and BayesTree 0.3-1.5
  (`test/reference/adapters/`, base R only) write records in the benchmark
  kit's output schema; `test/reference/oracle_runner.jl` prepares workloads,
  runs the adapters, validates records and applies the equivalence screen
  declared in `test/reference/equivalence-manifest.json`. The reference suite
  `test/reference/test_classic_oracles.jl` is registered, so strict mode
  (`BART_REQUIRE_REFERENCE=true`) now has a suite to run; without the engines
  it is skipped. `test/reference/run_equivalence.jl` runs the long plans
  outside `Pkg.test()`. Summaries are in `test/reference/results/`.
- **Test-only dependencies.** `MCMCDiagnosticTools` (MIT) and the standard
  library `Statistics`, for rank-normalized split R-hat, effective sample
  sizes and Monte Carlo standard errors in the equivalence screen. No
  runtime dependency changes.
- **Test support.** The JSON Schema checker in `test/parity_support.jl`
  supports `exclusiveMinimum` and `exclusiveMaximum`.
- **Documentation.** A page "Comparison with Other Engines".

- **Table input and the preprocessing map (roadmap M5, interface strand).**
  `bart(table, y)` and `BARTData(table, y)` accept any Tables.jl table. A
  `PredictorMap`, fitted on the training rows only and kept in the fit
  (`fit.data.preprocessing`), dummy codes unordered categoricals (one
  indicator for two levels, one per level otherwise), codes ordered
  categoricals as integers, and handles missing values by
  `missing_values = :error` (default), `:impute` (training median or mean,
  lower-median code, modal level) or `:indicator` (imputation plus
  `name[missing]` columns). Unseen levels are an error unless
  `unseen_levels = :other`. `encode_predictors` applies a map; every
  prediction function accepts a table and applies the fit's map unchanged.
  `predictor_groups` gives the input variable of each model column. A fit
  from a table with categorical or missing-value encoding rejects an
  unencoded matrix at prediction.
- **Model fingerprint inputs.** A non-plain map is hashed in the new
  canonical format `bart-features/2` into `features_sha256`; a table of
  numeric columns with default options keeps the `bart-features/1` digest of
  the equivalent matrix, so no pinned digest moved. `missing_predictors`
  gains `:impute_train_fitted` and `:indicator_and_impute_train_fitted`,
  `categorical_predictors` gains `:one_hot_train_fitted`, and both are
  realized from the data by `gaussian_model_config`, which now refuses them
  as keywords. `cutpoints` gains `:training_quantiles` and
  `:training_uniform`.
- **Cutpoint rules.** `MidpointGrid()`, `QuantileGrid(m)` and
  `UniformGrid(m)` for the `cutpoints` keyword, the last two capped at `m`
  cutpoints per predictor with a fall-back to the midpoint grid.
- **Summaries.** `variable_inclusion` (split counts and proportions per draw,
  inclusion probabilities, by input variable or by model column) and
  `partial_dependence` (posterior partial dependence with credible bands,
  and ICE curves), both computed on the training bins.
- **Diagnostics.** `convergence_diagnostics` reports the rank-normalized
  split R-hat and bulk and tail ESS of sigma, computed by the
  MCMCDiagnosticTools extension, with plain warnings below the thresholds
  of Vehtari et al. (2021). The display of a fit reports acceptance rates and
  these checks. `acceptance_rates` reports change and swap moves when the
  sampler counts them and stays inferrable.
- **Serialization.** `save_fit` and `load_fit`: versioned format 1, binary
  on the standard library (little-endian) or JSON with the JSON extension,
  bit-exact floats, validation of fingerprints and digests on load, and a
  clear error for an unknown version.
- **Extensions.** StatsModels (`bart(@formula(y ~ x1 + x2), table)`),
  CategoricalArrays (declared levels and order), MLJModelInterface
  (`BARTRegressor`, deterministic, passing MLJTestInterface's tests), MCMCChains
  (`Chains(fit)`), MCMCDiagnosticTools, RecipesBase (Plots recipes: sigma
  trace, fitted against observed, inclusion, partial dependence), JSON.
- **Dependencies.** `Tables` (MIT) is a new runtime dependency. Weak
  dependencies: CategoricalArrays, JSON, MCMCChains, MCMCDiagnosticTools,
  MLJModelInterface, RecipesBase, StatsModels (all MIT). MCMCDiagnosticTools,
  MCMCChains and StatsModels load Rmath through StatsFuns, which is why they
  are weak dependencies only. Test-only: DataFrames, MLJTestInterface.
- **Documentation and vignettes.** New pages Predictors, Diagnostics and
  Integrations; vignettes 02 (priors and calibration, BART companion), 03
  (convergence and diagnostics, BART and coda companion), 06 (categorical
  predictors and missing data, dbarts companion) and 07 (migrating from R and
  Python, dbarts, BART and StochTree companion).
- **Notices.** `THIRD_PARTY_NOTICES.md` reproduces the NumPy (BSD-3-Clause)
  and Boost (BSL-1.0) licences that StochTree's `distributions.h` credits for
  the variate algorithms translated in `src/compat/stochtree/transforms.jl`.

The package fits Gaussian regression, on numeric matrices or on tables with
categorical and missing values. One
deterministic comparison with another implementation exists (the StochTree
profile of the compatibility mode), and statistical comparisons with dbarts,
BART `wbart` and BayesTree on matched models, of which the one with dbarts
restricted to grow and prune moves passes; the summaries are in
`test/reference/results/`.
- **Change and swap moves (roadmap M5, sampler-core strand).** `MoveProposal`
  with four composable weights (grow, prune, change, swap), renormalized
  over the moves available in each tree; `propose_change!`,
  `propose_swap!`, and `propose!` / `structure_step!` with all four types.
  The acceptance ratios include the explicit forward and reverse proposal
  probabilities and the full prior ratio of the affected subtree, so they are
  exact under the default tree prior and the globally conditioned grid prior,
  including grid rules that leave a leaf empty or below `min_leaf_n`
  (rejected). `TransitionConfig` accepts positive `change_weight` and
  `swap_weight` (no format change: both were already serialized).
  `ProposalTrace` gains fields (`partner`, `variable_to`, `cutpoint_to`, the
  change and swap counts, `log_subtree_prior_from`/`_to`); `move_counts`
  gains `change_*` and `swap_*` entries; `bart` and `BARTSampler` take
  `change_weight` and `swap_weight`. Defaults are unchanged and the default
  sampler's draws are bit-identical to before.
- **Outcome models.** `AbstractOutcome`, `GaussianOutcome`, `ProbitOutcome`:
  probit BART by data augmentation with exact 0/1 labels, a fixed offset
  (`Φ⁻¹(mean(y))` or supplied), latent-scale leaf prior
  `N(0, (3/(k√m))²)` and no residual variance. A probit model's record is the
  new `ProbitModelConfig` (format `bart-probit-model/1`), built by
  `probit_model_config`; `AbstractModelConfig` is the supertype of both
  configurations. `predict` returns probabilities for a probit fit;
  `predict_latent` the latent mean, `class_probabilities` the probability
  with a credible interval; `posterior_predictive` draws 0/1 outcomes.
- **Observation weights.** `weights` with `weight_convention = :precision`
  (variance `σ²/w`) or `:sd_multiplier` (standard deviation `σw`) for a
  Gaussian model. `LeafSufficientStats` gains `wsum` and `logw`, and
  `leaf_sufficient_stats` a `weights` keyword; unit weights reproduce the
  unweighted path bit for bit.
- **Split-variable priors.** `AbstractSplitPrior`, `UniformSplitPrior`,
  `FixedSplitPrior` and the Dirichlet sparse `DirichletSplitPrior` (Linero
  2018) with groups, an exact Metropolis-Hastings update of the split
  probabilities that accounts for nodes where some variables have no legal
  rule, and a slice update of the concentration. Refused (with
  `NotImplementedError`) under the globally conditioned prior. Rule masses
  with unequal weights are computed in logarithms. `split_probabilities` and
  `posterior_inclusion_probabilities` summarize a fit.
- **Model fingerprint format `bart-gaussian-model/3`.** A Gaussian model with
  a split prior other than the uniform one or with weights is serialized in
  the new format 3: the keys of format 2 followed by `split_prior`,
  `split_weights`, `sparse_a`, `sparse_b`, `sparse_rho`,
  `sparse_concentration`, `split_groups` and `weights_sha256`. Every other
  model keeps format 2 and its digest (the pinned digests do not move).
  `GaussianModelConfig` gains the fields `split_prior` and `weights_sha256`;
  the options `likelihood = :probit_bernoulli` (as `ProbitModelConfig`),
  `weights = :precision | :sd_multiplier` and `sparsity = :dirichlet` are
  implemented.
- **Embeddable sampler.** `set_response!`, `set_offset!` (per-row offsets),
  `set_weights!` between sweeps; `fitted(sampler)`, `predict(sampler, X)`
  and `split_state(sampler)`. `BARTSampler` gains a fourth type parameter
  (the model configuration) and the fields `target`, `response`, `labels`,
  `offsets`, `raw_weights`, `split` and `weight_convention`; its `proposal`
  is a `MoveProposal`.
- **`BARTFit`.** A third type parameter (the model configuration type) and
  the fields `split_probabilities`, `concentration`, `weights` and
  `weight_convention`; `sigma` is empty for a probit fit.
- **Tests and reference suite.** `test/test_change_swap.jl`,
  `test_probit.jl`, `test_weights.jl`, `test_split_priors.jl` and
  `test_embedding.jl` with independent references
  (`test/m5_move_reference.jl`, `m5_probit_reference.jl`,
  `m5_ensemble_reference.jl`); a reference suite
  `test/reference/test_m5_oracles.jl` (dbarts probit and weights against
  exact posteriors, predeclared in `test/reference/m5-oracle-manifest.json`);
  `test/investigations/m5_change_swap_mixing.jl`.
