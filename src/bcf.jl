# Bayesian causal forests (milestone M7, part 4): the native model.
#
# Written for this package from Hahn, Murray and Carvalho (2020), "Bayesian
# regression tree models for causal inference: regularization, confounding,
# and heterogeneous effects", Bayesian Analysis 15(3), 965-1056, sections 3
# and 5: the response is the sum of a prognostic function and a treatment
# effect times the treatment,
#
#     y_i = mu(x_i, pi_i) + tau(x_i) z_i + e_i,   e_i ~ N(0, sigma2),
#
# with independent BART priors on `mu` (whose predictors include an estimate
# `pi` of the propensity) and on `tau` (with a stronger depth penalty and its
# own leaf scale). StochTree 0.4.5's `bcf()` fits the same model; here it is a
# Gibbs scheme of two blocks on the transformed scale of `bart`:
#
#   1. the trees of `mu` and `sigma2` given `tau`: one sweep of a `BARTSampler`
#      on predictors `[X pi]` whose offset is `tau(x_i) z_i` (`set_offset!`),
#      which draws `sigma2` from its conditional at the end of the sweep;
#   2. the trees of `tau` given `mu` and `sigma2`: one sweep of a
#      `BasisSampler` on `X` with basis `z` and the partial residual
#      `y* - mu(x)`, with `sigma2` fixed at the value of block 1.
#
# Each block is an exact conditional update of the package's (its grow/prune
# Metropolis-Hastings step and conjugate leaf draws), so the chain leaves the
# joint posterior invariant. With `sample_leaf_scale_mu` (`_tau`) each block
# ends with a draw of its forest's leaf variance from its inverse-gamma
# conditional given that forest's leaves (src/leafscale.jl), which is again
# an exact conditional update. The provenance record is
# design note provenance/native-bcf.
#
# Adaptive coding (backlog gap 22; Hahn, Murray and Carvalho 2020, section
# 5.3, and Krantsevich, He and Hahn 2023, section 3.1, the XBCF model): with
# `adaptive_coding = true` the treatment is binary and the model is
#
#     y_i = mu(x_i, pi_i) + b_{z_i} tau~(x_i) + e_i,   b_0, b_1 ~ N(0, 1/2),
#
# with the effect tau(x) = (b_1 - b_0) tau~(x). The treatment forest is the
# same `BasisSampler` with basis b_{z_i} (its leaves are tau~), and a third
# block draws b_0 and b_1 from their independent normal conditionals given
# both forests and sigma2 (`_bcf_draw_coding!`), again an exact conditional
# update. Derivation: design note provenance/xbart-gfr-options.
#
# Variances by arm (backlog gap 22; Krantsevich, He and Hahn 2023, section
# 3.1, the XBCF model, and the last update of section 3.2.1): with
# `arm_variances = true` the noise of row i has variance sigma_{z_i}^2 / w_i,
# one variance per arm, each with the noise prior of the common variance.
# The two forest blocks are unchanged given the variances (they run with
# sigma2 = sigma_0^2 and precisions w_i sigma_0^2 / sigma_{z_i}^2), and the
# variances are drawn after the prognostic block from their independent
# inverse-gamma conditionals (`_bcf_draw_arm_variances!`) in place of the
# common variance that block draws, an exact conditional update.
#
# The propensity's placement, separate covariates and the learned scales
# (backlog gaps 1 and 3; the approved specification
# design note specs/bcf-note and Hahn, Murray and Carvalho 2020, sections 5.2
# and 5.3; derivation and provenance in design note provenance/bcf-scales):
#
# - `include_pi` appends the propensity as the last predictor of the
#   prognostic forest (`:control`), of the treatment forest (`:moderate`), of
#   both (`:both`) or of neither (`:none`); `x_moderate` gives the treatment
#   forest its own covariates.
# - The half-Cauchy prior on the prognostic scale, by parameter expansion:
#   mu(x) = m f(x) with m ~ N(0, 1), the leaves of f N(0, s^2 / delta) given
#   delta ~ Gamma(1/2, rate 1/2), s^2 the fixed leaf variance. Then
#   |m| s / sqrt(delta) is half-Cauchy with scale s. The trees are kept as
#   g = m f, whose leaves are N(0, m^2 s^2 / delta) given (m, delta): the
#   prognostic block is the unchanged `BARTSampler` sweep with that leaf
#   variance, which is the exact conditional update of f given (m, delta)
#   expressed in g. Two exact Gibbs steps follow the treatment block: m from
#   its normal conditional (a regression of y* - b_z tau~ on f without
#   intercept, prior precision one) with g rescaled to the new m, then delta
#   from its gamma conditional Gamma((1 + L)/2, rate (1 + S)/2), S the sum of
#   the squared leaves of f over s^2. bcf 2.0.2's update of delta (rate
#   (1 + delta_old S)/2, specification D5) is offered as
#   `half_cauchy_update = :bcf`; it does not leave the half-Cauchy model's
#   posterior invariant.
# - The half-normal prior on the treatment scale is the adaptive coding with
#   the treatment forest's leaf standard deviation divided by the median of
#   |N(0, 1)|, so that the median of the prior of |b_1 - b_0| d equals the
#   fixed leaf standard deviation.
#
# The rest of BCF (backlog gap 3, decision 0021 item 3; derivations in
# design note provenance/bcf-completion). On the transformed scale (the
# latent scale for probit), with b_i the treatment basis of row i (z_i, the
# row of a treatment matrix, or b_{z_i} with adaptive coding), u_i the random
# effect and g the variance forest,
#
#     y*_i = mu(x_i) + b_i'(tau_0 + tau(x_i)) + u_i + e_i,
#     e_i ~ N(0, sigma2 exp(g(x_i)) / omega_i)            (Gaussian)
#     z_i = o + mu(x_i) + b_i'(tau_0 + tau(x_i)) + u_i + e_i, e_i ~ N(0, 1),
#     y_i = 1{z_i > 0}                                     (probit)
#
# - The treatment intercept tau_0 ~ N(0, V0 I): its full conditional is
#   normal with precision I/V0 + sum_i lambda_i b_i b_i' / sigma2 and mean
#   P^{-1} sum_i lambda_i b_i r_i / sigma2, r_i the response less every other
#   term and lambda_i the row's precision (`_bcf_draw_intercept!`).
# - The translation move of the intercept (design note
#   specs/bcf-tau0-joint-update). Only tau_0 + tau(x) enters the likelihood,
#   so the conditional above moves tau_0 along the ridge of the intercept and
#   the forest's level by about sigma / sqrt(n) per sweep. After it, with the
#   structures T fixed, the weights w_t = (1/L_t) / H (L_t the leaves of
#   treatment tree t, H = sum_u 1/L_u, h = 1/H) and a step c in R^q,
#
#       tau_0 -> tau_0 + c,   beta_{t,l} -> beta_{t,l} - w_t c,
#
#   which leaves b_i'(tau_0 + tau(x_i)) and hence the likelihood unchanged.
#   In the coordinates gamma_{t,l} = beta_{t,l} + w_t tau_0 (unit Jacobian
#   on each slice of fixed T) it is the Gibbs draw of tau_0 given gamma, so
#   it leaves the posterior invariant; c ~ N(P^{-1} r, P^{-1}) with
#   P = I / V0 + h Sigma^{-1} and r = -tau_0 / V0 + Sigma^{-1} sum_t w_t S_t
#   (S_t the sum of tree t's leaf coefficients, Sigma the current leaf
#   covariance; the data drop out). The weights 1/L_t are normative: they
#   make the direction orthogonal, in the prior, to the exchanges of level
#   between trees (`_bcf_translate_intercept!`). It runs whenever the
#   intercept is sampled, in the grow-from-root sweeps too, and the fit
#   records it (`tau0_update = :translation`).
# - The ridge translation with random slopes on the treatment (design note
#   specs/bcf-rfx-slope-translation). When a column of the random-effects
#   basis W equals a treatment column on every training row, the likelihood
#   sees tau_0, the treatment forest and the random effects eta_g =
#   alpha .* xi_g only through b_i'(tau_0 + tau(x_i)) + W_i' eta_g(i). With
#   matrices A_0 (q x d, absent without the intercept), A_b (q x d) and
#   U (k x d) such that B (A_0 - A_b) = W U on the training rows, the move
#
#       tau_0 -> tau_0 + A_0 c,  beta_{t,l} -> beta_{t,l} - w_t A_b c,
#       xi_{jg} -> xi_{jg} - (U c)_j / alpha_j   (every group g),
#
#   with the weights w_t above and alpha, s and the structures held fixed,
#   leaves the likelihood unchanged; c ~ N(P^{-1} r, P^{-1}) with
#
#       P = A_0'A_0 / V0 + h A_b' Sigma^{-1} A_b + U' diag(G / (alpha_j^2 s_j)) U,
#       r = -A_0' tau_0 / V0 + A_b' Sigma^{-1} sum_t w_t S_t
#           + U' (sum_g xi_{jg} / (alpha_j s_j))_j
#
#   (the priors alone; the data drop out) is a Gibbs step along the ridge
#   (`_bcf_translate_ridge!`). The directions (`_bcf_rfx_ridge`, exact
#   equality of whole columns, no tolerance): with a fixed basis, every
#   pair (a, j) with W[:, j] == B[:, a]; with adaptive coding, two of the
#   columns 1, z and 1 - z, whose coefficients are rebuilt from the current
#   coding (b_0, b_1) at every move. With p pairs, E = [e_{a_k}] (q x p) and
#   F = [e_{j_k}] (k x p): with the intercept translated (`tau0_update =
#   :translation`), d = q + p, A_0 = [I E], A_b = [I 0], U = [0 F], which
#   subsumes the intercept's translation; with the intercept drawn by its
#   conditional alone, A_0 = E, A_b = 0, U = F; without the intercept,
#   A_b = -E, U = F. It runs at the site of the intercept's translation,
#   in place of it, whenever a direction exists, and the fit records it
#   (`rfx_translation = :translation`); without a direction the sweep is
#   unchanged.
# - The level translation (design note specs/bcf-level-and-scale-moves,
#   move A). When column j0 of W is one on every training row (the default
#   basis; the smallest such index, exact equality, `_bcf_level_column`),
#   the likelihood sees the prognostic forest's level and the random
#   intercepts' mean only through their sum. With the prognostic weights
#   w^mu_t = (1/L^mu_t) / H_mu (normative, as w_t), one more column c_L of the
#   translation above moves every prognostic leaf by + w^mu_t c_L and
#   xi_{j0 g} by - c_L / alpha_j0; with A_mu the row that selects c_L, the
#   conditional adds (h_mu / tau2_mu) A_mu'A_mu to P and - A_mu' Lambda_mu /
#   tau2_mu to r (Lambda_mu = sum_t w^mu_t S^mu_t, tau2_mu the prognostic
#   leaf variance in its current value; the priors alone), and the draw is
#   joint with c_1 and the ridge's directions when those run
#   (`_bcf_translate_joint!`). The prognostic sampler's residual falls by the
#   level's change (its target changes only at the next `set_offset!`) and
#   `mu_fit` rises by it, so every later block reads a current state. The fit
#   records it (`level_translation = :translation`). Without such a column
#   the sweep is unchanged.
# - The coding moves under adaptive coding (same note, moves B1 and B2).
#   With T_i = tau_0 + tau~(x_i), only b_{z_i} T_i is identified, so the
#   coding's conditional draw is followed by two exact moves. B1, the scale
#   (b0, b1) -> c (b0, b1), is a generalized Gibbs step over the group
#   (R_{>0}, x) with the left-Haar measure dc/c: with a fixed treatment leaf
#   variance s2 (also the half-normal scale and probit), only the part of
#   theta = (tau_0, leaves) outside V, the between-tree exchanges of level
#   and the intercept against the level, is divided by c (the projection
#   orthogonal in the prior metric), and x = c^2 ~ GIG(1 - r/2, chi, 2 Bs),
#   r = K - m + 1, chi the prior energy of the moved part, Bs = b0^2 + b1^2
#   (V-F); with a sampled s2, every leaf and tau_0 are divided by c and s2 by
#   c^2, x ~ GIG(a_s + 1 - i0/2, tau_0^2 / V0, 2 (Bs + b_s / s2)), a gamma
#   without the intercept (V-S1). With a sampled s2 the sampler runs V-S1
#   and then V-F with the new s2 held (V-S2), each re-reading the state the
#   last left (amendment 1 of the note: V-S1 moves the overall scale, V-S2
#   the split between the identified part and the exchanges; the record is
#   `coding_update = :scale_shift_composed`). The draw is the exact log-GIG
#   sampler of src/gig.jl (`_bcf_coding_scale!`). B2, the shift (b0, b1) -> (b0 + e,
#   b1 + e) jointly with the prognostic level (m) and, with a level column,
#   the intercepts' mean (n), changes row i's mean by e T_i + m + n; its
#   conditional is normal with the data, precisions and noise variance the
#   coding block reads (`_bcf_coding_shift!`). B1 moves the scale of the
#   coding; B2 the split of mu + b0 T between its two terms, which no scale
#   move reaches. The fit records them (`coding_update = :scale_shift`, or
#   `:scale_shift_composed` with a sampled s2).
#   The sign of the coding is never changed.
# - The ratio direction (design note specs/bcf-ratio-direction, move B3).
#   B2 moves the prognostic forest only by its level, so the rest of e T(x)
#   that the leaves could absorb with their structures held pins e, and b0,
#   b1 and the forest level mix slowly. B3 is B2 with k = 8 more columns
#   (prognostic leaves only): the Krylov vectors of the leaves' conditional
#   precision A = Phi' Lambda Phi + I / tau2_mu seeded by Phi' Lambda T,
#   orthogonalised against w^mu; the directions are a function of the held
#   state alone, so the Gaussian draw of the d = 2 + n_on + k' coordinates
#   is exact (the lemma of design note specs/bcf-rfx-slope-translation;
#   `_bcf_subspace_directions`, `_bcf_subspace_conditional`,
#   `_bcf_coding_subspace!`). Its records are `coding_update =
#   :scale_subspace` (B1, then B3) and `:scale_subspace_composed` (V-S1,
#   V-S2, then B3), each naming the whole construction. The default is B2
#   (`_BCF_CODING_DEFAULT`): under the adoption rule of the note's section 8,
#   B3 cost 0.62 of a sweep but did not double the effective samples per
#   second of b0 on both of the diagnostic's workloads (benchmark report
#   bcf-ratio-direction-2026-12-09), so it is reached only through the
#   internal switch `_coding_update`.
# - Detection by the column span (design note
#   specs/rfx-level-ridge-and-detection, sections 3 and 6; provenance
#   design note provenance/rfx-level-ridge-and-detection). The exact-column
#   rules above (M-1, D-1, D-2) find a direction only when a whole column of
#   W equals a column of Phi = [1 B] (fixed coding) or of the coding-free
#   [1 z] (adaptive coding). The column span finds the rest of
#   A_S = {a : Phi a in span(W)} exactly (src/ridgedetection.jl,
#   `_bcf_span_directions`): main's directions are kept as they are, and each
#   further direction (a_mu, a_net, u) joins the joint translation as one
#   more column with its own prognostic part a_mu, treatment part a_net (on
#   tau_0 with an intercept, else on the leaves) and random-effects part u
#   (`_bcf_translate_span!`; under adaptive coding a direction with a z part
#   is rebuilt from the current coding at every move). The sweep calls it
#   only when the span added a column; otherwise main's moves run as they
#   are, so those fits keep their draws. A level found this way, (a_L, u_L)
#   with W u_L = a_L, gives B2 its n coordinate along u_L with the data term
#   a_L (`_bcf_shift_conditional_span`). The fit records `:span` in
#   `level_translation` (the pure level) and `rfx_translation` (a direction
#   with a treatment part).
# - Probit (Albert and Chib 1993): the latents are drawn from their truncated
#   normal conditionals at the start of the prognostic block (the
#   `BARTSampler`'s own step 0, given the offsets b_i'(tau_0 + tau) + u_i),
#   and every later block of the sweep conditions on them with sigma2 = 1.
# - Several treatment columns: the treatment forest is the same
#   `BasisSampler` with the treatment matrix as its basis (a vector leaf per
#   node, prior N(0, s2 I)).
# - Random effects: the parameter-expanded block of `bart_random_effects`
#   (src/randomeffects.jl) on the partial residual y* - mu - b'(tau_0 + tau)
#   with the rows' precisions, its effects an offset of the prognostic block.
# - A variance forest: the log-linear block of `bart_heteroskedastic`
#   (src/heteroskedastic.jl) on the full residual after the prognostic block;
#   its precisions exp(-g) then weight the prognostic and treatment blocks.
# Each is an exact conditional update, so the sweep keeps the joint posterior
# invariant.
#
# The treated variance forest (backlog gap 22 item 4, decision 0021 item 4;
# the exact model of the approved specification
# design note specs/xbart-heteroskedastic-xbcf with its review's choices,
# provenance in design note provenance/xbcf-heteroskedastic). With
# `ntrees_variance_tau > 0`, a binary treatment and a variance forest g,
#
#     e_i ~ N(0, sigma2 exp(g(x_i) + z_i h(v_i)) / omega_i),
#
# h a second log-linear forest on the treatment forest's covariates whose
# trees partition the treated rows only (its likelihood has no other row),
# with its own tree prior and leaf prior exp(leaf) ~ InvGamma(a_h, b_h). In
# precision form this is XBART's variant 2: the precision of row i is a
# product of gamma leaves of g and, for a treated row, of h. Its blocks,
# after the prognostic one:
#
# - g given h: the variance-forest block above with the known precisions
#   omega_i exp(-z_i h(v_i)), the exact conditional of every leaf
#   theta = exp(leaf) ~ InvGamma(a + n/2, b + S/2), S the sum over the leaf
#   of omega_i exp(-z_i h_i) r_i^2 exp(-g_{-t,i}) / sigma2;
# - h given g: the same block on the treated rows, with the known precisions
#   omega_i exp(-g(x_i)), its leaves InvGamma(a_h + n/2, b_h + S/2) over the
#   treated rows of the leaf;
#
# and the precisions omega_i exp(-g_i - z_i h_i) then weight every other
# block. Both are the package's grow-and-prune step with the leaves
# integrated (the full gamma marginal with n/2 and a log b - lgamma(a)), and
# grow-from-root warm-start sweeps regrow both forests with the same
# marginal. XBART's departures from these conditionals (the specification's
# H1 to H9) are not reproduced. `potential_outcomes` imputes the unobserved potential outcome
# under an assumed correlation rho of the two arms' errors (a summary that
# depends on rho, which the data do not identify).

"""
    BCFFit

The result of [`bcf`](@ref): posterior draws of the prognostic forest, of the
treatment-effect forest and of the noise standard deviation.

- `mu_data`, `tau_data`: the [`BARTData`](@ref) of the two forests (the
  prognostic forest's predictors are `[X propensity]` when the propensity is
  one of them, else `X`; the treatment forest's are `x_moderate`, or `X`,
  followed by the propensity when it is one of them).
- `with_propensity`: whether the propensity is a predictor of the prognostic
  forest.
- `mu_trees`: one vector of trees per kept draw (leaf values on the
  transformed scale); `tau_trees` and `tau_coefficients`: the treatment
  forest's trees and, per tree, the coefficient of every node (transformed
  scale per unit of treatment).
- `treatment`: the training treatment.
  The draws of chain `c` are `(c - 1) * nsave + 1` to `c * nsave`.
- `sigma`: the noise standard deviation in the units of the response,
  `nsave × nchains`.
- `weights`, `weight_convention`: the observation weights as supplied (empty
  and `:none` without weights).
- `seed`, `nsave`, `nburn`, `nthin`, `nchains`.
- `mu_leaf_prior`, `tau_leaf_prior`: with `sample_leaf_scale_mu`
  (`sample_leaf_scale_tau`), the realized `(shape, scale)` of the
  inverse-gamma prior of that forest's leaf variance on the transformed
  scale, and `mu_leaf_variance`, `tau_leaf_variance` its `nsave × nchains`
  draws; `nothing` for a fixed leaf scale. Read them with
  [`leaf_scale`](@ref leaf_scale(::BCFFit, ::Symbol)).
- `ngfr`, `num_features_subsample_mu`, `num_features_subsample_tau`: the
  grow-from-root warm-start sweeps per chain and the feature subsamples of
  the two forests (`0` and `nothing` without them).
- `nosplit_penalty_mu`, `nosplit_penalty_tau`: XBART's multipliers of the
  "no split" weight in the grow-from-root sweeps of either forest (`1.0`
  without them).
- `propensity_in_tau`: whether the propensity is the last predictor of the
  treatment forest (`include_pi = :moderate` or `:both`); `separate_moderate`:
  whether the treatment forest has its own covariates (`x_moderate`), whose
  columns `tau_data` then holds.
- `half_cauchy_update`: `:exact` or `:bcf` for a half-Cauchy prognostic scale
  (`sample_leaf_scale_mu = :half_cauchy`), `:none` otherwise; `mu_multiplier`
  and `mu_precision` are then the `nsave × nchains` draws of the multiplier
  `m` and of the precision `delta` of the parameter expansion (`nothing`
  otherwise), and `mu_leaf_variance` the draws of the leaf variance of
  `m f`, `m^2 s^2 / delta`. The stored prognostic trees are those of `m f`.
- `half_normal_tau`: whether the treatment scale has the half-normal prior
  (`sample_leaf_scale_tau = :half_normal`); `tau_leaf_variance` then holds the
  draws of the leaf variance of `(b1 - b0) tau~`, `(b1 - b0)^2 d^2`.
- `arm_variances`: whether the noise variance differs between the arms;
  `sigma` is then the control arm's noise standard deviation and `sigma1`
  the treated arm's (`nothing` otherwise).
- `adaptive_coding`: whether the treatment coding was learned; `b0` and `b1`
  are then the `nsave × nchains` draws of the coding of the control and of
  the treated arm (`nothing` otherwise), the treatment forest's coefficients
  are those of `tau~`, and the effect is `(b1 - b0) tau~(x)`.
- `outcome`: `:gaussian` or `:probit`; `latent_offset` the probit offset `o`
  of `P(y = 1) = Φ(o + ...)` (`0.0` for a Gaussian outcome). A probit fit's
  `sigma` holds ones (the latent standard deviation).
- `treatment_columns`: `0` for one treatment vector, else the number `q` of
  columns of the treatment matrix; `treatment` then holds that matrix
  column by column, and every node of a treatment tree has `q` coefficients
  (`tau_coefficients[d][t][(j - 1) * q + a]` is coefficient `a` of node `j`).
- `tau0`: with `treatment_intercept = true`, the `q × (nsave * nchains)`
  draws of the treatment intercept on the transformed scale (latent scale
  for probit) per unit of treatment, and `tau0_prior_variance` its prior
  variance on that scale; `nothing` otherwise.
- `tau0_update`: how the intercept was drawn: `:translation` (its normal
  conditional followed by the translation move that shifts the intercept
  and the treatment forest together, as `bcf` does), `:conditional` (the
  conditional alone, as in a fit saved in format 11 or earlier) or `:none`
  (no intercept).
- `rfx_effects`, `rfx_group_variance`, `rfx_labels`, `rfx_groups`,
  `rfx_basis`: with `groups`, the draws of the random effects `w' b_g` in
  the units of the response (latent units for probit), `k × G × ndraws`,
  of their variances, `k × ndraws`, the sorted group labels, each training
  row's group number and the basis; `nothing` otherwise.
- `variance_trees`, `variance_prior`: with `ntrees_variance > 0`, the trees
  of the log-variance forest `g` per draw and the `(shape, scale)` of the
  inverse-gamma prior of `exp` of its leaves; `nothing` otherwise.
- `variance_tau_trees`, `variance_tau_prior`: with `ntrees_variance_tau > 0`,
  the trees of the treated log-variance forest `h` per draw (on the
  treatment forest's covariates, `tau_data`) and the `(shape, scale)` of the
  inverse-gamma prior of `exp` of its leaves; `nothing` otherwise.
- `variance_nosplit_penalty`, `variance_nosplit_penalty_tau`: XBART's
  multipliers of the "no split" weight in the grow-from-root sweeps of the
  two variance forests (`1.0` without them).
- `min_arm_n`: the arm-count rule of the treatment trees (`bcf`'s
  `min_arm_n`), `0` without it.
- `rfx_translation`: `:translation` when a column of the random-effects
  basis equals a treatment column (or, with adaptive coding, the basis holds
  two of the columns `1`, `z` and `1 - z`), so that the sampler translated
  the treatment term against the random effects (see [`bcf`](@ref)); `:none`
  otherwise, and in a fit saved in format 13 or earlier.
- `level_translation`: `:translation` when the random-effects basis has a
  column of ones, so that the sampler translated the prognostic forest's
  level against the random intercepts; `:none` otherwise, and in a fit saved
  in format 14 or earlier. `coding_update`: with adaptive coding,
  `:scale_shift_composed` (with a sampled treatment leaf scale, as `bcf`
  does: the coding's conditional draw, then the scale move with the leaf
  variance, the scale move with it held, and the shift move),
  `:scale_shift` (the conditional draw, one scale move and the shift move;
  as `bcf` does with a fixed or half-normal treatment scale) or
  `:conditional` (the conditional draw alone, as in a fit saved in format 14
  or earlier); `:none` without it. `:scale_subspace` and
  `:scale_subspace_composed` (the shift move replaced by a translation that
  also moves the prognostic leaves along eight directions, fit format 16)
  come only from an internal switch of the tests, not from `bcf`.
- `rfx_scale_move`: the scale move of the random effects' working parameter
  that every sweep ran (see [`bcf`](@ref)): `:composed` with random effects;
  `:none` without them, and in a fit saved before the move. `:held`,
  `:with_variance` and `:none` with random effects also come from an
  internal switch of the tests, not from `bcf`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 10, nburn = 10, seed = 1);

julia> fit isa BCFFit, length(fit.sigma), length(fit.tau_trees[1])
(true, 10, 3)
```
"""
struct BCFFit
    mu_data::BARTData{Float64}
    tau_data::BARTData{Float64}
    with_propensity::Bool
    mu_trees::Vector{Vector{Tree{Float64}}}
    tau_trees::Vector{Vector{Tree{Float64}}}
    tau_coefficients::Vector{Vector{Vector{Float64}}}
    treatment::Vector{Float64}
    sigma::Matrix{Float64}
    weights::Vector{Float64}
    weight_convention::Symbol
    seed::Union{Nothing, UInt64}
    nsave::Int
    nburn::Int
    nthin::Int
    nchains::Int
    mu_leaf_prior::Union{Nothing, Tuple{Float64, Float64}}
    tau_leaf_prior::Union{Nothing, Tuple{Float64, Float64}}
    mu_leaf_variance::Union{Nothing, Matrix{Float64}}
    tau_leaf_variance::Union{Nothing, Matrix{Float64}}
    # Grow-from-root warm-start sweeps per chain and the feature subsamples
    # of the two forests (fit format 5).
    ngfr::Int
    num_features_subsample_mu::Union{Nothing, Int}
    num_features_subsample_tau::Union{Nothing, Int}
    # Backlog gap 22 (fit format 6): XBART's no-split multipliers of the two
    # forests' grow-from-root sweeps, and the adaptive treatment coding with
    # its draws of b0 and b1.
    nosplit_penalty_mu::Float64
    nosplit_penalty_tau::Float64
    adaptive_coding::Bool
    b0::Union{Nothing, Matrix{Float64}}
    b1::Union{Nothing, Matrix{Float64}}
    # Gap 22 (fit format 6): one noise variance per arm; `sigma` then holds
    # the control arm's draws and `sigma1` the treated arm's.
    arm_variances::Bool
    sigma1::Union{Nothing, Matrix{Float64}}
    # Gaps 1 and 3 (fit format 9): the propensity in the treatment forest,
    # separate covariates of the treatment forest, and the half-Cauchy and
    # half-normal scales with the draws of the parameter expansion.
    propensity_in_tau::Bool
    separate_moderate::Bool
    half_cauchy_update::Symbol
    mu_multiplier::Union{Nothing, Matrix{Float64}}
    mu_precision::Union{Nothing, Matrix{Float64}}
    half_normal_tau::Bool
    # Gap 3, decision 0021 (fit format 11): the outcome and probit offset,
    # several treatment columns, the treatment intercept, random effects and
    # the variance forest.
    outcome::Symbol
    latent_offset::Float64
    treatment_columns::Int
    tau0::Union{Nothing, Matrix{Float64}}
    tau0_prior_variance::Union{Nothing, Float64}
    rfx_effects::Union{Nothing, Array{Float64, 3}}
    rfx_group_variance::Union{Nothing, Matrix{Float64}}
    rfx_labels::Union{Nothing, Vector{Any}}
    rfx_groups::Union{Nothing, Vector{Int}}
    rfx_basis::Union{Nothing, Matrix{Float64}}
    variance_trees::Union{Nothing, Vector{Vector{Tree{Float64}}}}
    variance_prior::Union{Nothing, Tuple{Float64, Float64}}
    # Gap 22 item 4, decision 0021 (fit format 11): the treated variance
    # forest and the no-split multipliers of both variance forests.
    variance_tau_trees::Union{Nothing, Vector{Vector{Tree{Float64}}}}
    variance_tau_prior::Union{Nothing, Tuple{Float64, Float64}}
    variance_nosplit_penalty::Float64
    variance_nosplit_penalty_tau::Float64
    # Gap 22 item 5, XBCF-GP (fit format 11): the arm-count rule of the
    # treatment trees, 0 without it.
    min_arm_n::Int
    # The update of the treatment intercept (fit format 12, design note
    # specs/bcf-tau0-joint-update): `:translation` (its conditional followed
    # by the translation move), `:conditional` (the conditional alone) or
    # `:none` (no intercept).
    tau0_update::Symbol
    # The ridge translation with random slopes on the treatment (fit format
    # 14, design note specs/bcf-rfx-slope-translation): `:translation` when
    # it ran (a direction exists), `:none` otherwise; `:span` (fit format 16,
    # design note specs/rfx-level-ridge-and-detection) when the column span
    # of the random-effects basis added a direction with a treatment part.
    rfx_translation::Symbol
    # The level translation and the coding moves (fit format 15, design note
    # specs/bcf-level-and-scale-moves): `level_translation` is `:translation`
    # when the level direction was in the joint translation (an all-ones
    # column of the random-effects basis), `:span` (fit format 16) when the
    # column span found it without an all-ones column, `:none` otherwise;
    # `coding_update`
    # is `:scale_shift` (the coding's conditional draw followed by the scale
    # and shift moves), `:scale_shift_composed` (with the composed scale
    # move), `:scale_subspace` and `:scale_subspace_composed` (fit format 16,
    # design note specs/bcf-ratio-direction: the shift move replaced by B3),
    # `:conditional` (the conditional draw alone) or `:none` (no adaptive
    # coding).
    level_translation::Symbol
    coding_update::Symbol
    # The scale move of the random effects' working parameter (fit format
    # 16, design note specs/rfx-scale-move): `:composed`, `:held`,
    # `:with_variance` or `:none` (also without random effects).
    rfx_scale_move::Symbol
end

function Base.show(io::IO, fit::BCFFit)
    print(
        io, "BCFFit(", fit.outcome === :probit ? "probit, " : "",
        _draws_label(fit.nsave, fit.nchains), ", ",
        length(first(fit.mu_trees)),
        " prognostic trees, ", length(first(fit.tau_trees)), " treatment trees)"
    )
    return nothing
end

function _bcf_vector(name::AbstractString, values, n::Int)
    values isa AbstractVector || throw(
        ArgumentError(
            "$name must be a vector with one element per row, got $(typeof(values))"
        )
    )
    length(values) == n || throw(
        ArgumentError(
            "$name must have one element per row ($n), got $(length(values))"
        )
    )
    out = Vector{Float64}(undef, n)
    for (i, v) in enumerate(values)
        (v isa Real && !(v isa Bool) && isfinite(v)) || throw(
            ArgumentError(
                "$name must hold finite real numbers, got $(repr(v)) at $i"
            )
        )
        out[i] = Float64(v)
    end
    return out
end

# The treatment: real numbers as `_bcf_vector`, or a vector of `Bool`, a
# binary treatment, as 0/1 (bcf accepts a logical treatment).
function _bcf_treatment(Z, n::Int)
    Z isa AbstractVector{Bool} || return _bcf_vector("Z", Z, n)
    length(Z) == n || throw(
        ArgumentError(
            "Z must have one element per row ($n), got $(length(Z))"
        )
    )
    return Float64.(Z)
end

# The median of |N(0, 1)|, Phi^{-1}(3/4) (bcf 2.0.2 uses 0.674).
const _HALF_NORMAL_MEDIAN = 0.6744897501960817

# The value a `bcf` leaf-scale keyword passes to its sampler: the
# parameter-expanded scale (`special`, handled by `bcf`) passes `false`;
# any other symbol is refused here, the rest by the sampler.
function _bcf_leaf_scale_option(name::AbstractString, value, special::Symbol)
    value === special && return false
    value isa Symbol && throw(
        ArgumentError(
            "$name must be true, false, an InverseGammaLeafScale or $(repr(special)), got " *
                "$(repr(value))"
        )
    )
    return value
end

# The placement of the propensity (`include_pi`, gap 3): one of the four
# symbols, `:none` exactly when no propensity is given.
function _bcf_include_pi(include_pi, propensity)
    choice = _check_choice("include_pi", include_pi, (:control, :moderate, :both, :none))
    if propensity === nothing
        choice === :none || throw(
            ArgumentError(
                "include_pi = $(repr(choice)) needs a propensity, got propensity = nothing"
            )
        )
    else
        choice === :none && throw(
            ArgumentError(
                "include_pi = :none uses no propensity: pass propensity = nothing, or place it " *
                    "with include_pi = :control, :moderate or :both"
            )
        )
    end
    return choice
end

# The treatment forest's own covariates (`x_moderate`), or `nothing` for `X`.
function _bcf_moderate(x_moderate, n::Int)
    x_moderate === nothing && return nothing
    x_moderate isa AbstractMatrix || throw(
        ArgumentError(
            "x_moderate must be a matrix with one row per row of X (a single covariate as an " *
                "n x 1 matrix), got $(typeof(x_moderate))"
        )
    )
    size(x_moderate, 1) == n || throw(
        ArgumentError(
            "x_moderate must have one row per row of X ($n), got $(size(x_moderate, 1))"
        )
    )
    return x_moderate
end

# The full conditional of the multiplier `m ~ N(0, 1)` of the half-Cauchy
# expansion given the unscaled prognostic fit `f`, the partial residual `r`
# (`y* - b_z tau~(x)`, or `y* - tau(x) z`), the precisions `w` (empty: all
# one) and the noise variance `v`: the regression of `r` on `f` without
# intercept, `precision = 1 + sum(w f^2) / v` and
# `mean = (sum(w f r) / v) / precision`, returned as `(mean, precision)`.
function _half_cauchy_multiplier_conditional(
        f::AbstractVector, r::AbstractVector,
        w::AbstractVector, v::Real
    )
    P = 1.0
    S = 0.0
    for i in eachindex(f)
        wi = isempty(w) ? 1.0 : Float64(w[i])
        fi = Float64(f[i])
        P += wi * fi * fi / v
        S += wi * fi * Float64(r[i]) / v
    end
    return (S / P, P)
end

# The gamma distribution `(shape, rate)` from which the precision `delta` of the half-Cauchy
# expansion is drawn, given the `nleaves` leaves of the unscaled prognostic
# forest with `S` the sum of their squares over the fixed leaf variance and
# the current `delta`: `rule = :exact` gives the full conditional
# `Gamma((1 + L)/2, rate (1 + S)/2)` under `delta ~ Gamma(1/2, rate 1/2)`;
# `rule = :bcf` gives bcf 2.0.2's update, `rate (1 + delta S)/2`, which is not
# that conditional unless `delta = 1` (design note specs/bcf-note, D5).
function _half_cauchy_precision_conditional(
        nleaves::Integer, S::Real, delta::Real,
        rule::Symbol
    )
    shape = (1 + nleaves) / 2
    rule === :exact && return (shape, (1 + Float64(S)) / 2)
    rule === :bcf && return (shape, (1 + Float64(delta) * Float64(S)) / 2)
    throw(ArgumentError("rule must be :exact or :bcf, got $(repr(rule))"))
end

# The two steps of the half-Cauchy expansion after the treatment block
# (file header). The prognostic sampler holds g = m f with leaf variance
# m^2 s^2 / delta; `expansion` is (m, delta), `ystar` the transformed
# response, `tau_fit` the current treatment term and `base_tau2` = s^2.
#
# 1. m from its normal conditional given f = g / m, the partial residual
#    y* - tau_fit, the precisions and sigma2; then every leaf of g is
#    multiplied by m_new / m_old and the residual recomputed from the trees.
# 2. delta from `rule`'s gamma distribution given the leaves of f = g / m;
#    then the sampler's leaf variance is set to m^2 s^2 / delta.
#
# `other` (empty: none) holds further terms of the mean that are not the
# prognostic forest's, the random effects (gap 3); r is then y* - tau_fit -
# other.
function _bcf_draw_expansion!(
        expansion::Vector{Float64}, mu::BARTSampler{T},
        ystar::AbstractVector, tau_fit::Vector{Float64}, base_tau2::Float64,
        rule::Symbol, other::Vector{Float64} = Float64[]
    ) where {T}
    m_old, delta_old = expansion
    n = length(tau_fit)
    f = Vector{Float64}(undef, n)
    r = Vector{Float64}(undef, n)
    for i in 1:n
        f[i] = Float64(mu.target[i] - mu.residual[i]) / m_old
        r[i] = Float64(ystar[i]) - tau_fit[i]
        isempty(other) || (r[i] -= other[i])
    end
    mean, P = _half_cauchy_multiplier_conditional(
        f, r, mu.workspace.weights,
        Float64(mu.sigma2)
    )
    m = mean + randn(mu.rng) / sqrt(P)
    (isfinite(m) && m != 0) || throw(
        NumericalStateError(
            "the half-Cauchy multiplier draw $m is not a nonzero finite number"
        )
    )
    ratio = m / m_old
    count = 0
    sumsq = 0.0
    for state in mu.trees
        tree = state.tree
        for node in _node_ids(tree)
            (tree.used[node] && _is_leaf(tree, node)) || continue
            tree.value[node] = T(Float64(tree.value[node]) * ratio)
            unscaled = Float64(tree.value[node]) / m
            count += 1
            sumsq += unscaled * unscaled
        end
    end
    # The residual from the rescaled trees, exactly (as a residual check).
    fit = _ensemble_fit!(mu.scratch, mu.trees)
    largest = zero(T)
    for i in eachindex(mu.residual)
        mu.residual[i] = mu.target[i] - fit[i]
        largest = max(largest, abs(mu.residual[i]))
    end
    mu.sweeps_since_check = 0
    mu.magnitude = largest
    shape, rate = _half_cauchy_precision_conditional(
        count, sumsq / base_tau2, delta_old,
        rule
    )
    delta = _rand_gamma(mu.rng, shape) / rate
    (isfinite(delta) && delta > 0) || throw(
        NumericalStateError(
            "the half-Cauchy precision draw $delta is not a positive finite number"
        )
    )
    tau2 = T(m * m * base_tau2 / delta)
    (isfinite(tau2) && tau2 > 0) || throw(
        NumericalStateError(
            "the prognostic leaf variance $tau2 is not a positive finite number"
        )
    )
    mu.tau2 = tau2
    expansion[1] = m
    expansion[2] = delta
    return expansion
end

"""
    bcf(X, Z, y; propensity, ntrees_mu = 200, ntrees_tau = 50, nsave = 1000,
        nburn = 1000, nthin = 1, nchains = 1, k_mu = 2.0, alpha_mu = 0.95,
        beta_mu = 2.0, k_tau = 2.0, alpha_tau = 0.25, beta_tau = 3.0, min_leaf_n = 1,
        max_depth_mu = nothing, max_depth_tau = nothing, nu = 3.0,
        calibration_q = 0.9, sigest = nothing, weights = nothing,
        weight_convention = :precision, sample_leaf_scale_mu = false,
        sample_leaf_scale_tau = false, ngfr = 0, num_features_subsample_mu = nothing,
        num_features_subsample_tau = nothing, nosplit_penalty_mu = 1.0,
        nosplit_penalty_tau = 1.0, adaptive_coding = false, arm_variances = false,
        x_moderate = nothing, include_pi = :control, half_cauchy_update = :exact,
        outcome = GaussianOutcome(), delta_max = nothing,
        treatment_intercept = false, tau0_prior_variance = nothing,
        groups = nothing, rfx_basis = nothing, rfx_shape = 1.0, rfx_scale = 1.0,
        working_variance = 1.0, ntrees_variance = 0, variance_calibration = 1.5,
        variance_shape = nothing, variance_scale = nothing, variance_alpha = 0.95,
        variance_beta = 2.0, variance_min_leaf_n = 5, variance_max_depth = nothing,
        variance_num_features_subsample = nothing, variance_nosplit_penalty = 1.0,
        ntrees_variance_tau = 0, variance_calibration_tau = 1.5,
        variance_shape_tau = nothing, variance_scale_tau = nothing,
        variance_alpha_tau = 0.95, variance_beta_tau = 2.0, variance_min_leaf_n_tau = 5,
        variance_max_depth_tau = nothing, variance_num_features_subsample_tau = nothing,
        variance_nosplit_penalty_tau = 1.0, min_arm_n = nothing, seed = nothing,
        rng = nothing) -> BCFFit

Fit a Bayesian causal forest (Hahn, Murray and Carvalho 2020):

    y_i = mu(x_i, pi_i) + tau(x_i) z_i + e_i,   e_i ~ N(0, sigma²),

with a prognostic forest `mu` of `ntrees_mu` trees and a treatment-effect
forest `tau` of `ntrees_tau` trees, each with the package's tree prior
(`alpha_*`, `beta_*`, `min_leaf_n`, `max_depth_*`) and leaf prior
`N(0, 0.25 / (k_* ^2 ntrees_*))` on the transformed scale of [`bart`](@ref),
and the noise prior of `bart` (`nu`, `calibration_q`, `sigest`). The defaults
of the treatment forest (fewer trees, `alpha = 0.25`, `beta = 3`) shrink it
towards a homogeneous effect, as in the paper and in StochTree's `bcf()`.

`Z` is one treatment column, binary (0/1, or `false`/`true`) or continuous;
`tau(x)` is then the effect of one unit of treatment. A treatment that takes
one value on every training row (or a treatment-matrix column that does) is
refused with an `ArgumentError`: its effect cannot be estimated from data in
which the treatment never varies. `propensity` is a
required keyword: a vector of estimated propensities (or, for a continuous
treatment, of `E[Z | X]`), or `nothing`, which states that none is used. The
package fits no propensity model.

`include_pi` says where the propensity enters, as the last predictor of a
forest: `:control` (the default with a propensity; the prognostic forest, as
in the paper), `:moderate` (the treatment forest), `:both` or `:none` (the
default, and the only value, with `propensity = nothing`). A propensity
given with `include_pi = :none`, or any other value, is refused.
`x_moderate` is a matrix of the treatment forest's covariates with one row
per row of `X` (by default `X` itself); `X` then holds the prognostic
forest's. These are bcf's `include_pi` and `x_moderate` (in bcf 2.0.2 an
unrecognised `include_pi` acts as `"none"`; here it is an error).

Known observation weights (`weights`, `weight_convention`, as for
[`bart`](@ref)) scale the noise variance of each observation; both forests'
conditionals and that of `sigma²` are weighted. They are precision weights,
not frequency weights: the conditional of `sigma²` has shape `(nu + n)/2`
with `n` the number of rows, so integer weights do not reproduce a fit to
rows repeated that many times.

`sample_leaf_scale_mu` and `sample_leaf_scale_tau` (`false`, `true` or an
[`InverseGammaLeafScale`](@ref)) give the leaf variance of the prognostic
or the treatment forest an inverse-gamma prior, drawn at every sweep from
its conditional given that forest's leaves; the default prior has shape 1.5
and harmonic mean the fixed leaf variance above, and a given `scale` is in
squared response units (per squared unit of treatment for `tau`). This is
StochTree's `sample_sigma2_leaf` of `bcf()` (on for the prognostic forest
and off for the treatment forest by default there) with the package's
calibration.

The scale priors of Hahn, Murray and Carvalho (2020, section 5.2), sampled
by parameter expansion as bcf does (`use_muscale`, `use_tauscale`):

- `sample_leaf_scale_mu = :half_cauchy`: the prognostic function is
  `m f(x)` with `m ~ N(0, 1)` and the leaves of `f` `N(0, s²/δ)` given
  `δ ~ Gamma(1/2, rate 1/2)`, `s²` the fixed leaf variance above, so the leaf
  standard deviation `|m| s / √δ` of `m f` is half-Cauchy with scale (and
  median) `s`, and the prior scale of `mu(x)` has median `0.5 / k_mu` on the
  transformed scale (`0.5 r / k_mu` in response units, with
  `r = fit.mu_data.transform.scale`; choose `k_mu` for another median, such
  as the paper's `2 sd(y)`). `m` and `δ` are drawn at every sweep from their
  exact conditionals.
- `half_cauchy_update = :bcf` replaces the draw of `δ` by bcf 2.0.2's
  update, `Gamma((1 + L)/2, rate (1 + δ S)/2)` with the current `δ` (`L` the
  number of leaves of `f`, `S` the sum of their squares over `s²`). **It does
  not sample the half-Cauchy model**: the stated posterior is not its
  stationary distribution (with no data `δ` stays near one instead of
  following its chi-squared prior, so the scale is in effect half-normal).
  It is offered only to reproduce bcf; the default `:exact` draws `δ` from
  its conditional.
- `sample_leaf_scale_tau = :half_normal`: the adaptive coding below
  (`adaptive_coding` is then `true` and may not be set `false`) with the
  treatment forest's leaf standard deviation `d` set to `s_tau / 0.67449`
  (`s_tau` the fixed leaf standard deviation, `0.67449` the median of
  `|N(0, 1)|`), so that the leaf standard deviation `|b_1 - b_0| d` of the
  effect is half-normal with median `s_tau`, and the prior scale of `tau(x)`
  has median `0.5 / k_tau` on the transformed scale (bcf divides by `0.674`).

A sweep updates the prognostic trees and `sigma²` given the treatment term,
then the treatment trees given the prognostic fit and `sigma²`. With
`ngfr > 0` each chain first runs `ngfr` grow-from-root sweeps
([`grow_from_root!`](@ref)), the same two blocks with every tree regrown from
the root (the treatment trees' split weights integrate each leaf's effect
out); they are an approximate warm start and are never kept.
`num_features_subsample_mu` and `num_features_subsample_tau` subsample the
predictors of each regrown tree of either forest (the prognostic forest's
predictors include the propensity). `nosplit_penalty_mu` and
`nosplit_penalty_tau` multiply the weight of "no split" in those sweeps
(XBART's no-split penalty; see [`grow_from_root!`](@ref)); they change the
warm start, not the posterior. Grow-from-root sweeps cannot be combined
with a sampled leaf scale or the half-Cauchy prognostic scale.

`adaptive_coding = true` (binary treatment only) replaces `tau(x) z` by
`b_z tau~(x)` with `b_0, b_1 ~ N(0, 1/2)` independently (the adaptive coding
of Hahn, Murray and Carvalho 2020, section 5.3, which XBCF uses, Krantsevich,
He and Hahn 2023): the effect is `(b_1 - b_0) tau~(x)`, whose prior no longer
depends on which arm is labelled treated. `tau~` has the treatment forest's
prior and `b_0`, `b_1` are drawn at every sweep from their normal
conditionals, an exact Gibbs step; each chain starts from `b_0 = -1/2`,
`b_1 = 1/2`. The draws are kept in `fit.b0` and `fit.b1`; [`cate`](@ref),
`predict` and the other verbs include them. With a learned coding the model
treats the two arms alike: recoding `Z` as `1 - Z` negates the effect. Only
`(b_1 - b_0) tau~(x)` is identified: `b_0`, `b_1` and the treatment leaf
scale are identified neither in sign nor in scale. After the conditional
draw, every sweep moves the coding along its scale by an exact generalized
Gibbs step (the part of `tau~` the data see divided by the same factor),
then shifts `b_0` and `b_1` together with the prognostic forest's level (and
the random intercepts' mean) by an exact Gaussian step; `fit.coding_update`
records `:scale_shift`. With a sampled treatment leaf scale the scale move is
made twice, first with every leaf and the leaf variance, then on the part
the data see with the new leaf variance held (`:scale_shift_composed`). The sign is never changed; read the effect through
`cate` and `ate`, not through `fit.b0` and `fit.b1`.

`arm_variances = true` (binary treatment only) gives each arm its own noise
variance, `e_i ~ N(0, sigma_{z_i}^2)`, as XBCF does (Krantsevich, He and Hahn
2023, section 3.1); both variances have the noise prior of the common one
(`nu`, `calibration_q`, `sigest`) and are drawn at every sweep from their
inverse-gamma conditionals. `fit.sigma` then holds the control arm's draws
and `fit.sigma1` the treated arm's, and the predictive verbs add the noise
of each row's arm.

**The rest of BCF** (Hahn, Murray and Carvalho 2020; StochTree's `bcf()`):

- `treatment_intercept = true` adds an intercept to the effect,
  `tau_0 + tau(x)`, with `tau_0 ~ N(0, V0)` (one per treatment column),
  drawn at every sweep from its normal conditional and then moved together
  with the treatment forest by an exact translation along the ridge on
  which only `tau_0 + tau(x)` is identified (`fit.tau0_update` records
  `:translation`). `tau0_prior_variance`
  is `V0` in squared units of the response per squared unit of treatment;
  by default the sample variance of `y` (StochTree's default; of the labels,
  on the latent scale, for probit). With adaptive coding the term is
  `b_z (tau_0 + tau~(x))`. The draws are `fit.tau0` (transformed scale);
  [`cate`](@ref) and the predictive verbs include it.
- `outcome = ProbitOutcome()` fits a binary `y` (0/1 or `false`/`true`):
  `P(y = 1 | x, z) = Φ(o + mu(x) + tau(x) z)`, `o` the offset of
  [`ProbitOutcome`](@ref) (by default `Φ⁻¹(mean(y))`), sampled with the
  latent variables of Albert and Chib (1993), an exact Gibbs step. The
  prognostic forest has the probit leaf prior of [`bart`](@ref)
  (`N(0, (3 / (k_mu √ntrees_mu))²)`); the treatment forest's leaf variance
  is StochTree's calibration `(delta_max / (q φ(0)))² / ntrees_tau`
  (`q = Φ⁻¹(0.84135)`, `delta_max` the largest plausible change of the
  probability between the arms, default `0.9`), or, when `k_tau` is given,
  `(3 / (k_tau √ntrees_tau))²` (not both). [`cate`](@ref) is then on the
  latent scale; `predict` and `fitted` give probabilities. Not with weights,
  `arm_variances`, a variance forest, `sample_leaf_scale_tau` or the
  half-Cauchy and half-normal scales.
- A treatment **matrix** `Z` (one column per treatment) gives the treatment
  forest a vector leaf: `tau(x)` has one coefficient per column, with prior
  `N(0, s² I)` per leaf. [`cate`](@ref) then returns an
  `nrows × q × ndraws` array and [`ate`](@ref) an `ndraws × q` matrix. Not
  with `adaptive_coding`, `arm_variances`, `sample_leaf_scale_tau` or the
  half-normal scale.
- `groups` (one label per row) adds random effects `w_i' b_g(i)` with the
  parameter-expanded prior of [`bart_random_effects`](@ref) (`rfx_basis`,
  by default an intercept; `rfx_shape`, `rfx_scale`, `working_variance` on
  the transformed scale). They are part of the mean, not of `tau(x)`:
  [`cate`](@ref) excludes them; `predict` and the other verbs then take
  `groups` (and `rfx_basis`) for their rows; `random_effects(fit)` returns
  their draws. With random intercepts (a column of `rfx_basis` equal to one
  on every training row, as in the default basis) only the sum of the
  prognostic forest's level and the intercepts' mean is identified: every
  sweep moves the two together by an exact translation whose conditional
  involves only the priors (`fit.level_translation` records
  `:translation`), and the group effects `random_effects(fit)` returns share
  their overall level with the prognostic forest, a level set by the priors;
  compare centred effects. With random slopes on the treatment (a column of
  `rfx_basis` equal to a treatment column, such as `rfx_basis = [1 z]`; with adaptive
  coding, two of the columns `1`, `z` and `1 - z`), only the sum of the
  treatment term and the random effects is identified: every sweep then moves the treatment
  intercept, the treatment forest and the group slopes together by an exact
  translation along that ridge (`fit.rfx_translation` records
  `:translation`), and [`cate`](@ref) and [`ate`](@ref) are the effect for a
  group at the slopes' prior mean of zero, how the effect is divided between
  them and the slopes being set by the priors; for a counterfactual `Z`,
  pass the random-effects basis evaluated at that `Z`. These directions are
  also detected when `rfx_basis` reaches the constant or the treatment only
  through a combination of its columns (its column span on the training
  rows, such as `[1 .- z  z]` or `1 .+ z`); the same translation then moves
  along them and the fit records `:span` in `level_translation` (a level
  direction) or `rfx_translation` (one with a treatment part). The span is
  computed exactly, in real arithmetic on the stored values, so a complement
  computed in floating point (`1 .- x` for `x` given in decimals) may not
  qualify even though `x + (1 - x) == 1.0` evaluates true; to have the
  moves, include an all-ones column or code indicators as integers. Every
  sweep with groups also rescales the working parameter, the group
  parameters and the variance components along the direction that leaves
  every group effect unchanged, by an exact draw whose conditional involves
  only the priors (`fit.rfx_scale_move` records `:composed`); it changes how
  fast the group variance mixes, not the posterior.
- `ntrees_variance > 0` adds a log-linear variance forest,
  `e_i ~ N(0, sigma² exp(g(x_i)))`, with the prior and keywords of
  [`bart_heteroskedastic`](@ref) (`variance_*`; its trees split the
  prognostic forest's covariates). Read it with `conditional_variance(fit, X;
  propensity)`. Not with `arm_variances` or probit.
  `variance_nosplit_penalty` multiplies the weight of "no split" in its
  grow-from-root sweeps.
- `ntrees_variance_tau > 0` (with a variance forest and one binary
  treatment) adds a second log-linear variance forest `h` that acts on the
  treated rows only, `e_i ~ N(0, sigma² exp(g(x_i) + z_i h(v_i)))`, `v_i`
  the treatment forest's covariates (the heteroskedastic XBCF, with the
  noise of the two arms free to differ as a function of `v`). Its trees
  partition the treated rows, with their own tree prior and leaf prior
  (`variance_*_tau`, the defaults and the calibration of the forest `g`, by
  its own tree count). Both forests are drawn from their exact conditionals
  after the prognostic block. Read it with `conditional_variance(fit, X, Z;
  propensity, x_moderate)`.

**XBCF-GP's arm-count rule** (Wang, He and Hahn 2024, section 4.2, its
`Nmin`): `min_arm_n = k` (binary treatment vector only; off by default)
makes a rule of a treatment tree legal only if each of the two children it
realises keeps at least `k` training rows of each arm, in addition to
`min_leaf_n` rows in all. Rows with equal values of the split predictor go to
the same child, so ties cannot break the rule. Like `min_leaf_n` it is part
of the treatment trees' prior: the rule mass of a node is renormalized over
its legal rules and a node with none is a leaf, in the sampler's moves and in
the grow-from-root sweeps alike. Prognostic trees have no arm-count rule.
`min_arm_n = 1` forbids a treatment leaf holding a single arm; the paper uses
20 with 500 rows. The rule is meant for [`cate_gp`](@ref), which extrapolates
the treatment forest beyond the region where both arms are observed.

These blocks compose with each other and with the options above except where
stated; an unsupported combination is an error naming it.
[`potential_outcomes`](@ref) gives the joint posterior of both potential
outcomes of the training rows under an assumed correlation `rho`.

`nchains`
chains are run, in parallel when Julia has several threads, each with
`nburn` sweeps discarded and `nsave` kept, one every `nthin`; a seed alone
reproduces the run. Without `seed` or `rng` the run is unseeded and the
drawn seed recorded.

Read the fit with [`cate`](@ref) (conditional average treatment effects),
[`ate`](@ref), `predict(fit, X, Z; propensity, x_moderate)`, `fitted(fit)`,
`sigma`, `credible_interval`, `posterior_predictive` and
`predictive_interval`; bcf's `mu`, the expected response under control
`E[Y | z = 0, x]`, is `predict` with `Z` all zero.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1); z = repeat([0.0, 1.0], 50);

julia> y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.1 .* cos.(97 .* (1:100));

julia> fit = bcf(X, z, y; propensity = fill(0.5, 100), ntrees_mu = 20, ntrees_tau = 10,
           nsave = 200, nburn = 200, seed = 1)
BCFFit(200 draws, 20 prognostic trees, 10 treatment trees)

julia> effect = vec(sum(cate(fit, [0.1; 0.9;;]); dims = 2)) ./ 200;

julia> effect[2] > effect[1]
true

julia> hc = bcf(X, z, y; propensity = fill(0.5, 100), include_pi = :both, ntrees_mu = 20,
           ntrees_tau = 10, nsave = 50, nburn = 50, seed = 1,
           sample_leaf_scale_mu = :half_cauchy, sample_leaf_scale_tau = :half_normal);

julia> hc.adaptive_coding, hc.half_cauchy_update, size(hc.mu_multiplier)
(true, :exact, (50, 1))
```
"""
function bcf(
        X::AbstractMatrix, Z::AbstractVecOrMat, y::AbstractVector; propensity,
        kwargs...
    )
    haskey(kwargs, :_tau0_update) && throw(
        ArgumentError(
            "_tau0_update is an internal switch of the tests, not a keyword of bcf, got " *
                "_tau0_update = $(repr(kwargs[:_tau0_update])); the treatment intercept is always " *
                "drawn by its conditional followed by the translation move"
        )
    )
    haskey(kwargs, :_rfx_translation) && throw(
        ArgumentError(
            "_rfx_translation is an internal switch of the tests, not a keyword of bcf, got " *
                "_rfx_translation = $(repr(kwargs[:_rfx_translation])); the ridge translation " *
                "with random slopes on the treatment always runs when a direction exists"
        )
    )
    haskey(kwargs, :_level_translation) && throw(
        ArgumentError(
            "_level_translation is an internal switch of the tests, not a keyword of bcf, got " *
                "_level_translation = $(repr(kwargs[:_level_translation])); the level translation " *
                "always runs when the random-effects basis has an all-ones column"
        )
    )
    haskey(kwargs, :_coding_update) && throw(
        ArgumentError(
            "_coding_update is an internal switch of the tests, not a keyword of bcf, got " *
                "_coding_update = $(repr(kwargs[:_coding_update])); with adaptive coding the " *
                "coding scale and shift moves always follow the coding's conditional draw"
        )
    )
    haskey(kwargs, :_ridge_detection) && throw(
        ArgumentError(
            "_ridge_detection is an internal switch of the tests, not a keyword of bcf, got " *
                "_ridge_detection = $(repr(kwargs[:_ridge_detection])); the ridge directions are " *
                "always detected by the column span of the random-effects basis"
        )
    )
    haskey(kwargs, :_rfx_scale_move) && throw(
        ArgumentError(
            "_rfx_scale_move is an internal switch of the tests, not a keyword of bcf, got " *
                "_rfx_scale_move = $(repr(kwargs[:_rfx_scale_move])); the scale move of the random " *
                "effects' working parameter always runs with groups"
        )
    )
    prep = _bcf_prepare(X, Z, y; propensity = propensity, kwargs...)
    parts = _run_chains(c -> _bcf_run_chain(prep, c), prep.nchains)
    return _bcf_assemble(prep, parts)
end

# The treatment: a vector (one column, `ncols = 0`) as `_bcf_treatment`, or
# a matrix of finite reals (`ncols = q`). Returns the treatment basis (a
# vector or an n x q matrix), the scalar treatment (empty for a matrix) and
# `ncols`.
function _bcf_treatment_input(Z, n::Int)
    Z isa AbstractVector && (z = _bcf_treatment(Z, n); return (z, z, 0))
    Z isa AbstractMatrix || throw(
        ArgumentError(
            "Z must be a vector (one treatment) or a matrix (one column per treatment), got " *
                "$(typeof(Z))"
        )
    )
    size(Z, 1) == n || throw(
        ArgumentError(
            "Z must have one row per row of X ($n), got $(size(Z, 1))"
        )
    )
    eltype(Z) === Bool && throw(
        ArgumentError(
            "a treatment matrix must hold real numbers (code a logical treatment as 0/1), got " *
                "a matrix of Bool"
        )
    )
    W = _basis_matrix(Z, n)
    return (W, Float64[], size(W, 2))
end

# A treatment that never varies over the training rows leaves its effect
# unidentified: tau(x) z is then confounded with mu(x), and the fit would
# return a prior-driven effect. Refused for the treatment vector and for each
# column of a treatment matrix (`basis` as `_bcf_treatment_input` returns it,
# `Z` the caller's input, whose element is the value reported). Prediction
# at a constant treatment is not affected.
function _bcf_check_treatment_varies(Z, basis::AbstractVecOrMat{Float64})
    size(basis, 1) == 0 && return nothing
    for j in axes(basis, 2)
        col = view(basis, :, j)
        all(==(col[1]), col) || continue
        value = Z isa AbstractVector ? Z[firstindex(Z)] :
            Z[firstindex(Z, 1), firstindex(Z, 2) + j - 1]
        what = Z isa AbstractVector ? "the treatment Z" : "treatment column $j of Z"
        throw(
            ArgumentError(
                "$what is constant over the $(size(basis, 1)) training rows " *
                    "(every row is $(repr(value))); the treatment effect cannot be estimated from " *
                    "data in which the treatment never varies"
            )
        )
    end
    return nothing
end

# Resolve and check every option of `bcf`, and build the first chain's
# samplers; everything a chain needs, as a named tuple.
function _bcf_prepare(
        X::AbstractMatrix, Z, y::AbstractVector; propensity,
        ntrees_mu = 200, ntrees_tau = 50, nsave = 1000, nburn = 1000, nthin = 1, nchains = 1,
        k_mu = 2.0, alpha_mu = 0.95, beta_mu = 2.0, k_tau = nothing, alpha_tau = 0.25,
        beta_tau = 3.0, min_leaf_n = 1, max_depth_mu = nothing, max_depth_tau = nothing,
        nu = nothing, calibration_q = nothing, sigest = nothing, weights = nothing,
        weight_convention = :precision, sample_leaf_scale_mu = false,
        sample_leaf_scale_tau = false, ngfr = 0, num_features_subsample_mu = nothing,
        num_features_subsample_tau = nothing, nosplit_penalty_mu = 1.0, nosplit_penalty_tau = 1.0,
        adaptive_coding = sample_leaf_scale_tau === :half_normal, arm_variances = false,
        x_moderate = nothing, include_pi = propensity === nothing ? :none : :control,
        half_cauchy_update = :exact, outcome = GaussianOutcome(), delta_max = nothing,
        treatment_intercept = false, tau0_prior_variance = nothing, groups = nothing,
        rfx_basis = nothing, rfx_shape = 1.0, rfx_scale = 1.0, working_variance = 1.0,
        ntrees_variance = 0, variance_calibration = 1.5, variance_shape = nothing,
        variance_scale = nothing, variance_alpha = 0.95, variance_beta = 2.0,
        variance_min_leaf_n = 5, variance_max_depth = nothing,
        variance_num_features_subsample = nothing, variance_nosplit_penalty = 1.0,
        ntrees_variance_tau = 0, variance_calibration_tau = 1.5, variance_shape_tau = nothing,
        variance_scale_tau = nothing, variance_alpha_tau = 0.95, variance_beta_tau = 2.0,
        variance_min_leaf_n_tau = 5, variance_max_depth_tau = nothing,
        variance_num_features_subsample_tau = nothing, variance_nosplit_penalty_tau = 1.0,
        min_arm_n = nothing, seed = nothing, rng = nothing, _tau0_update = :translation,
        _rfx_translation = :translation, _level_translation = :translation,
        _coding_update = nothing, _ridge_detection = :span, _rfx_scale_move = :composed
    )
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    n = size(X, 1)
    basis_in, z, tcols = _bcf_treatment_input(Z, n)
    _bcf_check_treatment_varies(Z, basis_in)
    adaptive_coding isa Bool || throw(
        ArgumentError(
            "adaptive_coding must be true or false, got $(repr(adaptive_coding))"
        )
    )
    # The outcome (gap 3): Gaussian or probit.
    (outcome isa GaussianOutcome || outcome isa ProbitOutcome) || throw(
        NotImplementedError(
            "outcome of bcf", repr(outcome), "GaussianOutcome() or ProbitOutcome()"
        )
    )
    probit = outcome isa ProbitOutcome
    # The learned scales (gap 1): the half-Cauchy prognostic scale and the
    # half-normal treatment scale are values of the leaf-scale keywords.
    half_cauchy = sample_leaf_scale_mu === :half_cauchy
    half_normal = sample_leaf_scale_tau === :half_normal
    leaf_mu = _bcf_leaf_scale_option(
        "sample_leaf_scale_mu", sample_leaf_scale_mu,
        :half_cauchy
    )
    leaf_tau = _bcf_leaf_scale_option(
        "sample_leaf_scale_tau", sample_leaf_scale_tau,
        :half_normal
    )
    half_normal && !adaptive_coding && throw(
        ArgumentError(
            "sample_leaf_scale_tau = :half_normal is the learned coding b0, b1 with a " *
                "calibrated leaf scale; it cannot be combined with adaptive_coding = false"
        )
    )
    hc_rule = _check_choice("half_cauchy_update", half_cauchy_update, (:exact, :bcf))
    (hc_rule === :exact || half_cauchy) || throw(
        ArgumentError(
            "half_cauchy_update = $(repr(hc_rule)) applies only with sample_leaf_scale_mu = " *
                ":half_cauchy, got sample_leaf_scale_mu = $(repr(sample_leaf_scale_mu))"
        )
    )
    arm_variances isa Bool || throw(
        ArgumentError(
            "arm_variances must be true or false, got $(repr(arm_variances))"
        )
    )
    # Several treatment columns (gap 3): the options of one binary treatment
    # are refused.
    if tcols > 0
        for (flag, name) in (
                (adaptive_coding, "adaptive_coding"),
                (arm_variances, "arm_variances"),
            )
            flag && throw(
                NotImplementedError(
                    name, "true with a treatment matrix of " *
                        "$tcols columns", "$name = false, or one treatment vector"
                )
            )
        end
        leaf_tau === false || throw(
            NotImplementedError(
                "sample_leaf_scale_tau",
                "$(repr(sample_leaf_scale_tau)) with a treatment matrix of $tcols columns",
                "sample_leaf_scale_tau = false, or one treatment vector"
            )
        )
    end
    for (flag, name) in ((adaptive_coding, "adaptive_coding"), (arm_variances, "arm_variances"))
        flag || continue
        bad = findfirst(t -> !(t == 0.0 || t == 1.0), z)
        bad === nothing || throw(
            ArgumentError(
                "$name needs a binary (0/1) " *
                    "treatment, got Z[$bad] = $(z[bad])"
            )
        )
    end
    # XBCF-GP's arm-count rule (gap 22 item 5): a binary treatment vector.
    arm_n = min_arm_n === nothing ? 0 : _check_integer("min_arm_n", min_arm_n; min = 1)
    if arm_n > 0
        tcols == 0 || throw(
            NotImplementedError(
                "min_arm_n", "$arm_n with a treatment " *
                    "matrix of $tcols columns", "min_arm_n = nothing, or one binary treatment vector"
            )
        )
        bad = findfirst(t -> !(t == 0.0 || t == 1.0), z)
        bad === nothing || throw(
            ArgumentError(
                "min_arm_n needs a binary (0/1) treatment, " *
                    "got Z[$bad] = $(z[bad])"
            )
        )
    end
    arm_rule = arm_n == 0 ? nothing : _ArmRule(Bool[t == 1.0 for t in z], arm_n)
    treatment_intercept isa Bool || throw(
        ArgumentError(
            "treatment_intercept must be true or false, got $(repr(treatment_intercept))"
        )
    )
    (tau0_prior_variance === nothing || treatment_intercept) || throw(
        ArgumentError(
            "tau0_prior_variance applies only with treatment_intercept = true, got " *
                "tau0_prior_variance = $(repr(tau0_prior_variance))"
        )
    )
    # Probit (gap 3): the latent variance is one.
    if probit
        weights === nothing || throw(
            NotImplementedError(
                "weights",
                "observation weights with a probit outcome", "weights = nothing"
            )
        )
        arm_variances && throw(
            NotImplementedError(
                "arm_variances",
                "true with a probit outcome (its latent variance is one)", "arm_variances = false"
            )
        )
        for (value, name) in ((sigest, "sigest"), (nu, "nu"), (calibration_q, "calibration_q"))
            value === nothing || throw(
                ArgumentError(
                    "a probit outcome has latent variance one and no noise prior; $name must " *
                        "not be given, got $name = $(repr(value))"
                )
            )
        end
        half_cauchy && throw(
            NotImplementedError(
                "sample_leaf_scale_mu",
                ":half_cauchy with a probit outcome", "false, true or an InverseGammaLeafScale"
            )
        )
        half_normal && throw(
            NotImplementedError(
                "sample_leaf_scale_tau",
                ":half_normal with a probit outcome", "sample_leaf_scale_tau = false"
            )
        )
        leaf_tau === false || throw(
            NotImplementedError(
                "sample_leaf_scale_tau",
                "$(repr(sample_leaf_scale_tau)) with a probit outcome",
                "sample_leaf_scale_tau = false"
            )
        )
        (k_tau === nothing || delta_max === nothing) || throw(
            ArgumentError(
                "a probit treatment forest is calibrated by delta_max or by k_tau, not both; " *
                    "got delta_max = $(repr(delta_max)) and k_tau = $(repr(k_tau))"
            )
        )
    else
        delta_max === nothing || throw(
            ArgumentError(
                "delta_max calibrates the treatment forest of a probit outcome; got delta_max = " *
                    "$(repr(delta_max)) with $(repr(outcome))"
            )
        )
    end
    nu_value = nu === nothing ? 3.0 : nu
    q_value = calibration_q === nothing ? 0.9 : calibration_q
    k_tau_value = k_tau === nothing ? 2.0 : _check_positive("k_tau", k_tau)
    tau_leaf_latent = if probit
        m_tau = _check_integer("ntrees_tau", ntrees_tau; min = 1)
        if k_tau === nothing
            dmax = delta_max === nothing ? 0.9 : Float64(delta_max)
            (isfinite(dmax) && 0 < dmax < 1) || throw(
                ArgumentError(
                    "delta_max must be in (0, 1), got $(repr(delta_max))"
                )
            )
            _bcf_delta_max_leaf_variance(dmax, m_tau)
        else
            (3 / (k_tau_value * sqrt(m_tau)))^2
        end
    else
        NaN
    end
    # Random effects (gap 3).
    has_rfx = groups !== nothing
    has_rfx || rfx_basis === nothing || throw(
        ArgumentError(
            "rfx_basis applies only with groups, got rfx_basis without groups"
        )
    )
    rfx_labels, rfx_group, rfx_W = nothing, nothing, nothing
    if has_rfx
        (isfinite(rfx_shape) && rfx_shape > 0 && isfinite(rfx_scale) && rfx_scale > 0) ||
            throw(
            ArgumentError(
                "rfx_shape and rfx_scale must be positive and finite, got " *
                    "$rfx_shape and $rfx_scale"
            )
        )
        (isfinite(working_variance) && working_variance > 0) || throw(
            ArgumentError(
                "working_variance must be positive and finite, got $working_variance"
            )
        )
        groups isa AbstractVector || throw(
            ArgumentError(
                "groups must be a vector with one label per row, got $(typeof(groups))"
            )
        )
        length(groups) == n || throw(
            ArgumentError(
                "groups must have one label per row ($n), got $(length(groups))"
            )
        )
        any(ismissing, groups) && throw(ArgumentError("groups must not contain missing values"))
        rfx_labels = Vector{Any}(sort!(unique(collect(groups))))
        length(rfx_labels) >= 2 || throw(
            ArgumentError(
                "random effects need at least two groups, got $(length(rfx_labels))"
            )
        )
        rfx_W = _rfx_basis_matrix(rfx_basis, n)
        rfx_group = _rfx_group_numbers(groups, rfx_labels)
    end
    # The variance forest (gap 3).
    m_var = _check_integer("ntrees_variance", ntrees_variance; min = 0)
    if m_var == 0
        for (value, name) in (
                (variance_shape, "variance_shape"),
                (variance_scale, "variance_scale"),
                (variance_num_features_subsample, "variance_num_features_subsample"),
            )
            value === nothing || throw(
                ArgumentError(
                    "$name applies only with a variance forest (ntrees_variance > 0), got $name = " *
                        "$(repr(value))"
                )
            )
        end
    else
        probit && throw(
            NotImplementedError(
                "ntrees_variance",
                "$m_var with a probit outcome (its latent variance is one)", "ntrees_variance = 0"
            )
        )
        arm_variances && throw(
            NotImplementedError(
                "ntrees_variance",
                "$m_var with arm_variances = true (both model the noise variance)",
                "one of the two"
            )
        )
    end
    (isfinite(variance_calibration) && variance_calibration > 0) || throw(
        ArgumentError(
            "variance_calibration must be positive and finite, got $variance_calibration"
        )
    )
    vshape = variance_shape === nothing ? m_var / variance_calibration^2 + 0.5 :
        _check_positive("variance_shape", variance_shape)
    vscale = variance_scale === nothing ? m_var / variance_calibration^2 :
        _check_positive("variance_scale", variance_scale)
    vprior = m_var == 0 ? nothing :
        TreePrior(;
            alpha = variance_alpha, beta = variance_beta,
            min_leaf_n = variance_min_leaf_n, max_depth = variance_max_depth
        )
    # The treated variance forest (gap 22 item 4).
    vtau = _bcf_treated_variance_options(
        z, tcols, m_var, ntrees_variance_tau,
        variance_calibration_tau, variance_shape_tau, variance_scale_tau, variance_alpha_tau,
        variance_beta_tau, variance_min_leaf_n_tau, variance_max_depth_tau
    )
    # The basis of the treatment forest: z, or b_{z_i} from b0 = -1/2,
    # b1 = 1/2 with adaptive coding, or the treatment matrix.
    basis0 = adaptive_coding ? [t == 1.0 ? 0.5 : -0.5 for t in z] : basis_in
    q = tcols == 0 ? 1 : tcols
    # The covariates of the two forests and the propensity's placement (gap 3).
    placement = _bcf_include_pi(include_pi, propensity)
    pi_mu = placement === :control || placement === :both
    pi_tau = placement === :moderate || placement === :both
    Xmod = _bcf_moderate(x_moderate, n)
    pihat = propensity === nothing ? nothing : _bcf_vector("propensity", propensity, n)
    Xmu = pi_mu ? hcat(Matrix{Float64}(X), pihat) : X
    Xtau0 = Xmod === nothing ? X : Xmod
    Xtau = pi_tau ? hcat(Matrix{Float64}(Xtau0), pihat) : Xtau0
    # The treatment forest's k: the half-normal scale divides the leaf
    # standard deviation by the median of |N(0, 1)|.
    k_tau_eff = half_normal ? k_tau_value * _HALF_NORMAL_MEDIAN : k_tau_value
    streams, realized_seed = _chain_streams(seed, rng, chains)
    weight_kw = (weights = weights, weight_convention = weight_convention)
    # A probit treatment forest sees the latent residual: its sampler is
    # built on the labels as numbers, with a latent noise variance of one and
    # its leaf covariance set on the latent scale below.
    ytau = probit ? Float64[Float64(v) for v in y] : y
    function make_samplers(stream)
        mu = probit ?
            BARTSampler(
                Xmu, y; ntrees = ntrees_mu, k = k_mu, alpha = alpha_mu,
                beta = beta_mu, min_leaf_n = min_leaf_n, max_depth = max_depth_mu, rng = stream,
                sample_leaf_scale = leaf_mu, outcome = outcome
            ) :
            BARTSampler(
                Xmu, y; ntrees = ntrees_mu, k = k_mu, alpha = alpha_mu,
                beta = beta_mu, min_leaf_n = min_leaf_n, max_depth = max_depth_mu, nu = nu_value,
                calibration_q = q_value, sigest = sigest, rng = stream,
                sample_leaf_scale = leaf_mu, weight_kw...
            )
        tau = BasisSampler(
            Xtau, ytau, basis0; ntrees = ntrees_tau, k = k_tau_eff,
            alpha = alpha_tau,
            beta = beta_tau, min_leaf_n = min_leaf_n, max_depth = max_depth_tau, nu = nu_value,
            calibration_q = q_value, sigest = probit ? 1.0 : mu.sigest,
            sample_sigma2 = false, initial_sigma2 = probit ? 1.0 : Float64(mu.sigma2),
            rng = stream, sample_leaf_scale = leaf_tau, weight_kw...
        )
        # The arm-count rule restricts the treatment trees' legal rules.
        if arm_rule !== nothing
            tau = _basis_with_prior(tau, _with_arm_rule(tau.prior, arm_rule))
        end
        if probit
            _bcf_set_leaf_variance!(tau, tau_leaf_latent)
        else
            transform = mu.data.transform
            (
                transform.offset == tau.data.transform.offset &&
                    transform.scale == tau.data.transform.scale
            ) ||
                throw(ArgumentError("the two forests transform the response differently"))
        end
        return (mu, tau)
    end
    first_pair = make_samplers(streams[1])
    mu1, tau1 = first_pair
    # The weights as supplied, before a variance forest replaces the
    # sampler's.
    raw_weights = Vector{Float64}(mu1.raw_weights)
    convention = mu1.weight_convention
    scale = Float64(mu1.data.transform.scale)
    # The treatment intercept's prior variance on the transformed scale.
    tau0_var = if treatment_intercept
        V = tau0_prior_variance === nothing ?
            _bcf_tau0_default_variance(Float64[Float64(v) for v in y]) :
            _check_positive("tau0_prior_variance", tau0_prior_variance)
        Float64(V) / (scale * scale)
    else
        nothing
    end
    # The update of the intercept (design note specs/bcf-tau0-joint-update):
    # its conditional followed by the translation move; `:conditional`, the
    # conditional alone, is an internal switch of the tests that `bcf`
    # refuses. `:none` without an intercept.
    tau0_rule = _check_choice("_tau0_update", _tau0_update, (:translation, :conditional))
    tau0_update = tau0_var === nothing ? :none : tau0_rule
    # The ridge translation with random slopes on the treatment (design note
    # specs/bcf-rfx-slope-translation): its directions, found once from the
    # training rows; `:none`, no move, is an internal switch of the tests
    # that `bcf` refuses.
    rfx_rule = _check_choice("_rfx_translation", _rfx_translation, (:translation, :none))
    rfx_ridge = has_rfx && rfx_rule === :translation ?
        _bcf_rfx_ridge(rfx_W, tcols == 0 ? reshape(z, :, 1) : basis_in, adaptive_coding) :
        nothing
    rfx_translation = rfx_ridge === nothing ? :none : :translation
    # The level translation (design note specs/bcf-level-and-scale-moves,
    # move A): the smallest all-ones column of the random-effects basis,
    # found once from the training rows; and the coding scale and shift moves
    # (moves B1 and B2) after the coding's conditional draw, resolved below
    # once the treatment scale is known. `:none` and the explicit values of
    # `_coding_update` are internal switches of the tests that `bcf` refuses.
    level_rule = _check_choice(
        "_level_translation", _level_translation,
        (:translation, :none)
    )
    level_column = has_rfx && level_rule === :translation ? _bcf_level_column(rfx_W) :
        nothing
    # The directions the column span of the random-effects basis adds to the
    # exact-column rules above (design note specs/rfx-level-ridge-and-detection,
    # sections 3 and 6; `_bcf_span_directions`), found once from the training
    # rows. `_ridge_detection` (`:span`, or `:columns` for the exact-column
    # rules alone) is an internal switch of the tests that `bcf` refuses; it
    # selects only the rule, and the switches above apply to whatever it
    # finds: `_level_translation = :none` drops every level direction (no
    # treatment part) and `_rfx_translation = :none` every direction with a
    # treatment part.
    detection = _check_choice("_ridge_detection", _ridge_detection, (:span, :columns))
    span_found = has_rfx ?
        _bcf_span_directions(
            rfx_W, tcols == 0 ? reshape(z, :, 1) : basis_in,
            adaptive_coding, detection
        ) : _RidgeDirection[]
    span_columns = [
        (a = d.a, u = d.u) for d in span_found
            if (all(iszero, view(d.a, 2:length(d.a))) ? level_rule : rfx_rule) ===
            :translation
    ]
    # The span-found level (a = a_L e_1, W u_L = a_L), which B2 moves along.
    span_level = nothing
    for col in span_columns
        all(iszero, view(col.a, 2:length(col.a))) && (span_level = (a = col.a[1], u = col.u))
    end
    level_translation = level_column !== nothing ? :translation :
        span_level !== nothing ? :span : :none
    any(col -> any(!iszero, view(col.a, 2:length(col.a))), span_columns) &&
        (rfx_translation = :span)
    # The scale move of the random effects' working parameter (design note
    # specs/rfx-scale-move): `:composed` (the default), `:held`,
    # `:with_variance` or `:none`, an internal switch of the tests that `bcf`
    # refuses; the fit records `:none` without random effects.
    scale_rule = _check_choice("_rfx_scale_move", _rfx_scale_move, _RFX_SCALE_MOVES)
    rfx_scale_move = has_rfx ? scale_rule : :none
    coding_rule = _check_choice(
        "_coding_update", _coding_update,
        (
            nothing, :scale_subspace_composed, :scale_subspace, :scale_shift_composed,
            :scale_shift, :conditional,
        )
    )
    warm = _check_integer("ngfr", ngfr; min = 0)
    _check_subsample_needs_gfr("num_features_subsample_mu", num_features_subsample_mu, warm)
    _check_subsample_needs_gfr("num_features_subsample_tau", num_features_subsample_tau, warm)
    _check_subsample_needs_gfr(
        "variance_num_features_subsample",
        variance_num_features_subsample, warm
    )
    subsample_mu = _check_features_subsample(
        "num_features_subsample_mu",
        num_features_subsample_mu, size(mu1.data.bins, 2)
    )
    subsample_tau = _check_features_subsample(
        "num_features_subsample_tau",
        num_features_subsample_tau, size(tau1.data.bins, 2)
    )
    vsubsample = _check_features_subsample(
        "variance_num_features_subsample",
        variance_num_features_subsample, size(mu1.data.bins, 2)
    )
    _check_subsample_needs_gfr(
        "variance_num_features_subsample_tau",
        variance_num_features_subsample_tau, warm
    )
    (vtau.m == 0 && variance_num_features_subsample_tau !== nothing) && throw(
        ArgumentError(
            "variance_num_features_subsample_tau applies only with a treated variance forest " *
                "(ntrees_variance_tau > 0), got variance_num_features_subsample_tau = " *
                "$(repr(variance_num_features_subsample_tau))"
        )
    )
    vsubsample_tau = _check_features_subsample(
        "variance_num_features_subsample_tau",
        variance_num_features_subsample_tau, size(tau1.data.bins, 2)
    )
    penalty_v = _check_nosplit_penalty("variance_nosplit_penalty", variance_nosplit_penalty)
    penalty_vtau = _check_nosplit_penalty(
        "variance_nosplit_penalty_tau",
        variance_nosplit_penalty_tau
    )
    _check_penalty_needs_gfr("variance_nosplit_penalty", penalty_v, warm)
    _check_penalty_needs_gfr("variance_nosplit_penalty_tau", penalty_vtau, warm)
    (m_var == 0 && penalty_v != 1.0) && throw(
        ArgumentError(
            "variance_nosplit_penalty applies only with a variance forest (ntrees_variance > 0), " *
                "got variance_nosplit_penalty = $penalty_v"
        )
    )
    (vtau.m == 0 && penalty_vtau != 1.0) && throw(
        ArgumentError(
            "variance_nosplit_penalty_tau applies only with a treated variance forest " *
                "(ntrees_variance_tau > 0), got variance_nosplit_penalty_tau = $penalty_vtau"
        )
    )
    penalty_mu = _check_nosplit_penalty("nosplit_penalty_mu", nosplit_penalty_mu)
    penalty_tau = _check_nosplit_penalty("nosplit_penalty_tau", nosplit_penalty_tau)
    _check_penalty_needs_gfr("nosplit_penalty_mu", penalty_mu, warm)
    _check_penalty_needs_gfr("nosplit_penalty_tau", penalty_tau, warm)
    if warm > 0
        _check_gfr_sampler(mu1)
        _check_gfr_basis(tau1)
        half_cauchy && throw(
            NotImplementedError(
                "sample_leaf_scale_mu with grow-from-root sweeps (ngfr > 0)", ":half_cauchy",
                "a fixed or inverse-gamma prognostic leaf scale, or ngfr = 0"
            )
        )
    end
    mu_sampled = _samples_leaf_variance(mu1.model)
    tau_sampled = _samples_leaf_variance(tau1.model)
    # The coding moves (design note specs/bcf-level-and-scale-moves, section 3
    # and amendment 1; design note specs/bcf-ratio-direction for B3): with
    # adaptive coding, the composition V-S1, V-S2 with a sampled treatment
    # leaf scale (`_composed`) and B1 (V-F) with a fixed one, followed by the
    # shift move B2 (`:scale_shift`, `:scale_shift_composed`) or by its
    # subspace form B3 (`:scale_subspace`, `:scale_subspace_composed`); the
    # default is `_BCF_CODING_DEFAULT`. `:scale_shift` and `:scale_subspace`
    # with a sampled scale are V-S1, then B2 or B3, when given explicitly;
    # `:none` without adaptive coding.
    if coding_rule in (:scale_shift_composed, :scale_subspace_composed) &&
            !(adaptive_coding && tau_sampled)
        throw(
            ArgumentError(
                "_coding_update = $(repr(coding_rule)) needs adaptive coding " *
                    "with a sampled treatment leaf scale, got adaptive_coding = " *
                    "$(repr(adaptive_coding)) and sample_leaf_scale_tau = " *
                    "$(repr(sample_leaf_scale_tau))"
            )
        )
    end
    coding_update = !adaptive_coding ? :none :
        coding_rule === nothing ?
        (tau_sampled ? _BCF_CODING_DEFAULT.composed : _BCF_CODING_DEFAULT.single) :
        coding_rule
    return (;
        n, z, tcols, q, probit, streams, realized_seed, first_pair, make_samplers,
        draws, warmup, step, nchains = chains, warm, subsample_mu, subsample_tau, vsubsample,
        penalty_mu, penalty_tau, adaptive_coding, arm_variances, half_cauchy, half_normal,
        hc_rule, mu_sampled, tau_sampled, pi_mu, pi_tau, separate = Xmod !== nothing,
        raw_weights, convention, tau0_var, tau0_update, rfx_ridge, rfx_translation,
        level_column, level_translation, span_columns, span_level, coding_update,
        rfx_scale_move, rfx_labels,
        rfx_group, rfx_W,
        rfx_shape = Float64(rfx_shape), rfx_scale = Float64(rfx_scale),
        working_variance = Float64(working_variance), m_var, vprior,
        vshape = Float64(vshape), vscale = Float64(vscale), vtau, vsubsample_tau, penalty_v,
        penalty_vtau,
        basis_store = tcols == 0 ? z : vec(Matrix{Float64}(basis_in)), arm_n,
    )
end

# Set the prior covariance of every leaf of a treatment forest to `s2 I` on
# the sampler's scale (the latent scale of a probit `bcf`).
function _bcf_set_leaf_variance!(tau::BasisSampler, s2::Float64)
    (isfinite(s2) && s2 > 0) || throw(
        ArgumentError(
            "the treatment forest's leaf variance must be positive and finite, got $s2"
        )
    )
    d = size(tau.basis, 2)
    fill!(tau.leaf_covariance, 0.0)
    fill!(tau.leaf_precision, 0.0)
    for a in 1:d
        tau.leaf_covariance[a, a] = s2
        tau.leaf_precision[a, a] = 1 / s2
    end
    tau.logdet_covariance = d * log(s2)
    return tau
end

# ─── The treated variance forest (gap 22 item 4, decision 0021 item 4) ─────
#
# The second log-linear variance forest h of the file header: its trees are
# grown on the treated rows of the treatment forest's covariates (the
# training data `tau.data` restricted to those rows, on the same cutpoints),
# and it enters the noise variance of a treated row as exp(h).

# Resolve and check the keywords of the treated variance forest: the number
# of trees `m` (0: none), the realized leaf prior `(shape, scale)` of
# exp(leaf) ~ InvGamma, its tree prior and the treated rows.
function _bcf_treated_variance_options(
        z::Vector{Float64}, tcols::Int, m_var::Int, ntrees,
        calibration, shape, scale, alpha, beta, min_leaf_n, max_depth
    )
    m = _check_integer("ntrees_variance_tau", ntrees; min = 0)
    (isfinite(calibration) && calibration > 0) || throw(
        ArgumentError(
            "variance_calibration_tau must be positive and finite, got $calibration"
        )
    )
    if m == 0
        for (value, name) in ((shape, "variance_shape_tau"), (scale, "variance_scale_tau"))
            value === nothing || throw(
                ArgumentError(
                    "$name applies only with a treated variance forest (ntrees_variance_tau > " *
                        "0), got $name = $(repr(value))"
                )
            )
        end
        return (; m, shape = 0.0, scale = 0.0, prior = nothing, rows = Int[])
    end
    m_var > 0 || throw(
        NotImplementedError(
            "ntrees_variance_tau",
            "$m without a variance forest (ntrees_variance = 0)",
            "a treated variance forest on top of a variance forest (ntrees_variance > 0)"
        )
    )
    tcols == 0 || throw(
        NotImplementedError(
            "ntrees_variance_tau",
            "$m with a treatment matrix of $tcols columns", "one binary treatment vector"
        )
    )
    bad = findfirst(t -> !(t == 0.0 || t == 1.0), z)
    bad === nothing || throw(
        ArgumentError(
            "ntrees_variance_tau needs a binary (0/1) " *
                "treatment, got Z[$bad] = $(z[bad])"
        )
    )
    rows = findall(==(1.0), z)
    isempty(rows) && throw(
        ArgumentError(
            "ntrees_variance_tau = $m needs at least one treated row (Z = 1), got none"
        )
    )
    a = shape === nothing ? m / calibration^2 + 0.5 :
        _check_positive("variance_shape_tau", shape)
    b = scale === nothing ? m / calibration^2 : _check_positive("variance_scale_tau", scale)
    prior = TreePrior(;
        alpha = alpha, beta = beta, min_leaf_n = min_leaf_n,
        max_depth = max_depth
    )
    return (; m, shape = Float64(a), scale = Float64(b), prior, rows)
end

# The training data restricted to `rows`, on the same cutpoints, transform
# and feature map (the response is not used by a variance forest).
function _bcf_row_subset(data::BARTData{T, B}, rows::Vector{Int}) where {T, B}
    return BARTData{T, B}(
        Val(:restore), data.y[rows], data.bins[rows, :],
        data.cutpoints, data.lower_endpoint_cutpoints, data.transform,
        data.feature_names, data.cutpoint_source, data.cutpoints_sha256,
        data.features_sha256, data.preprocessing
    )
end

# One chain's treated variance forest: the ensemble on the treated rows, those
# rows, buffers of their residuals and known precisions, the known precisions
# of the forest g at every row, and the grow-from-root workspace.
struct _BCFTreatedVariance
    ve::_VarianceEnsemble
    rows::Vector{Int}
    r::Vector{Float64}
    omega::Vector{Float64}
    omega_g::Vector{Float64}
    ws::Union{Nothing, _GFRKernelWorkspace}
    ones_::Vector{Float64}
    subsample::Union{Nothing, Int}
end

function _BCFTreatedVariance(prep, data::BARTData, warm::Int)
    v = prep.vtau
    sub = _bcf_row_subset(data, v.rows)
    n1 = length(v.rows)
    ws = warm > 0 ? _GFRKernelWorkspace(sub, 2; nosplit_penalty = prep.penalty_vtau) : nothing
    return _BCFTreatedVariance(
        _VarianceEnsemble(sub, v.prior, v.m, v.shape, v.scale),
        v.rows, zeros(n1), zeros(n1), zeros(prep.n), ws, warm > 0 ? ones(n1) : Float64[],
        prep.vsubsample_tau
    )
end

# The known precisions of the forest g given h, omega_i exp(-z_i h_i), at
# every row.
function _bcf_common_variance_inputs!(ch)
    vt = ch.vtau
    w = vt.omega_g
    for i in eachindex(w)
        w[i] = isempty(ch.omega) ? 1.0 : ch.omega[i]
    end
    h = vt.ve.g
    for (k, i) in enumerate(vt.rows)
        w[i] *= exp(-h[k])
    end
    return w
end

# The residuals of the treated rows and the known precisions of the forest h
# given g there, omega_i exp(-g_i).
function _bcf_treated_variance_inputs!(ch)
    vt, mu = ch.vtau, ch.mu
    g = ch.ve.g
    for (k, i) in enumerate(vt.rows)
        vt.r[k] = Float64(mu.residual[i])
        vt.omega[k] = (isempty(ch.omega) ? 1.0 : ch.omega[i]) * exp(-g[i])
    end
    return (vt.r, vt.omega)
end

# The forest g given h (file header): the variance-forest block with the
# known precisions omega_i exp(-z_i h_i).
function _bcf_common_variance_step!(ch, sigma2::Float64, gfr::Bool)
    o, mu = ch.opts, ch.mu
    w = _bcf_common_variance_inputs!(ch)
    if gfr
        _variance_gfr_sweep!(
            mu.rng, ch.ve, mu.residual, sigma2, w, o.var_ws, o.vsubsample,
            o.ones_
        )
    else
        _variance_sweep!(mu.rng, ch.ve, mu.residual, sigma2, w)
    end
    return nothing
end

# The forest h given g (file header): the variance-forest block on the
# treated rows, with their residuals and the known precisions
# omega_i exp(-g_i).
function _bcf_treated_variance_step!(ch, sigma2::Float64, gfr::Bool)
    vt, mu = ch.vtau, ch.mu
    _bcf_treated_variance_inputs!(ch)
    if gfr
        _variance_gfr_sweep!(
            mu.rng, vt.ve, vt.r, sigma2, vt.omega, vt.ws, vt.subsample,
            vt.ones_
        )
    else
        _variance_sweep!(mu.rng, vt.ve, vt.r, sigma2, vt.omega)
    end
    return nothing
end

# One chain's state (file header): the two samplers and the current value of
# every other block, on the transformed scale (latent for probit).
struct _BCFChain{M <: BARTSampler, S <: BasisSampler}
    mu::M
    tau::S
    probit::Bool
    scale::Float64
    # The working response: the transformed response (the treatment
    # sampler's, Gaussian), or the latents less the probit offset, z - o,
    # redrawn at every sweep (probit).
    ystar::Vector{Float64}
    z::Vector{Float64}
    mu_fit::Vector{Float64}
    # The whole treatment term b_i'(tau_0 + tau(x_i)) and its intercept part.
    tau_fit::Vector{Float64}
    icpt_fit::Vector{Float64}
    # The random effects u_i (zeros without them).
    rfx_fit::Vector{Float64}
    offset::Vector{Float64}
    partial::Vector{Float64}
    unit_fit::Vector{Float64}
    coding::Vector{Float64}
    expansion::Vector{Float64}
    base_tau2::Float64
    arm_sigma2::Vector{Float64}
    base::Vector{Float64}
    # The treatment intercept (empty without it) and its prior precision.
    tau0::Vector{Float64}
    tau0_precision::Float64
    rfx::Union{Nothing, _RandomEffectsState}
    ve::Union{Nothing, _VarianceEnsemble}
    # The supplied precisions (empty: none) and the precisions of the current
    # variance forest, omega_i exp(-g_i).
    omega::Vector{Float64}
    lambda::Vector{Float64}
    opts::NamedTuple
    # The treated variance forest (nothing without it).
    vtau::Union{Nothing, _BCFTreatedVariance}
end

function _bcf_new_chain(prep, c::Int)
    mu, tau = c == 1 ? prep.first_pair : prep.make_samplers(prep.streams[c])
    return _bcf_new_chain(prep, mu, tau)
end

function _bcf_new_chain(prep, mu::BARTSampler, tau::BasisSampler)
    n = prep.n
    warm = prep.warm
    mu_ws = warm > 0 ? _GFRWorkspace(mu.data; nosplit_penalty = prep.penalty_mu) : nothing
    tau_ws = warm > 0 ?
        _GFRKernelWorkspace(
            tau.data, _gfr_nstats(_basis_gfr_kernel(tau));
            nosplit_penalty = prep.penalty_tau
        ) : nothing
    # Variances by arm: the current (sigma_0^2, sigma_1^2), both starting
    # at the common initial variance, and the supplied precisions; both
    # samplers then carry per-row precisions.
    arm_sigma2 = fill(Float64(mu.sigma2), 2)
    base = Float64[]
    if prep.arm_variances
        base = isempty(mu.workspace.weights) ? ones(n) : Float64.(mu.workspace.weights)
        isempty(mu.workspace.weights) && append!(mu.workspace.weights, ones(n))
        isempty(tau.precision) && append!(tau.precision, ones(n))
    end
    omega = Float64.(mu.workspace.weights)
    rfx = prep.rfx_labels === nothing ? nothing :
        _RandomEffectsState(
            prep.rfx_group, prep.rfx_W, length(prep.rfx_labels);
            working_variance = prep.working_variance, shape = prep.rfx_shape,
            scale = prep.rfx_scale, precision = Float64[], scale_move = prep.rfx_scale_move
        )
    ve = prep.m_var == 0 ? nothing :
        _VarianceEnsemble(mu.data, prep.vprior, prep.m_var, prep.vshape, prep.vscale)
    var_ws = ve !== nothing && warm > 0 ?
        _GFRKernelWorkspace(mu.data, 2; nosplit_penalty = prep.penalty_v) : nothing
    ones_ = ve !== nothing && warm > 0 ? ones(n) : Float64[]
    opts = (;
        adaptive_coding = prep.adaptive_coding, arm_variances = prep.arm_variances,
        half_cauchy = prep.half_cauchy, hc_rule = prep.hc_rule, mu_ws, tau_ws, var_ws, ones_,
        subsample_mu = prep.subsample_mu, subsample_tau = prep.subsample_tau,
        vsubsample = prep.vsubsample, tau0_update = prep.tau0_update,
        rfx_ridge = prep.rfx_ridge, level_column = prep.level_column,
        level_translation = prep.level_translation, span_columns = prep.span_columns,
        span_level = prep.span_level, coding_update = prep.coding_update,
        subspace_table = prep.coding_update in (:scale_subspace, :scale_subspace_composed) ?
            Matrix{Int32}(undef, length(mu.trees), n) : nothing,
    )
    ystar = prep.probit ? zeros(n) : tau.data.y
    return _BCFChain(
        mu, tau, prep.probit, Float64(mu.data.transform.scale), ystar, prep.z,
        zeros(n), zeros(n), zeros(n), zeros(n), zeros(n), zeros(n),
        prep.adaptive_coding ? zeros(n) : Float64[], [-0.5, 0.5], [1.0, 1.0],
        Float64(mu.tau2), arm_sigma2, base,
        prep.tau0_var === nothing ? Float64[] : zeros(prep.q),
        prep.tau0_var === nothing ? 0.0 : 1 / prep.tau0_var, rfx, ve, omega,
        ve === nothing ? Float64[] : zeros(n), opts,
        prep.vtau.m == 0 ? nothing : _BCFTreatedVariance(prep, tau.data, warm)
    )
end

# The noise variance the blocks after the prognostic one condition on: the
# prognostic sampler's draw (the control arm's with variances by arm), or
# one for probit.
_bcf_noise(ch::_BCFChain) = ch.probit ? 1.0 : Float64(ch.mu.sigma2)

#     _bcf_sweep!(ch, gfr = false; after_forest = nothing, translate! = nothing,
#                 recode! = nothing)
#
# One sweep (file header): the prognostic block (latents first for probit),
# the variances by arm, the variance forest, the treatment forest, the
# treatment intercept, the translation move (the joint translation with the
# level direction when there is one, else along the random-slope ridge when
# it has a direction, else of the intercept against the forest), the coding
# with its scale and shift moves, the half-Cauchy expansion and the random
# effects; with `gfr = true` the three forests are regrown from the root.
# For the tests only: `after_forest` is called with the chain after the
# treatment forest and before the intercept, `translate!`, when given,
# replaces whichever translation move would run (with or without the
# intercept), and `recode!`, when given, replaces the coding scale and shift
# moves together when they would run (the tests run each alone through it).
function _bcf_sweep!(
        ch::_BCFChain, gfr::Bool = false; after_forest = nothing,
        translate! = nothing, recode! = nothing
    )
    mu, tau, o = ch.mu, ch.tau, ch.opts
    n = length(ch.offset)
    for i in 1:n
        ch.offset[i] = ch.scale * (ch.tau_fit[i] + ch.rfx_fit[i])
    end
    set_offset!(mu, ch.offset)
    gfr ? _gfr_sweep!(mu, o.mu_ws, o.subsample_mu) : sample!(mu, 1)
    if ch.probit
        # The target is z - o - offset (the transform is the identity).
        for i in 1:n
            ch.ystar[i] = Float64(mu.target[i]) + ch.offset[i]
        end
    end
    ystar = ch.ystar
    for i in 1:n
        ch.mu_fit[i] = Float64(mu.target[i] - mu.residual[i])
        tau.residual[i] = ystar[i] - ch.mu_fit[i] - ch.rfx_fit[i] - ch.tau_fit[i]
    end
    o.arm_variances && _bcf_draw_arm_variances!(ch.arm_sigma2, mu, tau, ch.base, ch.z)
    if ch.ve !== nothing
        # The residual of the prognostic sampler is the full residual.
        sigma2 = Float64(mu.sigma2)
        if ch.vtau !== nothing
            _bcf_common_variance_step!(ch, sigma2, gfr)
            _bcf_treated_variance_step!(ch, sigma2, gfr)
        elseif gfr
            _variance_gfr_sweep!(
                mu.rng, ch.ve, mu.residual, sigma2, ch.omega, o.var_ws,
                o.vsubsample, o.ones_
            )
        else
            _variance_sweep!(mu.rng, ch.ve, mu.residual, sigma2, ch.omega)
        end
        _bcf_variance_precisions!(ch)
    end
    tau.sigma2 = _bcf_noise(ch)
    gfr ? _basis_gfr_sweep!(tau, o.tau_ws, o.subsample_tau) : sample!(tau, 1)
    for i in 1:n
        ch.tau_fit[i] = ystar[i] - ch.mu_fit[i] - ch.rfx_fit[i] - tau.residual[i]
    end
    after_forest === nothing || after_forest(ch)
    isempty(ch.tau0) || _bcf_draw_intercept!(ch)
    if !isempty(o.span_columns)
        # The joint translation with the directions of the column span added
        # to main's (design note specs/rfx-level-ridge-and-detection, 6.4).
        translate! === nothing ? _bcf_translate_span!(ch) : translate!(ch)
    elseif o.level_translation === :translation
        # The joint translation with the level direction (it includes the
        # ridge's directions and the intercept's translation when they run).
        translate! === nothing ? _bcf_translate_joint!(ch) : translate!(ch)
    elseif o.rfx_ridge !== nothing
        # The ridge translation (it includes the intercept's translation when
        # that runs).
        translate! === nothing ? _bcf_translate_ridge!(ch) : translate!(ch)
    elseif !isempty(ch.tau0) && o.tau0_update === :translation
        translate! === nothing ? _bcf_translate_intercept!(ch) : translate!(ch)
    end
    if o.adaptive_coding
        _bcf_draw_coding!(
            ch.coding, tau, ch.unit_fit, ch.z, ystar, ch.mu_fit, ch.tau_fit,
            ch.rfx === nothing ? Float64[] : ch.rfx_fit, ch.tau0, ch.icpt_fit
        )
        rule = o.coding_update
        if rule !== :conditional
            # The scale move (with a sampled leaf scale and the composition,
            # V-S1 then V-S2, which re-reads the leaf variance, leaves, tau_0
            # and coding V-S1 left), then the shift move B2 or its subspace
            # form B3, which read the final unit_fit and coding.
            if recode! !== nothing
                recode!(ch)
            else
                if rule === :scale_shift_composed || rule === :scale_subspace_composed
                    _bcf_coding_scale!(ch; variant = :with_scale)
                    _bcf_coding_scale!(ch; variant = :projected)
                else
                    _bcf_coding_scale!(ch)
                end
                if rule === :scale_subspace || rule === :scale_subspace_composed
                    _bcf_coding_subspace!(ch; table = o.subspace_table)
                else
                    _bcf_coding_shift!(ch)
                end
            end
        end
    end
    o.half_cauchy && _bcf_draw_expansion!(
        ch.expansion, mu, ystar, ch.tau_fit, ch.base_tau2,
        o.hc_rule, ch.rfx === nothing ? Float64[] : ch.rfx_fit
    )
    ch.rfx === nothing || _bcf_draw_random_effects!(ch)
    return ch
end

# The precisions omega_i exp(-g_i) of the current variance forest, given to
# the prognostic sampler (as weights) and to the treatment sampler.
function _bcf_variance_precisions!(ch::_BCFChain)
    g = ch.ve.g
    lambda = ch.lambda
    for i in eachindex(lambda)
        lambda[i] = isempty(ch.omega) ? exp(-g[i]) : ch.omega[i] * exp(-g[i])
    end
    # The treated variance forest: exp(-h) on the treated rows.
    if ch.vtau !== nothing
        h = ch.vtau.ve.g
        for (k, i) in enumerate(ch.vtau.rows)
            lambda[i] *= exp(-h[k])
        end
    end
    set_weights!(ch.mu, lambda; weight_convention = :precision)
    resize!(ch.tau.precision, length(lambda))
    copyto!(ch.tau.precision, lambda)
    return nothing
end

# The treatment intercept (file header): given everything else, with b_i the
# row of the treatment basis, lambda_i the precision and v the noise variance,
#
#     tau_0 | . ~ N(P^{-1} h, P^{-1}),  P = I / V0 + sum_i lambda_i b_i b_i' / v,
#                                       h = sum_i lambda_i b_i r_i / v,
#
# r_i = y*_i - mu(x_i) - u_i - b_i' tau(x_i). Then the treatment term is
# b_i'(tau_0 + tau(x_i)) with the new tau_0.
function _bcf_draw_intercept!(ch::_BCFChain)
    tau = ch.tau
    W = tau.basis
    q = size(W, 2)
    F, mean = _bcf_intercept_conditional(ch)
    draw = mean .+ (F.U \ randn(tau.rng, q))
    all(isfinite, draw) || throw(
        NumericalStateError(
            "the treatment intercept draw $draw is not finite"
        )
    )
    copyto!(ch.tau0, draw)
    for i in eachindex(ch.tau_fit)
        forest = ch.tau_fit[i] - ch.icpt_fit[i]
        icpt = 0.0
        for a in 1:q
            icpt += W[i, a] * draw[a]
        end
        ch.icpt_fit[i] = icpt
        ch.tau_fit[i] = forest + icpt
    end
    return ch.tau0
end

# The full conditional of the treatment intercept in the chain's current
# state: the Cholesky factor of its precision P and its mean P^{-1} h.
function _bcf_intercept_conditional(ch::_BCFChain)
    tau = ch.tau
    W = tau.basis
    q = size(W, 2)
    omega = tau.precision
    v = tau.sigma2
    P = zeros(q, q)
    h = zeros(q)
    for i in eachindex(ch.tau_fit)
        w = isempty(omega) ? 1.0 : omega[i]
        r = ch.ystar[i] - ch.mu_fit[i] - ch.rfx_fit[i] - (ch.tau_fit[i] - ch.icpt_fit[i])
        for a in 1:q
            wa = w * W[i, a] / v
            h[a] += wa * r
            for b in 1:q
                P[a, b] += wa * W[i, b]
            end
        end
    end
    for a in 1:q
        P[a, a] += ch.tau0_precision
    end
    F = cholesky(Symmetric(P))
    return (F, F \ h)
end

# The weights of the translation move for the treatment trees `trees`
# (file header): w_t = (1/L_t) / H,
# H = sum_u 1/L_u, L_t the number of leaves of treatment tree t; then
# h = sum_t L_t w_t^2 = 1/H. These weights are normative (design note
# specs/bcf-tau0-joint-update, "Weights"): they make the move's direction
# orthogonal, in the prior, to the exchanges of level between trees.
function _bcf_translation_weights(trees)
    H = sum(tree -> 1 / tree.nleaves, trees)
    return ([(1 / tree.nleaves) / H for tree in trees], 1 / H)
end

# The conditional of the step c of the translation move given the structures,
# gamma_{t,l} = beta_{t,l} + w_t tau_0 and everything else (file header):
#
#     c ~ N(P^{-1} r, P^{-1}),  P = I / V0 + h Sigma^{-1},
#                               r = -tau_0 / V0 + Sigma^{-1} sum_t w_t S_t,
#
# S_t the sum of the coefficients over the leaves of tree t and Sigma^{-1}
# the current leaf precision of the treatment forest (a matrix, so that a
# leaf covariance other than s^2 I is used as it is). The data do not enter.
# Returns the Cholesky factor of P, the mean and the weights.
function _bcf_translation_conditional(ch::_BCFChain)
    tau = ch.tau
    q = length(ch.tau0)
    w, h = _bcf_translation_weights(Iterators.map(state -> state.tree, tau.trees))
    S = zeros(q)
    for (t, state) in enumerate(tau.trees)
        beta = tau.coefficients[t]
        for leaf in leaves(state.tree), a in 1:q
            S[a] += w[t] * beta[a, leaf]
        end
    end
    Sinv = tau.leaf_precision
    P = h .* Sinv
    r = Sinv * S
    for a in 1:q
        P[a, a] += ch.tau0_precision
        r[a] -= ch.tau0_precision * ch.tau0[a]
    end
    F = cholesky(Symmetric(P))
    return (F, F \ r, w)
end

# The translation move (file header): tau_0 -> tau_0 + c and every leaf of
# treatment tree t -> beta - w_t c, c drawn from its conditional, the
# structures held fixed. The treatment term b_i'(tau_0 + tau(x_i)) is
# unchanged, so `tau_fit` is left as it is; `icpt_fit` receives b_i' tau_0.
function _bcf_translate_intercept!(ch::_BCFChain)
    tau = ch.tau
    W = tau.basis
    q = length(ch.tau0)
    F, mean, w = _bcf_translation_conditional(ch)
    c = mean .+ (F.U \ randn(tau.rng, q))
    all(isfinite, c) || throw(
        NumericalStateError(
            "the translation of the treatment intercept, $c, is not finite"
        )
    )
    ch.tau0 .+= c
    for (t, state) in enumerate(tau.trees)
        beta = tau.coefficients[t]
        for leaf in leaves(state.tree), a in 1:q
            beta[a, leaf] -= w[t] * c[a]
        end
    end
    for i in eachindex(ch.icpt_fit)
        icpt = 0.0
        for a in 1:q
            icpt += W[i, a] * ch.tau0[a]
        end
        ch.icpt_fit[i] = icpt
    end
    return c
end

#     _bcf_rfx_ridge(W, B, adaptive_coding) -> directions or nothing
#
# The directions of the ridge translation with random slopes on the
# treatment (file header; design note specs/bcf-rfx-slope-translation,
# "Detection"), from the random-effects basis `W` (n x k) and the treatment
# `B` (n x q; with adaptive coding the binary treatment z as one column), by
# exact equality of whole Float64 columns (no tolerance):
#
# - a fixed basis: every pair (a, j) with W[:, j] == B[:, a], a then j in
#   increasing order (`treatment` holds the a, `rfx` the j);
# - adaptive coding: the first of the column pairs (1, z), (1 - z, z),
#   (1, 1 - z) whose two columns are both in W, each at its smallest column
#   index (`rfx` holds the two indices, `pattern` the pair); one direction,
#   whose coefficients depend on the current coding.
#
# `nothing` when there is no direction.
function _bcf_rfx_ridge(
        W::AbstractMatrix{Float64}, B::AbstractMatrix{Float64},
        adaptive_coding::Bool
    )
    size(W, 1) == size(B, 1) || throw(
        DimensionMismatch(
            "the random-effects basis has $(size(W, 1)) rows and the treatment $(size(B, 1))"
        )
    )
    if !adaptive_coding
        treatment, rfx = Int[], Int[]
        for a in axes(B, 2), j in axes(W, 2)
            if view(W, :, j) == view(B, :, a)
                push!(treatment, a)
                push!(rfx, j)
            end
        end
        isempty(rfx) && return nothing
        return (coding = false, treatment = treatment, rfx = rfx, pattern = :fixed)
    end
    size(B, 2) == 1 || throw(
        ArgumentError(
            "adaptive coding has one binary treatment column, got $(size(B, 2))"
        )
    )
    z = view(B, :, 1)
    column(f) = findfirst(j -> all(i -> W[i, j] == f(z[i]), axes(W, 1)), axes(W, 2))
    one = column(_ -> 1.0)
    zc = column(identity)
    omz = column(t -> 1.0 - t)
    for (j1, j2, pattern) in ((one, zc, :one_z), (omz, zc, :omz_z), (one, omz, :one_omz))
        (j1 === nothing || j2 === nothing || j1 == j2) && continue
        return (coding = true, treatment = [1], rfx = [j1, j2], pattern = pattern)
    end
    return nothing
end

#     _bcf_ridge_directions(ridge, q, k, coding, intercept, with_c1) -> (A0, Ab, U)
#
# The matrices of the ridge translation (file header) for the directions
# `ridge` of `_bcf_rfx_ridge`, q treatment columns, k random-effects
# columns, the current coding (b_0, b_1) (read only with adaptive coding),
# whether the chain has an intercept and whether the intercept's own
# translation c_1 is part of the move. With p pairs, E = [e_{a_k}] and
# F = [e_{j_k}]; with adaptive coding p = 1, E = [1] and F holds the
# coefficients u of the two columns, W u = b_z:
#
#     (1, z): (b_0, b_1 - b_0);  (1 - z, z): (b_0, b_1);  (1, 1 - z): (b_1, b_0 - b_1).
#
# Then A0 = [I E], Ab = [I 0], U = [0 F] (with c_1); A0 = E, Ab = 0, U = F
# (the intercept drawn by its conditional alone); A0 empty, Ab = -E, U = F
# (no intercept).
function _bcf_ridge_directions(
        ridge, q::Int, k::Int, coding::AbstractVector{Float64},
        intercept::Bool, with_c1::Bool
    )
    if ridge.coding
        b0, b1 = coding[1], coding[2]
        u = ridge.pattern === :one_z ? (b0, b1 - b0) :
            ridge.pattern === :omz_z ? (b0, b1) : (b1, b0 - b1)
        p = 1
        E = ones(1, 1)
        F = zeros(k, 1)
        F[ridge.rfx[1], 1] = u[1]
        F[ridge.rfx[2], 1] = u[2]
    else
        p = length(ridge.rfx)
        E = zeros(q, p)
        F = zeros(k, p)
        for (m, (a, j)) in enumerate(zip(ridge.treatment, ridge.rfx))
            E[a, m] = 1.0
            F[j, m] = 1.0
        end
    end
    if with_c1
        Iq = Matrix{Float64}(I, q, q)
        return (hcat(Iq, E), hcat(Iq, zeros(q, p)), hcat(zeros(k, q), F))
    elseif intercept
        return (E, zeros(q, p), F)
    else
        return (zeros(0, p), -E, F)
    end
end

#     _bcf_ridge_conditional(ch) -> (F, mean, w, A0, Ab, U)
#
# The conditional of the step c of the ridge translation in the chain's
# current state (file header): the Cholesky factor F of
#
#     P = A0'A0 / V0 + h Ab' Sigma^{-1} Ab + U' diag(G / (alpha_j^2 s_j)) U
#
# and the mean P^{-1} r, r = -A0' tau_0 / V0 + Ab' Sigma^{-1} sum_t w_t S_t +
# U' (sum_g xi_{jg} / (alpha_j s_j))_j, with Sigma^{-1} the current leaf
# precision of the treatment forest (a matrix) and the current alpha and s
# of the random effects; the weights w_t = (1/L_t)/H and the directions.
# A random-effects column j that the directions move needs alpha_j != 0.
function _bcf_ridge_conditional(ch::_BCFChain)
    tau, st = ch.tau, ch.rfx
    q = size(tau.basis, 2)
    k, G = size(st.xi)
    intercept = !isempty(ch.tau0)
    with_c1 = intercept && ch.opts.tau0_update === :translation
    A0, Ab, U = _bcf_ridge_directions(ch.opts.rfx_ridge, q, k, ch.coding, intercept, with_c1)
    w, h = _bcf_translation_weights(Iterators.map(state -> state.tree, tau.trees))
    S = zeros(q)
    for (t, state) in enumerate(tau.trees)
        beta = tau.coefficients[t]
        for leaf in leaves(state.tree), a in 1:q
            S[a] += w[t] * beta[a, leaf]
        end
    end
    Sinv = tau.leaf_precision
    P = h .* (Ab' * Sinv * Ab)
    r = Ab' * (Sinv * S)
    if intercept
        P .+= ch.tau0_precision .* (A0' * A0)
        r .-= ch.tau0_precision .* (A0' * ch.tau0)
    end
    for j in 1:k
        any(!iszero, view(U, j, :)) || continue
        a, s = st.alpha[j], st.s[j]
        a == 0 && throw(
            NumericalStateError(
                "the ridge translation divides by the working parameter alpha[$j] of the " *
                    "random effects, which is zero"
            )
        )
        Uj = view(U, j, :)
        P .+= (G / (a * a * s)) .* (Uj * Uj')
        r .+= (sum(view(st.xi, j, :)) / (a * s)) .* Uj
    end
    F = cholesky(Symmetric(P))
    return (F, F \ r, w, A0, Ab, U)
end

# The ridge translation (file header): tau_0 -> tau_0 + A0 c, every leaf of
# treatment tree t -> beta - w_t Ab c and xi_{jg} -> xi_{jg} - (U c)_j /
# alpha_j for every group, c drawn from its conditional (d normals from the
# treatment forest's stream), the structures, alpha and s held fixed. Then
# `icpt_fit` = b_i' tau_0, `tau_fit` += b_i'(A0 c - Ab c) and `rfx_fit` is
# recomputed from the state, so that tau_fit + rfx_fit is unchanged and both
# are current for the coding and half-Cauchy blocks that read them.
function _bcf_translate_ridge!(ch::_BCFChain)
    tau, st = ch.tau, ch.rfx
    W = tau.basis
    q = size(W, 2)
    F, mean, w, A0, Ab, U = _bcf_ridge_conditional(ch)
    c = mean .+ (F.U \ randn(tau.rng, length(mean)))
    all(isfinite, c) || throw(
        NumericalStateError(
            "the ridge translation with random slopes on the treatment, $c, is not finite"
        )
    )
    intercept = !isempty(ch.tau0)
    intercept && (ch.tau0 .+= A0 * c)
    db = Ab * c
    for (t, state) in enumerate(tau.trees)
        beta = tau.coefficients[t]
        for leaf in leaves(state.tree), a in 1:q
            beta[a, leaf] -= w[t] * db[a]
        end
    end
    du = U * c
    for j in axes(U, 1)
        any(!iszero, view(U, j, :)) || continue
        for g in axes(st.xi, 2)
            st.xi[j, g] -= du[j] / st.alpha[j]
        end
    end
    dterm = intercept ? A0 * c .- db : -db
    for i in eachindex(ch.tau_fit)
        change = 0.0
        for a in 1:q
            change += W[i, a] * dterm[a]
        end
        ch.tau_fit[i] += change
        if intercept
            icpt = 0.0
            for a in 1:q
                icpt += W[i, a] * ch.tau0[a]
            end
            ch.icpt_fit[i] = icpt
        end
    end
    _rfx_effects!(ch.rfx_fit, st)
    return c
end

#     _bcf_level_column(W) -> j0 or nothing
#
# The level direction of the level translation (file header; design note
# specs/bcf-level-and-scale-moves, M-1): the smallest index j0 such that
# column j0 of the random-effects basis `W` is exactly 1.0 on every training
# row (whole Float64 columns, no tolerance). `nothing` without such a column;
# a constant reached only as a combination of columns, such as z + (1 - z),
# is not detected.
_bcf_level_column(W::AbstractMatrix{Float64}) =
    findfirst(j -> all(==(1.0), view(W, :, j)), axes(W, 2))

#     _bcf_prognostic_level(mu) -> (wm, hm, level)
#
# The weights of the prognostic forest's level, w^mu_t = (1/L^mu_t) / H_mu
# (L^mu_t the leaves of prognostic tree t, H_mu = sum_u 1/L^mu_u), h_mu =
# 1/H_mu, and the level Lambda_mu = sum_t w^mu_t S^mu_t (S^mu_t the sum of
# tree t's leaf values), whose prior variance is h_mu tau2_mu. The weights
# are normative, for the reason of the treatment forest's: orthogonality, in
# the prior, to the exchanges of level between trees.
function _bcf_prognostic_level(mu::BARTSampler)
    wm, hm = _bcf_translation_weights(Iterators.map(state -> state.tree, mu.trees))
    level = 0.0
    for (t, state) in enumerate(mu.trees)
        tree = state.tree
        for leaf in leaves(tree)
            level += wm[t] * Float64(tree.value[leaf])
        end
    end
    return (wm, hm, level)
end

# Every leaf of prognostic tree t -> + wm[t] dm, so that the prognostic
# function rises by dm at every row, and its readers kept current (file
# header, "Readers of the prognostic fit"): the sampler's residual falls by
# dm (its target is left alone until the next `set_offset!`, so residual =
# target - fit holds exactly), the magnitude of its periodic residual check
# covers the new residual, and `ch.mu_fit` rises by dm.
function _bcf_shift_prognostic!(ch::_BCFChain, wm::Vector{Float64}, dm::Float64)
    mu = ch.mu
    T = eltype(mu.residual)
    for (t, state) in enumerate(mu.trees)
        tree = state.tree
        step = wm[t] * dm
        for leaf in leaves(tree)
            tree.value[leaf] = T(Float64(tree.value[leaf]) + step)
        end
    end
    largest = mu.magnitude
    for i in eachindex(mu.residual)
        mu.residual[i] = T(Float64(mu.residual[i]) - dm)
        largest = max(largest, abs(mu.residual[i]))
        ch.mu_fit[i] += dm
    end
    mu.magnitude = largest
    return nothing
end

#     _bcf_joint_conditional(ch) -> (F, mean, w, wm, A0, Ab, Am, U)
#
# The conditional of the step c of the joint translation with the level
# direction (file header; design note specs/bcf-level-and-scale-moves,
# section 2.2): the existing directions (the ridge's with random slopes, or
# the intercept's c_1, or none) with one more column c_L, which moves the
# prognostic leaves by w^mu_t c_L and the random effects' column j0 by
# -c_L / alpha_j0. With Am the 1 x d row of the prognostic level (zero but
# for c_L), the Cholesky factor F of
#
#     P = A0'A0 / V0 + h Ab' Sigma^{-1} Ab + (h_mu / tau2_mu) Am'Am
#         + U' diag(G / (alpha_j^2 s_j)) U
#
# and the mean P^{-1} r, r = -A0' tau_0 / V0 + Ab' Sigma^{-1} sum_t w_t S_t
# - Am' Lambda_mu / tau2_mu + U' (sum_g xi_{jg} / (alpha_j s_j))_j, the priors
# alone (tau2_mu the prognostic sampler's current leaf variance); the weights
# of both forests and the directions. A random-effects column the directions
# move needs alpha_j != 0.
function _bcf_joint_conditional(ch::_BCFChain)
    tau, st = ch.tau, ch.rfx
    q = size(tau.basis, 2)
    k, G = size(st.xi)
    intercept = !isempty(ch.tau0)
    with_c1 = intercept && ch.opts.tau0_update === :translation
    if ch.opts.rfx_ridge !== nothing
        A0, Ab, U = _bcf_ridge_directions(
            ch.opts.rfx_ridge, q, k, ch.coding, intercept,
            with_c1
        )
    elseif with_c1
        A0, Ab, U = Matrix{Float64}(I, q, q), Matrix{Float64}(I, q, q), zeros(k, q)
    else
        A0, Ab, U = zeros(intercept ? q : 0, 0), zeros(q, 0), zeros(k, 0)
    end
    d = size(Ab, 2) + 1
    A0 = hcat(A0, zeros(size(A0, 1), 1))
    Ab = hcat(Ab, zeros(q, 1))
    Am = zeros(1, d)
    Am[1, d] = 1.0
    UL = zeros(k, 1)
    UL[ch.opts.level_column, 1] = 1.0
    U = hcat(U, UL)
    w, h = _bcf_translation_weights(Iterators.map(state -> state.tree, tau.trees))
    S = zeros(q)
    for (t, state) in enumerate(tau.trees)
        beta = tau.coefficients[t]
        for leaf in leaves(state.tree), a in 1:q
            S[a] += w[t] * beta[a, leaf]
        end
    end
    wm, hm, level = _bcf_prognostic_level(ch.mu)
    tau2 = Float64(ch.mu.tau2)
    Sinv = tau.leaf_precision
    P = h .* (Ab' * Sinv * Ab) .+ (hm / tau2) .* (Am' * Am)
    r = Ab' * (Sinv * S) .- (level / tau2) .* vec(Am)
    if intercept
        P .+= ch.tau0_precision .* (A0' * A0)
        r .-= ch.tau0_precision .* (A0' * ch.tau0)
    end
    for j in 1:k
        any(!iszero, view(U, j, :)) || continue
        a, s = st.alpha[j], st.s[j]
        a == 0 && throw(
            NumericalStateError(
                "the level translation divides by the working parameter alpha[$j] of the " *
                    "random effects, which is zero"
            )
        )
        Uj = view(U, j, :)
        P .+= (G / (a * a * s)) .* (Uj * Uj')
        r .+= (sum(view(st.xi, j, :)) / (a * s)) .* Uj
    end
    F = cholesky(Symmetric(P))
    return (F, F \ r, w, wm, A0, Ab, Am, U)
end

# The joint translation with the level direction (file header): tau_0 ->
# tau_0 + A0 c, every leaf of treatment tree t -> beta - w_t Ab c, every leaf
# of prognostic tree t -> + w^mu_t Am c, xi_{jg} -> xi_{jg} - (U c)_j /
# alpha_j for every group, c drawn from its conditional (d normals from the
# treatment forest's stream), the structures, alpha, s and both leaf
# variances held fixed. Then `icpt_fit` = b_i' tau_0, `tau_fit` +=
# b_i'(A0 c - Ab c), `rfx_fit` recomputed, and the prognostic fit's readers
# moved by Am c (`_bcf_shift_prognostic!`), so that mu_fit + tau_fit +
# rfx_fit is unchanged and every block after it reads a current state.
function _bcf_translate_joint!(ch::_BCFChain)
    F, mean, w, wm, A0, Ab, Am, U = _bcf_joint_conditional(ch)
    c = mean .+ (F.U \ randn(ch.tau.rng, length(mean)))
    all(isfinite, c) || throw(
        NumericalStateError(
            "the level translation of the prognostic forest and the random effects, $c, is " *
                "not finite"
        )
    )
    return _bcf_apply_joint!(ch, c, w, wm, A0, Ab, Am, U)
end

# The state change of the joint translation for the step c (as above):
# tau_0, the treatment leaves, xi, `tau_fit`, `icpt_fit`, `rfx_fit` and the
# prognostic forest with its readers.
function _bcf_apply_joint!(ch::_BCFChain, c::Vector{Float64}, w, wm, A0, Ab, Am, U)
    tau, st = ch.tau, ch.rfx
    W = tau.basis
    q = size(W, 2)
    intercept = !isempty(ch.tau0)
    intercept && (ch.tau0 .+= A0 * c)
    db = Ab * c
    for (t, state) in enumerate(tau.trees)
        beta = tau.coefficients[t]
        for leaf in leaves(state.tree), a in 1:q
            beta[a, leaf] -= w[t] * db[a]
        end
    end
    du = U * c
    for j in axes(U, 1)
        any(!iszero, view(U, j, :)) || continue
        for g in axes(st.xi, 2)
            st.xi[j, g] -= du[j] / st.alpha[j]
        end
    end
    dterm = intercept ? A0 * c .- db : -db
    for i in eachindex(ch.tau_fit)
        change = 0.0
        for a in 1:q
            change += W[i, a] * dterm[a]
        end
        ch.tau_fit[i] += change
        if intercept
            icpt = 0.0
            for a in 1:q
                icpt += W[i, a] * ch.tau0[a]
            end
            ch.icpt_fit[i] = icpt
        end
    end
    _rfx_effects!(ch.rfx_fit, st)
    _bcf_shift_prognostic!(ch, wm, (Am * c)[1])
    return c
end

#     _bcf_span_columns(ch) -> (A0, Ab, Am, U)
#
# The directions of the joint translation with the column span (design note
# specs/rfx-level-ridge-and-detection, 6.1, 6.2 and 6.4): main's columns
# first, in main's order (the ridge's with random slopes or the intercept's
# c_1, then main's level column c_L when M-1 found one), then one column per
# direction the span rule kept, each with its own prognostic coefficient
# A_mu, treatment part and random-effects coefficients. A span direction is
# a = (a_mu, a_net) and u, with Phi a = W u on the training rows:
#
# - a fixed coding (Phi = [1 B]): A_mu = a_mu; a_net on tau_0 when the chain
#   has an intercept (A_0 = a_net, A_b = 0) and otherwise on the leaves
#   (A_b = -a_net); U = u;
# - adaptive coding (coding-free Phi = [1 z], a = (p, q) and W u = p + q z):
#   the level (q = 0) is (A_mu, a_net, U) = (p, 0, u), the stored scalar
#   carried as it is; q != 0 is a_net = 1, A_mu = (p/q)(b_1 - b_0) - b_0,
#   U = ((b_1 - b_0)/q) u, rebuilt from the current coding, so that
#   A_mu + b_z a_net = W U.
function _bcf_span_columns(ch::_BCFChain)
    tau, st = ch.tau, ch.rfx
    q = size(tau.basis, 2)
    k = size(st.xi, 1)
    o = ch.opts
    intercept = !isempty(ch.tau0)
    with_c1 = intercept && o.tau0_update === :translation
    if o.rfx_ridge !== nothing
        A0, Ab, U = _bcf_ridge_directions(o.rfx_ridge, q, k, ch.coding, intercept, with_c1)
    elseif with_c1
        A0, Ab, U = Matrix{Float64}(I, q, q), Matrix{Float64}(I, q, q), zeros(k, q)
    else
        A0, Ab, U = zeros(intercept ? q : 0, 0), zeros(q, 0), zeros(k, 0)
    end
    Am = zeros(1, size(Ab, 2))
    cols0 = Vector{Float64}[]
    colsb = Vector{Float64}[]
    colsm = Float64[]
    colsu = Vector{Float64}[]
    if o.level_column !== nothing
        push!(cols0, zeros(size(A0, 1)))
        push!(colsb, zeros(q))
        push!(colsm, 1.0)
        ul = zeros(k)
        ul[o.level_column] = 1.0
        push!(colsu, ul)
    end
    b0, b1 = o.adaptive_coding ? (ch.coding[1], ch.coding[2]) : (0.0, 0.0)
    for col in o.span_columns
        if o.adaptive_coding
            p, qz = col.a[1], col.a[2]
            if qz == 0
                a_mu, a_net, u = p, [0.0], col.u
            else
                a_mu, a_net, u = (p / qz) * (b1 - b0) - b0, [1.0], ((b1 - b0) / qz) .* col.u
            end
        else
            a_mu, a_net, u = col.a[1], col.a[2:end], col.u
        end
        push!(cols0, intercept ? a_net : zeros(0))
        push!(colsb, intercept ? zeros(q) : -a_net)
        push!(colsm, a_mu)
        push!(colsu, u)
    end
    A0 = hcat(A0, cols0...)
    Ab = hcat(Ab, colsb...)
    Am = hcat(Am, reshape(colsm, 1, :))
    U = hcat(U, colsu...)
    return (A0, Ab, Am, U)
end

#     _bcf_span_conditional(ch) -> (F, mean, w, wm, A0, Ab, Am, U)
#
# The conditional of the step c of the joint translation with the column
# span's directions (`_bcf_span_columns`), the prior-only form of
# `_bcf_joint_conditional` with a general prognostic row Am:
#
#     P = A0'A0 / V0 + h Ab' Sigma^{-1} Ab + (h_mu / tau2_mu) Am'Am
#         + U' diag(G / (alpha_j^2 s_j)) U,
#     r = -A0' tau_0 / V0 + Ab' Sigma^{-1} sum_t w_t S_t - Am' Lambda_mu / tau2_mu
#         + U' (sum_g xi_{jg} / (alpha_j s_j))_j.
#
# A random-effects column the directions move needs alpha_j != 0. `columns`
# replaces the directions, for the tests' controls only.
function _bcf_span_conditional(ch::_BCFChain; columns = _bcf_span_columns(ch))
    tau, st = ch.tau, ch.rfx
    q = size(tau.basis, 2)
    k, G = size(st.xi)
    intercept = !isempty(ch.tau0)
    A0, Ab, Am, U = columns
    w, h = _bcf_translation_weights(Iterators.map(state -> state.tree, tau.trees))
    S = zeros(q)
    for (t, state) in enumerate(tau.trees)
        beta = tau.coefficients[t]
        for leaf in leaves(state.tree), a in 1:q
            S[a] += w[t] * beta[a, leaf]
        end
    end
    wm, hm, level = _bcf_prognostic_level(ch.mu)
    tau2 = Float64(ch.mu.tau2)
    Sinv = tau.leaf_precision
    P = h .* (Ab' * Sinv * Ab) .+ (hm / tau2) .* (Am' * Am)
    r = Ab' * (Sinv * S) .- (level / tau2) .* vec(Am)
    if intercept
        P .+= ch.tau0_precision .* (A0' * A0)
        r .-= ch.tau0_precision .* (A0' * ch.tau0)
    end
    for j in 1:k
        any(!iszero, view(U, j, :)) || continue
        a, s = st.alpha[j], st.s[j]
        a == 0 && throw(
            NumericalStateError(
                "the ridge translation divides by the working parameter alpha[$j] of the " *
                    "random effects, which is zero"
            )
        )
        Uj = view(U, j, :)
        P .+= (G / (a * a * s)) .* (Uj * Uj')
        r .+= (sum(view(st.xi, j, :)) / (a * s)) .* Uj
    end
    F = cholesky(Symmetric(P))
    return (F, F \ r, w, wm, A0, Ab, Am, U)
end

# The joint translation with the column span's directions: c from
# `_bcf_span_conditional` (d normals from the treatment forest's stream),
# then the state change of the joint translation (`_bcf_apply_joint!`).
function _bcf_translate_span!(ch::_BCFChain)
    F, mean, w, wm, A0, Ab, Am, U = _bcf_span_conditional(ch)
    c = mean .+ (F.U \ randn(ch.tau.rng, length(mean)))
    all(isfinite, c) || throw(
        NumericalStateError(
            "the ridge translation along the column span of the random-effects basis, $c, " *
                "is not finite"
        )
    )
    return _bcf_apply_joint!(ch, c, w, wm, A0, Ab, Am, U)
end

# The random-effects block (file header): the partial residual
# y* - mu(x) - b'(tau_0 + tau(x)) with the rows' precisions (the prognostic
# sampler's weights) and the noise variance, then the new effects. The
# block's update ends with the scale move of the working parameter
# (src/randomeffects.jl, design note specs/rfx-scale-move), which leaves
# every effect unchanged; the translations, B2 and B3 earlier in the next
# sweep read the state it leaves.
function _bcf_draw_random_effects!(ch::_BCFChain)
    mu = ch.mu
    st = ch.rfx
    for i in eachindex(ch.partial)
        ch.partial[i] = ch.ystar[i] - Float64(mu.target[i] - mu.residual[i]) - ch.tau_fit[i]
    end
    weights = ch.probit ? Float64[] : mu.workspace.weights
    resize!(st.precision, length(weights))
    copyto!(st.precision, weights)
    _rfx_update!(mu.rng, st, ch.partial, _bcf_noise(ch))
    _rfx_effects!(ch.rfx_fit, st)
    return nothing
end

# One chain of `bcf`: `warm` grow-from-root sweeps, `warmup` sweeps, then
# `draws` kept sweeps, one every `step`.
function _bcf_run_chain(prep, c::Int)
    ch = _bcf_new_chain(prep, c)
    mu, tau = ch.mu, ch.tau
    scale = ch.scale
    draws, step = prep.draws, prep.step
    for _ in 1:prep.warm
        _bcf_sweep!(ch, true)
    end
    for _ in 1:prep.warmup
        _bcf_sweep!(ch)
    end
    adaptive_coding, arm_variances = prep.adaptive_coding, prep.arm_variances
    half_cauchy, half_normal = prep.half_cauchy, prep.half_normal
    mu_sampled, tau_sampled = prep.mu_sampled, prep.tau_sampled
    mu_trees = Vector{Vector{Tree{Float64}}}(undef, draws)
    tau_trees = Vector{Vector{Tree{Float64}}}(undef, draws)
    tau_coefficients = Vector{Vector{Vector{Float64}}}(undef, draws)
    sigma = Vector{Float64}(undef, draws)
    sigma1 = Vector{Float64}(undef, arm_variances ? draws : 0)
    b0 = Vector{Float64}(undef, adaptive_coding ? draws : 0)
    b1 = Vector{Float64}(undef, adaptive_coding ? draws : 0)
    multiplier = Vector{Float64}(undef, half_cauchy ? draws : 0)
    precision = Vector{Float64}(undef, half_cauchy ? draws : 0)
    mu_leaf = Vector{Float64}(undef, mu_sampled || half_cauchy ? draws : 0)
    tau_leaf = Vector{Float64}(undef, tau_sampled || half_normal ? draws : 0)
    tau0 = zeros(length(ch.tau0), isempty(ch.tau0) ? 0 : draws)
    rfx = ch.rfx
    k, G = rfx === nothing ? (0, 0) : size(rfx.xi)
    effects = zeros(k, G, rfx === nothing ? 0 : draws)
    group_variance = zeros(k, rfx === nothing ? 0 : draws)
    vtrees = Vector{Vector{Tree{Float64}}}(undef, ch.ve === nothing ? 0 : draws)
    vtau_trees = Vector{Vector{Tree{Float64}}}(undef, ch.vtau === nothing ? 0 : draws)
    for d in 1:draws
        for _ in 1:step
            _bcf_sweep!(ch)
        end
        mu_trees[d] = [deepcopy(t.tree) for t in mu.trees]
        tau_trees[d] = [deepcopy(t.tree) for t in tau.trees]
        tau_coefficients[d] = [vec(copy(tau.coefficients[t])) for t in eachindex(tau.trees)]
        sigma[d] = ch.probit ? 1.0 : sqrt(Float64(mu.sigma2)) * scale
        arm_variances && (sigma1[d] = sqrt(ch.arm_sigma2[2]) * scale)
        (mu_sampled || half_cauchy) && (mu_leaf[d] = Float64(mu.tau2))
        tau_sampled && (tau_leaf[d] = tau.leaf_covariance[1, 1])
        # The half-normal scale: the leaf variance of (b1 - b0) tau~.
        half_normal &&
            (tau_leaf[d] = (ch.coding[2] - ch.coding[1])^2 * tau.leaf_covariance[1, 1])
        if adaptive_coding
            b0[d] = ch.coding[1]
            b1[d] = ch.coding[2]
        end
        if half_cauchy
            multiplier[d] = ch.expansion[1]
            precision[d] = ch.expansion[2]
        end
        isempty(ch.tau0) || (tau0[:, d] .= ch.tau0)
        if rfx !== nothing
            for g in 1:G, a in 1:k
                effects[a, g, d] = scale * rfx.alpha[a] * rfx.xi[a, g]
            end
            for a in 1:k
                group_variance[a, d] = scale^2 * rfx.alpha[a]^2 * rfx.s[a]
            end
        end
        ch.ve === nothing || (vtrees[d] = [deepcopy(t.tree) for t in ch.ve.trees])
        ch.vtau === nothing ||
            (vtau_trees[d] = [deepcopy(t.tree) for t in ch.vtau.ve.trees])
    end
    return (
        mu_trees = mu_trees, tau_trees = tau_trees,
        tau_coefficients = tau_coefficients, sigma = sigma, mu_leaf = mu_leaf,
        tau_leaf = tau_leaf, b0 = b0, b1 = b1, sigma1 = sigma1, multiplier = multiplier,
        precision = precision, tau0 = tau0, effects = effects,
        group_variance = group_variance, vtrees = vtrees, vtau_trees = vtau_trees,
    )
end

# The fit from the chains' draws.
function _bcf_assemble(prep, parts)
    mu1, tau1 = prep.first_pair
    leaf_prior(model) = _samples_leaf_variance(model) ?
        (model.leaf_variance_shape, model.leaf_variance_scale) : nothing
    mu_sampled, tau_sampled = prep.mu_sampled, prep.tau_sampled
    half_cauchy, half_normal = prep.half_cauchy, prep.half_normal
    adaptive_coding, arm_variances = prep.adaptive_coding, prep.arm_variances
    has_rfx = prep.rfx_labels !== nothing
    return BCFFit(
        mu1.data, tau1.data, prep.pi_mu,
        _pool_chains([p.mu_trees for p in parts]), _pool_chains([p.tau_trees for p in parts]),
        _pool_chains([p.tau_coefficients for p in parts]), prep.basis_store,
        _chain_matrix([p.sigma for p in parts]), prep.raw_weights, prep.convention,
        prep.realized_seed, prep.draws, prep.warmup, prep.step, prep.nchains,
        leaf_prior(mu1.model), leaf_prior(tau1.model),
        mu_sampled || half_cauchy ? _chain_matrix([p.mu_leaf for p in parts]) : nothing,
        tau_sampled || half_normal ? _chain_matrix([p.tau_leaf for p in parts]) : nothing,
        prep.warm, prep.subsample_mu, prep.subsample_tau, prep.penalty_mu, prep.penalty_tau,
        adaptive_coding,
        adaptive_coding ? _chain_matrix([p.b0 for p in parts]) : nothing,
        adaptive_coding ? _chain_matrix([p.b1 for p in parts]) : nothing, arm_variances,
        arm_variances ? _chain_matrix([p.sigma1 for p in parts]) : nothing, prep.pi_tau,
        prep.separate, half_cauchy ? prep.hc_rule : :none,
        half_cauchy ? _chain_matrix([p.multiplier for p in parts]) : nothing,
        half_cauchy ? _chain_matrix([p.precision for p in parts]) : nothing, half_normal,
        prep.probit ? :probit : :gaussian,
        prep.probit ? Float64(mu1.model.offset) : 0.0, prep.tcols,
        prep.tau0_var === nothing ? nothing : reduce(hcat, [p.tau0 for p in parts]),
        prep.tau0_var,
        has_rfx ? _pool_chains_last([p.effects for p in parts]) : nothing,
        has_rfx ? reduce(hcat, [p.group_variance for p in parts]) : nothing,
        prep.rfx_labels, prep.rfx_group, prep.rfx_W,
        prep.m_var == 0 ? nothing : _pool_chains([p.vtrees for p in parts]),
        prep.m_var == 0 ? nothing : (prep.vshape, prep.vscale),
        prep.vtau.m == 0 ? nothing : _pool_chains([p.vtau_trees for p in parts]),
        prep.vtau.m == 0 ? nothing : (prep.vtau.shape, prep.vtau.scale), prep.penalty_v,
        prep.penalty_vtau, prep.arm_n, prep.tau0_update, prep.rfx_translation,
        prep.level_translation, prep.coding_update, prep.rfx_scale_move
    )
end

# The variance block of `arm_variances` (file header), after the prognostic
# block: from the residual r_i of the full model (the prognostic sampler's,
# whose offset is the treatment term) and the supplied precisions w_i, draw
#
#     sigma_j^2 | . ~ InverseGamma((nu + n_j) / 2, (nu lambda + sum_{z_i = j} w_i r_i^2) / 2)
#
# for j = 0 then 1 (the conjugate update with the common variance's prior),
# replacing the common variance the block drew; then run both samplers with
# sigma2 = sigma_0^2 and precisions w_i sigma_0^2 / sigma_{z_i}^2.
function _bcf_draw_arm_variances!(
        arm_sigma2::Vector{Float64}, mu::BARTSampler,
        tau::BasisSampler, base::Vector{Float64}, z::Vector{Float64}
    )
    r = mu.residual
    model = mu.model
    for (j, arm) in ((1, 0.0), (2, 1.0))
        count = 0
        rss = 0.0
        for i in eachindex(z)
            z[i] == arm || continue
            count += 1
            rss += base[i] * Float64(r[i])^2
        end
        arm_sigma2[j] = draw_noise_variance(mu.rng, model.nu, model.lambda, count, rss)
    end
    v0 = arm_sigma2[1]
    weights = mu.workspace.weights
    for i in eachindex(z)
        w = base[i] * (z[i] == 1.0 ? v0 / arm_sigma2[2] : 1.0)
        weights[i] = w
        tau.precision[i] = w
    end
    mu.sigma2 = v0
    return arm_sigma2
end

# The third block of an adaptive-coding sweep (file header). Given the
# treatment forest just drawn with basis b_{z_i}, compute its unit-basis fit
# tau~(x_i) (the sum of the leaf coefficients of row i), then draw
#
#     b_j | . ~ N(m_j, 1 / P_j),  P_j = 2 + sum_{z_i = j} w_i tau~_i^2 / v,
#                                 m_j = (sum_{z_i = j} w_i tau~_i r_i / v) / P_j,
#
# for j = 0 then 1, with r_i = y*_i - mu(x_i), precisions w_i and noise
# variance v (the prior N(0, 1/2) has precision 2); then set the basis to the
# new b_{z_i}, the treatment fit to b_{z_i} tau~_i and the sampler's residual
# to match.
#
# Gap 3: with random effects `rfx` (empty: none) r_i is y*_i - mu(x_i) - u_i;
# with a treatment intercept `tau0` (empty: none) tau~_i is replaced by
# tau_0 + tau~_i (the term is b_{z_i} (tau_0 + tau~(x_i))) and `icpt_fit`
# receives b_{z_i} tau_0.
function _bcf_draw_coding!(
        coding::Vector{Float64}, tau::BasisSampler,
        unit_fit::Vector{Float64}, z::Vector{Float64}, ystar::AbstractVector,
        mu_fit::Vector{Float64}, tau_fit::Vector{Float64}, rfx::Vector{Float64} = Float64[],
        tau0::Vector{Float64} = Float64[], icpt_fit::Vector{Float64} = Float64[]
    )
    _bcf_unit_fit!(unit_fit, tau, tau0)
    v = tau.sigma2
    omega = tau.precision
    for (j, arm) in ((1, 0.0), (2, 1.0))
        P = 2.0
        S = 0.0
        for i in eachindex(z)
            z[i] == arm || continue
            w = isempty(omega) ? 1.0 : omega[i]
            u = unit_fit[i]
            P += w * u * u / v
            r = Float64(ystar[i]) - mu_fit[i]
            isempty(rfx) || (r -= rfx[i])
            S += w * u * r / v
        end
        coding[j] = S / P + randn(tau.rng) / sqrt(P)
    end
    W = tau.basis
    for i in eachindex(z)
        b = z[i] == 1.0 ? coding[2] : coding[1]
        W[i, 1] = b
        tau_fit[i] = b * unit_fit[i]
        isempty(tau0) || (icpt_fit[i] = b * tau0[1])
        r = Float64(ystar[i]) - mu_fit[i]
        isempty(rfx) || (r -= rfx[i])
        tau.residual[i] = r - tau_fit[i]
    end
    return coding
end

# The unit-basis fit of the treatment term with adaptive coding, T_i = tau_0 +
# tau~(x_i) (tau_0 empty: none), from the treatment forest's leaves.
function _bcf_unit_fit!(
        unit_fit::Vector{Float64}, tau::BasisSampler,
        tau0::Vector{Float64}
    )
    fill!(unit_fit, 0.0)
    for (t, state) in enumerate(tau.trees)
        beta = tau.coefficients[t]
        for leaf in leaves(state.tree)
            value = beta[1, leaf]
            for i in _node_rows(state, leaf)
                unit_fit[i] += value
            end
        end
    end
    if !isempty(tau0)
        for i in eachindex(unit_fit)
            unit_fit[i] += tau0[1]
        end
    end
    return unit_fit
end

# ─── The coding moves under adaptive coding (design note
# specs/bcf-level-and-scale-moves, section 3) ────────────────────────────────

#     _bcf_scale_conditional(coding, tau0, leaves, s2, V0, variant; shape, scale)
#
# The conditional of x = c^2 of the coding scale move B1 (file header) from
# the coding (b_0, b_1), the intercept `tau0` (empty: none), the leaves of
# the treatment forest by tree (`leaves[t]` the values of tree t's leaves,
# not of its node slots), the leaf variance `s2`, the intercept's prior
# variance `V0` and, for `:with_scale`, the inverse-gamma prior (`shape`,
# `scale`) of the leaf variance. x ~ GIG(lambda, chi, psi), density
# x^(lambda - 1) exp(-(chi / x + psi x) / 2), with Bs = b_0^2 + b_1^2, K the
# number of leaves, m of trees and i0 of intercepts:
#
# - `:projected` (V-F; V-S2 with the current s2 held): only the part of
#   (tau_0, beta) outside V, the between-tree exchanges of level and the
#   intercept against the level, is scaled; lambda = 1 - r/2, r = K - m + 1,
#   chi = W_s / s2 + (tau_0 + Lbar)^2 / (V0 + H s2) (without the intercept
#   Lbar^2 / (H s2)), psi = 2 Bs, where W_s is the sum of the squared
#   deviations of the leaves from their tree's mean, Lbar = sum_t S_t / L_t
#   and H = sum_t 1 / L_t. Also returns the projection Pi_V theta of the
#   update: a_t* = (S_t - kappa s2) / L_t and c0* = tau_0 - kappa V0, kappa =
#   (tau_0 + Lbar) / (V0 + H s2) (Lbar / (H s2) without the intercept).
# - `:full` (the full-scale form, s2 held; exact, but the sampler does not use
#   it): lambda = 1 - (K + i0)/2, chi = sum beta^2 / s2 + tau_0^2 / V0,
#   psi = 2 Bs.
# - `:with_scale` (V-S1, a sampled leaf variance scaled with the leaves):
#   lambda = a_s + 1 - i0/2, chi = tau_0^2 / V0 (0 without the intercept),
#   psi = 2 (Bs + b_s / s2).
function _bcf_scale_conditional(
        coding::AbstractVector{Float64},
        tau0::AbstractVector{Float64}, leaves::AbstractVector{<:AbstractVector{Float64}},
        s2::Float64, V0::Float64, variant::Symbol; shape::Float64 = NaN, scale::Float64 = NaN
    )
    variant in (:projected, :full, :with_scale) || throw(
        ArgumentError(
            "the coding scale move's variant must be :projected, :full or :with_scale, got " *
                "$(repr(variant))"
        )
    )
    i0 = length(tau0)
    b0, b1 = coding[1], coding[2]
    Bs = b0 * b0 + b1 * b1
    m = length(leaves)
    K = sum(length, leaves)
    t0 = i0 == 1 ? tau0[1] : 0.0
    if variant === :with_scale
        (isfinite(shape) && shape > 0 && isfinite(scale) && scale > 0) || throw(
            ArgumentError(
                "the coding scale move with a sampled leaf variance needs its inverse-gamma " *
                    "prior, got shape $shape and scale $scale"
            )
        )
        return (;
            variant, lambda = shape + 1 - i0 / 2, chi = i0 == 1 ? t0 * t0 / V0 : 0.0,
            psi = 2 * (Bs + scale / s2), Bs, r = K + i0, K, m, i0, astar = Float64[],
            c0 = 0.0,
        )
    elseif variant === :full
        sumsq = 0.0
        for l in leaves, v in l
            sumsq += v * v
        end
        r = K + i0
        return (;
            variant, lambda = 1 - r / 2,
            chi = sumsq / s2 + (i0 == 1 ? t0 * t0 / V0 : 0.0), psi = 2 * Bs, Bs, r, K, m, i0,
            astar = Float64[], c0 = 0.0,
        )
    end
    H = 0.0
    Lbar = 0.0
    within = 0.0
    S = zeros(m)
    for (t, l) in enumerate(leaves)
        L = length(l)
        St = sum(l)
        S[t] = St
        H += 1 / L
        Lbar += St / L
        mean = St / L
        for v in l
            within += (v - mean)^2
        end
    end
    if i0 == 1
        total = t0 + Lbar
        denominator = V0 + H * s2
        kappa = total / denominator
        chi = within / s2 + total * total / denominator
        c0 = t0 - kappa * V0
    else
        kappa = Lbar / (H * s2)
        chi = within / s2 + Lbar * Lbar / (H * s2)
        c0 = 0.0
    end
    astar = [(S[t] - kappa * s2) / length(leaves[t]) for t in 1:m]
    r = K - m + 1
    return (; variant, lambda = 1 - r / 2, chi, psi = 2 * Bs, Bs, r, K, m, i0, astar, c0)
end

# A draw of x = c^2 from the conditional `cond` of `_bcf_scale_conditional`:
# exact, by the log-GIG sampler of src/gig.jl, or from Gamma(a_s + 1, rate
# psi / 2) for V-S1 without the intercept (chi = 0). b_0 = b_1 = 0, or chi = 0
# where the GIG needs it positive, has probability zero and is refused.
function _bcf_scale_draw(rng::AbstractRNG, cond)
    (isfinite(cond.Bs) && cond.Bs > 0) || throw(
        NumericalStateError(
            "the coding scale move needs b0^2 + b1^2 > 0, got $(cond.Bs)"
        )
    )
    if cond.variant === :with_scale && cond.i0 == 0
        return _rand_gamma(rng, cond.lambda) / (cond.psi / 2)
    end
    (isfinite(cond.chi) && cond.chi > 0) || throw(
        NumericalStateError(
            "the coding scale move's conditional of c^2 needs chi > 0, got chi = $(cond.chi)"
        )
    )
    return exp(_rand_log_gig(rng, cond.lambda, cond.chi / 2, cond.psi / 2))
end

# The update of B1 at x = c^2 (file header): coding -> c coding; with
# `:projected`, every leaf of tree t -> beta / c + (1 - 1/c) a_t* and tau_0 ->
# tau_0 / c + (1 - 1/c) c0* (each tree's leaves scaled, then shifted by a
# constant of the tree, so that the treatment function at every row becomes
# T / c); otherwise every leaf and tau_0 -> / c. Returns c and the new leaf
# variance (s2 / x for `:with_scale`, else s2).
function _bcf_scale_apply!(
        coding::AbstractVector{Float64}, tau0::AbstractVector{Float64},
        leaves::AbstractVector{<:AbstractVector{Float64}}, x::Float64, cond, s2::Float64
    )
    c = sqrt(x)
    (isfinite(c) && c > 0) || throw(
        NumericalStateError(
            "the coding scale move's draw c = $c is not a positive finite number"
        )
    )
    coding[1] *= c
    coding[2] *= c
    if cond.variant === :projected
        f = 1 - 1 / c
        isempty(tau0) || (tau0[1] = tau0[1] / c + f * cond.c0)
        for (t, l) in enumerate(leaves), j in eachindex(l)
            l[j] = l[j] / c + f * cond.astar[t]
        end
    else
        isempty(tau0) || (tau0[1] /= c)
        for l in leaves, j in eachindex(l)
            l[j] /= c
        end
    end
    return (c, cond.variant === :with_scale ? s2 / x : s2)
end

#     _bcf_coding_scale_kernel!(rng, coding, tau0, leaves, s2, V0, variant; shape, scale)
#         -> (c, s2_new)
#
# The kernel of the coding scale move B1 as a pure function of the moved
# coordinates (the coding, the intercept, the leaves by tree), the leaf
# variance, the intercept's prior variance and the prior parameters: the
# conditional, the exact draw of x = c^2 and the update, in place.
function _bcf_coding_scale_kernel!(
        rng::AbstractRNG, coding::AbstractVector{Float64},
        tau0::AbstractVector{Float64}, leaves::AbstractVector{<:AbstractVector{Float64}},
        s2::Float64, V0::Float64, variant::Symbol; shape::Float64 = NaN, scale::Float64 = NaN
    )
    cond = _bcf_scale_conditional(
        coding, tau0, leaves, s2, V0, variant; shape = shape,
        scale = scale
    )
    x = _bcf_scale_draw(rng, cond)
    return _bcf_scale_apply!(coding, tau0, leaves, x, cond, s2)
end

# The variant of B1 that the sampler runs: V-S1 (`:with_scale`) with a
# sampled treatment leaf variance, else V-F (`:projected`; a fixed leaf
# variance, the half-normal scale's fixed d^2 and probit).
_bcf_scale_variant(ch::_BCFChain) =
    _samples_leaf_variance(ch.tau.model) ? :with_scale : :projected

# The values of the leaves of every treatment tree (not of its node slots), by
# tree, and their write-back.
_bcf_leaf_values(tau::BasisSampler) =
    [
    Float64[tau.coefficients[t][1, leaf] for leaf in leaves(state.tree)]
        for (t, state) in enumerate(tau.trees)
]
function _bcf_set_leaf_values!(tau::BasisSampler, values)
    for (t, state) in enumerate(tau.trees)
        beta = tau.coefficients[t]
        for (j, leaf) in enumerate(leaves(state.tree))
            beta[1, leaf] = values[t][j]
        end
    end
    return tau
end

# The coding scale move B1 (file header; design note
# specs/bcf-level-and-scale-moves, section 3.1): the kernel on the chain's
# coding, intercept and treatment leaves with the current leaf variance
# (`variant` as `_bcf_scale_variant`; the tests pass others), then its
# bookkeeping: the basis b_{z_i}, with V-S1 the leaf variance s2 / c^2
# (covariance, precision, log determinant), `unit_fit` recomputed from the
# leaves and tau_0, and `icpt_fit` = b_{z_i} tau_0 (the projected form changes
# b_z tau_0, though not b_z T). `tau_fit` and `tau.residual` are unchanged.
function _bcf_coding_scale!(ch::_BCFChain; variant::Symbol = _bcf_scale_variant(ch))
    tau = ch.tau
    values = _bcf_leaf_values(tau)
    s2 = tau.leaf_covariance[1, 1]
    V0 = isempty(ch.tau0) ? NaN : 1 / ch.tau0_precision
    sampled = _samples_leaf_variance(tau.model)
    shape = sampled ? Float64(tau.model.leaf_variance_shape) : NaN
    scale = sampled ? Float64(tau.model.leaf_variance_scale) : NaN
    c, s2_new = _bcf_coding_scale_kernel!(
        tau.rng, ch.coding, ch.tau0, values, s2, V0,
        variant; shape = shape, scale = scale
    )
    _bcf_set_leaf_values!(tau, values)
    variant === :with_scale && _bcf_set_leaf_variance!(tau, s2_new)
    W = tau.basis
    for i in eachindex(ch.z)
        W[i, 1] = ch.z[i] == 1.0 ? ch.coding[2] : ch.coding[1]
    end
    _bcf_unit_fit!(ch.unit_fit, tau, ch.tau0)
    if !isempty(ch.tau0)
        for i in eachindex(ch.icpt_fit)
            ch.icpt_fit[i] = W[i, 1] * ch.tau0[1]
        end
    end
    return c
end

#     _bcf_shift_conditional(ch; with_n = true) -> (F, mean, wm, n_on)
#
# The conditional of the step (e, m, n) of the coding shift move B2 (file
# header; design note specs/bcf-level-and-scale-moves, section 3.2): e moves
# (b_0, b_1) -> (b_0 + e, b_1 + e), m the prognostic leaves by w^mu_t m and,
# with a level direction j0 (and `with_n`), n the random effects' column j0
# by n / alpha_j0; row i's mean changes by e T_i + m + n. With X_i =
# (T_i, 1, 1), res_i = y*_i - mu(x_i) - u_i - b_{z_i} T_i, the precisions
# lambda_i and the noise variance v the coding block reads (the treatment
# sampler's), the Cholesky factor F of
#
#     P = diag(4, h_mu / tau2_mu, G / (alpha_j0^2 s_j0)) + sum_i lambda_i X_i X_i' / v
#
# and the mean P^{-1} r, r = (-2 (b_0 + b_1), -Lambda_mu / tau2_mu,
# -sum_g xi_{j0 g} / (alpha_j0 s_j0)) + sum_i lambda_i X_i res_i / v; the
# prognostic weights and whether n is a coordinate. T_i is `ch.unit_fit`.
function _bcf_shift_conditional(
        ch::_BCFChain; with_n::Bool = true,
        span_level = ch.opts.span_level
    )
    tau, st = ch.tau, ch.rfx
    j0 = ch.opts.level_column
    # A level found by the column span (no all-ones column): n moves along
    # its u_L, and row i's mean by a_L n (design note
    # specs/rfx-level-ridge-and-detection, 6.3).
    j0 === nothing && with_n && span_level !== nothing &&
        return _bcf_shift_conditional_span(ch, span_level)
    n_on = with_n && j0 !== nothing
    d = n_on ? 3 : 2
    b0, b1 = ch.coding[1], ch.coding[2]
    wm, hm, level = _bcf_prognostic_level(ch.mu)
    tau2 = Float64(ch.mu.tau2)
    P = zeros(d, d)
    r = zeros(d)
    P[1, 1] = 4.0
    r[1] = -2 * (b0 + b1)
    P[2, 2] = hm / tau2
    r[2] = -level / tau2
    if n_on
        a, s = st.alpha[j0], st.s[j0]
        a == 0 && throw(
            NumericalStateError(
                "the coding shift move divides by the working parameter alpha[$j0] of the " *
                    "random effects, which is zero"
            )
        )
        P[3, 3] = size(st.xi, 2) / (a * a * s)
        r[3] = -sum(view(st.xi, j0, :)) / (a * s)
    end
    v = tau.sigma2
    omega = tau.precision
    for i in eachindex(ch.tau_fit)
        wl = (isempty(omega) ? 1.0 : omega[i]) / v
        res = ch.ystar[i] - ch.mu_fit[i] - ch.rfx_fit[i] - ch.tau_fit[i]
        T = ch.unit_fit[i]
        P[1, 1] += wl * T * T
        P[1, 2] += wl * T
        P[2, 2] += wl
        r[1] += wl * T * res
        r[2] += wl * res
        if n_on
            P[1, 3] += wl * T
            P[2, 3] += wl
            P[3, 3] += wl
            r[3] += wl * res
        end
    end
    F = cholesky(Symmetric(P))
    return (F, F \ r, wm, n_on)
end

#     _bcf_shift_conditional_span(ch, level) -> (F, mean, wm, true)
#
# B2 along a level (a_L, u_L) found by the column span, W u_L = a_L on every
# training row (design note specs/rfx-level-ridge-and-detection, 6.3): n
# moves xi_{jg} by u_{L,j} n / alpha_j for every j with u_{L,j} != 0, so row
# i's mean changes by e T_i + m + a_L n. With X_i = (T_i, 1, a_L), the prior
# block of n is G sum_j u_{L,j}^2 / (alpha_j^2 s_j) and
# -sum_j u_{L,j} sum_g xi_{jg} / (alpha_j s_j), and the rest is
# `_bcf_shift_conditional`'s. The first moved column with alpha_j = 0 raises
# `NumericalStateError` naming it, before anything is changed.
function _bcf_shift_conditional_span(ch::_BCFChain, level)
    tau, st = ch.tau, ch.rfx
    aL, uL = level.a, level.u
    for j in eachindex(uL)
        (uL[j] != 0 && st.alpha[j] == 0) && throw(
            NumericalStateError(
                "the coding shift move divides by the working parameter alpha[$j] of the " *
                    "random effects, which is zero"
            )
        )
    end
    b0, b1 = ch.coding[1], ch.coding[2]
    wm, hm, lvl = _bcf_prognostic_level(ch.mu)
    tau2 = Float64(ch.mu.tau2)
    P = zeros(3, 3)
    r = zeros(3)
    P[1, 1] = 4.0
    r[1] = -2 * (b0 + b1)
    P[2, 2] = hm / tau2
    r[2] = -lvl / tau2
    G = size(st.xi, 2)
    for j in eachindex(uL)
        uL[j] == 0 && continue
        a, s = st.alpha[j], st.s[j]
        P[3, 3] += G * uL[j]^2 / (a * a * s)
        r[3] -= uL[j] * sum(view(st.xi, j, :)) / (a * s)
    end
    v = tau.sigma2
    omega = tau.precision
    for i in eachindex(ch.tau_fit)
        wl = (isempty(omega) ? 1.0 : omega[i]) / v
        res = ch.ystar[i] - ch.mu_fit[i] - ch.rfx_fit[i] - ch.tau_fit[i]
        T = ch.unit_fit[i]
        P[1, 1] += wl * T * T
        P[1, 2] += wl * T
        P[2, 2] += wl
        r[1] += wl * T * res
        r[2] += wl * res
        P[1, 3] += wl * T * aL
        P[2, 3] += wl * aL
        P[3, 3] += wl * aL * aL
        r[3] += wl * aL * res
    end
    F = cholesky(Symmetric(P))
    return (F, F \ r, wm, true)
end

# The coding shift move B2 (file header): (e, m, n) from its conditional (d
# normals from the treatment forest's stream), then coding -> coding + e,
# the basis b_{z_i}, `tau_fit` = b_{z_i} T_i, `icpt_fit` = b_{z_i} tau_0, the
# prognostic leaves and their readers by m (`_bcf_shift_prognostic!`), xi_{j0
# g} -> xi_{j0 g} + n / alpha_j0 with `rfx_fit` recomputed, and the treatment
# sampler's residual y* - mu - u - b_z T to match. `unit_fit` is unchanged.
# A level found by the column span moves xi along its u_L instead
# (`_bcf_shift_conditional_span`); `span_level` replaces it, for the tests'
# controls only.
function _bcf_coding_shift!(
        ch::_BCFChain; with_n::Bool = true,
        span_level = ch.opts.span_level
    )
    tau, st = ch.tau, ch.rfx
    F, mean, wm, n_on = _bcf_shift_conditional(ch; with_n = with_n, span_level = span_level)
    c = mean .+ (F.U \ randn(tau.rng, length(mean)))
    all(isfinite, c) || throw(
        NumericalStateError(
            "the coding shift move's step $c is not finite"
        )
    )
    e = c[1]
    ch.coding[1] += e
    ch.coding[2] += e
    W = tau.basis
    intercept = !isempty(ch.tau0)
    for i in eachindex(ch.z)
        b = ch.z[i] == 1.0 ? ch.coding[2] : ch.coding[1]
        W[i, 1] = b
        ch.tau_fit[i] = b * ch.unit_fit[i]
        intercept && (ch.icpt_fit[i] = b * ch.tau0[1])
    end
    _bcf_shift_prognostic!(ch, wm, c[2])
    if n_on
        j0 = ch.opts.level_column
        if j0 !== nothing
            step = c[3] / st.alpha[j0]
            for g in axes(st.xi, 2)
                st.xi[j0, g] += step
            end
        else
            # A span-found level: every column of u_L (6.3).
            uL = span_level.u
            for j in eachindex(uL)
                uL[j] == 0 && continue
                step = uL[j] * c[3] / st.alpha[j]
                for g in axes(st.xi, 2)
                    st.xi[j, g] += step
                end
            end
        end
        _rfx_effects!(ch.rfx_fit, st)
    end
    for i in eachindex(ch.tau_fit)
        tau.residual[i] = ch.ystar[i] - ch.mu_fit[i] - ch.rfx_fit[i] - ch.tau_fit[i]
    end
    return c
end

# ─── The ratio direction: the subspace translation of the coding shift
# (design note specs/bcf-ratio-direction, move B3) ────────────────────────────

# The number of Krylov vectors of B3 (design note specs/bcf-ratio-direction,
# 3.7): part of the kernel the values `:scale_subspace` and
# `:scale_subspace_composed` of `coding_update` name, with the seed
# Phi' Lambda T, the recursion on the unprojected A, Gram-Schmidt twice at
# both stages and the cut-off `_BCF_SUBSPACE_CUTOFF`. A change to any of
# them is a new value of `coding_update`.
const _BCF_SUBSPACE_K = 8
const _BCF_SUBSPACE_CUTOFF = 1.0e-8

# The coding moves `bcf` runs by default with adaptive coding, with a fixed
# (or half-normal) treatment leaf scale and with a sampled one: B2, not B3
# (the adoption rule of design note specs/bcf-ratio-direction, section 8,
# was not met; file header).
const _BCF_CODING_DEFAULT = (single = :scale_shift, composed = :scale_shift_composed)

# The prognostic forest's leaf design for B3, as one object: `cols[j]` =
# (tree, leaf) of leaf column j, in the order of the trees and of `leaves`;
# `table[t, i]` the column of row i's leaf in tree t (Phi g as a gather over
# the rows); Phi' w is a gather over each leaf's rows (`_node_rows`).
function _bcf_leaf_design(mu::BARTSampler, table::Matrix{Int32})
    cols = Tuple{Int, Int}[]
    for (t, state) in enumerate(mu.trees)
        for leaf in leaves(state.tree)
            push!(cols, (t, Int(leaf)))
            j = Int32(length(cols))
            for i in _node_rows(state, leaf)
                table[t, i] = j
            end
        end
    end
    return cols
end

# out = Phi g: row i's sum over the trees of g at its leaf. Four partial sums
# (trees t = 4l + a, a = 1..4) in a fixed order, then ((s1 + s2) + (s3 + s4)).
function _bcf_phi!(
        out::AbstractVector{Float64}, table::Matrix{Int32},
        g::AbstractVector{Float64}
    )
    m = size(table, 1)
    m4 = m - m % 4
    @inbounds for i in axes(table, 2)
        s1 = s2 = s3 = s4 = 0.0
        for t in 1:4:m4
            s1 += g[table[t, i]]
            s2 += g[table[t + 1, i]]
            s3 += g[table[t + 2, i]]
            s4 += g[table[t + 3, i]]
        end
        for t in (m4 + 1):m
            s1 += g[table[t, i]]
        end
        out[i] = (s1 + s2) + (s3 + s4)
    end
    return out
end

# out = Phi' w: each leaf column's sum of w over its rows, with the four
# partial sums of `_bcf_phi!` over the leaf's rows in `_node_rows` order.
function _bcf_phi_t!(
        out::AbstractVector{Float64}, mu::BARTSampler,
        cols::Vector{Tuple{Int, Int}}, w::AbstractVector{Float64}
    )
    @inbounds for (j, (t, leaf)) in enumerate(cols)
        rows = _node_rows(mu.trees[t], leaf)
        c = length(rows)
        c4 = c - c % 4
        s1 = s2 = s3 = s4 = 0.0
        for p in 1:4:c4
            s1 += w[rows[p]]
            s2 += w[rows[p + 1]]
            s3 += w[rows[p + 2]]
            s4 += w[rows[p + 3]]
        end
        for p in (c4 + 1):c
            s1 += w[rows[p]]
        end
        out[j] = (s1 + s2) + (s3 + s4)
    end
    return out
end

# y -> y minus its projections on the columns `1:p` of V, by modified
# Gram-Schmidt run twice; the same multiples are taken from `py` with the
# columns of `PV` (the images under Phi), when given.
function _bcf_orthogonalise!(
        y::AbstractVector{Float64}, V::AbstractMatrix{Float64}, p::Int,
        py = nothing, PV = nothing
    )
    for _ in 1:2, j in 1:p
        v = view(V, :, j)
        a = 0.0
        @inbounds for l in eachindex(y)
            a += v[l] * y[l]
        end
        @inbounds for l in eachindex(y)
            y[l] -= a * v[l]
        end
        if py !== nothing
            pv = view(PV, :, j)
            @inbounds for i in eachindex(py)
                py[i] -= a * pv[i]
            end
        end
    end
    return y
end

#     _bcf_subspace_directions(ch; k = _BCF_SUBSPACE_K, seed = :unit) -> directions
#
# The columns of D for B3 (design note specs/bcf-ratio-direction, 3.1), a
# function of the held state alone (the prognostic structures, T =
# `ch.unit_fit`, the precisions and noise variance the coding block reads,
# the prognostic leaf variance, the random effects' working parameters and
# the level): e (b0 and b1 by 1), m (every prognostic leaf by w^mu_t), n
# (with a level (a_L, u_L) of the random intercepts: xi_{jg} by u_{L,j} /
# alpha_j) and the Krylov columns (prognostic leaves only). The Krylov
# recursion runs on the unprojected A = Phi' Lambda Phi + I / tau2_mu from
# x_1 = Phi' Lambda T: q_j is x_j orthogonalised against q_1..q_{j-1}
# (Gram-Schmidt twice), the recursion stops when |q_j| < 1e-8 |x_j|, and
# x_{j+1} = A q_j. For D alone each q_j is then orthogonalised (twice)
# against w^mu / |w^mu| and the columns already kept, normalised, and
# dropped below 1e-8. With Phi' a gather over each leaf's rows, 2k passes
# over the membership table; Phi of every column is carried along (Phi w^mu
# = 1 on every row, as sum_t w^mu_t = 1). Returns the leaf columns `cols`,
# their weights `w` (w^mu_t of the leaf's tree), `hm` and the level
# Lambda_mu of `_bcf_prognostic_level`, the Krylov columns `Q` (K x k') and
# their images `PQ` (n x k'), and the level `(a, u)` of the n column
# (`nothing`: no n column). `seed = :residual` seeds the recursion from the
# residual y* - mu - u - b_z T instead, a control of the tests (it reads the
# moved state).
function _bcf_subspace_directions(
        ch::_BCFChain; k::Int = _BCF_SUBSPACE_K,
        seed::Symbol = :unit, table::Matrix{Int32} = _bcf_subspace_table(ch)
    )
    seed in (:unit, :residual) || throw(
        ArgumentError(
            "the seed of B3's directions must be :unit or :residual, got $(repr(seed))"
        )
    )
    mu, tau = ch.mu, ch.tau
    n = length(ch.z)
    cols = _bcf_leaf_design(mu, table)
    K = length(cols)
    wm, hm, level = _bcf_prognostic_level(mu)
    w = [wm[t] for (t, _) in cols]
    tau2 = Float64(mu.tau2)
    v = tau.sigma2
    omega = tau.precision
    wl = [(isempty(omega) ? 1.0 : omega[i]) / v for i in 1:n]
    # The recursion on the unprojected A.
    q = zeros(K, k)
    pq = zeros(n, k)
    x = zeros(K)
    buf = zeros(n)
    for i in 1:n
        s = seed === :unit ? ch.unit_fit[i] :
            ch.ystar[i] - ch.mu_fit[i] - ch.rfx_fit[i] - ch.tau_fit[i]
        buf[i] = wl[i] * s
    end
    _bcf_phi_t!(x, mu, cols, buf)
    kept = 0
    for j in 1:k
        nx = sqrt(sum(abs2, x))
        y = view(q, :, j)
        copyto!(y, x)
        _bcf_orthogonalise!(y, q, j - 1)
        ny = sqrt(sum(abs2, y))
        (nx == 0 || ny < _BCF_SUBSPACE_CUTOFF * nx) && break
        y ./= ny
        kept = j
        _bcf_phi!(view(pq, :, j), table, y)
        j == k && break
        for i in 1:n
            buf[i] = wl[i] * pq[i, j]
        end
        _bcf_phi_t!(x, mu, cols, buf)
        for l in 1:K
            x[l] += y[l] / tau2
        end
    end
    # The projection against w^mu, for D only.
    nw = sqrt(sum(abs2, w))
    Q = zeros(K, kept + 1)
    PQ = zeros(n, kept + 1)
    Q[:, 1] .= w ./ nw
    PQ[:, 1] .= 1 / nw
    p = 1
    for j in 1:kept
        y = view(Q, :, p + 1)
        py = view(PQ, :, p + 1)
        copyto!(y, view(q, :, j))
        copyto!(py, view(pq, :, j))
        _bcf_orthogonalise!(y, Q, p, py, PQ)
        ny = sqrt(sum(abs2, y))
        ny < _BCF_SUBSPACE_CUTOFF && continue
        y ./= ny
        py ./= ny
        p += 1
    end
    return (;
        cols, w, hm, level, Q = Q[:, 2:p], PQ = PQ[:, 2:p], krylov = kept,
        nlevel = _bcf_subspace_level(ch),
    )
end

# The membership table B3's directions fill (trees x rows).
_bcf_subspace_table(ch::_BCFChain) = Matrix{Int32}(undef, length(ch.mu.trees), length(ch.z))

# The level of the random intercepts B3's n column moves along (design note
# specs/rfx-level-ridge-and-detection, 6.3): an all-ones column j0 (u_L =
# e_j0, a_L = 1), else the level the column span found, else `nothing`.
function _bcf_subspace_level(ch::_BCFChain)
    ch.rfx === nothing && return nothing
    j0 = ch.opts.level_column
    if j0 !== nothing
        u = zeros(size(ch.rfx.xi, 1))
        u[j0] = 1.0
        return (a = 1.0, u = u)
    end
    return ch.opts.span_level
end

#     _bcf_subspace_conditional(ch, dirs; unit, leaf_prior, level) -> (P, r, XD)
#
# The conditional N(P^{-1} r, P^{-1}) of B3's step c along the columns of
# `dirs` (design note specs/bcf-ratio-direction, 3.2), in the order e, m, n
# (with a level), Krylov:
#
#     P = (X D)' Lambda (X D) + D' Pi D,   r = (X D)' Lambda res - D' Pi zeta,
#
# (X D)_{i.} = (T_i, 1, a_L, (Phi Q)_{i.}), res_i = y*_i - mu_i - u_i -
# b_{z_i} T_i, Pi the prior precisions (2 for b0 and b1, 1/tau2_mu for the
# leaves, 1/s_j for xi_{j.}; every prior mean 0). For the tests' controls
# only: `unit` replaces T in the e column, `leaf_prior` multiplies the
# leaves' prior terms and `level` replaces the level.
function _bcf_subspace_conditional(
        ch::_BCFChain, dirs; unit = ch.unit_fit,
        leaf_prior::Float64 = 1.0, level = dirs.nlevel
    )
    mu, tau, st = ch.mu, ch.tau, ch.rfx
    n = length(ch.z)
    Q, PQ, w = dirs.Q, dirs.PQ, dirs.w
    kq = size(Q, 2)
    n_on = level !== nothing
    o = n_on ? 3 : 2
    d = o + kq
    tau2 = Float64(mu.tau2)
    b0, b1 = ch.coding[1], ch.coding[2]
    P = zeros(d, d)
    r = zeros(d)
    # The priors: b, the leaves (m and the Krylov columns), xi.
    P[1, 1] = 4.0
    r[1] = -2 * (b0 + b1)
    theta = [Float64(mu.trees[t].tree.value[l]) for (t, l) in dirs.cols]
    f = leaf_prior / tau2
    P[2, 2] = f * dirs.hm
    r[2] = -f * dirs.level
    for a in 1:kq
        qa = view(Q, :, a)
        P[2, o + a] = f * dot(w, qa)
        for c in 1:a
            P[o + c, o + a] = f * dot(view(Q, :, c), qa)
        end
        r[o + a] = -f * dot(qa, theta)
    end
    if n_on
        uL = level.u
        G = size(st.xi, 2)
        for j in eachindex(uL)
            uL[j] == 0 && continue
            al, s = st.alpha[j], st.s[j]
            P[3, 3] += G * uL[j]^2 / (al * al * s)
            r[3] -= uL[j] * sum(view(st.xi, j, :)) / (al * s)
        end
    end
    # The data.
    XD = zeros(n, d)
    v = tau.sigma2
    omega = tau.precision
    x = zeros(d)
    for i in 1:n
        x[1] = unit[i]
        x[2] = 1.0
        n_on && (x[3] = level.a)
        for a in 1:kq
            x[o + a] = PQ[i, a]
        end
        for a in 1:d
            XD[i, a] = x[a]
        end
        wl = (isempty(omega) ? 1.0 : omega[i]) / v
        res = ch.ystar[i] - ch.mu_fit[i] - ch.rfx_fit[i] - ch.tau_fit[i]
        for a in 1:d
            wa = wl * x[a]
            r[a] += wa * res
            for c in 1:a
                P[c, a] += wa * x[c]
            end
        end
    end
    for a in 1:d, c in 1:(a - 1)
        P[a, c] = P[c, a]
    end
    return (P, r, XD)
end

#     _bcf_coding_subspace!(ch; k, seed, unit, leaf_prior, level) -> c
#
# Move B3 (design note specs/bcf-ratio-direction): zeta = (b0, b1, the
# prognostic leaves, xi_{j.} of the level) -> zeta + D c, c drawn from its
# Gaussian conditional (`_bcf_subspace_conditional`; d normals from the
# treatment forest's stream), D from the held state alone
# (`_bcf_subspace_directions`). Then (3.3) coding += e; the basis b_{z_i},
# `tau_fit` = b_{z_i} T_i and `icpt_fit` = b_{z_i} tau_0; every prognostic
# leaf by its part dtheta of D c, the sampler's residual down and
# `ch.mu_fit` up by the rows' change Phi dtheta, the magnitude of the
# residual check covering it; xi_{jg} by u_{L,j} c_n / alpha_j with `rfx_fit` recomputed;
# the treatment sampler's residual y* - mu - u - b_z T. `unit_fit` is
# unchanged. A moved column with alpha_j = 0 raises `NumericalStateError`
# before anything changes, as does a P that is not positive definite or a
# step that is not finite. The keywords other than `k` are the tests'
# controls (`unit` also replaces T in the bookkeeping of `tau_fit`).
function _bcf_coding_subspace!(
        ch::_BCFChain; k::Int = _BCF_SUBSPACE_K, seed::Symbol = :unit,
        unit = ch.unit_fit, leaf_prior::Float64 = 1.0, level = :held,
        table::Matrix{Int32} = _bcf_subspace_workspace(ch)
    )
    tau, st, mu = ch.tau, ch.rfx, ch.mu
    held = _bcf_subspace_level(ch)
    lv = level === :held ? held : level
    if lv !== nothing
        for j in eachindex(lv.u)
            (lv.u[j] != 0 && st.alpha[j] == 0) && throw(
                NumericalStateError(
                    "the coding subspace move divides by the working parameter alpha[$j] of " *
                        "the random effects, which is zero"
                )
            )
        end
    end
    dirs = _bcf_subspace_directions(ch; k = k, seed = seed, table = table)
    P, r, XD = _bcf_subspace_conditional(
        ch, dirs; unit = unit, leaf_prior = leaf_prior,
        level = lv
    )
    d = length(r)
    F = cholesky(Symmetric(P); check = false)
    issuccess(F) || throw(
        NumericalStateError(
            "the coding subspace move's precision matrix (d = $d, with $(size(dirs.Q, 2)) " *
                "Krylov columns) is not positive definite"
        )
    )
    c = (F \ r) .+ (F.U \ randn(tau.rng, d))
    all(isfinite, c) || throw(
        NumericalStateError(
            "the coding subspace move's step $c is not finite"
        )
    )
    o = lv === nothing ? 2 : 3
    kq = size(dirs.Q, 2)
    # The coding.
    e = c[1]
    ch.coding[1] += e
    ch.coding[2] += e
    W = tau.basis
    intercept = !isempty(ch.tau0)
    for i in eachindex(ch.z)
        b = ch.z[i] == 1.0 ? ch.coding[2] : ch.coding[1]
        W[i, 1] = b
        ch.tau_fit[i] = b * unit[i]
        intercept && (ch.icpt_fit[i] = b * ch.tau0[1])
    end
    # The prognostic leaves and their readers. The rows' change is Phi
    # dtheta, gathered from the leaves' increments in the order of the trees
    # (one pass): (X D)_theta c is the same in exact arithmetic, but its
    # rounding is not that of the trees' sum, which the prognostic sampler's
    # residual check compares with.
    T = eltype(mu.residual)
    dtheta = zeros(length(dirs.cols))
    for j in eachindex(dtheta)
        step = dirs.w[j] * c[2]
        for a in 1:kq
            step += dirs.Q[j, a] * c[o + a]
        end
        dtheta[j] = step
    end
    for (j, (t, l)) in enumerate(dirs.cols)
        tree = mu.trees[t].tree
        tree.value[l] = T(Float64(tree.value[l]) + dtheta[j])
    end
    df = _bcf_phi!(zeros(length(ch.z)), table, dtheta)
    largest = mu.magnitude
    for i in eachindex(mu.residual)
        mu.residual[i] = T(Float64(mu.residual[i]) - df[i])
        largest = max(largest, abs(mu.residual[i]))
        ch.mu_fit[i] += df[i]
    end
    mu.magnitude = largest
    # The random intercepts' level.
    if lv !== nothing
        uL = lv.u
        for j in eachindex(uL)
            uL[j] == 0 && continue
            step = uL[j] * c[3] / st.alpha[j]
            for g in axes(st.xi, 2)
                st.xi[j, g] += step
            end
        end
        _rfx_effects!(ch.rfx_fit, st)
    end
    for i in eachindex(ch.tau_fit)
        tau.residual[i] = ch.ystar[i] - ch.mu_fit[i] - ch.rfx_fit[i] - ch.tau_fit[i]
    end
    return c
end

# The membership table of a chain that runs B3 (allocated once per chain),
# or a new one.
function _bcf_subspace_workspace(ch::_BCFChain)
    ws = get(ch.opts, :subspace_table, nothing)
    return ws === nothing ? _bcf_subspace_table(ch) : ws
end

"""
    leaf_scale(fit::BCFFit, forest::Symbol) -> Matrix{Float64}

The `nsave × nchains` draws of the leaf standard deviation of the
prognostic (`forest = :mu`) or treatment (`forest = :tau`) forest of a
[`bcf`](@ref) fit made with `sample_leaf_scale_mu` (`sample_leaf_scale_tau`),
on the transformed scale (multiply by `fit.mu_data.transform.scale` for
response units, per unit of treatment for `:tau`). For the half-Cauchy
prognostic scale (`sample_leaf_scale_mu = :half_cauchy`) these are the
draws of `|m| s / √δ`, the leaf standard deviation of `m f`; for the
half-normal treatment scale (`sample_leaf_scale_tau = :half_normal`) those
of `|b_1 - b_0| d`, the leaf standard deviation of the effect. A forest with
a fixed leaf scale raises an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 10, nburn = 10, seed = 1, sample_leaf_scale_mu = true);

julia> size(leaf_scale(fit, :mu))
(10, 1)

julia> leaf_scale(fit, :tau)
ERROR: ArgumentError: the tau forest of this fit has a fixed leaf scale (it was made without sample_leaf_scale_tau)
[...]
```
"""
function leaf_scale(fit::BCFFit, forest::Symbol)
    forest in (:mu, :tau) || throw(
        ArgumentError(
            "forest must be :mu (prognostic) or :tau (treatment), got $(repr(forest))"
        )
    )
    draws = forest === :mu ? fit.mu_leaf_variance : fit.tau_leaf_variance
    draws === nothing && throw(
        ArgumentError(
            "the $forest forest of this fit has a fixed " *
                "leaf scale (it was made without sample_leaf_scale_$forest)"
        )
    )
    return sqrt.(draws)
end

# The number of coefficients of every node of the treatment forest.
_bcf_q(fit::BCFFit) = max(fit.treatment_columns, 1)

# Coefficient `a` of the treatment effect (transformed scale per unit of
# treatment, without the intercept) of draw d at row i of `bins`.
function _bcf_tau(fit::BCFFit, d::Int, bins::AbstractMatrix, i::Int, a::Int = 1)
    q = _bcf_q(fit)
    total = 0.0
    for (tree, beta) in zip(fit.tau_trees[d], fit.tau_coefficients[d])
        total += beta[(leaf_node(tree, bins, i) - 1) * q + a]
    end
    return total
end

# The intercept of coefficient a in draw d (zero without one).
_bcf_tau0(fit::BCFFit, d::Int, a::Int = 1) = fit.tau0 === nothing ? 0.0 : fit.tau0[a, d]

function _bcf_mu(fit::BCFFit, d::Int, bins::AbstractMatrix, i::Int)
    total = 0.0
    for tree in fit.mu_trees[d]
        total += tree.value[leaf_node(tree, bins, i)]
    end
    return total
end

# The coding (b0, b1) of draw d; (0, 1) without adaptive coding.
function _bcf_coding(fit::BCFFit, d::Int)
    fit.adaptive_coding || return (0.0, 1.0)
    return (fit.b0[d], fit.b1[d])
end

# The scale of the treatment effect: the response transform's (one for
# probit, whose transform is the identity).
_bcf_scale(fit::BCFFit) = Float64(fit.mu_data.transform.scale)

# The CATE draws at the rows of `bins`: `nrows × ndraws` for one treatment,
# `nrows × q × ndraws` for a treatment matrix; the intercept included.
function _bcf_tau_draws(fit::BCFFit, bins::AbstractMatrix)
    scale = _bcf_scale(fit)
    q = _bcf_q(fit)
    total = length(fit.mu_trees)
    out = Array{Float64, 3}(undef, size(bins, 1), q, total)
    for d in 1:total
        b0, b1 = _bcf_coding(fit, d)
        for a in 1:q, i in axes(bins, 1)
            tau = _bcf_tau(fit, d, bins, i, a)
            fit.tau0 === nothing || (tau += _bcf_tau0(fit, d, a))
            out[i, a, d] = fit.adaptive_coding ? scale * ((b1 - b0) * tau) : scale * tau
        end
    end
    fit.treatment_columns == 0 && return reshape(out, size(bins, 1), total)
    return out
end

# The treatment term of draw d at row i with treatment row `t` (a vector of
# q values): sum_a t_a (tau_0a + tau_a(x)), or b_t (tau_0 + tau~(x)) with
# adaptive coding (t is then 0 or 1).
function _bcf_treatment_term(
        fit::BCFFit, d::Int, bins::AbstractMatrix, i::Int,
        t::AbstractVector{Float64}
    )
    if fit.adaptive_coding
        tau = _bcf_tau(fit, d, bins, i)
        fit.tau0 === nothing || (tau += _bcf_tau0(fit, d))
        b0, b1 = _bcf_coding(fit, d)
        return (t[1] == 1.0 ? b1 : b0) * tau
    end
    total = 0.0
    for a in eachindex(t)
        tau = _bcf_tau(fit, d, bins, i, a)
        fit.tau0 === nothing || (tau += _bcf_tau0(fit, d, a))
        total += tau * t[a]
    end
    return total
end

"""
    cate(fit::BCFFit, X; propensity = nothing) -> Array{Float64}
    cate(fit::BCFFit) -> Array{Float64}

Draws of the conditional average treatment effect `tau(x)` (with the
treatment intercept, `tau_0 + tau(x)`, when the fit has one) at the rows of
`X` (the training rows when `X` is omitted), in units of the response per
unit of treatment (on the latent scale for a probit fit), one column per draw
(`nsave * nchains` columns, chain by chain): an `nrows × ndraws` matrix, or
for a fit with a treatment matrix of `q` columns an `nrows × q × ndraws`
array. Random effects are not part of it. `X` holds the treatment forest's
covariates: the columns of `x_moderate` for a fit made with one, else those
of `X`. `propensity` must be given if and only if the treatment forest uses
it (`include_pi = :moderate` or `:both`).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 10, nburn = 10, seed = 2);

julia> size(cate(fit, X[1:4, :])), size(cate(fit))
((4, 10), (50, 10))

julia> both = bcf(X, z, vec(X) .+ 2 .* z; propensity = fill(0.5, 50), include_pi = :both,
           ntrees_mu = 5, ntrees_tau = 3, nsave = 10, nburn = 10, seed = 2);

julia> size(cate(both, X[1:4, :]; propensity = fill(0.5, 4)))
(4, 10)

julia> Z2 = hcat(z, repeat([0.0, 0.0, 1.0, 1.0], 13)[1:50]);

julia> two = bcf(X, Z2, vec(X) .+ 2 .* Z2[:, 1] .- Z2[:, 2]; propensity = nothing,
           ntrees_mu = 5, ntrees_tau = 3, nsave = 10, nburn = 10, seed = 2);

julia> size(cate(two, X[1:4, :]))
(4, 2, 10)
```
"""
function cate(fit::BCFFit, X::AbstractMatrix; propensity = nothing)
    _bcf_check_propensity(
        fit.propensity_in_tau, propensity,
        "the treatment forest of this fit"
    )
    Xtau = fit.propensity_in_tau ?
        hcat(Matrix{Float64}(X), _bcf_vector("propensity", propensity, size(X, 1))) : X
    return _bcf_tau_draws(fit, bin_predictors(fit.tau_data, Xtau))
end
cate(fit::BCFFit) = _bcf_tau_draws(fit, fit.tau_data.bins)

# A propensity must be given exactly when `needed` (the forest, or forests,
# named by `what` use it).
function _bcf_check_propensity(needed::Bool, propensity, what::AbstractString)
    needed == (propensity !== nothing) || throw(
        ArgumentError(
            needed ?
                "$what uses the propensity: supply propensity" :
                "$what uses no propensity: pass propensity = nothing"
        )
    )
    return nothing
end

"""
    ate(fit::BCFFit; rows = :) -> Vector{Float64} or Matrix{Float64}

Draws of the average treatment effect over the training rows `rows` (all by
default): for every kept draw, the mean of [`cate`](@ref) over those rows (the
sample average treatment effect). Pass, for example, the indices of the
treated rows for the effect on the treated. For a fit with a treatment
matrix of `q` columns the result is an `ndraws × q` matrix, one column per
treatment.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 10, nburn = 10, seed = 3);

julia> length(ate(fit)), length(ate(fit; rows = findall(==(1), z)))
(10, 10)
```
"""
function ate(fit::BCFFit; rows = Colon())
    values = cate(fit)
    if fit.treatment_columns == 0
        draws = values[rows, :]
        size(draws, 1) >= 1 || throw(ArgumentError("rows selects no training row"))
        return vec(sum(draws; dims = 1)) ./ size(draws, 1)
    end
    draws = values[rows, :, :]
    size(draws, 1) >= 1 || throw(ArgumentError("rows selects no training row"))
    return permutedims(dropdims(sum(draws; dims = 1); dims = 1) ./ size(draws, 1), (2, 1))
end

# The treatment of `rows` as an n x q matrix: a vector for a one-treatment
# fit (binary when the fit needs it), a matrix of the fit's q columns
# otherwise.
function _bcf_treatment_rows(fit::BCFFit, Z, n::Int)
    if fit.treatment_columns == 0
        Z isa AbstractVector || throw(
            ArgumentError(
                "this fit has one treatment: Z must be a vector, got $(typeof(Z))"
            )
        )
        z = _bcf_treatment(Z, n)
        if fit.adaptive_coding || fit.arm_variances || fit.variance_tau_trees !== nothing
            bad = findfirst(t -> !(t == 0.0 || t == 1.0), z)
            bad === nothing || throw(
                ArgumentError(
                    "this fit has a binary treatment " *
                        "(adaptive coding, variances by arm or a treated variance forest): Z must " *
                        "be 0 or 1, got Z[$bad] = $(z[bad])"
                )
            )
        end
        return reshape(z, n, 1)
    end
    q = fit.treatment_columns
    (Z isa AbstractMatrix && size(Z, 2) == q) || throw(
        ArgumentError(
            "this fit has a treatment matrix of $q columns: Z must be a matrix with $q columns, " *
                "got $(Z isa AbstractMatrix ? "$(size(Z, 2)) columns" : typeof(Z))"
        )
    )
    return _bcf_treatment_input(Z, n)[1]
end

# The random effects of rows: (group numbers, basis), or nothing for a fit
# without them.
function _bcf_rfx_rows(fit::BCFFit, groups, rfx_basis, n::Int)
    if fit.rfx_effects === nothing
        (groups === nothing && rfx_basis === nothing) || throw(
            ArgumentError(
                "this fit has no random effects: pass groups = nothing and rfx_basis = nothing"
            )
        )
        return nothing
    end
    groups === nothing && throw(
        ArgumentError(
            "this fit has random effects: supply groups (one training label per row)"
        )
    )
    (groups isa AbstractVector && length(groups) == n) || throw(
        ArgumentError(
            "groups must be a vector with one label per row ($n)"
        )
    )
    group = _rfx_group_numbers(groups, fit.rfx_labels)
    W = _rfx_basis_matrix(rfx_basis, n)
    size(W, 2) == size(fit.rfx_basis, 2) || throw(
        ArgumentError(
            "rfx_basis must have $(size(fit.rfx_basis, 2)) columns, as in the fit, got " *
                "$(size(W, 2))"
        )
    )
    return (group, W)
end

# The random effect (response units; latent for probit) of draw d at row i.
function _bcf_rfx(fit::BCFFit, rfx, d::Int, i::Int)
    rfx === nothing && return 0.0
    group, W = rfx
    total = 0.0
    for a in axes(W, 2)
        total += W[i, a] * fit.rfx_effects[a, group[i], d]
    end
    return total
end

"""
    predict(fit::BCFFit, X, Z; propensity, x_moderate = nothing, groups = nothing,
            rfx_basis = nothing, draws = false)

The posterior mean of `mu(x, pi) + tau(x) z` (with the treatment intercept
and random effects when the fit has them) at the rows of `X` with treatment
`Z`, in the units of the response, or for a probit fit of the probability
`Φ(o + mu + tau z)`; with `draws = true` its draws, of size
`(nsave, nchains, nrows)`. `Z` is a vector, or a matrix with the fit's
columns for a fit with a treatment matrix. `propensity` must be given if and
only if the fit used one, `x_moderate` (the treatment forest's covariates of
the same rows) if and only if the fit was made with one, and `groups` (with
`rfx_basis` when the fit has its own basis) if and only if it has random
effects. With `Z` all zero this is `E[Y | z = 0, x]`, bcf's `mu`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = fill(0.5, 50), ntrees_mu = 5,
           ntrees_tau = 3, nsave = 10, nburn = 10, seed = 4);

julia> length(predict(fit, X[1:3, :], [0.0, 1.0, 1.0]; propensity = fill(0.5, 3)))
3
```
"""
function predict(
        fit::BCFFit, X::AbstractMatrix, Z::AbstractVecOrMat; propensity,
        x_moderate = nothing, groups = nothing, rfx_basis = nothing, draws::Bool = false
    )
    rows = _bcf_rows(fit, X, Z, propensity, x_moderate, groups, rfx_basis)
    draws && return _bcf_mean_draws(fit, rows...)
    return _bcf_mean(fit, rows...)
end

function _bcf_rows(
        fit::BCFFit, X::AbstractMatrix, Z, propensity, x_moderate,
        groups = nothing, rfx_basis = nothing
    )
    n = size(X, 1)
    T = _bcf_treatment_rows(fit, Z, n)
    rfx = _bcf_rfx_rows(fit, groups, rfx_basis, n)
    return (_bcf_forest_bins(fit, X, propensity, x_moderate)..., T, rfx)
end

# The bins of rows of `X` on the cutpoints of the prognostic and of the
# treatment forest, after checking `propensity` and `x_moderate`.
function _bcf_forest_bins(fit::BCFFit, X::AbstractMatrix, propensity, x_moderate)
    n = size(X, 1)
    _bcf_check_propensity(
        fit.with_propensity || fit.propensity_in_tau, propensity,
        "this fit"
    )
    if fit.separate_moderate
        x_moderate === nothing && throw(
            ArgumentError(
                "this fit was made with x_moderate: supply x_moderate for these rows"
            )
        )
        _bcf_moderate(x_moderate, n)
    else
        x_moderate === nothing || throw(
            ArgumentError(
                "this fit was made without x_moderate (X is the covariates of both forests): " *
                    "pass x_moderate = nothing"
            )
        )
    end
    pihat = propensity === nothing ? nothing : _bcf_vector("propensity", propensity, n)
    Xm = fit.separate_moderate ? x_moderate : X
    Xmu = fit.with_propensity ? hcat(Matrix{Float64}(X), pihat) : X
    Xtau = fit.propensity_in_tau ? hcat(Matrix{Float64}(Xm), pihat) : Xm
    return (bin_predictors(fit.mu_data, Xmu), bin_predictors(fit.tau_data, Xtau))
end

# The training rows, as `_bcf_rows` gives them.
function _bcf_training_rows(fit::BCFFit)
    n = size(fit.mu_data.bins, 1)
    T = reshape(fit.treatment, n, _bcf_q(fit))
    rfx = fit.rfx_effects === nothing ? nothing : (fit.rfx_groups, fit.rfx_basis)
    return (fit.mu_data.bins, fit.tau_data.bins, T, rfx)
end

# The mean of draw d at row i: c + s(mu + treatment term) + u (Gaussian), or
# Phi(o + mu + treatment term + u) (probit).
_bcf_draw_mean(fit::BCFFit, d::Int, mu_bins, tau_bins, T, rfx, i::Int) =
    _bcf_point_mean(fit, d, mu_bins, tau_bins, view(T, i, :), rfx, i)

# The same with the treatment of row i given as `t`.
function _bcf_point_mean(
        fit::BCFFit, d::Int, mu_bins, tau_bins, t::AbstractVector{Float64},
        rfx, i::Int
    )
    f = _bcf_mu(fit, d, mu_bins, i) + _bcf_treatment_term(fit, d, tau_bins, i, t)
    u = _bcf_rfx(fit, rfx, d, i)
    fit.outcome === :probit && return _normal_cdf(fit.latent_offset + f + u)
    value = mean_to_original(fit.mu_data.transform, f)
    rfx === nothing && return value
    return value + u
end

function _bcf_mean(fit::BCFFit, mu_bins, tau_bins, T, rfx)
    total = length(fit.mu_trees)
    out = zeros(size(T, 1))
    for d in 1:total, i in axes(T, 1)
        out[i] += _bcf_draw_mean(fit, d, mu_bins, tau_bins, T, rfx, i) / total
    end
    return out
end

function _bcf_mean_draws(fit::BCFFit, mu_bins, tau_bins, T, rfx)
    out = Array{Float64, 3}(undef, fit.nsave, fit.nchains, size(T, 1))
    for i in axes(T, 1), c in 1:fit.nchains, d in 1:fit.nsave
        k = (c - 1) * fit.nsave + d
        out[d, c, i] = _bcf_draw_mean(fit, k, mu_bins, tau_bins, T, rfx, i)
    end
    return out
end

"""
    fitted(fit::BCFFit) -> Vector{Float64}

The posterior mean of `mu(x, pi) + tau(x) z` (with the treatment intercept
and random effects when the fit has them) at the training rows, in the units
of the response, or the probability of `y = 1` for a probit fit.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 10, nburn = 10, seed = 5);

julia> length(fitted(fit))
50
```
"""
fitted(fit::BCFFit) = _bcf_mean(fit, _bcf_training_rows(fit)...)

"""
    sigma(fit::BCFFit) -> Matrix{Float64}

The draws of the noise standard deviation, in the units of the response, as
an `nsave × nchains` matrix. For a fit with `arm_variances = true` these are
the control arm's; the treated arm's are `fit.sigma1`. With a variance
forest it is the base scale `σ` of `σ² exp(g(x))` (see
[`conditional_variance`](@ref conditional_variance(::BCFFit, ::AbstractMatrix))).
A probit fit, whose latent variance is one, raises an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 10, nburn = 10, seed = 6);

julia> size(sigma(fit))
(10, 1)
```
"""
function sigma(fit::BCFFit)
    fit.outcome === :probit && throw(
        ArgumentError(
            "a probit fit has no noise standard deviation (its latent variance is one)"
        )
    )
    return copy(fit.sigma)
end

"""
    conditional_variance(fit::BCFFit, X; propensity) -> Matrix{Float64}

The draws of the noise variance `σ² exp(g(x))` of a [`bcf`](@ref) fit with a
variance forest (`ntrees_variance > 0`) at the rows of `X` (the prognostic
forest's covariates; `propensity` as for `predict`), in squared units of
the response, one column per draw (`nsave * nchains` columns, chain by
chain). For a fit with observation weights it is the variance of an
observation of weight one. A fit without a variance forest raises an
`ArgumentError`, and so does a fit with a treated variance forest
(`ntrees_variance_tau > 0`), whose variance depends on the treatment: use
[`conditional_variance(fit, X, Z; propensity, x_moderate)`](@ref
conditional_variance(::BCFFit, ::AbstractMatrix, ::AbstractVector)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z .+ vec(X) .* cos.(1:50); propensity = nothing,
           ntrees_mu = 5, ntrees_tau = 3, ntrees_variance = 3, nsave = 10, nburn = 10,
           seed = 6);

julia> v = conditional_variance(fit, X[1:4, :]; propensity = nothing);

julia> size(v), all(>(0), v)
((4, 10), true)
```
"""
function conditional_variance(fit::BCFFit, X::AbstractMatrix; propensity)
    fit.variance_trees === nothing && throw(
        ArgumentError(
            "this fit has no variance forest (it was made with ntrees_variance = 0)"
        )
    )
    fit.variance_tau_trees === nothing || throw(
        ArgumentError(
            "this fit has a treated variance forest (ntrees_variance_tau > 0), so the variance " *
                "depends on the treatment: call conditional_variance(fit, X, Z; propensity, " *
                "x_moderate)"
        )
    )
    _bcf_check_propensity(fit.with_propensity, propensity, "the prognostic forest of this fit")
    Xmu = fit.with_propensity ?
        hcat(Matrix{Float64}(X), _bcf_vector("propensity", propensity, size(X, 1))) : X
    return _bcf_variance_draws(fit, bin_predictors(fit.mu_data, Xmu))
end

"""
    conditional_variance(fit::BCFFit, X, Z; propensity, x_moderate = nothing)
        -> Matrix{Float64}

The draws of the noise variance `σ² exp(g(x) + z h(v))` of a [`bcf`](@ref)
fit with a variance forest at the rows of `X` with treatment `Z` (a 0/1
vector for a fit with a treated variance forest, `ntrees_variance_tau > 0`;
`propensity` and `x_moderate` as for `predict`; `h` is evaluated on the
treatment forest's covariates of the treated rows), in squared units of the
response, one column per draw (`nsave * nchains` columns, chain by chain).
For a fit without a treated variance forest the variance does not depend on
`Z` and this equals `conditional_variance(fit, X; propensity)`. For a fit
with observation weights it is the variance of an observation of weight
one. A fit without a variance forest raises an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> y = vec(X) .+ 2 .* z .+ (0.1 .+ 0.4 .* z) .* cos.(1:50);   # noisier when treated

julia> fit = bcf(X, z, y; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           ntrees_variance = 2, ntrees_variance_tau = 2, nsave = 10, nburn = 10, seed = 6);

julia> v = conditional_variance(fit, X[1:2, :], [0.0, 1.0]; propensity = nothing);

julia> size(v), all(>(0), v), length(fit.variance_tau_trees[1])
((2, 10), true, 2)
```
"""
function conditional_variance(
        fit::BCFFit, X::AbstractMatrix, Z::AbstractVector; propensity,
        x_moderate = nothing
    )
    fit.variance_trees === nothing && throw(
        ArgumentError(
            "this fit has no variance forest (it was made with ntrees_variance = 0)"
        )
    )
    fit.treatment_columns == 0 || throw(
        ArgumentError(
            "this fit has a treatment matrix; its variance does not depend on the treatment: " *
                "call conditional_variance(fit, X; propensity)"
        )
    )
    T = _bcf_treatment_rows(fit, Z, size(X, 1))
    mu_bins, tau_bins = _bcf_forest_bins(fit, X, propensity, x_moderate)
    return _bcf_variance_draws(fit, mu_bins, tau_bins, T)
end

# sigma^2 exp(g(x)) at the rows of the prognostic bins, `nrows × ndraws`;
# with a treated variance forest, sigma^2 exp(g(x) + z h(v)) for the
# treatments `T` (n x 1; `nothing`: every row under control) and the rows'
# bins `tau_bins` of the treatment forest.
function _bcf_variance_draws(
        fit::BCFFit, bins::AbstractMatrix, tau_bins = nothing,
        T = nothing
    )
    sig = vec(fit.sigma)
    treated = fit.variance_tau_trees
    out = Matrix{Float64}(undef, size(bins, 1), length(fit.mu_trees))
    for d in eachindex(fit.mu_trees), i in axes(bins, 1)
        g = _hetero_sum(fit.variance_trees[d], bins, i)
        if treated !== nothing && T !== nothing && T[i, 1] == 1.0
            g += _hetero_sum(treated[d], tau_bins, i)
        end
        out[i, d] = sig[d]^2 * exp(g)
    end
    return out
end

"""
    random_effects(fit::BCFFit) -> Array{Float64,3}

The draws of the random effects `b_g` of a [`bcf`](@ref) fit made with
`groups`, `k × G × ndraws` (basis coefficient, group in the order of the
sorted labels `fit.rfx_labels`, draw), in the units of the response (latent
units for a probit fit). A fit without random effects raises an
`ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> g = repeat(["a", "b", "c", "d", "e"], 10);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z .+ (g .== "a"); propensity = nothing, groups = g,
           ntrees_mu = 5, ntrees_tau = 3, nsave = 10, nburn = 10, seed = 6);

julia> size(random_effects(fit)), fit.rfx_labels[1]
((1, 5, 10), "a")
```
"""
function random_effects(fit::BCFFit)
    fit.rfx_effects === nothing && throw(
        ArgumentError(
            "this fit has no random effects (it was made without groups)"
        )
    )
    return copy(fit.rfx_effects)
end

"""
    credible_interval(fit::BCFFit, X, Z; propensity, x_moderate = nothing,
                      groups = nothing, rfx_basis = nothing,
                      level = 0.95) -> (; lower, upper)

The equal-tailed `level` credible interval of `mu(x, pi) + tau(x) z` (a
probability for a probit fit) at the rows of `X` with treatment `Z`, from
the draws pooled over chains (`propensity`, `x_moderate`, `groups` and
`rfx_basis` as for `predict`). For an interval of the treatment effect
itself, take quantiles of [`cate`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 20, nburn = 10, seed = 6);

julia> ci = credible_interval(fit, X[1:2, :], [0.0, 1.0]; propensity = nothing);

julia> all(ci.lower .<= ci.upper)
true
```
"""
credible_interval(
    fit::BCFFit, X::AbstractMatrix, Z::AbstractVecOrMat; propensity,
    x_moderate = nothing, groups = nothing, rfx_basis = nothing, level = 0.95
) =
    _draws_interval(
    _bcf_mean_draws(
        fit,
        _bcf_rows(fit, X, Z, propensity, x_moderate, groups, rfx_basis)...
    ), level
)

"""
    posterior_predictive(fit::BCFFit, X, Z; propensity, x_moderate = nothing,
                         groups = nothing, rfx_basis = nothing,
                         rng = Random.default_rng())

Draws of new outcomes at the rows of `X` with treatment `Z`, of size
`(nsave, nchains, nrows)`: each draw of `mu(x, pi) + tau(x) z` plus a normal
error with that draw's noise standard deviation (an observation of weight
one; the row's arm with `arm_variances`, times `exp(g(x)/2)` with a variance
forest), or for a probit fit a 0/1 label drawn with that draw's probability,
the variates from `rng` in the storage order of the result (`propensity`,
`x_moderate`, `groups` and `rfx_basis` as for `predict`).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 20, nburn = 10, seed = 6);

julia> size(posterior_predictive(fit, X[1:2, :], [0.0, 1.0]; propensity = nothing,
           rng = Xoshiro(1)))
(20, 1, 2)
```
"""
function posterior_predictive(
        fit::BCFFit, X::AbstractMatrix, Z::AbstractVecOrMat; propensity,
        x_moderate = nothing, groups = nothing, rfx_basis = nothing,
        rng::AbstractRNG = default_rng()
    )
    rows = _bcf_rows(fit, X, Z, propensity, x_moderate, groups, rfx_basis)
    draws = _bcf_mean_draws(fit, rows...)
    if fit.outcome === :probit
        for i in axes(draws, 3), c in axes(draws, 2), d in axes(draws, 1)
            draws[d, c, i] = rand(rng) < draws[d, c, i] ? 1.0 : 0.0
        end
        return draws
    end
    (fit.arm_variances || fit.variance_trees !== nothing) ||
        return _add_gaussian_noise!(draws, fit.sigma, rng)
    # One noise scale per arm (backlog gap 22), or sigma exp(g(x)/2) with a
    # variance forest (gap 3): each row's.
    T = rows[3]
    variance = fit.variance_trees === nothing ? nothing :
        _bcf_variance_draws(fit, rows[1], rows[2], T)
    sd = Array{Float64, 3}(undef, size(draws))
    for i in axes(T, 1), c in 1:fit.nchains, d in 1:fit.nsave
        sd[d, c, i] = if variance !== nothing
            sqrt(variance[i, (c - 1) * fit.nsave + d])
        else
            T[i, 1] == 1.0 ? fit.sigma1[d, c] : fit.sigma[d, c]
        end
    end
    return _add_gaussian_noise!(draws, sd, rng)
end

"""
    predictive_interval(fit::BCFFit, X, Z; propensity, x_moderate = nothing,
                        groups = nothing, rfx_basis = nothing, level = 0.95,
                        rng = Random.default_rng()) -> (; lower, upper)

The equal-tailed `level` interval of the posterior predictive draws at each
row (`propensity`, `x_moderate`, `groups` and `rfx_basis` as for `predict`).
A probit fit, whose predictive draws are 0/1 labels, raises an
`ArgumentError`: use `posterior_predictive` or `credible_interval`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 20, nburn = 10, seed = 6);

julia> band = predictive_interval(fit, X[1:2, :], [0.0, 1.0]; propensity = nothing,
           rng = Xoshiro(1));

julia> all(band.lower .< band.upper)
true
```
"""
function predictive_interval(
        fit::BCFFit, X::AbstractMatrix, Z::AbstractVecOrMat; propensity,
        x_moderate = nothing, groups = nothing, rfx_basis = nothing, level = 0.95,
        rng::AbstractRNG = default_rng()
    )
    fit.outcome === :probit && throw(
        ArgumentError(
            "the predictive draws of a probit fit are 0/1 labels; use posterior_predictive, or " *
                "credible_interval for the probability"
        )
    )
    return _draws_interval(
        posterior_predictive(
            fit, X, Z; propensity = propensity,
            x_moderate = x_moderate, groups = groups, rfx_basis = rfx_basis, rng = rng
        ), level
    )
end

"""
    potential_outcomes(fit::BCFFit; rho, rng = Random.default_rng())
        -> (; y0, y1, ite)

Draws of both potential outcomes `Y_i(0)` and `Y_i(1)` of every training row
of a [`bcf`](@ref) fit with a binary treatment, and of the individual
treatment effects `Y_i(1) - Y_i(0)`, each an `nrows × ndraws` matrix (one
column per draw, chain by chain), under the **assumption** that the errors of
the two potential outcomes of a row have correlation `rho` (in `[-1, 1]`).

The model gives each arm's outcome a normal distribution with mean
`m_a(x_i) = mu(x_i) + tau term of arm a (+ random effect)` and standard
deviation `s_a(x_i)`, but says nothing about how the two errors of one unit
are related: the data never show both outcomes of a unit, so `rho` is not
identified and does not change the posterior of the model's parameters. For
a posterior draw of the parameters, the outcome of the observed arm is the
observed `y_i`, and the other is drawn from its conditional normal given it
(Imbens and Rubin 2015, chapter 8):

    Y_i(1 - z_i) | y_i ~ N(m' + rho s'/s (y_i - m), s'^2 (1 - rho^2)),

with `(m, s)` the observed arm's mean and standard deviation and `(m', s')`
the other arm's. Means of `ite` over rows give draws of the sample average
treatment effect; its posterior spread depends on `rho`, and `rho = 0`
(conditional independence) is a choice, not a default of nature. Report
results for several values of `rho`.

Supported: a Gaussian fit of one 0/1 treatment (adaptive coding, variances
by arm, weights, a treatment intercept, a variance forest and random effects
with the default intercept basis are taken into account). A probit fit, a
continuous treatment, a treatment matrix and random effects with a custom
basis (which may depend on the treatment) raise an error. The normal draws
come from `rng`, row by row within each draw.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> y = vec(X) .+ 2 .* z .+ 0.1 .* cos.(1:50);

julia> fit = bcf(X, z, y; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3, nsave = 10,
           nburn = 10, seed = 6);

julia> po = potential_outcomes(fit; rho = 0.5, rng = Xoshiro(1));

julia> size(po.ite), po.y1[2, 1] ≈ y[2], po.y0[1, 1] ≈ y[1]   # the observed arms
((50, 10), true, true)
```
"""
function potential_outcomes(fit::BCFFit; rho, rng::AbstractRNG = default_rng())
    (rho isa Real && isfinite(rho) && -1 <= rho <= 1) || throw(
        ArgumentError(
            "rho must be a number in [-1, 1], got $(repr(rho))"
        )
    )
    fit.outcome === :probit && throw(
        NotImplementedError(
            "potential_outcomes",
            "a probit fit", "a Gaussian fit"
        )
    )
    fit.treatment_columns == 0 || throw(
        NotImplementedError(
            "potential_outcomes",
            "a fit with a treatment matrix of $(fit.treatment_columns) columns",
            "one binary treatment"
        )
    )
    z = fit.treatment
    bad = findfirst(t -> !(t == 0.0 || t == 1.0), z)
    bad === nothing || throw(
        ArgumentError(
            "potential_outcomes needs a binary (0/1) " *
                "treatment, got Z[$bad] = $(z[bad])"
        )
    )
    if fit.rfx_basis !== nothing && !all(==(1.0), fit.rfx_basis)
        throw(
            NotImplementedError(
                "potential_outcomes",
                "a fit with random effects on a custom basis (its rows may depend on the " *
                    "treatment)", "random effects with the default intercept basis"
            )
        )
    end
    mu_bins, tau_bins, _, rfx = _bcf_training_rows(fit)
    n = length(z)
    yobs = _bcf_observed_response(fit)
    precision = _bcf_row_precisions(fit, n)
    variance = fit.variance_trees === nothing ? nothing : _bcf_variance_draws(fit, mu_bins)
    # With a treated variance forest the treated arm's variance differs.
    variance1 = fit.variance_tau_trees === nothing ? variance :
        _bcf_variance_draws(fit, mu_bins, tau_bins, ones(n, 1))
    total = length(fit.mu_trees)
    y0 = Matrix{Float64}(undef, n, total)
    y1 = Matrix{Float64}(undef, n, total)
    t0, t1 = [0.0], [1.0]
    r = Float64(rho)
    for d in 1:total, i in 1:n
        m0 = _bcf_point_mean(fit, d, mu_bins, tau_bins, t0, rfx, i)
        m1 = _bcf_point_mean(fit, d, mu_bins, tau_bins, t1, rfx, i)
        s0, s1 = _bcf_arm_sds(fit, d, i, precision, variance, variance1)
        if z[i] == 1.0
            y1[i, d] = yobs[i]
            y0[i, d] = m0 + r * s0 / s1 * (yobs[i] - m1) + s0 * sqrt(1 - r * r) * randn(rng)
        else
            y0[i, d] = yobs[i]
            y1[i, d] = m1 + r * s1 / s0 * (yobs[i] - m0) + s1 * sqrt(1 - r * r) * randn(rng)
        end
    end
    return (y0 = y0, y1 = y1, ite = y1 .- y0)
end

# The training response in its original units.
function _bcf_observed_response(fit::BCFFit)
    t = fit.mu_data.transform
    return [mean_to_original(t, Float64(v)) for v in fit.mu_data.y]
end

# The precision of each training row's noise: the supplied weights in the
# precision convention (ones without weights).
function _bcf_row_precisions(fit::BCFFit, n::Int)
    isempty(fit.weights) && return ones(n)
    return _precision_weights!(Float64[], fit.weights, fit.weight_convention)
end

# The noise standard deviations of the two arms of training row i in draw d
# (`variance1`, the treated arm's variances, is `variance` without a treated
# variance forest).
function _bcf_arm_sds(
        fit::BCFFit, d::Int, i::Int, precision::Vector{Float64}, variance,
        variance1 = variance
    )
    w = precision[i]
    if variance !== nothing
        return (sqrt(variance[i, d] / w), sqrt(variance1[i, d] / w))
    end
    s0 = fit.sigma[d] / sqrt(w)
    s1 = fit.arm_variances ? fit.sigma1[d] / sqrt(w) : s0
    return (s0, s1)
end
