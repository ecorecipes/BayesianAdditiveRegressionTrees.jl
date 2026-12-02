# Third-party notices

This file reproduces the licence notices of third-party code that has been
**ported into** this package, as rule 4 of the project's clean-room policy
requires. It does not list dependencies installed by the package manager,
which carry their own licences, and it does not list engines that are only
run as black-box oracles in tests. Provenance records are kept with the maintainer's design notes,
outside the repository, and are named here by their identifier.

## Register

| Upstream project | Version or commit | Licence | Files in this repository | Provenance record |
| :---- | :---- | :---- | :---- | :---- |
| StochTree | tag `v0.4.5`, commit `1c289728d3410b6c97f2991a9c8e3a4b6ae3325b` | MIT | `src/compat/stochtree/profile.jl`, `transforms.jl`, `kernels.jl`, `moves.jl`, `sampler.jl`, `gfr.jl`, `gfr_sweep.jl`, `leaf_models.jl`, `random_effects.jl`, `variance_forest.jl`, `bcf.jl`, `cloglog.jl`; `src/stochtree_import.jl`; `src/bcf_stochtree_defaults.jl` | `provenance/stochtree-gaussian-mcmc-port`, `provenance/stochtree-gfr-port`, `provenance/stochtree-leaf-regression-port`, `provenance/stochtree-random-effects-port`, `provenance/stochtree-variance-forest-port`, `provenance/stochtree-bcf-port`, `provenance/stochtree-cloglog-port`, `provenance/stochtree-json-import`, `provenance/bcf-completion-stochtree-defaults` |
| NumPy (credited by StochTree) | licence file at `main`, commit `0b31b9b33b276e5d4886729532c51e3785f06bdd` (fetched 2026-11-28) | BSD-3-Clause | `src/compat/stochtree/transforms.jl` (indirectly; see below) | `provenance/stochtree-gaussian-mcmc-port` |
| Boost.Random (credited by StochTree) | licence file of `boostorg/boost` at `master`, commit `1be7c27e1ab4ad49f512d634bf4d6c003bf0561b` (fetched 2026-11-28) | BSL-1.0 | `src/compat/stochtree/transforms.jl` (indirectly; see below) | `provenance/stochtree-gaussian-mcmc-port` |
| bartz | release 0.14.0, PyPI sdist `bartz-0.14.0.tar.gz`, SHA-256 `6739c7db0e73407ab978bea747025a2929d6c04cd872ffbbe80241a16741bae4` | MIT | `src/fixeddepth.jl`, `src/fixeddepth_mv.jl`, `src/fixeddepth_split.jl`, `ext/BayesianAdditiveRegressionTreesKernelAbstractionsExt.jl`, `ext/BayesianAdditiveRegressionTreesKernelAbstractionsExt/multivariate.jl` | `provenance/fixed-depth-heap-sampler`, `provenance/fixed-depth-multivariate`, `provenance/fixed-depth-split-priors`, `provenance/fixed-depth-sharded-rows`, `provenance/fixed-depth-multivariate-device` |
| BART.jl (Butcher) | commit `6aaaf428e0d3c7fc45ec206c6df2f5a387c8b14c` (2020-06-16, `Project.toml` version 0.1.0) | MIT | `src/tree_deviance.jl` | `provenance/tree-deviance` |

## StochTree

- Source: https://github.com/StochasticTree/stochtree
- Version or commit: tag `v0.4.5`, commit `1c289728d3410b6c97f2991a9c8e3a4b6ae3325b`
- Licence: MIT
- Files in this repository: `src/compat/stochtree/profile.jl`,
  `src/compat/stochtree/transforms.jl`, `src/compat/stochtree/kernels.jl`,
  `src/compat/stochtree/moves.jl`, `src/compat/stochtree/sampler.jl`, and,
  since milestone M7, `src/compat/stochtree/gfr.jl` and
  `src/compat/stochtree/gfr_sweep.jl` (the grow-from-root sampler; the
  presorted index structure in `gfr.jl` is written independently), and
  `src/compat/stochtree/leaf_models.jl` (leaf regression on a basis, M7
  part 2), `src/compat/stochtree/random_effects.jl` (additive random
  effects, M7 part 3), `src/compat/stochtree/variance_forest.jl` (the
  learned variance forest, M7 part 3), `src/compat/stochtree/bcf.jl`
  (Bayesian causal forests, M7 part 4) and `src/compat/stochtree/cloglog.jl`
  (complementary log-log outcomes, M7 part 4), `src/stochtree_import.jl`
  (reading StochTree's saved-model JSON and its prediction rules, backlog
  gap 30), and `src/bcf_stochtree_defaults.jl` (two default calibrations of
  `bcf()`: the probit treatment forest's leaf variance from `delta_max` and
  the prior variance of the treatment intercept, backlog gap 3). The other
  files under `src/compat/` contain no ported code.
- Provenance records: `provenance/stochtree-gaussian-mcmc-port`,
  `provenance/stochtree-gfr-port`,
  `provenance/stochtree-leaf-regression-port`,
  `provenance/stochtree-random-effects-port`,
  `provenance/stochtree-variance-forest-port`,
  `provenance/stochtree-bcf-port`,
  `provenance/stochtree-cloglog-port`,
  `provenance/stochtree-json-import`,
  `provenance/bcf-completion-stochtree-defaults`

Only StochTree's own code was translated. Nothing was taken from the headers
its dependency notice (`CPP_DEPS_LICENSE.md`) attributes to Apache-2.0
projects, nor from its vendored dependencies. The upstream file
`include/stochtree/distributions.h` credits NumPy and Boost.Random in its
comments for algorithms it implements; their notices are reproduced below
as a precaution (decision D16 of the project's open decisions).

`test/reference/stochtree/instrumentation.patch` and
`test/reference/stochtree/instrumentation-gfr.patch` are patches to
StochTree's source used to build reference copies of the engine for tests.
Their context lines are StochTree's, under the same notice; they are not
part of the package. `test/reference/stochtree/m7/leaf-kernels.cpp`, a test
harness, contains four expressions copied from StochTree's
`src/leaf_model.cpp` and `include/stochtree/normal_sampler.h`, under the same
notice; it is compiled at test-generation time against the Eigen headers
unpacked from StochTree's CRAN archive (MPL-2.0), which are not copied into
this repository. `leaf_models.jl` reproduces the order of Eigen's
floating-point operations for 2 x 2 matrices, established by reading its
headers for behaviour and by comparison with that harness; no Eigen code is
translated. `test/reference/stochtree/m7/rfx-kernels.cpp`, likewise a test
harness, contains expressions copied from StochTree's
`src/random_effects.cpp`, `include/stochtree/random_effects.h` and
`include/stochtree/normal_sampler.h` under the same notice, compiled the same
way; `random_effects.jl` reproduces the order of Eigen's operations on the
random-effects model's matrices, established the same way.

```text
MIT License

Copyright (c) 2023-2025 stochtree authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## NumPy (credited by StochTree's `distributions.h`)

- Source: https://github.com/numpy/numpy
- Version or commit: the licence file `LICENSE.txt` at branch `main`,
  commit `0b31b9b33b276e5d4886729532c51e3785f06bdd`, fetched on
  2026-11-28. No NumPy source was read or copied for this package.
- Licence: BSD-3-Clause
- What it covers: StochTree's `include/stochtree/distributions.h`, which
  `src/compat/stochtree/transforms.jl` translates, says in its comments that
  its 53-bit uniform draw follows NumPy's `mt19937.h`
  (`numpy/random/src/mt19937/mt19937.h`) and that its two gamma samplers
  (the modified Ahrens-Dieter method below shape 1 and the Marsaglia-Tsang
  method above it) are those of NumPy's `distributions.c`
  (`numpy/random/src/distributions/distributions.c`). In
  `transforms.jl` these are the uniform, the gamma variate and the polar
  normals used inside the gamma sampler (`StochTreeGenerator`). The
  translation was made from StochTree's text, which StochTree licenses
  under MIT; this notice is reproduced in case any expression in that text
  derives from NumPy's.
- Provenance record: `provenance/stochtree-gaussian-mcmc-port`

```text
Copyright (c) 2005-2026, NumPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
       notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above
       copyright notice, this list of conditions and the following
       disclaimer in the documentation and/or other materials provided
       with the distribution.

    * Neither the name of the NumPy Developers nor the names of any
       contributors may be used to endorse or promote products derived
       from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Boost.Random (credited by StochTree's `distributions.h`)

- Source: https://github.com/boostorg/random
- Version or commit: Boost.Random has no licence file of its own; the
  Boost Software License text is the file `LICENSE_1_0.txt` of
  https://github.com/boostorg/boost at branch `master`, commit
  `1be7c27e1ab4ad49f512d634bf4d6c003bf0561b`, fetched on 2026-11-28. No
  Boost source was read or copied for this package.
- Licence: BSL-1.0
- What it covers: StochTree's `distributions.h` says its Walker-Vose alias
  table is "simplified from" Boost.Random's
  `include/boost/random/discrete_distribution.hpp`. In `transforms.jl` this
  is the alias-table sampler (`walker_vose` upstream). The translation was
  made from StochTree's text under its MIT licence; this notice is
  reproduced as a precaution.
- Copyright line: "Copyright Steven Watanabe 2009-2011", from the comment
  at the top of `include/boost/random/discrete_distribution.hpp` in
  https://github.com/boostorg/random at tag `boost-1.86.0` (git ref
  `29ac88879985418c6284587485d0ad8c36e33cbc`), fetched on 2026-11-28 (M10).
  Only that header comment was read; no Boost code was read or copied.
- Provenance record: `provenance/stochtree-gaussian-mcmc-port`

```text
Boost Software License - Version 1.0 - August 17th, 2003

Permission is hereby granted, free of charge, to any person or organization
obtaining a copy of the software and accompanying documentation covered by
this license (the "Software") to use, reproduce, display, distribute,
execute, and transmit the Software, and to prepare derivative works of the
Software, and to permit third-parties to whom the Software is furnished to
do so, all subject to the following:

The copyright notices in the Software and this entire statement, including
the above license grant, this restriction and the following disclaimer,
must be included in all copies of the Software, in whole or in part, and
all derivative works of the Software, unless such copies or derivative
works are solely in the form of machine-executable object code generated by
a source language processor.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE, TITLE AND NON-INFRINGEMENT. IN NO EVENT
SHALL THE COPYRIGHT HOLDERS OR ANYONE DISTRIBUTING THE SOFTWARE BE LIABLE
FOR ANY DAMAGES OR OTHER LIABILITY, WHETHER IN CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

## bartz

- Source: https://github.com/bartz-org/bartz
- Version or commit: release 0.14.0, the PyPI source distribution
  `bartz-0.14.0.tar.gz` (SHA-256
  `6739c7db0e73407ab978bea747025a2929d6c04cd872ffbbe80241a16741bae4`)
- Licence: MIT
- Files in this repository: `src/fixeddepth.jl` (the heap layout of a tree,
  the grow/prune proposal and its Metropolis-Hastings ratio, the univariate
  likelihood ratio and leaf conditional, the cached leaf indices), and
  `ext/BayesianAdditiveRegressionTreesKernelAbstractionsExt.jl` (the device
  design: leaf indices per row and tree, per-leaf reductions; the kernels
  themselves are written for KernelAbstractions; and, backlog gap 21, the
  splitting of the training rows across several devices with per-device
  leaf sums added together, after bartz's `num_data_devices`, a design taken
  over without code), and `src/fixeddepth_mv.jl`
  (vector leaves: the multivariate likelihood ratio and leaf conditional, the
  stabilized Cholesky factor, the Wishart and diagonal-gamma precision
  updates, the probit augmentation of binary components, the default priors
  of the interface, and masked (missing) response entries: zero precision at
  a masked entry, per-component counts, the diagonal error precision under a
  per-entry mask and the defaults from the observed entries; decision 0021
  item 5a: per-component error scales, the `K x K` leaf totals and the
  likelihood ratio, leaf draw and error-precision scatter with a dense error
  precision, and the probit latent with a scaled error), and
  `ext/BayesianAdditiveRegressionTreesKernelAbstractionsExt/multivariate.jl`
  (decision 0021 item 5a: the device design of the fixed-depth model applied
  to vector leaves, with bartz's precision-scaled residual sums by leaf; the
  kernels are written for KernelAbstractions), and
  `src/fixeddepth_split.jl` (the weighted choice of the split variable and
  the exact data augmentation of the Dirichlet split probabilities, backlog
  gap 7). `test/reference/adapters/bartz_fixed_depth.py`,
  `test/reference/adapters/bartz_multivariate.py` and
  `test/reference/adapters/bartz_error_scales.py` call bartz and contain none
  of its code (the second replicates, to recover its Bartlett factor, the
  six-line body of bartz's `_sample_wishart_bartlett`; the third replaces
  bartz's float32-only `pow2_near_sqrt` by the same rule on float64 bits so
  that the other functions run in float64). The fixture
  `test/fixtures/bartz-0.14.0-error-scales/error_scales.json` holds outputs
  of bartz's functions.
- Provenance records: `provenance/fixed-depth-heap-sampler`,
  `provenance/fixed-depth-multivariate`,
  `provenance/fixed-depth-split-priors`,
  `provenance/fixed-depth-sharded-rows`,
  `provenance/fixed-depth-multivariate-device`

```text
MIT License

Copyright (c) 2024-2026 The Bartz Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## BART.jl

- Source: https://github.com/brandondbutcher/BART.jl
- Version or commit: commit `6aaaf428e0d3c7fc45ec206c6df2f5a387c8b14c`
  (2020-06-16; `Project.toml` version 0.1.0; no release), the copy installed
  by `test/reference/setup.sh` in the reference environment's Julia depot
- Licence: MIT
- Files in this repository: `src/tree_deviance.jl` (the posterior tree
  deviance, `ptd` of `src/proposals.jl`, adapted to hard trees)
- Provenance record: `provenance/tree-deviance`

```text
Copyright (c) 2019 Brandon Butcher, University of Iowa

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Format of an entry

Add a row to the register and a section below it, in the same change that adds
the ported code:

```markdown
## <Upstream project>

- Source: <repository URL>
- Version or commit: <tag or full commit hash>
- Licence: <SPDX identifier>
- Files in this repository: <paths under src/ or ext/ that contain ported code>
- Provenance record: <identifier of the provenance record, provenance/<name>>

<The upstream copyright and permission notice, reproduced in full.>
```

Each ported file also carries a header naming the upstream project, commit and
licence. Only permissively licensed engines are ported; see the route table in
the licensing page before adding an entry.
