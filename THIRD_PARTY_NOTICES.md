# Third-party notices

This file reproduces the licence notices of third-party code that has been
**ported into** this package, as the clean-room policy requires
(`lab/wiki/plan/licensing-and-clean-room.md`, rule 4). It does not list
dependencies installed by the package manager, which carry their own
licences, and it does not list engines that are only run as black-box oracles
in tests.

## Register

| Upstream project | Version or commit | Licence | Files in this repository | Provenance record |
| :---- | :---- | :---- | :---- | :---- |
| StochTree | tag `v0.4.5`, commit `1c289728d3410b6c97f2991a9c8e3a4b6ae3325b` | MIT | `src/compat/stochtree/profile.jl`, `transforms.jl`, `kernels.jl`, `moves.jl`, `sampler.jl` | `lab/wiki/provenance/stochtree-gaussian-mcmc-port.md` |

## StochTree

- Source: https://github.com/StochasticTree/stochtree
- Version or commit: tag `v0.4.5`, commit `1c289728d3410b6c97f2991a9c8e3a4b6ae3325b`
- Licence: MIT
- Files in this repository: `src/compat/stochtree/profile.jl`,
  `src/compat/stochtree/transforms.jl`, `src/compat/stochtree/kernels.jl`,
  `src/compat/stochtree/moves.jl`, `src/compat/stochtree/sampler.jl`. The
  other files under `src/compat/` contain no ported code.
- Provenance record: `lab/wiki/provenance/stochtree-gaussian-mcmc-port.md`

Only StochTree's own code was translated. Nothing was taken from the headers
its dependency notice (`CPP_DEPS_LICENSE.md`) attributes to Apache-2.0
projects, nor from its vendored dependencies. The upstream file
`include/stochtree/distributions.h` credits numpy and Boost.Random in its
comments for algorithms it implements; whether that calls for further
notices here is open (decision D16 in `lab/wiki/plan/open-decisions.md`).

`test/reference/stochtree/instrumentation.patch` is a patch to StochTree's
source used to build a reference copy of the engine for tests. Its context
lines are StochTree's, under the same notice; it is not part of the package.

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

## Format of an entry

Add a row to the register and a section below it, in the same change that adds
the ported code:

```markdown
## <Upstream project>

- Source: <repository URL>
- Version or commit: <tag or full commit hash>
- Licence: <SPDX identifier>
- Files in this repository: <paths under src/ or ext/ that contain ported code>
- Provenance record: <path under lab/wiki/provenance/>

<The upstream copyright and permission notice, reproduced in full.>
```

Each ported file also carries a header naming the upstream project, commit and
licence. Only permissively licensed engines are ported; see the route table in
the licensing page before adding an entry.
