# Third-party notices

This file reproduces the licence notices of third-party code that has been
**ported into** this package, as the clean-room policy requires
(`lab/wiki/plan/licensing-and-clean-room.md`, rule 4). It does not list
dependencies installed by the package manager, which carry their own
licences, and it does not list engines that are only run as black-box oracles
in tests.

## Register

No third-party code has been ported. The register is empty.

| Upstream project | Version or commit | Licence | Files in this repository | Provenance record |
| :---- | :---- | :---- | :---- | :---- |
| (none) | | | | |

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
