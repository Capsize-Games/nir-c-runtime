# Contributing to nir-c-runtime

Thanks for your interest in improving `nir-c-runtime`. This is a thin,
project-specific guide. Family-wide norms (conduct, security reporting,
issue/PR shape) are shared with
[spikeforge](https://github.com/Capsize-Games/spikeforge); links below
point at the relevant file here or at the family text where this repo
intentionally reuses it.

By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

- **Bug reports:** open an issue with the bug template. Include the exact
  command, the observed output, and the expected output. For wrong-numerics
  reports, name the topology, the fixture or export used, and the max abs
  diff you saw versus the reference interpreter.
- **Feature requests:** open an issue with the feature template. This
  runtime covers an explicit subset of NIR node kinds (see
  [README.md](README.md#scope)); proposals that extend that subset should
  name the new kind and how the unsupported-node error should change.
- **Pull requests:** small, focused changes with tests and a clear
  rationale are the easiest to review.

## Getting set up

You need CMake >= 3.20 and a C11 compiler. No Python environment is
required for ordinary C builds and tests.

```sh
just setup    # configure a Debug CMake tree in build/
just build    # compile the library and tests
just test     # run ctest with output on failure
```

`build/` and `build-asan/` are generated local trees and must not be
committed (see `AGENTS.md`).

### Regenerating fixtures (only when reference semantics change)

`tests/fixtures/` is committed and kept small for manual inspection. The NIR
graph and IO fixtures are regenerated with `tools/export_fixture.py`, which
requires spikeforge on `PYTHONPATH` (for example, a Python environment with
`spikeforge[nir]` installed). `tools/encode_golden.py` and
`tools/make_mnist_fixture.py` use only the Python standard library. Ordinary
C tests never invoke Python; CI also runs the training example with Python
removed from `PATH`.

## The gates a change must pass

CMake compiles with warnings treated as errors (`-Wall -Wextra -Werror` on
GCC/Clang and `/W3 /WX` on MSVC). CI and release automation enforce the
gates; do not block changes, PRs, commits, or pushes on local state. Run the
checks, record the results, and keep working:

```sh
just ci       # setup + warning-gated build + tests
```

CI also runs Debug and Release builds on Ubuntu and Windows (MSVC), an
AddressSanitizer + UBSan pass on Ubuntu, and the no-Python training check on
both platforms (see `.github/workflows/ci.yml`). If your change touches graph
semantics or the ABI, add a test or fixture that pins the behavior, and keep
the validation claims in [README.md](README.md) accurate.

## Branches

The default branch is `master` (historical for this repo; sibling family
repos use `main`). Target `master` in pull requests unless a rename to
`main` has been announced. See
[Capsize-Games/nir-c-runtime#57](https://github.com/Capsize-Games/nir-c-runtime/issues/57)
for the tracked decision.

## Pull requests

- Keep changes focused; one concern per pull request.
- Add or update tests for any behavior change.
- Update [CHANGELOG.md](CHANGELOG.md) under `## [Unreleased]`.
- Keep the [README.md](README.md) claims accurate if your change alters
  what they state (supported node kinds, validation results, timing).
- Fill in the pull-request template.

## Reporting security issues

Do **not** open a public issue for a vulnerability. Follow
[SECURITY.md](SECURITY.md).

## License

Contributions are accepted under the project's [BSD 3-Clause
license](LICENSE). By submitting a pull request you agree that your
contribution is licensed under those terms.
