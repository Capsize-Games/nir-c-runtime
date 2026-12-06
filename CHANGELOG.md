# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.2] - 2026-12-06

### Added

- Windows CI coverage: a `windows-latest` (MSVC) `windows` job in
  `.github/workflows/ci.yml` runs the same cmake/ctest suite in
  Debug and Release, plus the no-Python training proof; `README.md`
  Building section notes the Windows coverage
  ([#59](https://github.com/Capsize-Games/nir-c-runtime/issues/59)).

### Fixed

- MSVC-portable build: `CMakeLists.txt` uses `/W3 /WX` with
  `_CRT_SECURE_NO_WARNINGS` under MSVC (instead of GCC-only
  `-Wall -Wextra -Werror`) and links `libm` only off-MSVC; binary
  IDX fixtures are marked `binary` in `.gitattributes` so Windows
  checkouts never corrupt them; test temp files honor
  `$TEMP`/`$TMP` via a shared `test_temp_dir()` helper
  ([#59](https://github.com/Capsize-Games/nir-c-runtime/issues/59)).
- README minimal example: route the snippet through the caller-owned
  workspace API (`nir_runtime_run_workspace`) with checked returns,
  matching `include/` headers; corrects the `0.8.1` entry which
  described a snippet that did not match the API
  ([#58](https://github.com/Capsize-Games/nir-c-runtime/issues/58)).

## [0.8.1] - 2026-11-29

### Added

- Public-project community files: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`,
  `SECURITY.md`, bug/feature issue templates, and a pull-request template
  (audit
  [#57](https://github.com/Capsize-Games/nir-c-runtime/issues/57)).
- README: CI workflow badge, a minimal C load-and-run snippet, and
  Related-projects plus Community sections; GitHub links normalized to
  canonical `Capsize-Games` case.
- `docs/usage.md`: minimal usage snippet with a header/API map. The internal
  fleet-audit note moved out of the public docs folder to `internal/`.

## Release history

Tagged releases `v0.1.0`–`v0.7.0` predate this changelog; per-release notes
live on the [releases
page](https://github.com/Capsize-Games/nir-c-runtime/releases).
