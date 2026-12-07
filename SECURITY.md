# Security Policy

## Supported versions

`nir-c-runtime` is pre-1.0. Security fixes are made against the latest
released line and `master`; older `0.x` releases are not maintained.

| Version | Supported |
|---|---|
| `0.8.x` (current) | Yes |
| `< 0.8.0` | No |

## Reporting a vulnerability

**Please do not open a public issue, pull request, or discussion for a
security problem.**

Use GitHub's private vulnerability reporting: on the repository, go to
**Security → Advisories → Report a vulnerability**. This opens a private
advisory visible only to the maintainers.

If private reporting is unavailable, email the maintainer at
**`contact@capsizegames.com`** (a monitored inbox).

Please include:

- the affected version or commit,
- a description of the issue and its impact,
- a minimal reproduction (a command or a short snippet),
- any suggested mitigation, if you have one.

## What to expect

- **Acknowledgement** within a few days.
- **Assessment** of the report and a decision on severity.
- **A fix and disclosure** coordinated with you; we will credit reporters who
  wish to be named.

## Scope

This is a portable C11 library that parses untrusted-shape inputs: NIR JSON
graph exports, IDX dataset files, and versioned weight checkpoints. Reports
we care most about include, but are not limited to:

- out-of-bounds reads/writes or uncontrolled allocation in the JSON, graph,
  IDX, or checkpoint parsers on malformed input,
- integer-overflow or shape-confusion issues in tensor, convolution, or
  training-math paths reachable from those inputs,
- secret or credential exposure in the repository.

The documented scope boundaries (no SIMD yet, no allocation-free guarantee
outside `nir_runtime_run_workspace` and `fixed_event.h`, and no
board-specific MCU port) are listed in [README.md](README.md#scope) and are
**not** vulnerabilities in themselves.
