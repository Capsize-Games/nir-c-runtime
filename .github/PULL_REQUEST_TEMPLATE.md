<!--
Thanks for the pull request. Keep it focused on one concern, and fill in the
sections below. Delete this comment before submitting.
-->

## Summary

<!-- What does this change do, and why? Link the issue it closes with "Closes #N". -->

## Related issue

<!-- e.g. Closes #123. Write "N/A" if there is none. -->

## Type of change

- [ ] Bug fix (non-breaking)
- [ ] New feature (non-breaking)
- [ ] Breaking change (explain the migration in the summary)
- [ ] Documentation only
- [ ] CI / tooling only

## How it was verified

<!-- Paste the exact commands and their results. -->

## Checklist

- [ ] `just ci` passes: warning-gated build (`-Wall -Wextra -Werror`) and `ctest` are green.
- [ ] New behavior has a C test that proves it; graph-semantics or ABI changes add or update a fixture.
- [ ] The AddressSanitizer + UBSan suite passes if allocation, parsing, or numeric paths changed.
- [ ] The honesty rule holds: unsupported node kinds still fail with a named error — nothing is silently reinterpreted.
- [ ] [`CHANGELOG.md`](CHANGELOG.md) is updated under `## [Unreleased]`.
- [ ] The [`README.md`](README.md) claims (supported node kinds, validation results, timing) are still accurate.
