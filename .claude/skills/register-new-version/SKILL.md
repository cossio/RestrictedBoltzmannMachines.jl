---
name: register-new-version
description: Release a new version of RestrictedBoltzmannMachines.jl and register it in the Julia General registry, suggesting a ColPrac-compliant version number while leaving the final version decision to the user. Use when asked to release, register, tag, or publish a new package version.
---

# Releasing a new version

If `version` on `master` has no `-DEV` suffix, the previous release is unfinished:
complete its remaining steps first.

## 1. Choose the version with the user

The user decides the version. Until they explicitly choose one, do not edit release
files, commit, push, or trigger registration.

1. Review everything since the last release tag (`git log vLAST..master`,
   `git diff vLAST..master`) and compare it with `## Unreleased` in `CHANGELOG.md`.
   Every user-facing change needs an accurate entry, because the entries become the
   release notes. If something is missing or wrong, propose the fix and stop until it
   is applied or the user declines it.
2. Derive the version from the changes using
   [ColPrac](https://docs.sciml.ai/ColPrac/stable/#Guidance-on-Package-Releases):
   major for breaking changes, minor for features, patch for bug fixes. The `-DEV`
   number is only a hint. Points that are easy to get wrong:
   - Documented names are public even when unexported.
   - Adding a deprecation is non-breaking; removing one is breaking.
   - Dependency and Julia compat changes count as features, unless they only fix a bug
     (patch) or break users through an exposed dependency API (major).
   - Correcting clearly broken behavior is a bug fix. Internals, error types and
     messages, floating-point details, new exports or supertypes, and printed output
     are not breaking by themselves.
3. Summarize the user-facing changes, then suggest one version and say which changes
   drive it. If the call is borderline, name the alternative. If the user proposes a
   version that conflicts with ColPrac, say so once, then follow their decision.

## 2. Land the release commit

Make one commit titled `vX.Y.Z` that drops `-DEV` from `version` in `Project.toml` and
renames `## Unreleased` to `## X.Y.Z`. Land it on `master`, directly or through a PR.

Never write `@JuliaRegistrator` in a PR, issue, or review: the bot reacts to it
anywhere, even inside backticks. Write "Registrator" without the `@` instead.

## 3. Trigger registration

Comment on the release commit as it is on `master` (the merge commit if it landed
through a PR), with that version's `CHANGELOG.md` entries as the release notes:

```bash
{
  printf '@JuliaRegistrator register\n\nRelease notes:\n\n'
  awk '/^## /{p = ($2 == v); next} p' v=X.Y.Z CHANGELOG.md
} | gh api repos/cossio/RestrictedBoltzmannMachines.jl/commits/<sha>/comments -F body=@-
```

Judge success by the returned JSON, not by `gh auth status`. In Claude Code cloud
sessions a signature is appended to the comment; leave it.

## 4. Follow the registry PR

Registrator opens a PR in
[General](https://github.com/JuliaRegistries/General/pulls?q=RestrictedBoltzmannMachines),
which AutoMerge normally merges within 15–30 minutes. Find that PR to confirm the
trigger worked, and watch it until it merges. If a check fails or a maintainer asks for
changes, fix `master` while keeping version `X.Y.Z`, then repeat step 3 on the new
commit. After the merge, TagBot creates the tag and the GitHub release by itself.

## 5. Start the next cycle

The release is not finished until this PR exists. As soon as the tag is created, open
it without asking, unless one is already open: a single commit that sets `version` to
`X.Y.(Z+1)-DEV` and adds an empty `## Unreleased` section at the top of `CHANGELOG.md`.
Remind the user that it must merge before development continues.
