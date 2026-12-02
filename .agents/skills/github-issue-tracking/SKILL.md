---
name: github-issue-tracking
description: Workflow for tracking backlog in GitHub Issues with the gh CLI in dot-node-viewer — filing, labeling, searching, linking commits/PRs, epics, deferred follow-ups, and closing. Use whenever you discover out-of-scope work, schedule or finish a stage, propose a feature or idea, or are asked about roadmap or backlog status.
---

# GitHub Issue Tracking (`gh`)

Authoritative rules: [ADR 0011](../../../docs/adr/0011-github-issues-for-backlog-tracking.md) and `AGENTS.md` Section 8. Backlog lives in **GitHub Issues**, not in markdown. ADRs, designs and stage briefs stay in the repo.

## Preflight
```bash
gh auth status            # must be logged in to github.com
gh repo view --json nameWithOwner
```
`gh` needs network access; if the sandbox blocks it, request elevated execution for the `gh` command only. If unauthenticated, follow `AGENTS.md` §8 rule 6.

## 1. Search before filing
```bash
gh issue list --search "<keywords>" --state all --limit 20
gh issue list --label analysis --state open
```
Comment on an existing issue (`gh issue comment <n> --body-file f.md`) rather than duplicating.

## 2. File an issue
Always write the body to a file (avoids shell-quoting bugs) and pass labels.
```bash
gh issue create --title "<Area>: <imperative summary>" \
  --label analysis --label core --label priority:P2 --label deferred \
  --body-file /tmp/issue.md
```
**Body template**
```markdown
## Summary
## Why (ML-engineer perspective)
## Proposed scope
- ...
## Acceptance criteria
- [ ] ...
## Notes
Origin: <stage / PR / discussion link>. Design/ADR: <links>
```

## 3. Labels (pick all that apply)
| Group | Labels |
|---|---|
| Area (≥1, by what the work touches) | `core`, `layout`, `analysis`, `ui`, `cli`, `docs`, `ci`, `wasm`, `perf`, `wpf` |
| Type | `epic`, `tech-debt`, `deferred`, `format`, `stage-brief`, `needs-adr`, `bug`, `enhancement`, `documentation` |
| Priority (exactly 1) | `priority:P1` (next), `priority:P2` (soon), `priority:P3` (later) |

Mapping hints: parser/IR/readers → `core`; Sugiyama/spatial index → `layout`; stats/cost/diff/lint/quantization → `analysis`; Avalonia views/canvas/inspector → `ui`; `DotNodeViewer.Cli` → `cli`; README/DocFX/ADR → `docs`; workflows/release → `ci`; WASM/AOT limits → `wasm`; throughput/allocation → `perf`. If a label is missing: `gh label create <name> --color <hex> --description "<text>"` and document it in ADR 0011/this skill.

## 4. During a stage
- **Out-of-scope discovery** → issue with `deferred` + area + priority; list it in the stage's `PROGRESS.md` hand-off.
- **Frozen contract affected** (IR, abstractions, manifest schema, CI guardrails) → label `needs-adr`; accept the ADR before coding.
- **Commits/PRs** reference issues: `S14: add Welford merge (#35)`; PR body `Closes #35`.
- **Epics:** an `epic` issue holds a task list of child issues (`- [ ] #36`). Children say `Part of #34`. Update the epic task list when adding children: `gh issue edit <n> --body-file f.md`.
- **Stage briefs:** when a stage is scheduled, its issue gets `stage-brief` and links the brief in `docs/roadmap/stages/`.

## 5. Finish
```bash
gh issue close <n> --comment "Done in <commit/PR>. Verified: <commands>."
```
Then record issues closed/filed in the `PROGRESS.md` hand-off entry.

## 6. Useful queries
```bash
gh issue list --label epic
gh issue list --label deferred --state open
gh issue list --label priority:P1 --state open
gh issue view <n> --comments
```

## Don'ts
- Don't add new `docs/wishes/Wxx` files or backlog bullets in markdown.
- Don't close issues you did not complete or verify.
- Don't create labels ad hoc without recording them here.
