# ADR 0011: GitHub Issues for Backlog Tracking

- **Status:** Accepted
- **Date:** 2026-12-02
- **Stage:** S14

## Context

Backlog items currently live in in-repo markdown: `docs/wishes/Wxx-*.md` briefs with a status index, and a **Deferred** section in `docs/roadmap/PROGRESS.md`. Markdown files are poor at tracking state, ownership, discussion, labels, cross-references and PR linkage, and they create merge conflicts when several agents append at once. At the same time, some content genuinely belongs in the repo: decisions, specifications and the history of completed work.

## Decision

**What lives where**

| Kind | Home |
|---|---|
| Backlog: features, ideas, wishes, bugs, tech-debt, deferred follow-ups, epics | **GitHub Issues** |
| Architectural decisions | `docs/adr/` (unchanged) |
| Design documents and detailed stage briefs (specs an agent executes) | `docs/design/`, `docs/roadmap/stages/` (unchanged) |
| Completed-work hand-off log | `docs/roadmap/PROGRESS.md` (unchanged; Deferred section replaced by issue links) |
| Existing `docs/wishes/W01..W13` | Kept as historical/detailed briefs. Done ones stay as is. Proposed ones are mirrored by an issue; **the issue is the source of truth for status**. No new `Wxx` files are created. |

**Rules**

1. Use the `gh` CLI (`gh issue create/list/view/edit/comment/close`) for tracking. Never hand-edit status tables for backlog items.
2. Every issue gets labels:
   - **Area** (at least one): `core`, `layout`, `analysis`, `ui`, `cli`, `docs`, `ci`, `wasm`, `perf`, `wpf`
   - **Type** where applicable: `epic`, `tech-debt`, `deferred`, `format`, `stage-brief`, `needs-adr`, plus GitHub defaults (`bug`, `enhancement`, `documentation`)
   - **Priority:** `priority:P1` / `P2` / `P3`
3. Out-of-scope discoveries during a stage are filed as issues labeled `deferred` (plus area labels) and referenced from the stage's PROGRESS.md hand-off entry, not appended to a markdown list.
4. An issue that changes a frozen contract carries `needs-adr`; the ADR must be accepted before code is written.
5. When a stage is scheduled, its brief stays in `docs/roadmap/stages/` and its issue carries `stage-brief` and links the brief. Commits and PRs reference issues (`Sxx: ... (#123)`, `Closes #123`).
6. Large work is an `epic` issue with a task list of child issues.
7. Search before filing: `gh issue list --search "<keywords>" --state all`.

## Consequences

- **Positive:** Real state, discussion, labels and PR linkage; no merge conflicts on shared markdown; easy filtering by area.
- **Tradeoffs:** Backlog is no longer fully offline/greppable in the repo; agents need `gh` authenticated (documented in `PREREQUISITES.md`). Offline agents must record a deferred item in the PROGRESS.md hand-off as plain text and file the issue later.
- **Downstream:** `AGENTS.md`, `docs/wishes/README.md`, `docs/roadmap/README.md`, `PROGRESS.md` and the repo skills are updated to follow these rules.
