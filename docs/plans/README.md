# Development Plans

This directory holds historical design and implementation plans. They are useful
for rationale, call-site checklists, and verification notes, but they are not the
primary source of truth.

When a plan conflicts with the implementation or `DEVLOG.md`, prefer the code
and `DEVLOG.md`.

## Layout

Core-model plans live flat in this directory. Per-feature plans are grouped in
subfolders, each holding the feature's model plan alongside its playground plan:

- `aline/` — ALINE extension (`PLAN-aline.md`) and its playground tab
  (`PLAN-aline-playground.md`).
- `arbuffer/` — AR-buffer extension (`PLAN-arbuffer.md`) and its playground tab
  (`PLAN-arbuffer-playground.md`).
- `playground/` — the core web playground (`PLAN-web-playground.md`).

Plans are plans: they track scope, steps, progress, and mechanical verification.
**Experimental results and their interpretation belong in the relevant DEVLOG**
(root `DEVLOG.md`, or an extension's local one), not in plan trackers — a plan
entry should at most say a run happened and point to the DEVLOG entry. (Recorded
2026-06-12; earlier plans such as `PLAN-arbuffer.md` predate this rule and carry
result numbers in their trackers.)
