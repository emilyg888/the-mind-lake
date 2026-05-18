# Issues Pending Review

## Summary

| ID | Severity | Area | Issue | Recommended action | Status |
|---|---|---|---|---|---|
| ISSUE-001 | Medium | CI/CD | No checked-in CI workflow validates tests or smoke runs on push. | Add a GitHub Actions workflow that runs `uv run pytest` and a mock-provider smoke command. | Pending review |
| ISSUE-002 | Low | Docs | `CLAUDE_CODE_FEATURE_REQUESTS.md` and `CLAUDE_CODE_FR_RAG_EXPERIMENT.md` appear to be unreferenced planning artefacts but were not archived automatically because their long-term value is unclear. | Review whether these planning documents should stay at repo root, move under `docs/`/`notes_ai/`, or be archived. | Pending review |
| ISSUE-003 | Low | Config | The project can be run with `uv`, but lockfile usage was not previously part of the committed repo state. | Keep `uv.lock` committed if `uv run` remains the standard validation path. | Pending review |

## SIT Results

| Command | Result | Notes |
|---|---|---|
| `uv run pytest` | Passed | 43 tests passed on 2026-05-18. |
| `uv run python -m orchestrator.run_experiment --experiment experiments/example_experiment.yaml --dry-run --provider mock --no-index` | Passed | End-to-end smoke run completed, produced exploration/evaluation outputs, and finished with a silver dry-run result. |

## Archived Code Review

| Original path | Archived path | Reason | Review needed? |
|---|---|---|---|
| `AI_Lab_RAG_Experiment.docx.pdf` | `src_archives/2026-05-18_housekeeping/AI_Lab_RAG_Experiment.docx.pdf` | Generated PDF duplicate of the retained `.docx` source, with no repo references found. | No |

## Detailed Issues

### ISSUE-001 — Missing CI validation workflow

- Severity: Medium
- Area: CI/CD
- Evidence: No `.github/workflows/` directory is present in the repository tree.
- Impact: Test and smoke validation depend on local execution before push, which increases the chance of regressions landing undetected.
- Recommended action: Add a minimal GitHub Actions workflow for `uv run pytest` and a mock-provider CLI smoke test.
- Status: Pending review

### ISSUE-002 — Unreferenced planning documents remain at repo root

- Severity: Low
- Area: Docs
- Evidence: `rg` searches found no repo references to `CLAUDE_CODE_FEATURE_REQUESTS.md` or `CLAUDE_CODE_FR_RAG_EXPERIMENT.md`.
- Impact: Root-level project navigation stays noisier than necessary, but the files may still have historical design value.
- Recommended action: Decide whether to archive them, relocate them under a documentation subtree, or formally treat them as retained design inputs.
- Status: Pending review

### ISSUE-003 — `uv.lock` standardization needs an explicit decision

- Severity: Low
- Area: Config
- Evidence: `uv run` was used successfully for validation and produced a lockfile that was not previously part of the tracked baseline.
- Impact: Without a clear decision, contributors may alternate between ad hoc installs and lockfile-based execution.
- Recommended action: Treat `uv.lock` as part of the repo if `uv` is the preferred workflow, or document an alternate dependency management standard.
- Status: Pending review
