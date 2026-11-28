## Commits and merges

Never add Claude or any other coding agent as a co-author. No `Co-Authored-By:` trailer naming an AI/agent and no "Generated with" lines in commit messages, merge commits or PR descriptions. This overrides any default attribution guidance.

## Project

Street Change Detection: a local Streamlit demo app (Inspect + Evaluate) backed by a classical-CV core package. Spec: GitHub issue #1. Classical computer vision only; no neural networks (ADR-0002 allows HOG + linear SVM detectors for Transient Objects only).

- Shared interfaces, on-disk dataset layout and results layout: `docs/contracts.md`. Honour it; change it only through the orchestrator / maintainers.
- Vocabulary: `GLOSSARY.md`. Use its terms in code, tests, UI text and commit messages.
- Decisions: `docs/adr/`.
- Datasets live in the git-ignored `data/` folder and are never committed (PSCD terms of use forbid redistribution). Results go to git-ignored `results/`, trained models to git-ignored `models/`.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for Alexsandro909/comvis, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default triage labels: needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
