# Offline Repository Matching Stress & Independent Validation Suite

This directory holds frozen offline evaluation suites and the unified replay runner for `RepositoryScoringService` (`src/module_agent/code/application/scoring.py`).

## Files & Frozen Checksums

- `stress_cases.json`: 28 frozen offline stress scenarios (`sha256: fca14931dd77...`) covering 8 required categories:
  `high_star_third_party` (4), `paper_cited_benchmark` (3), `author_homonym` (4), `evidence_conflict` (4), `insufficient_evidence` (3), `valid_official_link` (4), `no_official_implementation` (3), and `order_permutation` (3).
- `independent_cases.json`: 12 frozen synthetic final-validation scenarios (`sha256: 543e0869fd19...`) kept strictly untouched during rule iteration (no label edits, no tuning).
- `run_repo_eval.py`: Replays `eval/repository-matches.json` (16 original cases), `stress_cases.json` (28 cases), and `independent_cases.json` (12 cases) through production `RepositoryScoringService`, comparing against the naive top-Star baseline and checking candidate-order invariance.

## Provenance Discipline

- `local_real_traceable`: Metadata traced directly to existing local repository docs/tests (`docs/evidence/eval-benchmark.md`, `tests/code/test_evidence_harness.py`), without touching `eval/holdout-papers.json`.
- `local_real_variant`: Real papers from `eval/repository-matches.json` or local docs/tests paired with controlled adversarial README/description perturbations (e.g., BibTeX citations, unofficial disclaimers, reverse-alphabetical clones, multi-candidate abstentions).
- `synthetic`: Deterministic synthetic papers and repositories testing specific algorithmic boundaries (surname substring collisions, conflicting first initials, DOI prefix collisions, short-acronym word boundaries, comparative official-code citations).
- `eval/holdout-papers.json` was **never** read or consumed as a tuning set.

## Replay Command

```bash
.venv/bin/python eval/repo_quality/run_repo_eval.py --phase post_fix --output /usr/agent/Antigravity-Repo-results/post_fix_repo_eval.json
```
