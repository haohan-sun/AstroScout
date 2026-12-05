---
name: research-validation
description: Audit actual execution and model admission, reproduce tests and baselines, identify missing coverage and distinguish research from production.
---

# Research and operational validation

Record exact commit, environment, data origin, inputs, model hash, split isolation and commands actually executed. Start with relevant tests; run `python -m pytest -q` when changing shared runtime behavior. Do not interrupt unrelated downloads or training.

For learning models, inspect actual GPU logs, optimization history, persisted weights, strict loading and independent blind evaluation. For comet models, report proposal and verifier recall separately by camera, brightness, direction and frame count; verify negative/background controls. For AEA/CASA, compare strong baselines under equal cost, record errors and uncertainty, distinguish historical replay and simulated faults from real prospective results.

For integration, verify actual provider receipts, candidate denominators, model selection, request budget, retry/failure semantics, restart behavior and empty research outbox. Verify private state never leaves the allowed workspace.

Use statuses implemented, tested, real-data exercised, scientifically validated, and production admitted separately. Never mark a module complete based solely on code or a README. Keep manuscript and private data out of public code changes. Do not cut over production without explicit operator instruction and evidence of admission.
