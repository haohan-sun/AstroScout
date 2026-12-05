# AstroScout agent operating instructions

AstroScout is an autonomous astronomical discovery framework, not an LLM chatbot. The external agent supplies goals, manages authorized tool calls and interprets scientific results. Existing AstroScout planners, evidence validators and scientific gates remain authoritative. No LLM provider is required.

## Start here

- Install with `python -m pip install -e ".[test]"` in an isolated environment. Add `[research]` or `[learning]` only for tasks requiring those dependencies.
- Read `docs/agent_api.md` for the stable tool contract and `docs/integrated_research_runtime.md` for actual execution status.
- Use `python -m astroscout.agent_api tools` to obtain provider-neutral JSON function schemas. Use `python -m astroscout.agent_api --state runs/agent call TOOL JSON` to execute.
- Prefer the installed Python API or structured CLI. Do not bypass scientific checks, write ad hoc direct database rows, or reinvent existing algorithms.
- Inspect the corresponding skill under `.agents/skills/` before taking action.

## Autonomous discovery workflow

1. Use run_mission for joint public-alert and coronagraph investigation, or a specialized tool for one domain. Select a bounded time interval, survey coverage and request budget. Start with fresh public alerts rather than only reviewing old candidates.
2. Run discovery, inspect coverage receipts and list candidates. Missing or failed providers are not negative scientific evidence.
3. Prioritize plausible unknown targets. Investigate exact source identifiers, preserve full precision, cross-check prior activity, known-object registries, astrometry and original image evidence.
4. Use CASA and the integrated dispatcher for scientific acquisition. Inspect task receipts, unresolved claims and version identifiers before deciding what to do next. Repeat with a new cycle only when there is useful new evidence or an unresolved request.
5. Separate unknown candidates, known sources, rejected artifacts and deferred objects. Produce a scientific evidence summary, not an invented discovery.
6. Record source URLs, timestamps, observation IDs, units, hashes, failed coverage and actual actions. Keep the research state and raw evidence locally.
7. For public coronagraph observations, call discover_coronagraph, list_coronagraph and get_coronagraph_review. Use a new cycle with fetch=false to work on existing candidates without fresh network acquisition. For local XMO use the dedicated skill and integrated CLI; private coordinates never enter the public API. Do not send private target coordinates or raw files to remote LLMs or browser services.

## Boundaries

- The agent API is public-object research only, with no TNS submission, production numbering, private archive write, arbitrary shell execution or user-supplied network URL.
- Do not enable or configure an LLM provider without operator request. Tool schemas and local functions are the integration point; external agents implement their own model loop.
- Do not treat candidate seeds, measured detections, extrapolated trajectories, simulations, or TNS registration as verified astrophysical classifications.
- Do not change thresholds to make a result pass. Do not invent raw data, scores, labels, logs, weights, or claim that a process ran unless execution evidence exists.
- The live native-task AEA participates in rolling CASA dispatch by selecting near-optimal scientific actions using conditional expected information gain. The separate BTS classifier has archived-feature validation only; it is not a live general classifier. CASA has a partial-evidence cold start and learns from verified evidence; its controlled experiments are not a discovery-rate measurement.
- C2/C3 learned detector remains research-only until actual training and full-field blind detection pass. CCOR1/2 do not have an independently verified trained detector. Classical proposals are not confirmations.
- Preserve the first paper and private second-paper repository. Do not publish private manuscript, candidate coordinates, checkpoints containing private data, or raw archives.
- Respect request limits, data-source access controls, authentication requirements and local GPU/disk capacity. Never bypass an access denial with an automated browser.
- Do not assume a successful unit test establishes real-sky accuracy or deployment readiness.

## Skill index

| Task | Skill |
|---|---|
| Find new public alert candidates | `.agents/skills/astronomical-discovery/SKILL.md` |
| Investigate an exact object and revise claims | `.agents/skills/scientific-evidence/SKILL.md` |
| Plan evidence requests and learn from prior outcomes | `.agents/skills/scientific-planning/SKILL.md` |
| Analyze transient photometry and physical interpretation | `.agents/skills/lightcurve-analysis/SKILL.md` |
| Search unknown sources in local XMO images | `.agents/skills/xmo-discovery/SKILL.md` |
| Search moving faint objects in coronagraph images | `.agents/skills/comet-search/SKILL.md` |
| Prepare an evidence dossier and assess report readiness | `.agents/skills/discovery-report/SKILL.md` |
| Audit real execution, models and experiments | `.agents/skills/research-validation/SKILL.md` |

Use the actual code and result files as the source of truth. When functionality is absent, report the missing capability rather than inventing a successful call.
