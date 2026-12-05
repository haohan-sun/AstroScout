---
name: scientific-evidence
description: Investigate exact astronomical candidates, validate original observations, check known sources and repair conflicting scientific evidence.
---

# Scientific investigation

Use public exact IDs through the agent API. Call inspect with an explicit cycle and budget, then get_investigation. Inspect stored task states and version before interpreting any result.

Original task contract: sync, broker_crosscheck, tns, catalogs, history, minor_planet, image. Use the scientific assessment and evidence graph, not a language-model vote.

- Synchronize original observations; preserve ID, time, filter, units, measurement uncertainty and provenance.
- Check TNS for the same event, not merely a nearby record. Check catalogue positions, proper motion when available, historical activity and moving-object ephemeris at the correct observation epoch and observatory.
- Confirm image evidence from the bound science, template and difference exposures; distinguish observed point-source evidence from a predicted coordinate.
- Examine earlier detections and upper limits only when coverage is actually documented. Failed requests and absent coverage are different from no match.
- Read blocked claims and task receipt hashes. Use a new cycle for missing or outdated evidence, not repeated identical requests. Preserve alternative support sets and version-bound conclusions.

Report each claim with its scientific support, unresolved evidence and disposition. A report-ready state is still not authorization to submit. Never expose private coordinates to external services.
