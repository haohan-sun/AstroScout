---
name: astronomical-discovery
description: Find new unknown public Rubin and ZTF transient candidates, preserve coverage receipts, and prioritize scientific investigation using AstroScout.
---

# Public alert discovery

Read AGENTS.md and docs/agent_api.md. Use the actual tool schema from `python -m astroscout.agent_api tools`.

1. Choose explicit hours (1–168), pages, query limit, logical budget and target count. Use a new cycle ID for new observations.
2. Call `discover` with `extra_brokers=true` when permitted. Inspect Fink Rubin, ALeRCE, Fink ZTF and optional Lasair coverage individually. Query limits and tag filters do not establish full-stream coverage.
3. Use `list_candidates` with pagination. Retain exact string IDs and all broker provenance. Don't count the same object twice across brokers.
4. Use `get_investigation` with workspace discovery to see what the autonomous dispatcher actually checked. Use `inspect` for exact high-value targets.
5. Look for new objects and recent activity; do not spend the entire cycle rechecking an unchanged archive. Keep unresolved candidates for later evidence.
6. Report queried interval, source receipts, distinct seeds, actually inspected objects, and reasoned candidate dispositions. Never equate seeds to discoveries.

If a broker is unavailable, continue with others, record the gap and do not assert that no candidates exist. For a user-authorized external browser, honor provider access controls and verify public source identity before importing it as a seed.
