---
name: comet-search
description: Search native coronagraph FITS sequences for faint moving comet candidates; distinguish stars, artifacts, real detections and predicted tracks.
---

# Coronagraph research

Read docs/sungrazer.md and docs/sungrazer_advanced.md. Use the actual CLI:
```bash
python -m astroscout.sungrazer --camera c3 --date YYYY-MM-DD --input /path/to/fits --output /path/to/result.json --beam-search --shift-and-stack
```
Verify output and input argument semantics with --help. Use --download only when acquiring public images is authorized. C2, C3, CCOR1 and CCOR2 need separate instrument validation.

- Verify raw FITS camera, scale, exposure, timestamp, filter, calibration, duplicate IDs and compatible cadence.
- Screen all directions, including diagonal motion; account for stellar drift, CME structures, cosmic rays and detector masks.
- Distinguish measured peaks from aggregate shift-and-stack or extrapolated positions; preserve native coordinates and exact timestamps.
- Four-frame C3 support is implemented. A four-frame proposal is not a confirmed comet.
- Require known-object/stellar checks and visually inspect original frames before any discovery dossier.

The MCFNet C2/C3 GPU campaign is separate from this worktree and research-only until full-field blind recall is validated. Do not substitute candidate-conditioned accuracy or injections for real comet recall. CCOR learned-model admission remains unresolved. No automatic official comet reporting.

For the autonomous public workflow use the three coronagraph AgentAPI tools in docs/agent_api.md. A new cycle with fetch=false reviews the persisted queue without new downloads. Review the integrity, measured trajectory and native-frame receipts before considering an unknown-object hypothesis. The scheduler does not yet perform automatic catalogue/ephemeris checks; invoke the existing geometry diagnostics separately with verified public frames. Never count predicted positions as observations or treat same-frame aperture remeasurement as independent evidence.
