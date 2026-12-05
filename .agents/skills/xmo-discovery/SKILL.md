---
name: xmo-discovery
description: Find unknown local XMO/HMT image sources using native FITS subtraction, cross-night association and local evidence checks.
---

# XMO local workflow

The user has paused expanded XMO performance experiments. Focus on unknown-source screening and scientific inspection. Keep private data local.

Use the isolated integration entry:
```bash
python -m astroscout.integrated_runtime --state runs/xmo-research --no-public --xmo-root /path/to/local/fits --xmo-pairs 4 --cycle 1
```
Or use `astroscout.xmo_discovery.search` with explicitly configured local files. An optional checkpoint enables transfer inference; it is not calibrated HMT training.

Check instrument, filter, field geometry, timestamps and hashes. MJD-OBS=0 is missing only when another valid absolute timestamp corroborates DATE-OBS. Review poor registration, high proposal density, subtraction artifacts and duplicate exposures. Require independently valid nights for repeated evidence. Use local known-object catalogues where available; unresolved catalogue matches remain unresolved. Do not upload private coordinates to brokers, external agents, browsers or APIs.

Retain candidates, measured evidence, and reasons for deferral. Do not label unverified proposals as new objects. Fresh acquisition via --fetch-xmo is separate and must be requested; don't expand tests by default.

The integrated runtime now schedules a bounded local integrity and epoch-support review of queued XMO proposals. It checks unique image pairs, verified epochs, registration, filters, and ZOGY evidence; no additional forced-photometry experiment or external coordinate query is triggered. Do not export these candidates via the public API.
