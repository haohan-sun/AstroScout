---
name: discovery-report
description: Prepare a local scientific candidate dossier, assess registry and image evidence, and identify unresolved requirements without automatic submission.
---

# Local candidate dossier

Collect existing investigation records, exact source identifiers, source timestamps, coordinates and uncertainties, photometry, filter, instrument, original image references, catalogue checks and moving-object checks. Do not infer a discovery from an isolated bright pixel or an API success.

Separate candidate status, independent existing registrations, suspected classification, actual classification, and outstanding evidence. Include an explicit distinction between observed evidence and model inference. Preserve relevant source citations and hashes. Use the repository scientific gate and current report schema; consult docs/autonomous_candidate_review.md and the outbox implementation, but do not invoke submission tools.

The external agent API does not send reports or allocate production discovery numbers. Store the draft locally and identify which checks must pass before an authorized human/production process can submit. Never send private coordinates or credentials to an unapproved external service.
