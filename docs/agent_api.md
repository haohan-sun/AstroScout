# External agent API

No provider SDK, API key, model call or network server is started by AstroScout. The local interface is compatible with external function-calling adapters, Codex shell tools and Python callers. All tools are public research only.

## Python

```python
from astroscout.agent_api import AgentAPI, tool_specs
api = AgentAPI("runs/agent")
schemas = tool_specs()
# Supply schemas to your own model's function-calling interface.
# Parse the selected tool name and JSON arguments yourself:
result = api.call("discover", {"cycle": 1, "hours": 168, "budget": 24})
print(result)
```

For an OpenAI-style tool call object, the adapter can call
`api.call(call.function.name, json.loads(call.function.arguments))`.
Return the serialized tool result to the caller according to the selected provider's protocol. Other providers may require translating the JSON schema wrapper. Never put API keys in the repository.

## CLI

```bash
python -m astroscout.agent_api tools
python -m astroscout.agent_api --state runs/agent call capabilities '{}'
python -m astroscout.agent_api --state runs/agent call discover '{"cycle":1,"hours":168,"budget":24,"targets":4}'
python -m astroscout.agent_api --state runs/agent call list_candidates '{"limit":25}'
```

For shell quoting portability, pass `-` and pipe a JSON object through stdin. In Windows PowerShell use:

```powershell
'{"cycle":1,"hours":168,"budget":24,"targets":4}' | python -m astroscout.agent_api --state runs/agent call discover -
'{"cycle":1}' | python -m astroscout.agent_api --state runs/agent call get_cycle -
```

For inspection, use the exact string ID returned by discovery:
```python
api.call("inspect", {"cycle": 1, "survey": survey, "oid": oid, "budget": 24})
api.call("get_investigation", {"survey": survey, "oid": oid})
```
A targeted investigation has a separate persistent per-object workspace; it does not accidentally enroll another object from a backlog. This also means target-specific work does not automatically train the shared discovery workspace. Use the discovery workspace for shared CASA learning. `get_investigation` accepts workspace "target" or "discovery". A cycle ID identifies an immutable cycle in its workspace; same configuration can be reused, but use a new cycle ID for new acquisition. Retrying a saved failed stage is not automatic.

## Tool contract

| Name | Actual action |
|---|---|
| run_mission | Shared public-alert/coronagraph workspace with bounded cross-domain resource allocation |
| discover | Bounded public broker acquisition, persistent queue and scientific dispatcher |
| inspect | Exact public object investigation with persisted task evidence |
| list_candidates | Paginated source IDs and broker provenance, no network access |
| get_investigation | Stored claim state, task hashes and request receipts, no network access |
| get_cycle | Stored public alert or coronagraph cycle coverage and dispatch summary |
| discover_coronagraph | Public FITS acquisition, classical screening and bounded native review; fetch=false processes the existing queue |
| list_coronagraph | Paginated public candidate IDs, measured/predicted counts and review state |
| get_coronagraph_review | Current-version public track measurements and review receipts |
| capabilities | Supported scope and unavailable integration capabilities |

All tools return `research_only=true` and `report_allowed=false` at the envelope. Inspect `stage_status`, `coverage`, actual requests, `claim`, `version` and `tasks`. A returned object is not necessarily a verified candidate. Receipt hashes in task summaries identify stored JSON; they are not proof that a provider supplied scientifically admissible evidence. Full raw evidence remains local.

The CLI exits 2 on malformed arguments or local failures. An integrated cycle can return a saved failed stage even with exit 0, so inspect its stage state. Bounds apply per cycle: up to 168 hours, 100 objects per bounded query, 64 logical task tokens and 100 HTTP attempts. Overall session budgets must be enforced by the external agent/operator. No model may request an arbitrary filesystem path or URL using the tool contract.

## Local research capabilities

Private XMO remains outside this public API. Public coronagraph acquisition and native review use a separate persistent workspace. See the skills and `astroscout.integrated_runtime`, `astroscout.sungrazer`, and `astroscout.offline_batch`. Rolling dispatch automatically uses native-task AEA within CASA scientific value constraints; inspect `aea_modes` and `aea_decisions`. The separate AEA `ExpectedRuntime` accepts a frozen classifier/policy manifest and feature callbacks; see `docs/integrated_research_runtime.md`. It does not convert arbitrary live data into validated model inputs.

A browser-capable external agent can obtain public broker data when authorized, verify its source/IDs/times, then call the public object tools. It must not bypass authorization or submit private coordinates. Lasair is optional; missing access is recorded as not configured. An MCP or HTTP transport can wrap these ten local functions independently; no transport server is included or running in this release.

### Public coronagraph follow-up

```python
api.call("discover_coronagraph", {"cycle": 1, "local_budget": 15, "local_targets": 3})
items = api.call("list_coronagraph", {"camera": "all", "limit": 10})["result"]["items"]
if items:
    api.call("get_coronagraph_review", {"candidate_id": items[0]["candidate_id"]})
api.call("get_cycle", {"cycle": 1, "workspace": "coronagraph"})
api.call("discover_coronagraph", {"cycle": 2, "fetch": False, "local_budget": 15, "local_targets": 3})
```

Local budget is a separate integer resource (0–128), not HTTP requests or measured CPU time. The scheduler checks integrity, measured trajectory and native-frame photometry; XMO locally checks multi-night evidence. Unavailable native evidence may be retried up to three total attempts across cycles. All task receipts are bound to the candidate payload version. Predicted positions never count as measured peaks. Native remeasurement uses the same exposures, not independent detections. Stellar and known-solar-system clearance, active exposure selection and learned detector admission are not part of this scheduler. All outputs remain research-only.

## Joint mission (API 1.2)

Call run_mission with cycle, mission_budget, http_limit and per_host; fetch_corona defaults to true. The joint workspace is discovery. Read alert candidates with list_candidates and coronagraph candidates with list_coronagraph(workspace="discovery"); use get_coronagraph_review with the same workspace. The mission_plan records the frozen allocation and mission_accounting records actual charged logical units. Both kinds of tasks share the HTTP ledger. The logical budget is a design unit, not measured seconds. Acquisition stages may still contend for HTTP capacity; coverage failures remain explicit. Private XMO is available only via local integrated_runtime CLI with --mission-budget and --xmo-root or --fetch-xmo.
