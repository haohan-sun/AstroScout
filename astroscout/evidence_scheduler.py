"""Persistent evidence-aware scheduling for bounded transient follow-up.

The scheduler observes only information available at each decision time.
Failed queries do not erase previous verified evidence or imply no match.
No external reports are submitted.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math

UTC = timezone.utc
VERIFIED_TNS = {"match", "no_match"}
VERIFIED_CATALOG = {"match", "no_match"}
VERIFIED_SKYBOT = {"nearby_objects", "no_match"}

def parse_time(value):
    if not value:
        return None
    try:
        t = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return t.astimezone(UTC) if t.tzinfo else None
    except (ValueError, TypeError):
        return None

def source_version(source_ids):
    """Stable exact-ID fingerprint; order and repeated broker records do not matter."""
    ids = set()
    for value in source_ids:
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ValueError("source ID must be an exact integer or string")
        ids.add(str(value))
    return hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest()

def _hours(now, t):
    return max(0.0, (now-t).total_seconds()/3600) if t else math.inf

def _score(value):
    try:
        p = float(value)
        return min(1.0, max(0.0, p/(1.0+abs(p)))) if math.isfinite(p) else 0.0
    except (ValueError, TypeError):
        return 0.0

def plan(jobs, budget, now, *, refresh_hours=12, overdue_hours=24, cadence_hours=2, mode="adaptive"):
    """Return chosen IDs and decision reasons, with finite priority and aging.

    Each job has oid, version, priority, and previous state. New observations
    trigger a refresh unless a retry backoff is active. An oldest-attempt
    overdue queue precedes weighted urgency, preventing persistent high-score
    targets from monopolizing capacity when the workload is serviceable.
    The adaptive policy reserves one eighth of capacity for overdue targets;
    the v1 ablation uses an unconditional overdue queue. Budget counts target
    bundles, not individual network calls. Cadence must match scheduling.
    """
    if now.tzinfo is None or budget < 0 or not 0 < refresh_hours <= overdue_hours or cadence_hours<=0:
        raise ValueError("invalid scheduler parameters")
    if mode not in {"adaptive", "adaptive_v1", "age_only", "event_only"}:
        raise ValueError("unknown mode")
    seen = set()
    candidates = []
    skipped = []
    fairness = []
    for job in jobs:
        oid = str(job["oid"])
        if oid in seen:
            raise ValueError("duplicate target")
        seen.add(oid)
        state = job.get("state") or {}
        previous = parse_time(state.get("last_attempt_utc"))
        next_retry = parse_time(state.get("retry_after_utc"))
        age = _hours(now, previous)
        changed = job["version"] != state.get("attempted_version")
        retry = int(state.get("consecutive_unresolved", 0)) > 0
        if next_retry and now < next_retry:
            skipped.append({"oid":oid,"reason":"retry_backoff"})
            continue
        if not (previous is None or changed or retry or age >= refresh_hours):
            skipped.append({"oid":oid,"reason":"fresh"})
            continue
        overdue = previous is None or age >= overdue_hours
        age_score = min(age/overdue_hours, 1.0)
        priority = _score(job.get("priority",0))
        urgency = (2.0*float(changed)+priority+age_score+0.25*float(retry))
        if mode == "adaptive":
            pending = job["version"] != state.get("last_fully_verified_version")
            # New or not yet verified data outrank periodic refresh; age breaks
            # ties. A small periodic quota protects overdue targets instead of
            # forcing all overdue objects ahead of new observations.
            key = (-float(pending), -float(changed), -min(age/overdue_hours,2.0), -priority, oid)
            if overdue:
                fairness.append((-age, -priority, oid))
        elif mode == "age_only":
            key = (0 if overdue else 1, -age, oid)
        elif mode == "event_only":
            key = (-float(changed), -priority, -age, oid)
        elif overdue:
            key = (0, -age, -priority, oid)
        else:
            key = (1, -urgency, -age, oid)
        candidates.append((key, {"oid":oid,"reason":"never_checked" if previous is None else
                     "overdue" if overdue else "new_observation" if changed else
                     "retry" if retry else "refresh_due","age_hours":None if math.isinf(age) else age,
                     "new_observation":changed,"priority_component":priority}))
    candidates.sort(key=lambda p:p[0])
    if mode=="adaptive":
        tick=int(now.timestamp()//(cadence_hours*3600))
        quota=min(budget,((tick+1)*budget)//8-(tick*budget)//8)
        fair_ids=[oid for _,_,oid in sorted(fairness)[:quota]]
        lookup={row["oid"]:row for _,row in candidates}
        selected=[{**lookup[oid],"reason":"fairness_overdue"} for oid in fair_ids]
        selected.extend(row for _,row in candidates if row["oid"] not in fair_ids and len(selected)<budget)
    else:
        selected=[row for _,row in candidates[:budget]]
    return {"selected":selected,"deferred":len(candidates)-len(selected),
            "skipped":skipped,"budget":budget,"mode":mode}

def _tns_state(check):
    state = check.get("state")
    if state not in VERIFIED_TNS:
        return False
    # A staged positive is evidence of a known report; its no-match is not
    # a live negative. Mirrors and conflicting evidence never count as verified.
    return check.get("authority") in {"official_api","official_public_web","official_staged_csv"} and not (
        state=="no_match" and check.get("authority")=="official_staged_csv")

def update_state(previous, checks, version, now, *, base_retry_hours=2, max_retry_hours=12):
    """Store the latest attempt and separately retain last verified evidence.

    Only the metadata and actual evidence values are retained, never an
    inferred astronomical classification. A prior verified result may be
    stale; consumers must check its timestamp and version.
    """
    if now.tzinfo is None or not 0<base_retry_hours<=max_retry_hours:
        raise ValueError("invalid update parameters")
    previous = previous or {}
    last = dict(previous.get("last_verified") or {})
    outcomes={}
    tns = checks.get("official_tns") or {}
    if tns:
        ok=_tns_state(tns)
        outcomes["tns"]="verified" if ok else "unresolved"
        if ok:
            last["tns"]={"checked_utc":now.isoformat(),"version":version,"evidence":tns}
    # Catalog groups are individually evaluated; missing/outside coverage is
    # not an empty catalog. Do not replace a good result with a later failure.
    for name, attempts in (checks.get("catalog_evidence") or {}).items():
        valid = [x for x in attempts if x.get("state") in VERIFIED_CATALOG and not x.get("truncated",False)]
        outcomes["catalog:"+name]="verified" if valid else (
            "outside_coverage" if attempts and all(x.get("state")=="outside_nominal_coverage" for x in attempts) else "unresolved")
        if valid:
            last["catalog:"+name]={"checked_utc":now.isoformat(),"version":version,"evidence":valid[-1]}
    sky = checks.get("skybot") or {}
    if sky and sky.get("state")!="not_checked":
        ok=sky.get("state") in VERIFIED_SKYBOT
        outcomes["skybot"]="verified" if ok else "unresolved"
        if ok:
            last["skybot"]={"checked_utc":now.isoformat(),"version":version,"evidence":sky}
    unresolved = not outcomes or any(x=="unresolved" for x in outcomes.values())
    failures = int(previous.get("consecutive_unresolved",0))+1 if unresolved else 0
    delay = min(max_retry_hours,base_retry_hours*2**min(max(0,failures-1),12)) if unresolved else 0
    return {"last_attempt_utc":now.isoformat(),"attempted_version":version,
            "consecutive_unresolved":failures,
            "retry_after_utc":(now+timedelta(hours=delay)).isoformat() if unresolved else None,
            "latest_outcomes":outcomes,"last_verified":last,
            "last_fully_verified_utc":now.isoformat() if not unresolved else previous.get("last_fully_verified_utc"),
            "last_fully_verified_version":version if not unresolved else previous.get("last_fully_verified_version")}
