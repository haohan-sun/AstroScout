"""Read-only review of the numbered private candidate archive.

Ratings are triage priorities, not calibrated discovery probabilities.
No network request, remote write, or discovery submission is made here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

UTC = timezone.utc
POLICY = "candidate-review-v1"
REQUIRED = ("image", "history", "identity", "minor_planet", "non_detection", "tns")
TNS_NAME = re.compile(r"(?:AT |SN )?\d{4}[a-z]+")
OID = re.compile(r"(?:ZTF\d{2}[a-z]{7}|[0-9]{12,24})")
ALIAS = re.compile(r"AS-\d{3,}")
TERMINAL = {"R", "D", "P"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def source_version(rows, survey):
    """Hash exact observation identities and content; a corrected row invalidates checks."""
    key = "candid" if survey.lower() == "ztf" else "r:diaSourceId"
    unique = {}
    for row in rows:
        v = row.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, str)) or not re.fullmatch(r"\d+", str(v)):
            raise ValueError("inexact source identity")
        normalized = dict(row, **{key: str(v)})
        object_key = "oid" if survey.lower() == "ztf" else "r:diaObjectId"
        if object_key in normalized:
            obj = normalized[object_key]
            if isinstance(obj, bool) or not isinstance(obj, (int, str)):
                raise ValueError("inexact object identity")
            normalized[object_key] = str(obj)
        h = digest(normalized)
        if str(v) in unique and unique[str(v)] != h:
            raise ValueError("conflicting duplicate source")
        unique[str(v)] = h
    return digest(sorted(unique.items()))


def instant(value):
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("timezone required")
    return t.astimezone(UTC)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}


def index(root):
    with (root / "targets.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    aliases, objects = set(), set()
    for row in rows:
        a, oid, folder = row["AS_alias"], row["object_id"], row["folder"]
        if (not ALIAS.fullmatch(a) or not OID.fullmatch(oid) or folder != a + "_" + oid
                or a in aliases or oid in objects or row["survey"].lower() not in ("ztf", "rubin")):
            raise ValueError("invalid or duplicate numbered target")
        if (row["survey"].lower() == "ztf") != oid.startswith("ZTF"):
            raise ValueError("survey/object mismatch")
        p = root / folder
        if not p.is_dir() or p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError("unsafe or missing candidate folder")
        aliases.add(a)
        objects.add(oid)
    return rows


def admissible(check, version, oid, now, max_age_hours):
    """Only explicit, attributable, version-scoped evidence can establish a result."""
    if not isinstance(check, dict) or check.get("version") != version or check.get("oid") != oid:
        return False
    if not isinstance(check.get("provider"), str) or not check["provider"].strip():
        return False
    if not re.fullmatch(r"[a-f0-9]{64}", str(check.get("response_sha256", ""))):
        return False
    if not isinstance(check.get("reference"), str) or not check["reference"].strip():
        return False
    try:
        age = (now - instant(check["checked_utc"])).total_seconds() / 3600
        return 0 <= age <= max_age_hours
    except (KeyError, ValueError, AttributeError, TypeError):
        return False


def decide(row, snapshot, evidence, *, now, max_age_hours=24):
    alias, oid, survey = row["AS_alias"], row["object_id"], row["survey"]
    out = {"alias": alias, "oid": oid, "survey": survey, "policy": POLICY,
           "archive_status": row.get("status"), "grade": "C", "decision": "followup",
           "missing": list(REQUIRED), "version": None, "report_allowed": False}
    prior = row.get("external_TNS", "").strip()
    # Preserve recorded historical dispositions without manufacturing a new confirmation.
    if row.get("status") == "externally_reported" and TNS_NAME.fullmatch(prior):
        out.update(grade="R", decision="recorded_external_report", tns_name=prior)
        return out
    if row.get("status") in ("excluded", "rejected", "confirmed_excluded"):
        out.update(decision="preserve_archive_exclusion")
        return out
    if not isinstance(snapshot, dict) or snapshot.get("oid") != oid or not snapshot.get("rows"):
        out.update(decision="missing_snapshot")
        return out
    try:
        rows = snapshot["rows"]
        object_key = "oid" if survey.lower() == "ztf" else "r:diaObjectId"
        if any((object_key in r and str(r[object_key]) != oid)
               or (survey.lower() == "rubin" and object_key not in r) for r in rows):
            raise ValueError("snapshot identity mismatch")
        v = source_version(rows, survey)
    except (TypeError, ValueError, AttributeError):
        out.update(decision="invalid_snapshot")
        return out
    out["version"] = v
    checks = evidence.get("checks", {}) if isinstance(evidence, dict) else {}
    if not isinstance(checks, dict):
        checks = {}
    valid = {k: c for k, c in checks.items() if admissible(c, v, oid, now, max_age_hours)}
    tns = valid.get("tns", {})
    # A nearby coordinate match or broker mirror alone does not identify an event.
    authoritative = tns.get("provider") in ("official_api", "official_public_web")
    if (authoritative and tns.get("state") == "same_event"
            and tns.get("identity_verified") is True
            and TNS_NAME.fullmatch(str(tns.get("tns_name", "")))):
        owned = tns.get("our_submission_verified") is True
        out.update(grade="P" if owned else "R", decision="confirmed_our_report" if owned else
                   "confirmed_external_report", tns_name=tns["tns_name"], missing=[])
        return out
    # Terminal rejection requires affirmative, attributable event-level proof.
    exclusion = valid.get("exclusion", {})
    if (exclusion.get("state") == "confirmed" and exclusion.get("identity_verified") is True
            and exclusion.get("kind") in ("artifact", "moving_object", "known_nonreportable_event")):
        out.update(grade="D", decision="confirmed_exclusion", exclusion=exclusion["kind"], missing=[])
        return out
    review = snapshot.get("review") or {}
    nights = review.get("independent_nights", review.get("quality_nights", 0))
    pos = review.get("position") or snapshot.get("position") or {}
    offset = pos.get("max_offset_arcsec")
    good = (isinstance(nights, int) and not isinstance(nights, bool) and nights >= 2
            and isinstance(offset, (int, float)) and not isinstance(offset, bool)
            and math.isfinite(offset) and 0 <= offset <= .8)
    pass_states = {"image": "point_source_verified", "history": "event_verified",
                   "identity": "reportable_event", "minor_planet": "no_match_verified",
                   "non_detection": "verified", "tns": "no_match"}
    missing = [k for k in REQUIRED if valid.get(k, {}).get("state") != pass_states[k]]
    if not authoritative and "tns" not in missing:
        missing.append("tns")
    # TNS no-match has a much shorter lifetime than other evidence.
    if not admissible(tns, v, oid, now, min(0.25, max_age_hours)) and "tns" not in missing:
        missing.append("tns")
    out["missing"] = sorted(missing)
    try:
        fresh = 0 <= (now - instant(snapshot["fetched_utc"])).total_seconds() <= 86400
    except (KeyError, ValueError, TypeError, AttributeError):
        fresh = False
    if good and review.get("disposition") == "review":
        out.update(grade="A" if fresh else "B", decision="followup")
        if not missing and fresh:
            out.update(grade="S", decision="prepare_report", report_allowed=True)
    elif review.get("quality_rows", 0):
        out.update(grade="B")
    if not fresh:
        out["stale_snapshot"] = True
    return out


def run(root, *, now, max_age_hours=24):
    results = []
    for row in index(root):
        folder = root / row["folder"]
        snapshot = read_json(folder / "cloud-followup" / "latest.json")
        evidence = read_json(folder / "autonomous-review" / "evidence.json")
        results.append(decide(row, snapshot, evidence, now=now, max_age_hours=max_age_hours))
    # Terminal records are not selected for regular rechecks. S still needs final duplicate check.
    queues = sorted((r for r in results if r["grade"] not in TERMINAL and
                     r["decision"] != "preserve_archive_exclusion"),
                    key=lambda r: ("SABC".index(r["grade"]), int(r["alias"][3:])))
    return {"policy": POLICY, "as_of": now.isoformat(), "counts": dict(Counter(r["grade"] for r in results)),
            "targets": results, "recheck_queue": [r["alias"] for r in queues],
            "report_preparation_queue": [r["alias"] for r in results if r["report_allowed"]],
            "submitted": 0}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-age-hours", type=float, default=24)
    a = p.parse_args(argv)
    if not math.isfinite(a.max_age_hours) or not 0 < a.max_age_hours <= 24:
        p.error("evidence age must be in (0, 24] hours")
    if a.output.exists() or a.output.resolve().is_relative_to(a.archive.resolve()):
        p.error("output must be a new path outside the private archive")
    result = run(a.archive, now=datetime.now(UTC), max_age_hours=a.max_age_hours)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({"counts": result["counts"], "submitted": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
