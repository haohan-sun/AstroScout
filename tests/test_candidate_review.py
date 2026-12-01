"""Synthetic policy experiments: do not interpret as astronomical precision."""
import csv
import json
import tempfile
import unittest
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
from astroscout.candidate_review import decide, source_version, run, REQUIRED

NOW = datetime(2026, 12, 2, tzinfo=timezone.utc)
OID = "171000000000000001"
ROW = {"AS_alias": "AS-001", "object_id": OID, "folder": "AS-001_" + OID,
       "survey": "Rubin", "status": "followup_unresolved", "external_TNS": ""}
ROWS = [{"r:diaObjectId": OID, "r:diaSourceId": "171000000000000002"},
        {"r:diaObjectId": OID, "r:diaSourceId": "171000000000000003"}]
SNAP = {"oid": OID, "rows": ROWS, "fetched_utc": NOW.isoformat(),
        "review": {"disposition": "review", "independent_nights": 2,
                   "position": {"max_offset_arcsec": .2}, "quality_rows": 2}}
V = source_version(ROWS, "Rubin")
STATES = dict(zip(REQUIRED, ("point_source_verified", "event_verified",
    "reportable_event", "no_match_verified", "verified", "no_match")))


def record(k, state=None, **extra):
    return {"state": state or STATES[k], "oid": OID, "version": V,
            "checked_utc": NOW.isoformat(), "provider": "official_api" if k == "tns" else "synthetic",
            "reference": "synthetic-fixture", "response_sha256": "a" * 64, **extra}


def complete():
    return {"checks": {k: record(k) for k in REQUIRED}}


def evaluate(e=None, snap=None, row=None):
    return decide(row or ROW, snap or SNAP, e or {}, now=NOW)


class PolicyTests(unittest.TestCase):
    def test_complete(self):
        self.assertEqual(evaluate(complete())["grade"], "S")

    def test_missing_evidence(self):
        self.assertEqual(evaluate()["grade"], "A")
        for key in REQUIRED:
            ev = complete()
            del ev["checks"][key]
            self.assertFalse(evaluate(ev)["report_allowed"])

    def test_failures_and_mirrors(self):
        for state in ("unavailable", "rate_limited", "mirror_no_match_only", "nearby_objects", "match"):
            ev = complete()
            ev["checks"]["tns"]["state"] = state
            self.assertEqual(evaluate(ev)["grade"], "A")
        ev = complete()
        ev["checks"]["tns"]["provider"] = "broker_mirror"
        self.assertFalse(evaluate(ev)["report_allowed"])

    def test_version_and_age(self):
        ev = complete()
        ev["checks"]["tns"]["checked_utc"] = (NOW - timedelta(minutes=16)).isoformat()
        self.assertEqual(evaluate(ev)["grade"], "A")
        ev = complete()
        ev["checks"]["image"]["version"] = "wrong"
        self.assertFalse(evaluate(ev)["report_allowed"])
        changed = dict(SNAP, rows=ROWS + [{"r:diaObjectId": OID, "r:diaSourceId": "171000000000000004"}])
        self.assertFalse(evaluate(complete(), changed)["report_allowed"])

    def test_exact_identity(self):
        ev = complete()
        ev["checks"]["tns"] = record("tns", "same_event", tns_name="AT 2026abc", identity_verified=True)
        self.assertEqual(evaluate(ev)["grade"], "R")
        ev["checks"]["tns"]["identity_verified"] = False
        self.assertEqual(evaluate(ev)["grade"], "A")
        ev["checks"]["tns"].update(identity_verified=True, our_submission_verified=True)
        self.assertEqual(evaluate(ev)["grade"], "P")

    def test_exclusion(self):
        ev = {"checks": {"exclusion": record("exclusion", "confirmed",
              identity_verified=True, kind="artifact")}}
        self.assertEqual(evaluate(ev)["grade"], "D")
        ev["checks"]["exclusion"]["identity_verified"] = False
        self.assertNotEqual(evaluate(ev)["grade"], "D")

    def test_version_integrity(self):
        self.assertEqual(V, source_version(list(reversed(ROWS)) + [ROWS[0]], "Rubin"))
        with self.assertRaises(ValueError):
            source_version([{"r:diaSourceId": 171000000000000002.0}], "Rubin")
        with self.assertRaises(ValueError):
            source_version(ROWS + [dict(ROWS[0], flux=1)], "Rubin")

    def test_archive_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "targets.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(ROW))
                w.writeheader()
                w.writerow(ROW)
            folder = root / ROW["folder"] / "cloud-followup"
            folder.mkdir(parents=True)
            p = folder / "latest.json"
            p.write_text(json.dumps(SNAP))
            before = p.read_bytes()
            result = run(root, now=NOW)
            self.assertEqual(result["counts"], {"A": 1})
            self.assertEqual(result["recheck_queue"], ["AS-001"])
            self.assertEqual(result["submitted"], 0)
            self.assertEqual(p.read_bytes(), before)

    def test_exhaustive_missing_state_experiment(self):
        # Every combination of the six independent readiness conditions.
        counts = Counter()
        for mask in range(64):
            ev = complete()
            for i, k in enumerate(REQUIRED):
                if mask & (1 << i):
                    ev["checks"][k]["state"] = "unavailable"
            d = evaluate(ev)
            counts[d["grade"]] += 1
            self.assertEqual(d["report_allowed"], mask == 0)
        self.assertEqual(counts, {"S": 1, "A": 63})
        print("Synthetic readiness masks:", dict(counts), "unsafe admissions: 0/63")


if __name__ == "__main__":
    unittest.main(verbosity=2)
