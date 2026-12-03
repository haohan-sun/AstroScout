from unittest.mock import patch

from astroscout.bot_runtime import Store, discovery


HOUR = 3600
DAY = 24 * HOUR
BASE = 1_800_000_000


def scan(store, at, ztf_state="ok", rubin_state="ok"):
    ztf = ({"ZTF26abcdefg"}, [{"provider": "alerce", "state": ztf_state}])
    rubin = ({"171145617831100564"}, [{"provider": "fink", "tag": "most_likely_sn", "state": rubin_state}])
    with patch("astroscout.bot_runtime.now", return_value=at), \
            patch("astroscout.survey_engine.discover_ztf", return_value=ztf) as ztf_call, \
            patch("astroscout.survey_engine.discover_rubin", return_value=rubin) as rubin_call:
        discovery(store)
        coverage = store.summary()["scan_coverage"]
    return coverage, ztf_call.call_args.args, rubin_call.call_args.args


def test_initial_failure_preserves_earliest_window_across_restart(tmp_path):
    store = Store(tmp_path)
    try:
        first, _, _ = scan(store, BASE, ztf_state="unavailable")
        assert first["ztf"]["oldest_pending"] == BASE - 6 * HOUR
        assert first["ztf"]["covered_through"] is None
    finally:
        store.close()

    store = Store(tmp_path)
    try:
        recovered, args, _ = scan(store, BASE + HOUR)
        assert args[0].timestamp() == BASE - 6 * HOUR
        assert args[1].timestamp() == BASE
        assert recovered["ztf"]["covered_through"] == BASE
        assert recovered["ztf"]["oldest_pending"] == BASE
        final, _, _ = scan(store, BASE + 2 * HOUR)
        assert final["ztf"]["oldest_pending"] is None
        assert final["ztf"]["covered_through"] == BASE + 2 * HOUR
        assert store.db.execute("SELECT count(*) FROM inbox WHERE survey='ztf'").fetchone()[0] == 1
    finally:
        store.close()


def test_rubin_success_advances_only_tag_scoped_coverage(tmp_path):
    store = Store(tmp_path)
    try:
        first, _, _ = scan(store, BASE)
        assert first["rubin"]["scope"] == "fink_selected_tags"
        assert first["rubin"]["covered_through"] == BASE
        assert store.getmeta("watermark:rubin") is None
        second, _, args = scan(store, BASE + HOUR, rubin_state="budget_limit")
        assert args[0].timestamp() == BASE - HOUR / 2
        assert second["rubin"]["covered_through"] == BASE
        assert second["rubin"]["latest_attempt"]["states"] == {"budget_limit": 1}
        assert second["rubin"]["latest_attempt"]["requests"][0]["tag"] == "most_likely_sn"
        assert second["rubin"]["oldest_pending"] == BASE - HOUR / 2
    finally:
        store.close()


def test_saturated_ztf_retries_a_smaller_oldest_window(tmp_path):
    store = Store(tmp_path)
    try:
        first, _, _ = scan(store, BASE, ztf_state="budget_limit")
        assert first["ztf"]["covered_through"] is None
        recovered, args, _ = scan(store, BASE + HOUR)
        assert args[0].timestamp() == BASE - 6 * HOUR
        assert args[1].timestamp() == BASE - 3 * HOUR
        assert recovered["ztf"]["oldest_pending"] == BASE - 3 * HOUR
        assert recovered["ztf"]["latest_attempt"]["state"] == "ok"
    finally:
        store.close()


def test_retention_gap_stays_visible_after_newer_intervals_succeed(tmp_path):
    store = Store(tmp_path)
    try:
        scan(store, BASE)
        resumed, args, _ = scan(store, BASE + 9 * DAY)
        lower = BASE + 2 * DAY
        gap = [{"start": BASE, "end": lower}]
        assert args[0].timestamp() == lower
        assert resumed["ztf"]["retention_gaps"] == gap
        assert resumed["ztf"]["current_segment_start"] == lower
        assert resumed["ztf"]["covered_through"] == lower + 6 * HOUR
        later, _, _ = scan(store, BASE + 9 * DAY + HOUR)
        assert later["ztf"]["retention_gaps"] == gap
    finally:
        store.close()


def test_empty_provider_receipt_does_not_advise_coverage(tmp_path):
    store = Store(tmp_path)
    try:
        with patch("astroscout.bot_runtime.now", return_value=BASE), \
                patch("astroscout.survey_engine.discover_ztf", return_value=(set(), [])), \
                patch("astroscout.survey_engine.discover_rubin", return_value=(set(), [{"state": "ok"}])):
            discovery(store)
        status = store.scan_coverage("ztf")
        assert status["covered_through"] is None
        assert status["latest_attempt"]["states"] == {"empty_manifest": 1}
        assert status["oldest_pending"] == BASE - 6 * HOUR
    finally:
        store.close()
