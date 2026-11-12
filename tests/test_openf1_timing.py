from datetime import datetime, timezone
import time

from fastapi.testclient import TestClient
import pytest


def fixture_fetch(resource, **params):
    day = "2025-05-24T14:"
    if resource == "meetings":
        return [dict(year=2025, meeting_key=1261, meeting_name="Monaco Grand Prix", location="Monaco",
                     date_start="2025-05-23T11:30:00+00:00", date_end="2025-05-25T15:00:00+00:00"),
                dict(year=2025, meeting_key=1300, meeting_name="Pre-Season Testing", location="Bahrain",
                     date_start="2025-02-24T14:00:00+00:00", date_end="2025-02-25T15:00:00+00:00")]
    if resource == "sessions":
        return [dict(session_name="Qualifying", session_key=9975, date_start=day + "00:00+00:00",
                     date_end=day + "59:00+00:00"),
                dict(session_name="Race", session_key=9979, date_start="2025-05-25T13:00:00+00:00",
                     date_end="2025-05-25T15:00:00+00:00")]
    assert params == {"session_key": 9975}
    if resource == "drivers":
        return [dict(driver_number=4, name_acronym="NOR", full_name="Lando Norris", team_name="McLaren",
                     team_colour="FF8000")]
    if resource == "stints":
        return [dict(driver_number=4, stint_number=1, compound="SOFT", lap_start=1, lap_end=6, tyre_age_at_start=2)]
    if resource == "laps":
        return [dict(driver_number=4, lap_number=lap, lap_duration=72, duration_sector_1=22,
                     duration_sector_2=25, duration_sector_3=25, is_pit_out_lap=False,
                     date_start=day + minute + ":00+00:00")
                for lap, minute in enumerate(("01", "04", "12", "22", "34", "44"), 1)]
    if resource == "race_control":
        return [dict(category="SessionStatus", message=f"SESSION {action}", qualifying_phase=phase,
                     date=day + minute + ":00+00:00")
                for minute, action, phase in [("00", "STARTED", 1), ("10", "ABORTED", 1),
                                              ("20", "STARTED", 1), ("25", "FINISHED", 1),
                                              ("30", "STARTED", 2), ("39", "FINISHED", 2),
                                              ("40", "STARTED", 3), ("50", "FINISHED", 3)]] + [
            dict(message="CAR 4 (NOR) TIME 1:12.000 DELETED - TRACK LIMITS LAP 2 14:05:12",
                 date=day + "06:00+00:00"),
        ]
    if resource == "session_result":
        return [dict(driver_number=4, duration=[72.015, 71.1, None])]
    raise AssertionError(resource)


def test_openf1_sources_phase_stint_and_conservative_timing_evidence():
    from race_strategy.openf1_timing import OpenF1Archive

    archive = OpenF1Archive(fixture_fetch, now=lambda: datetime(2025, 5, 26, tzinfo=timezone.utc))
    meeting, = archive.meetings(2025)
    weekend, snapshot = archive.prepare(meeting)
    assert meeting == dict(year=2025, meeting_key=1261, event="Monaco Grand Prix", location="Monaco",
                           date="2025-05-25")
    assert weekend["sessions"] == [dict(code="Q", date="2025-05-24", laps=6)]
    assert weekend["missing"] == ["FP1", "FP2", "FP3"]
    assert snapshot["source"] == "OpenF1"
    assert snapshot["qualifying_results"] == {"NOR": [72.015, 71.1, None]}
    laps = snapshot["sessions"]["Q"]["NOR"]
    assert [lap[12] if len(lap) == 13 else None for lap in laps] == ["Q1", "Q1", None, "Q1", "Q2", "Q3"]
    assert [lap[3] for lap in laps] == [3, 4, 5, 6, 7, 8]
    assert laps[0][5:12] == [None, None, False, False, None, None, True]
    assert laps[1][6] is True
    assert [lap[11] for lap in laps] == [True, False, False, True, True, False]


def test_openf1_route_shares_completed_result_and_rejects_unknown_keys():
    from race_strategy.openf1_timing import OpenF1Archive
    from race_strategy.service import create_app

    calls = []

    def record(resource, **params):
        calls.append(resource)
        return fixture_fetch(resource, **params)

    archive = OpenF1Archive(record, now=lambda: datetime(2025, 5, 26, tzinfo=timezone.utc))
    with TestClient(create_app(openf1=archive)) as client:
        path = "/api/timing/meetings/2025/1261"
        assert client.get("/api/timing/meetings/2025").json()["meetings"][0]["meeting_key"] == 1261
        assert client.post("/api/timing/meetings/2025/1262").status_code == 404
        response = client.post(path)
        for _ in range(30):
            if response.status_code != 202:
                break
            time.sleep(0.01)
            response = client.get(path)
        assert response.status_code == 200
        assert response.json()["status"] == "ready"
        assert client.post(path).json() == response.json()
        assert calls.count("sessions") == calls.count("meetings") == 1


def test_archive_reloads_evicted_weekends_and_keeps_recent_results():
    from race_strategy.openf1_timing import ArchiveUnavailable, TimingJobs

    calls = []

    class Archive:
        def prepare(self, meeting):
            key = meeting["meeting_key"]
            calls.append(key)
            if key == 1307:
                raise ArchiveUnavailable("Source unavailable")
            return {**meeting, "missing": []}, {"evidence_complete": True}

    jobs = TimingJobs(Archive())

    def request(key):
        identity = (2025, key)
        result = jobs.lookup(identity, {"meeting_key": key})
        deadline = time.monotonic() + 2
        while result["status"] == "pending" and time.monotonic() < deadline:
            time.sleep(0.005)
            result = jobs.lookup(identity)
        return result

    try:
        for key in range(1301, 1306):
            assert request(key)["status"] == "ready"
        assert request(1301)["status"] == "ready"  # A cache hit keeps this weekend recent.
        assert request(1306)["status"] == "ready"
        assert jobs.lookup((2025, 1302)) is None
        assert request(1307)["status"] == "failed"
        assert jobs.lookup((2025, 1303))["status"] == "ready"
        assert request(1302)["status"] == "ready"
        assert calls == [1301, 1302, 1303, 1304, 1305, 1306, 1307, 1302]
    finally:
        jobs.pool.shutdown()


def test_archive_queue_deduplicates_a_request_while_both_slots_are_in_use():
    from threading import Event
    from race_strategy.openf1_timing import ArchiveUnavailable, TimingJobs

    unblock = Event()
    calls = []

    class Archive:
        def prepare(self, meeting):
            unblock.wait(2)
            calls.append(meeting["meeting_key"])
            return {**meeting, "missing": []}, {"evidence_complete": True}

    jobs = TimingJobs(Archive())
    try:
        for key in (1301, 1302, 1301):
            assert jobs.lookup((2025, key), {"meeting_key": key})["status"] == "pending"
        with pytest.raises(ArchiveUnavailable, match="busy"):
            jobs.lookup((2025, 1303), {"meeting_key": 1303})
    finally:
        unblock.set()
        jobs.pool.shutdown()

    assert calls == [1301, 1302]


def test_openf1_keeps_timing_when_supporting_archive_requests_fail():
    from race_strategy.openf1_timing import ArchiveUnavailable, OpenF1Archive

    def fetch(resource, **params):
        if resource in {"stints", "race_control"}:
            raise ArchiveUnavailable("The supporting feed is temporarily unavailable.")
        return fixture_fetch(resource, **params)

    archive = OpenF1Archive(fetch, now=lambda: datetime(2025, 5, 26, tzinfo=timezone.utc))
    meeting, = archive.meetings(2025)

    _, snapshot = archive.prepare(meeting)

    laps = snapshot["sessions"]["Q"]["NOR"]
    assert len(laps) == 6
    assert all(lap[1:5] == [None, None, None, 72] for lap in laps)
    assert all(lap[11:] == [False] for lap in laps)
    assert snapshot["qualifying_results"]["NOR"] == [72.015, 71.1, None]


def test_openf1_waits_for_the_public_archive_before_requesting_laps():
    from race_strategy.openf1_timing import ArchiveUnavailable, OpenF1Archive

    def fetch(resource, **params):
        assert resource in {"meetings", "sessions"}
        return fixture_fetch(resource, **params)

    archive = OpenF1Archive(fetch, now=lambda: datetime(2025, 5, 24, 15, 28, tzinfo=timezone.utc))
    meeting, = archive.meetings(2025)

    with pytest.raises(ArchiveUnavailable, match="30 minutes"):
        archive.prepare(meeting)


def test_openf1_background_fetch_waits_out_the_rolling_limit_without_holding_lock(monkeypatch):
    from io import BytesIO

    from race_strategy import openf1_timing

    fetch = openf1_timing.OpenF1HTTP()
    fetch.starts.extend(range(30))
    clock = [50]
    waits = []

    def sleep(delay):
        assert not fetch.lock.locked()
        waits.append(delay)
        clock[0] += delay

    monkeypatch.setattr(openf1_timing.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(openf1_timing.time, "sleep", sleep)
    monkeypatch.setattr(openf1_timing, "urlopen", lambda *_args, **_kwargs: BytesIO(b"[]"))

    assert fetch("laps", session_key=9975) == []
    assert waits == [10]
