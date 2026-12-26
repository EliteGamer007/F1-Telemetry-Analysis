"""The season comparison is derived from observed timing only."""
import pytest

from tools.publish_seasons import summarise


def test_recorded_timing_preserves_gaps_and_deduplicates_lap_numbers():
    meeting = {"session_key": 81, "date_start": "2026-05-03T12:00:00", "location": "Miami Gardens"}
    codes = ["VER", "HAM", "LEC", "RUS", "NOR", "PIA", "HAD", "ANT"]
    drivers = [dict(session_key=81, name_acronym=code, driver_number=i) for i, code in enumerate(codes)]
    laps = [dict(session_key=81, driver_number=i, lap_number=lap, lap_duration=90+lap)
            for i in range(8) for lap in range(1, 16)]
    laps[0]["lap_duration"] = None
    laps.extend([laps[1], dict(laps[2], driver_number=99)])
    stints = [dict(session_key=81, driver_number=0, lap_start=lap, compound=tyre)
              for lap, tyre in [(1, "MEDIUM"), (8, "UNKNOWN"), (22, "SOFT")]]
    event = summarise(meeting, laps, stints, drivers)
    assert event["date"] == "2026-05-03"
    assert event["drivers"]["VER"] == {
        "timed": 14, "through": 15, "median": 98.5, "best": 92, "sets": [[1, "M"], [8, "?"]]
    }
    assert len(event["drivers"]) == 8
    assert summarise(meeting, laps[:40], stints, drivers) is None


def test_sessions_cannot_be_combined_by_accident():
    with pytest.raises(ValueError, match="Session mismatch"):
        summarise({"session_key": 81}, [{"session_key": 82}], [], [])
