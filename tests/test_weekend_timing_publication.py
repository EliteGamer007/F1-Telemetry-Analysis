import json

from tools.publish_weekend_timing import publish_weekend_timing


def test_timing_export_preserves_observations_and_marks_existing_clean_filter(tmp_path):
    source = tmp_path / "prepared" / "2026-4"
    source.mkdir(parents=True)
    valid_lap = dict(driver="VER", session="FP1", lap=1, stint=1, compound="MEDIUM",
                     tyre_age=2, seconds=90.123, accurate=True, deleted=None, pit_in=False,
                     pit_out=False, track_status="1", fresh=False, private_telemetry=[1, 2, 3])
    bundle = dict(year=2026, round=4, event="Miami Grand Prix", location="Miami Gardens",
                  date="2026-05-03", format="sprint_qualifying", cutoff="2026-05-01T18:00:00Z",
                  sessions=[dict(code="FP1", end="2026-05-01T18:00:00Z", laps=3),
                            dict(code="Q", end="2026-05-01T18:00:00Z", laps=2)],
                  missing_sessions=[],
                  drivers=[dict(code="VER", name="Max Verstappen", team="Red Bull", color="#3671C6")],
                  laps=[valid_lap, dict(valid_lap, lap=2, pit_in=None, deleted=False),
                        dict(valid_lap, lap=3, seconds=None, pit_out=True),
                        dict(valid_lap, session="Q", phase="Q2"), dict(valid_lap, session="Q", lap=2)])
    (source / "weekend.json").write_text(json.dumps(bundle), encoding="utf-8")
    output = tmp_path / "public"

    index = json.loads(publish_weekend_timing(source.parent, output).read_text(encoding="utf-8"))
    entry = index["weekends"][0]
    data = json.loads((output / entry["file"]).read_text(encoding="utf-8"))
    laps = data["sessions"]["FP1"]["VER"]

    assert entry["sessions"] == [{"code": "FP1", "date": "2026-05-01", "laps": 3},
                                 {"code": "Q", "date": "2026-05-01", "laps": 2}]
    assert entry["missing"] == []
    assert laps == [
        [1, 1, "MEDIUM", 2, 90.123, True, None, False, False, "1", False, True],
        [2, 1, "MEDIUM", 2, 90.123, True, False, None, False, "1", False, False],
        [3, 1, "MEDIUM", 2, None, True, None, False, True, "1", False, False],
    ]
    assert data["sessions"]["Q"]["VER"] == [
        [1, 1, "MEDIUM", 2, 90.123, True, None, False, False, "1", False, True, "Q2"],
        [2, 1, "MEDIUM", 2, 90.123, True, None, False, False, "1", False, True],
    ]
    assert "private_telemetry" not in json.dumps(data)
