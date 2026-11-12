"""Publish saved practice and qualifying timing from locally prepared weekends."""

import argparse
import json
from pathlib import Path

from race_strategy.features import clean_laps
from race_strategy.weekend import atomic_json, digest, validate_bundle


TIMING_FIELDS = (
    "lap", "stint", "compound", "tyre_age", "seconds", "accurate", "deleted",
    "pit_in", "pit_out", "track_status", "fresh",
)


def publish_weekend_timing(source_dir, output_dir):
    output_dir = Path(output_dir)
    entries = []
    for path in sorted(Path(source_dir).glob("*/weekend.json")):
        bundle = validate_bundle(json.loads(path.read_text(encoding="utf-8")))
        sessions = {session["code"]: {} for session in bundle["sessions"]}
        eligible = {id(lap) for lap in clean_laps(bundle["laps"])}

        for lap in sorted(bundle["laps"], key=lambda row: (row["driver"], row["lap"])):
            driver_laps = sessions[lap["session"]].setdefault(lap["driver"], [])
            fields = [*(lap.get(field) for field in TIMING_FIELDS), id(lap) in eligible]
            if lap["session"] == "Q" and lap.get("phase") in ("Q1", "Q2", "Q3"):
                fields.append(lap["phase"])
            driver_laps.append(fields)

        drivers = {
            driver["code"]: {field: driver.get(field) for field in ("name", "team", "color")}
            for driver in bundle["drivers"]
        }
        snapshot = dict(schema_version=1, drivers=drivers, sessions=sessions)
        filename = f"{bundle['year']}-{bundle['round']}-{digest(snapshot)[:12]}.json"
        atomic_json(output_dir / filename, snapshot)
        entries.append({key: bundle[key] for key in ("year", "round", "event", "location", "date")} | {
            "file": filename,
            "sessions": [
                dict(code=session["code"], date=session["end"][:10], laps=session["laps"])
                for session in bundle["sessions"]
            ],
            "missing": [session["code"] for session in bundle["missing_sessions"]],
        })

    if not entries:
        raise ValueError("No prepared weekends to publish")
    index = output_dir / "index.json"
    atomic_json(index, dict(schema_version=1, weekends=sorted(
        entries, key=lambda entry: (entry["year"], entry["round"]), reverse=True,
    )))
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Prepared directory containing year-round/weekend.json")
    parser.add_argument("destination", type=Path, help="Public timing sample directory")
    args = parser.parse_args()
    print(publish_weekend_timing(args.source, args.destination))
