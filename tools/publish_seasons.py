"""Build small observed race summaries. This command reads an offline OpenF1 cache."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median
import re
import time
from urllib.error import HTTPError
from urllib.request import urlopen

TRACKS = {
    "2": "silverstone",
    "4": "budapest",
    "6": "imola",
    "7": "spa",
    "9": "austin",
    "10": "melbourne",
    "12": "sepang",
    "14": "interlagos",
    "15": "barcelona",
    "19": "spielberg",
    "22": "monaco",
    "23": "montreal",
    "39": "monza",
    "46": "suzuka",
    "49": "shanghai",
    "55": "zandvoort",
    "61": "singapore",
    "63": "sakhir",
    "65": "mexico",
    "70": "yas",
    "144": "baku",
    "149": "jeddah",
    "150": "lusail",
    "151": "miami",
    "152": "vegas",
    "153": "madrid"
}
YEARS = (2026, 2025)
TYRES = {"SOFT": "S", "MEDIUM": "M", "HARD": "H", "INTERMEDIATE": "I", "WET": "W"}


def rows(folder, path, query, download):
    source = folder / path
    if download and not source.exists():
        time.sleep(2.3)
        try:
            with urlopen("https://api.openf1.org/v1/" + query, timeout=30) as response:
                payload = json.load(response)
        except HTTPError as exc:
            if exc.code == 404:
                return []
            raise
        if isinstance(payload, list) and payload:
            source.write_text(json.dumps(payload), encoding="utf8")
    return json.loads(source.read_text(encoding="utf-8-sig")) if source.exists() else []


def summarise(session, laps, stints, drivers):
    sid = session["session_key"]
    if any(row["session_key"] != sid for group in (laps, stints, drivers) for row in group):
        raise ValueError("Session mismatch")
    by_number = {row["driver_number"]: row["name_acronym"] for row in drivers
                 if re.fullmatch("[A-Z]{3}", row.get("name_acronym") or "")}
    timing = defaultdict(dict)
    for row in laps:
        number, lap = row["driver_number"], row["lap_number"]
        if number in by_number and lap and lap > 0:
            timing[number][lap] = row
    if len(timing) < 8:
        return None
    sets = defaultdict(list)
    for stint in stints:
        start, number = stint["lap_start"], stint["driver_number"]
        if start and start > 0 and number in timing and start <= max(timing[number]):
            sets[number].append([start, TYRES.get(stint["compound"], "?")])
    result = {}
    for number, times in timing.items():
        timed = [row["lap_duration"] for row in times.values()
                 if row.get("lap_duration") and math.isfinite(row["lap_duration"])
                 and row["lap_duration"] > 0]
        if not timed:
            continue
        result[by_number[number]] = {"sets": sorted(sets[number]), "timed": len(timed), "through": max(times),
                                     "best": round(min(timed), 3), "median": round(median(timed), 3)}
    if len(result) < 8 or sum(x["timed"] for x in result.values()) < 100:
        return None
    return {"session": sid, "date": session["date_start"][:10], "location": session["location"],
            "drivers": dict(sorted(result.items()))}


def build(cache, download=False):
    archive = {}
    for year in YEARS:
        calendar = rows(cache, f"sessions-{year}.json", f"sessions?year={year}&session_name=Race", download)
        for session in calendar:
            key = TRACKS.get(str(session["circuit_key"]))
            if not key or session["year"] != year or session["session_name"] != "Race":
                continue
            sid = session["session_key"]
            parts = []
            for kind in ("laps", "stints", "drivers"):
                data = rows(cache, f"{kind}-{sid}.json", f"{kind}?session_key={sid}", download)
                if not data:
                    break
                parts.append(data)
            event = summarise(session, *parts) if len(parts) == 3 else None
            if event:
                archive.setdefault(key, {})[str(year)] = event
            else:
                print("Missing or insufficient timing", year, key, sid)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch missing historical sessions only")
    parser.add_argument("--output", type=Path, default=Path("frontend/public/pit-wall/v1/seasons.json"))
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    seasons = build(args.cache, args.download)
    if not all(any(str(year) in item for item in seasons.values()) for year in YEARS):
        raise ValueError("Both seasons must contain verified timing")
    for y in YEARS:
        print(y, sum(str(y) in item for item in seasons.values()), "races")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(json.dumps(seasons, separators=(",", ":"), sort_keys=True).encode("utf8"))
