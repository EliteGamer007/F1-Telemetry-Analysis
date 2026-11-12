"""Adapt the public OpenF1 archive to the timing snapshot format."""

from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import logging
import math
import re
from threading import Lock
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from .regimes import utc


SESSION_CODES = {"Practice 1": "FP1", "Practice 2": "FP2", "Practice 3": "FP3", "Qualifying": "Q"}
ARCHIVE_DELAY = timedelta(minutes=30)
PRACTICE_EVIDENCE = (
    "Lap duration matches all three sectors within 5 ms. The lap and the next lap "
    "are consecutive non-out-laps in the same stint. Excludes recorded deletions "
    "and laps overlapping recorded caution periods. Timing accuracy and full track status are unavailable."
)


class ArchiveUnavailable(Exception):
    """A source error that can safely be shown to the visitor."""


class OpenF1HTTP:
    def __init__(self):
        self.lock = Lock()
        self.starts = deque()

    def __call__(self, endpoint, **filters):
        while True:
            with self.lock:
                now = time.monotonic()
                while self.starts and now - self.starts[0] >= 60:
                    self.starts.popleft()
                delay = self.starts[-1] + 0.4 - now if self.starts else 0
                if len(self.starts) >= 30:
                    delay = max(delay, self.starts[0] + 60 - now)
                if delay <= 0:
                    self.starts.append(now)
                    break
            if endpoint == "meetings" and delay > 8:
                raise ArchiveUnavailable("The OpenF1 archive request limit was reached. Retry in a minute.")
            time.sleep(delay)

        url = f"https://api.openf1.org/v1/{endpoint}?{urlencode(filters)}"
        try:
            with urlopen(url, timeout=8) as response:
                raw = response.read(2_000_001)
            if len(raw) > 2_000_000:
                raise ArchiveUnavailable("OpenF1 returned a larger than expected response. Try another weekend.")
            rows = json.loads(raw)
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                raise ArchiveUnavailable("OpenF1 returned an unexpected response. Retry shortly.")
            return rows
        except HTTPError as exc:
            if exc.code in (401, 403):
                raise ArchiveUnavailable("OpenF1 has not made these sessions public yet. Retry after the archive delay.") from exc
            if exc.code == 429:
                raise ArchiveUnavailable("OpenF1 is rate limiting requests. Retry in a minute.") from exc
            if exc.code == 404:
                return []
            raise ArchiveUnavailable("OpenF1 is temporarily unavailable. Retry shortly.") from exc
        except (URLError, TimeoutError, ValueError, OSError) as exc:
            raise ArchiveUnavailable("The OpenF1 archive could not be reached. Retry shortly.") from exc


def source_time(value):
    try:
        return utc(value).timestamp()
    except (ValueError, OverflowError):
        return None


def positive_seconds(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value > 0 else None


def control_evidence(messages):
    """Read named starts and finishes, flags and identifiable lap deletions."""
    phase_starts, phases, cautions, open_cautions = {}, [], [], {}
    deleted, deleted_times, uncertain_drivers = set(), defaultdict(set), set()
    coverage = False
    events = [(source_time(row.get("date")), row) for row in messages]
    for when, row in sorted((event for event in events if event[0] is not None), key=lambda event: event[0]):
        message = (row.get("message") or "").upper()
        flag = row.get("flag")
        scope = row.get("scope") or "Track"
        phase = row.get("qualifying_phase")
        phase_start = message in ("SESSION STARTED", "GREEN LIGHT - PIT EXIT OPEN")
        phase_stop = message in ("SESSION ABORTED", "SESSION FINISHED") or (flag == "CHEQUERED" and scope == "Track")
        if phase in (1, 2, 3):
            if phase_start:
                phase_starts.setdefault(phase, when)
            elif phase_stop and phase in phase_starts:
                phases.append((phase_starts.pop(phase), when, f"Q{phase}"))

        flag_key = (scope, row.get("sector"))
        if flag in ("RED", "YELLOW", "DOUBLE YELLOW"):
            open_cautions.setdefault(flag_key, when)
        elif flag in ("CLEAR", "GREEN") and flag_key in open_cautions:
            cautions.append((open_cautions.pop(flag_key), when))
        if message == "SESSION ABORTED":
            open_cautions.setdefault("suspended", when)
        if row.get("category") == "SafetyCar" and "DEPLOYED" in message:
            open_cautions.setdefault("safety car", when)
        if phase_start or (flag == "GREEN" and scope == "Track"):
            coverage = True
            for key in ("suspended", "safety car"):
                if key in open_cautions:
                    cautions.append((open_cautions.pop(key), when))

        if "DELETED" in message:
            car = re.search(r"\bCAR (\d+)\b", message)
            number = row.get("driver_number") or (int(car[1]) if car else None)
            lap = re.search(r"\bLAP (\d+)\b", message)
            duration = re.search(r"\bTIME (\d+):(\d{2}\.\d+)\b", message)
            lap_number = row.get("lap_number") or (int(lap[1]) if lap else None)
            if number is not None and lap_number is not None:
                deleted.add((number, lap_number))
            elif number is not None and duration:
                deleted_times[number].add(round(int(duration[1]) * 60 + float(duration[2]), 3))
            else:
                uncertain_drivers.add(number)
    cautions.extend((start, float("inf")) for start in open_cautions.values())
    return phases, cautions, coverage, deleted, deleted_times, uncertain_drivers


def session_laps(laps, stints, messages, drivers):
    phases, cautions, coverage, deleted_laps, deleted_times, uncertain_drivers = control_evidence(messages)
    runs = defaultdict(list)
    for row in stints:
        if all(type(row.get(field)) is int for field in ("lap_start", "lap_end", "stint_number")):
            runs[row.get("driver_number")].append(row)

    prepared = {}
    for row in laps:
        number, lap = row.get("driver_number"), row.get("lap_number")
        if number not in drivers or type(lap) is not int or lap <= 0:
            continue
        matches = [run for run in runs[number] if run["lap_start"] <= lap <= run["lap_end"]]
        stint = matches[0] if len(matches) == 1 else {}
        age_at_start = stint.get("tyre_age_at_start")
        age = age_at_start + lap - stint["lap_start"] + 1 if type(age_at_start) is int and age_at_start >= 0 else None
        prepared[number, lap] = row, stint.get("stint_number"), stint.get("compound"), age

    output = defaultdict(list)
    for (number, lap), (row, stint, compound, age) in sorted(prepared.items()):
        seconds = positive_seconds(row.get("lap_duration"))
        sectors = [positive_seconds(row.get(f"duration_sector_{part}")) for part in (1, 2, 3)]
        pit_out = row.get("is_pit_out_lap")
        if type(pit_out) is not bool:
            pit_out = None
        following = prepared.get((number, lap + 1))
        pit_in = False if stint is not None and following and following[1] == stint and following[0].get("is_pit_out_lap") is False else None
        deleted = True if (number, lap) in deleted_laps or (seconds and round(seconds, 3) in deleted_times[number]) else None
        start = source_time(row.get("date_start"))
        clean = bool(
            seconds is not None and 30 < seconds < 240 and all(sectors) and abs(sum(sectors) - seconds) <= 0.005
            and age and compound in ("SOFT", "MEDIUM", "HARD") and pit_in is False and pit_out is False
            and deleted is not True and number not in uncertain_drivers and None not in uncertain_drivers
            and start is not None and coverage
            and not any(start - 1 < end and start + seconds + 1 > begin for begin, end in cautions)
        )
        fields = [lap, stint, compound, age, seconds, None, deleted, pit_in, pit_out, None, None, clean]
        lap_phases = {phase for begin, end, phase in phases if start is not None and begin <= start < end}
        if len(lap_phases) == 1:
            fields.append(lap_phases.pop())
        output[drivers[number]].append(fields)
    return dict(output)


class OpenF1Archive:
    def __init__(self, fetch=None, now=None):
        self.fetch = fetch or OpenF1HTTP()
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.catalogues = {}
        self.catalogue_lock = Lock()

    def meetings(self, year):
        now = self.now()
        if not 2023 <= year <= now.year:
            raise ValueError("OpenF1 archives Grand Prix weekends from 2023 onward.")
        with self.catalogue_lock:
            cached = self.catalogues.get(year)
            if cached and cached[0] > now:
                return cached[1]
            meetings = []
            for row in self.fetch("meetings", year=year):
                name = row.get("meeting_name", "")
                start = source_time(row.get("date_start"))
                if (row.get("year") != year or type(row.get("meeting_key")) is not int
                        or not name.endswith("Grand Prix") or row.get("is_cancelled")
                        or start is None or start >= now.timestamp() or not row.get("date_end")):
                    continue
                meetings.append(dict(meeting_key=row["meeting_key"], year=year, event=name,
                                     location=row.get("location") or "", date=row["date_end"][:10]))
            meetings.sort(key=lambda meeting: meeting["date"], reverse=True)
            self.catalogues[year] = now + timedelta(minutes=10), meetings
            return meetings

    def prepare(self, meeting):
        now = self.now()
        rows = self.fetch("sessions", meeting_key=meeting["meeting_key"])
        sessions, drivers, results = {}, {}, {}
        available = []
        expected = ("FP1", "Q") if any("Sprint" in row.get("session_name", "") for row in rows) else ("FP1", "FP2", "FP3", "Q")
        unavailable = []

        def supporting_data(resource, session_key):
            try:
                return self.fetch(resource, session_key=session_key)
            except ArchiveUnavailable as exc:
                unavailable.append(str(exc))
                return []

        for row in rows:
            code = SESSION_CODES.get(row.get("session_name"))
            key = row.get("session_key")
            end = source_time(row.get("date_end"))
            if (not code or type(key) is not int or row.get("is_cancelled") or end is None
                    or end + ARCHIVE_DELAY.total_seconds() > now.timestamp()):
                continue
            try:
                observations = self.fetch("laps", session_key=key)
                if not observations:
                    continue
                session_drivers = self.fetch("drivers", session_key=key)
            except ArchiveUnavailable as exc:
                unavailable.append(str(exc))
                continue
            stints = supporting_data("stints", key)
            control = supporting_data("race_control", key)

            driver_codes = {}
            for driver in session_drivers:
                label = driver.get("name_acronym")
                if not label or type(driver.get("driver_number")) is not int:
                    continue
                color = driver.get("team_colour") or ""
                driver_codes[driver["driver_number"]] = label
                drivers[label] = dict(name=driver.get("full_name"), team=driver.get("team_name"),
                                      color=f"#{color}" if re.fullmatch(r"[\da-fA-F]{6}", color) else None)

            observations = session_laps(observations, stints, control, driver_codes)
            if observations:
                sessions[code] = observations
                available.append(dict(code=code, date=(row.get("date_start") or row["date_end"])[:10],
                                      laps=sum(map(len, observations.values()))))
            if code == "Q":
                for result in supporting_data("session_result", key):
                    times = result.get("duration")
                    label = driver_codes.get(result.get("driver_number"))
                    if label and isinstance(times, list) and len(times) == 3:
                        results[label] = [positive_seconds(value) for value in times]

        if not sessions:
            message = unavailable[0] if unavailable else "No archived practice or qualifying laps yet. Retry at least 30 minutes after the session ends."
            raise ArchiveUnavailable(message)

        weekend = dict(meeting, sessions=sorted(available, key=lambda row: row["code"]),
                       missing=[code for code in expected if code not in sessions])
        evidence = PRACTICE_EVIDENCE
        if unavailable:
            evidence += " Some supporting data is temporarily unavailable."
        snapshot = dict(schema_version=1, source="OpenF1", evidence=evidence, evidence_complete=not unavailable,
                        drivers=drivers, sessions=sessions, qualifying_results=results)
        return weekend, snapshot


class TimingJobs:
    CACHE_SIZE = 5
    QUEUE_SIZE = 2

    def __init__(self, archive):
        self.archive = archive
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="openf1")
        self.lock = Lock()
        self.pending = set()
        self.completed = OrderedDict()
        self.failures = OrderedDict()

    def _prepare(self, key, meeting):
        try:
            weekend, snapshot = self.archive.prepare(meeting)
            result = dict(status="ready", message="OpenF1 archive timing ready.", weekend=weekend, snapshot=snapshot)
            ttl = 180 if weekend["missing"] or not snapshot["evidence_complete"] else 21_600
        except ArchiveUnavailable as exc:
            result = dict(status="failed", message=str(exc))
            ttl = 60
        except Exception:
            logging.getLogger(__name__).exception("OpenF1 weekend preparation failed")
            result = dict(status="failed", message="OpenF1 timing could not be prepared. Retry in a minute.")
            ttl = 60

        with self.lock:
            self.pending.remove(key)
            cache = self.completed if result["status"] == "ready" else self.failures
            cache[key] = result, time.monotonic() + ttl
            if len(cache) > self.CACHE_SIZE:
                cache.popitem(last=False)

    def lookup(self, key, meeting=None):
        with self.lock:
            if key in self.pending:
                return dict(status="pending", message="Preparing the archived weekend from OpenF1.")
            cache = self.completed if key in self.completed else self.failures
            saved = cache.get(key)
            if saved and (meeting is None or time.monotonic() < saved[1]):
                cache.move_to_end(key)
                return saved[0]
            if meeting is None:
                return None
            if len(self.pending) >= self.QUEUE_SIZE:
                raise ArchiveUnavailable("Weekend preparation is busy. Retry shortly.")
            self.pool.submit(self._prepare, key, meeting)
            self.pending.add(key)
            cache.pop(key, None)
            return dict(status="pending", message="Preparing the archived weekend from OpenF1.")
