"""The photographer's collector: every sunrise and sunset, a bracket a minute.

Sunrise and sunset come from Open-Meteo for the house (LATITUDE, LONGITUDE:
the lidlesseye-location Secret), fetched each day and kept in DATA/sun.json,
so a day the API is down uses the last answer (the times move a minute or
two a day). The windows (the user, 2026-12-10): sunrise from 30 minutes
before to 10 after, sunset from 15 before to 30 after; the camera faces
north, so the frames are the sky's colour, not the sun.

For each window it holds the camera (lidlesseye's shutter: the live view is
off meanwhile), asks for a bracket at each minute, downloads it into
DATA/raw/<date>/<sunrise|sunset>/<HHMM>/ with the shutter's answer as
shot.json, deletes it from the camera, and lets the hold go. Every bracket is
kept as captured: the processing modules read from here, so any of them can
run again on any day.

Standard library only: it runs on the stock Python image (this file is a
ConfigMap) until the photographer has its own.
"""

import json
import logging
import os
import shutil
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Set as AbstractSet
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo(os.environ.get("TZ", "America/New_York"))
SHUTTER = os.environ.get("SHUTTER", "http://lidlesseye:8090")
DATA = Path(os.environ.get("DATA", "/data"))
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
WINDOWS = {"sunrise": (-30, 10), "sunset": (-15, 30)}  # minutes around the event
HOLD_SPARE = 5  # minutes of hold past the window, in case a shot runs late
SHOT_TIMEOUT = 90

log = logging.getLogger("collect")


@dataclass(frozen=True)
class Window:
    kind: str  # sunrise or sunset
    event: datetime  # the sun on the horizon
    start: datetime
    end: datetime  # exclusive: the last shot is at end - 1 minute

    def minutes(self) -> list[datetime]:
        count = int((self.end - self.start).total_seconds() // 60)
        return [self.start + timedelta(minutes=i) for i in range(count)]


def window(kind: str, event: datetime) -> Window:
    before, after = WINDOWS[kind]
    start = event.replace(second=0, microsecond=0) + timedelta(minutes=before)
    return Window(kind, event, start, start + timedelta(minutes=after - before))


def parse_open_meteo(body: dict) -> dict[str, dict[str, str]]:
    """{"2026-12-11": {"sunrise": "2026-12-11T07:16", "sunset": ...}, ...}"""
    daily = body["daily"]
    return {day: {"sunrise": rise, "sunset": set_}
            for day, rise, set_ in zip(daily["time"], daily["sunrise"], daily["sunset"])}


def fetch_sun(latitude: str, longitude: str) -> dict[str, dict[str, str]]:
    query = urllib.parse.urlencode({"latitude": latitude, "longitude": longitude,
                                    "daily": "sunrise,sunset", "timezone": str(TZ), "forecast_days": 3})
    with urllib.request.urlopen(f"{OPEN_METEO}?{query}", timeout=30) as resp:
        return parse_open_meteo(json.load(resp))


def sun_times(cache: Path, fetch: Callable[[], dict[str, dict[str, str]]]) -> dict[str, dict[str, str]]:
    """Today's and the next days' times; the cache when the API is down."""
    known = json.loads(cache.read_text()) if cache.exists() else {}
    try:
        known.update(fetch())
        cache.write_text(json.dumps(known, indent=1, sort_keys=True))
    except (OSError, ValueError, KeyError) as e:
        log.warning("Open-Meteo unreadable, using the last answer: %s", e)
    return known


def event_on(times: dict[str, dict[str, str]], day: date, kind: str) -> datetime | None:
    """The event on `day`; when only another day is known, its clock time."""
    if (entry := times.get(day.isoformat())) is None:
        if not times:
            return None
        entry = times[max(times)]
    clock = datetime.fromisoformat(entry[kind]).time()
    return datetime.combine(day, clock, tzinfo=TZ)


def next_window(times: dict[str, dict[str, str]], now: datetime,
                done: AbstractSet[tuple[str, date]] = frozenset()) -> Window | None:
    """The window under way or next to come, other than those already done."""
    for offset in range(3):
        day = now.date() + timedelta(days=offset)
        for kind in ("sunrise", "sunset"):
            event = event_on(times, day, kind)
            if event is None or (kind, day) in done:
                continue
            if (w := window(kind, event)).end > now:
                return w
    return None


class Shutter:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")

    def call(self, method: str, path: str, timeout: float = 30) -> bytes:
        req = urllib.request.Request(f"{self.base}{path}", method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()

    def hold(self, minutes: int) -> None:
        self.call("POST", f"/hold?minutes={minutes}")

    def release(self) -> None:
        self.call("DELETE", "/hold")

    def shoot(self) -> dict:
        return json.loads(self.call("POST", "/shoot", timeout=SHOT_TIMEOUT))

    def fetch(self, shot: str, file: str) -> bytes:
        return self.call("GET", f"/shots/{shot}/{file}", timeout=60)

    def forget(self, shot: str) -> None:
        self.call("DELETE", f"/shots/{shot}")


def keep(shutter: Shutter, w: Window, minute: datetime, root: Path) -> Path:
    """One minute's bracket, downloaded whole before it's deleted from the camera."""
    shot = shutter.shoot()
    dest = root / "raw" / w.start.date().isoformat() / w.kind / minute.strftime("%H%M")
    part = dest.with_name(dest.name + ".part")
    part.mkdir(parents=True, exist_ok=True)
    try:
        for file in shot["files"]:
            (part / file).write_bytes(shutter.fetch(shot["shot"], file))
    except (OSError, KeyError):
        shutil.rmtree(part, ignore_errors=True)
        raise
    meta = {**shot, "minute": minute.isoformat(), "kind": w.kind, "event": w.event.isoformat(),
            "offset_minutes": round((minute - w.event).total_seconds() / 60)}
    (part / "shot.json").write_text(json.dumps(meta, indent=1))
    part.rename(dest)
    shutter.forget(shot["shot"])
    return dest


def run_window(shutter: Shutter, w: Window, root: Path,
               clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep) -> int:
    """Hold, a bracket each minute (skipping minutes already gone), release."""
    kept = 0
    minutes = w.minutes()
    total = len(minutes)
    shutter.hold(total + HOLD_SPARE)
    try:
        for minute in minutes:
            wait = minute.timestamp() - clock()
            if wait < -30:  # that minute is gone (a late start, a slow shot)
                continue
            if wait > 0:
                sleep(wait)
            try:
                dest = keep(shutter, w, minute, root)
                kept += 1
                log.info("%s %s kept (%d/%d)", w.kind, dest.name, kept, total)
            # One bad minute (the camera busy, Wi-Fi, a garbled answer) must
            # not end the window: log it and go on to the next.
            except (OSError, ValueError, KeyError) as e:
                log.warning("%s %s missed: %s", w.kind, minute.strftime("%H%M"), e)
    finally:
        try:
            shutter.release()
        except OSError as e:
            log.warning("release failed (the hold runs out by itself): %s", e)
    summary = {"kind": w.kind, "event": w.event.isoformat(), "start": w.start.isoformat(),
               "end": w.end.isoformat(), "kept": kept, "minutes": total}
    folder = root / "raw" / w.start.date().isoformat() / w.kind
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "window.json").write_text(json.dumps(summary, indent=1))
    log.info("%s %s: %d of %d minutes kept", w.kind, w.start.date(), kept, total)
    return kept


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    latitude, longitude = os.environ["LATITUDE"], os.environ["LONGITUDE"]
    shutter = Shutter(SHUTTER)
    DATA.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, date]] = set()
    while True:
        times = sun_times(DATA / "sun.json", lambda: fetch_sun(latitude, longitude))
        now = datetime.now(TZ)
        done = {(kind, day) for kind, day in done if day >= now.date()}
        w = next_window(times, now, done)
        if w is None:
            log.warning("no sun times yet: trying again in 10 minutes")
            time.sleep(600)
            continue
        # Wake a minute early for the hold; refresh the times at least hourly.
        wait = (w.start - now).total_seconds() - 60
        if wait > 0:
            log.info("next: %s at %s (window %s-%s)", w.kind, w.event.strftime("%H:%M"),
                     w.start.strftime("%H:%M"), w.end.strftime("%H:%M"))
            time.sleep(min(wait, 3600))
            continue
        run_window(shutter, w, DATA)
        done.add((w.kind, w.event.date()))


if __name__ == "__main__":
    main()
