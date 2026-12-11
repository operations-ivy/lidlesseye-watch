"""The collector (k8s_config/collector/collect.py): windows, sun times, a run."""

import json
import logging
from collections.abc import Collection
from datetime import date, datetime, timedelta

import pytest

import collect

TZ = collect.TZ
TIMES = {"2026-12-11": {"sunrise": "2026-12-11T07:16", "sunset": "2026-12-11T16:51"},
         "2026-12-12": {"sunrise": "2026-12-12T07:17", "sunset": "2026-12-12T16:51"}}


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=TZ)


class FakeShutter:
    """The shutter's API, with a camera that answers instantly."""

    def __init__(self, fail_at: Collection[int] = ()):
        self.calls: list[str] = []
        self.count = 0
        self.fail_at = fail_at
        self.held: list[int] = []

    def hold(self, minutes):
        self.held.append(minutes)
        self.calls.append("hold")

    def release(self):
        self.calls.append("release")

    def shoot(self):
        self.count += 1
        if self.count in self.fail_at:
            raise OSError("camera busy")
        self.calls.append("shoot")
        return {"shot": f"2026121{self.count:02d}T000000Z", "files": ["0-ev-2.jpg", "1-ev+0.jpg"],
                "metered": {"shutter_us": 2000, "gain": 1.0}}

    def fetch(self, shot, file):
        return f"{shot}/{file}".encode()

    def forget(self, shot):
        self.calls.append(f"forget {shot}")


class FakeClock:
    def __init__(self, now: float):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def sunrise():
    return collect.window("sunrise", at("2026-12-11T07:16"))


@pytest.fixture
def clock(sunrise):
    return FakeClock(sunrise.start.timestamp() - 5)


def test_the_users_windows():
    # Sunrise: 30 before to 10 after (40 shots); sunset 15 before to 30 after (45).
    rise = collect.window("sunrise", at("2026-12-11T07:16:30"))
    assert (rise.start, rise.end) == (at("2026-12-11T06:46"), at("2026-12-11T07:26"))
    assert len(rise.minutes()) == 40
    sunset = collect.window("sunset", at("2026-12-11T16:51"))
    assert (sunset.start, sunset.end) == (at("2026-12-11T16:36"), at("2026-12-11T17:21"))
    assert len(sunset.minutes()) == 45


@pytest.mark.parametrize("now,kind,start", [
    ("2026-12-11T03:00", "sunrise", "2026-12-11T06:46"),
    ("2026-12-11T07:00", "sunrise", "2026-12-11T06:46"),  # under way
    ("2026-12-11T07:30", "sunset", "2026-12-11T16:36"),
    ("2026-12-11T20:00", "sunrise", "2026-12-12T06:47"),
])
def test_next_window(now, kind, start):
    w = collect.next_window(TIMES, at(now))
    assert (w.kind, w.start) == (kind, at(start))


def test_a_window_done_is_not_run_again():
    done = {("sunrise", date(2026, 12, 11))}
    assert collect.next_window(TIMES, at("2026-12-11T07:00"), done).kind == "sunset"


def test_a_day_not_fetched_uses_the_last_days_clock():
    assert collect.next_window(TIMES, at("2026-12-14T03:00")).event == at("2026-12-14T07:17")


def test_no_times_no_window():
    assert collect.next_window({}, at("2026-12-11T03:00")) is None


def test_open_meteos_answer():
    body = {"daily": {"time": ["2026-12-11"], "sunrise": ["2026-12-11T07:16"], "sunset": ["2026-12-11T16:51"]}}
    assert collect.parse_open_meteo(body) == {"2026-12-11": {"sunrise": "2026-12-11T07:16", "sunset": "2026-12-11T16:51"}}


def test_the_cache_covers_an_outage(tmp_path, caplog):
    cache = tmp_path / "sun.json"
    assert collect.sun_times(cache, lambda: TIMES) == TIMES

    def down():
        raise OSError("no route")

    assert collect.sun_times(cache, down) == TIMES
    assert "Open-Meteo unreadable" in caplog.text


def test_every_minute_kept_then_released(tmp_path, sunrise, clock):
    shutter = FakeShutter()
    assert collect.run_window(shutter, sunrise, tmp_path, clock, clock.sleep) == 40
    assert shutter.held == [45]  # the window and 5 spare
    assert (shutter.calls[0], shutter.calls[-1]) == ("hold", "release")
    first = tmp_path / "raw" / "2026-12-11" / "sunrise" / "0646"
    assert sorted(p.name for p in first.iterdir()) == ["0-ev-2.jpg", "1-ev+0.jpg", "shot.json"]
    meta = json.loads((first / "shot.json").read_text())
    assert (meta["offset_minutes"], meta["kind"]) == (-30, "sunrise")
    summary = json.loads((tmp_path / "raw" / "2026-12-11" / "sunrise" / "window.json").read_text())
    assert (summary["kept"], summary["minutes"]) == (40, 40)


def test_a_failed_minute_is_skipped_and_the_hold_still_released(tmp_path, sunrise, clock, caplog):
    caplog.set_level(logging.INFO, logger="collect")
    shutter = FakeShutter(fail_at={3})
    assert collect.run_window(shutter, sunrise, tmp_path, clock, clock.sleep) == 39
    assert "missed: camera busy" in caplog.text
    assert shutter.calls[-1] == "release"
    assert not any(p.name.endswith(".part") for p in (tmp_path / "raw").rglob("*"))


def test_a_late_start_skips_the_minutes_gone(tmp_path, sunrise, clock):
    clock.now = (sunrise.start + timedelta(minutes=10)).timestamp()
    assert collect.run_window(FakeShutter(), sunrise, tmp_path, clock, clock.sleep) == 30
