"""The collector (k8s_config/collector/collect.py): windows, sun times, a run."""

import importlib.util
import json
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "k8s_config" / "collector" / "collect.py"
spec = importlib.util.spec_from_file_location("collect", PATH)
collect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collect)
TZ = collect.TZ

TIMES = {"2026-12-11": {"sunrise": "2026-12-11T07:16", "sunset": "2026-12-11T16:51"},
         "2026-12-12": {"sunrise": "2026-12-12T07:17", "sunset": "2026-12-12T16:51"}}


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=TZ)


class FakeShutter:
    """The shutter's API, with a camera that answers instantly."""

    def __init__(self, fail_at: set[int] = frozenset()):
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


class Windows(unittest.TestCase):
    def test_the_users_windows(self):
        # Sunrise: 30 before to 10 after (40 shots); sunset 15 before to 30 after (45).
        rise = collect.window("sunrise", at("2026-12-11T07:16:30"))
        self.assertEqual((rise.start, rise.end), (at("2026-12-11T06:46"), at("2026-12-11T07:26")))
        self.assertEqual(len(rise.minutes()), 40)
        sunset = collect.window("sunset", at("2026-12-11T16:51"))
        self.assertEqual((sunset.start, sunset.end), (at("2026-12-11T16:36"), at("2026-12-11T17:21")))
        self.assertEqual(len(sunset.minutes()), 45)

    def test_next_window(self):
        cases = [
            ("2026-12-11T03:00", "sunrise", "2026-12-11T06:46"),
            ("2026-12-11T07:00", "sunrise", "2026-12-11T06:46"),  # under way
            ("2026-12-11T07:30", "sunset", "2026-12-11T16:36"),
            ("2026-12-11T20:00", "sunrise", "2026-12-12T06:47"),
        ]
        for now, kind, start in cases:
            with self.subTest(now=now):
                w = collect.next_window(TIMES, at(now))
                self.assertEqual((w.kind, w.start), (kind, at(start)))

    def test_a_window_done_is_not_run_again(self):
        done = frozenset({("sunrise", date(2026, 12, 11))})
        self.assertEqual(collect.next_window(TIMES, at("2026-12-11T07:00"), done).kind, "sunset")

    def test_a_day_not_fetched_uses_the_last_days_clock(self):
        w = collect.next_window(TIMES, at("2026-12-14T03:00"))
        self.assertEqual(w.event, at("2026-12-14T07:17"))

    def test_no_times_no_window(self):
        self.assertIsNone(collect.next_window({}, at("2026-12-11T03:00")))


class SunTimes(unittest.TestCase):
    def test_open_meteos_answer(self):
        body = {"daily": {"time": ["2026-12-11"], "sunrise": ["2026-12-11T07:16"], "sunset": ["2026-12-11T16:51"]}}
        self.assertEqual(collect.parse_open_meteo(body),
                         {"2026-12-11": {"sunrise": "2026-12-11T07:16", "sunset": "2026-12-11T16:51"}})

    def test_the_cache_covers_an_outage(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "sun.json"
            self.assertEqual(collect.sun_times(cache, lambda: TIMES), TIMES)

            def down():
                raise OSError("no route")

            with self.assertLogs("collect", "WARNING"):
                self.assertEqual(collect.sun_times(cache, down), TIMES)


class RunWindow(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.w = collect.window("sunrise", at("2026-12-11T07:16"))
        self.now = self.w.start.timestamp() - 5
        self.slept: list[float] = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def test_every_minute_kept_then_released(self):
        shutter = FakeShutter()
        with self.assertLogs("collect", "INFO"):
            kept = collect.run_window(shutter, self.w, self.root, self.clock, self.sleep)
        self.assertEqual(kept, 40)
        self.assertEqual(shutter.held, [45])  # the window and 5 spare
        self.assertEqual((shutter.calls[0], shutter.calls[-1]), ("hold", "release"))
        first = self.root / "raw" / "2026-12-11" / "sunrise" / "0646"
        self.assertEqual(sorted(p.name for p in first.iterdir()), ["0-ev-2.jpg", "1-ev+0.jpg", "shot.json"])
        meta = json.loads((first / "shot.json").read_text())
        self.assertEqual((meta["offset_minutes"], meta["kind"]), (-30, "sunrise"))
        summary = json.loads((self.root / "raw" / "2026-12-11" / "sunrise" / "window.json").read_text())
        self.assertEqual((summary["kept"], summary["minutes"]), (40, 40))

    def test_a_failed_minute_is_skipped_and_the_hold_still_released(self):
        shutter = FakeShutter(fail_at={3})
        with self.assertLogs("collect", "INFO") as logs:
            kept = collect.run_window(shutter, self.w, self.root, self.clock, self.sleep)
        self.assertEqual(kept, 39)
        self.assertTrue(any("missed: camera busy" in line for line in logs.output))
        self.assertEqual(shutter.calls[-1], "release")
        self.assertFalse(any(p.name.endswith(".part") for p in (self.root / "raw").rglob("*")))

    def test_a_late_start_skips_the_minutes_gone(self):
        self.now = (self.w.start + timedelta(minutes=10)).timestamp()
        shutter = FakeShutter()
        with self.assertLogs("collect", "INFO"):
            kept = collect.run_window(shutter, self.w, self.root, self.clock, self.sleep)
        self.assertEqual(kept, 30)


if __name__ == "__main__":
    unittest.main()
