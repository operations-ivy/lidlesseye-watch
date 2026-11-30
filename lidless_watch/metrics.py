"""Prometheus metrics, on /metrics (k8s_config/podmonitor.yaml). Labels are
object names from the model's fixed list (at most 600), never anything else."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

FRAMES = Counter("lidless_watch_frames_total", "Frames taken, by what became of them", ["outcome"])
CHANGE = Gauge("lidless_watch_change_ratio", "Share of the view that changed in the last frame taken (0-1)")
OBJECTS = Gauge("lidless_watch_objects", "Objects of each kind in the last processed frame", ["label"])
DETECTIONS = Counter("lidless_watch_detections_total", "Objects found, by kind", ["label"])
DETECT_SECONDS = Histogram("lidless_watch_detect_seconds", "Time to detect the objects in one frame",
                           buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60))
LAST_PROCESSED = Gauge("lidless_watch_last_processed_timestamp_seconds", "When the last frame was processed")
LAST_TAKEN = Gauge("lidless_watch_last_taken_timestamp_seconds", "When the camera last gave a frame")

OUTCOMES = ("processed", "unchanged", "unavailable", "failed")
for _outcome in OUTCOMES:
    FRAMES.labels(_outcome)  # every series from the start, so rate() sees the first one

_in_view: set[str] = set()  # the labels OBJECTS has a series for


def objects_in_view(counts: dict[str, int]) -> None:
    """Set the per-kind gauge to the last processed frame's counts; kinds no
    longer in view are removed, not left at their old value."""
    for gone in _in_view - counts.keys():
        OBJECTS.remove(gone)
    for label, n in counts.items():
        OBJECTS.labels(label).set(n)
    _in_view.clear()
    _in_view.update(counts)
