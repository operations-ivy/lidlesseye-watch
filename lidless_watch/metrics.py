"""Prometheus metrics, on /metrics (k8s_config/podmonitor.yaml). Labels are
object names from the model's fixed list (at most 600), the config's classes
and zones, and the fixed reasons below, never anything else."""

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

STREAM_UP = Gauge("lidless_watch_stream_up", "1 while the camera's stream is being read")
STREAM_FRAMES = Counter("lidless_watch_stream_frames_total", "Frames read from the stream")
NIGHT_STACK = Gauge("lidless_watch_night_stack_frames",
                    "Frames averaged into the last snapshot (stack.py); 0: a single frame, by day")
MOTION_SECONDS = Histogram("lidless_watch_motion_seconds", "Time to find and track the motion in one frame",
                           buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5))
DROPPED = Counter("lidless_watch_dropped_total", "Detections and candidates not kept, by why", ["reason"])
CANDIDATES = Counter("lidless_watch_candidates_total", "Moving things tracked far enough to look at, by zone",
                     ["zone"])
SIGHTINGS = Counter("lidless_watch_sightings_total", "Moving things the verifier named, by class", ["label"])
VERIFY_SECONDS = Histogram("lidless_watch_verify_seconds", "Time for the verifier to score a batch of crops",
                           buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))

# Why a detection or a candidate wasn't kept (DROPPED's reason).
REASONS = ("outside", "class", "zone", "confidence", "verifier", "busy")
for _reason in REASONS:
    DROPPED.labels(_reason)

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
