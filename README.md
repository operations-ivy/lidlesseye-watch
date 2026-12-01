# lidlesseye-watch

Watches lidlesseye's camera (the rooftop OctoCam, a Pi Zero W streaming
RTSP) for the brick homelab. Every minute it takes a frame; when the view has
changed enough since the last frame it processed, it names every object in it
with a detector on bricktop's RTX 2060, and keeps the frame, a copy with the
objects marked, and what was found. A page shows it all, surveillance-console
style, and Prometheus and Grafana chart it.

**Locals only:** the page is `https://lidlesseye.brick.nozdormu.cloud`, which
leads nowhere outside the house. Frames stay on bricktop. Nothing notifies a
phone.

## How it works

1. **A frame a minute** (`grab.py`): OpenCV reads the RTSP stream over TCP for
   three seconds (the camera sends a keyframe every two) and keeps the last
   frame. A camera that's off is counted as `unavailable`, not an error.
2. **Has the view changed?** (`change.py`): both frames are shrunk to 96x54,
   grayed and blurred; the overall brightness shift is taken out (clouds, the
   camera's exposure), and the share of cells that moved more than `NOISE`
   grey levels is the change. Below `THRESHOLD` (5%) the frame is skipped.
3. **Detection** (`detect.py`): YOLOv8x trained on Open Images V7, 600 kinds
   of object (person, bird, squirrel, cat, car, tree, ...), at 1280 pixels on
   the long side, confidence 0.3 and up. A detector finds *things*; a surface
   that fills the view (the roof in front of the camera) isn't one.
   **Tiles** (`tiles.py`): the frame is also cut into eight overlapping
   640-pixel tiles, each seen by the model at 1280, so a small, far-off
   object gets three times the pixels it gets in the whole frame. A box a
   tile cuts off is dropped (the overlap means a neighbouring tile sees that
   object whole), and duplicates are merged: of two boxes with the same
   label, the less confident goes when they mostly overlap or it lies mostly
   inside the other. Warm on the 2060: 0.10 s for the whole frame, 1.45 s
   with the tiles.
4. **Kept** (`store.py`): `/data/frames/<date>/<HHMMSS>.jpg` and
   `.boxes.jpg`, indexed in SQLite (`/data/watch.db`), 30 days.
5. **Shown** (`web.py`, `static/index.html`): the last change with its
   targets, an event log, the day's subjects, and the archive, searchable by
   kind of object.

## Settings (environment)

| Name | Default | |
| --- | --- | --- |
| `STREAM` | `rtsp://lidlesseye:8554/cam` | the camera |
| `DATA` | `/data` | frames and `watch.db` |
| `WEIGHTS` | `/models/yolov8x-oiv7.pt` | in the image |
| `INTERVAL` | `60` | seconds between frames |
| `THRESHOLD` | `0.05` | share of the view that must change |
| `NOISE` | `24` | grey levels a cell must move to count |
| `MIN_CONFIDENCE` | `0.3` | weaker detections are dropped |
| `IMAGE_SIZE` | `1280` | the long side the model sees |
| `TILE` | `640` | tiles' side in frame pixels; `0` turns tiling off |
| `TILE_OVERLAP` | `160` | pixels neighbouring tiles share at least |
| `TILE_IMAGE_SIZE` | `1280` | the side the model sees a tile at |
| `KEEP_DAYS` | `30` | |
| `PORT` | `8080` | |

## Does tiling help?

`python -m lidless_watch.compare [DAY ...]` runs the whole frame alone and
the whole frame plus tiles on frames already kept, and prints what tiling
added or lost on each, with the totals and the time per frame. Run it in the
pod, where the model and the GPU are:

    kubectl -n lidlesseye-watch exec deploy/lidlesseye-watch -- python -m lidless_watch.compare 2026-12-01

## Metrics

| Metric | Labels | |
| --- | --- | --- |
| `lidless_watch_frames_total` | `outcome`: processed, unchanged, unavailable, failed | |
| `lidless_watch_change_ratio` | | the last frame's change (0-1) |
| `lidless_watch_objects` | `label` | objects of each kind in the last processed frame |
| `lidless_watch_detections_total` | `label` | |
| `lidless_watch_detect_seconds` | | histogram |
| `lidless_watch_last_taken_timestamp_seconds`, `lidless_watch_last_processed_timestamp_seconds` | | |

Plus brick-observe's HTTP metrics and `service_info`. The Grafana dashboard
is `k8s_config/dashboard.yaml`.

## The GPU

bricktop's NVIDIA driver is 550 (CUDA 12.4). PyPI's PyTorch for amd64 is
built for CUDA 13 (driver 580+), so the image takes PyTorch's CUDA 12.6 build
from download.pytorch.org instead (`pyproject.toml`); arm64 gets the CPU
build. A newer driver on bricktop would let both move to PyPI's.

## Develop

```sh
poetry install           # without the model: PyTorch and Ultralytics are the optional `detect` group
poetry run pytest        # a stand-in detector and synthetic frames
```

The image (`Dockerfile`) installs the `detect` group and fetches the
weights at a fixed sha256. Built by brick-cicd-config's Jenkins
(`build-image`); deployed by Argo CD from `k8s_config/` (brick-k8s-config's
`argocd/apps/lidlesseye-watch.yaml`). The store is a hostPath on bricktop,
`/srv/ssd2/lidlesseye-watch`, owned by uid 1000.

## License

AGPL-3.0-only, as Ultralytics (which it uses) requires. The Terminus font
in the page is under the SIL Open Font License (`static/OFL-terminus.txt`).
