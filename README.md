# lidlesseye-watch

Watches lidlesseye's camera (the rooftop OctoCam, a Pi Zero W streaming
RTSP) for the brick homelab: planes, helicopters and birds in the sky,
squirrels and birds in the trees and along the roofs. It reads the stream
without a break, tracks what moves in the parts of the view that matter, and
has each moving thing named on bricktop's RTX 2060. Once a minute it also
names what's in the whole view when the view has changed. A page shows it
all, surveillance-console style, and Prometheus and Grafana chart it.

**Locals only:** the page is `https://lidlesseye.brick.nozdormu.cloud`, which
leads nowhere outside the house. Frames stay on bricktop. Nothing notifies a
phone.

## How it works

1. **Zones** (`config.py`, `k8s_config/watch.yaml`): polygons on the view.
   `sky` above the tree line, `trees`, and `ridge` along the roof edges;
   outside them (the near roof that fills the bottom of the frame) nothing is
   reported. Each zone lists the few **classes** it may report (Airplane,
   Helicopter, Drone, Balloon, Bird in the sky; Bird, Squirrel, Cat, Raccoon
   in the trees and on the ridge) and how confident the detector must be.
   Check them on a frame with `python -m lidless_watch.zones OUT [IMAGE]`.
2. **The stream** (`stream.py`): one thread reads the RTSP stream over TCP
   all the time (1080p at 5 fps, 2 Mbit/s; the camera streams whether or not
   anyone reads it), and reconnects every few seconds when it drops.
3. **Motion** (`motion.py`): every frame, shrunk by half and grayed, goes to
   OpenCV's MOG2 background model, inside the zones only. Specks of one pixel
   (sensor noise) are erased; a zone where much moves at once (the exposure
   stepping) is skipped for that frame; in the dark a pixel must stray twice
   as far. The moving blobs are chained into tracks. A track seen in four
   frames or more that travelled far enough (a swaying branch doesn't) is a
   **candidate**, with its speed and how straight its path was.
4. **The verifier** (`verify.py`, `judge.py`): CLIP (open_clip ViT-L-14,
   LAION-2B) looks at a tight square crop around each candidate (twice its
   size, 32 pixels at least) and chooses between its zone's classes and what
   it might be instead (empty sky, clouds, branches, a roof, noise), from a
   few text prompts per class. A target with at least `verify_min` (0.4) is a **sighting**: kept
   with its crop and the frame with its path drawn. The rest are kept as
   rejected candidates (crop only), to tune by. Each keeps its contrast (how
   many grey levels it stood out from the learned background) in the judged
   frame and at its clearest, to find out why some crops show nothing
   (lidlesseye-watch#13).
5. **Snapshots** (`change.py`, `detect.py`, `tiles.py`, `stack.py`): every minute the
   stream's newest frame, when 5% of a 96x54 grid of it changed since the last
   one processed, goes to YOLOv8x trained on Open Images V7 (600 kinds), on
   the whole frame and eight overlapping tiles. A find is kept only if its
   label maps to a class its zone reports, it's confident enough for the zone,
   and the verifier agrees on its crop; it's kept as the class (Sparrow
   becomes Bird). **At night** (the view's mean grey level under 40) the
   snapshot is instead the last ~10 s of frames averaged (a running average
   on the stream's thread, from the first dark frame on), its shadows lifted
   with CLAHE: the camera doesn't move, so the sensor's noise averages out and
   the scene stays. Motion still sees every single frame. `python -m
   lidless_watch.stack OUT` in the pod writes a single frame and a stacked one
   side by side, with each one's grain.
6. **Kept** (`store.py`): `/data/frames/<date>/`: `<HHMMSS>.jpg` and
   `.boxes.jpg` for snapshots, `<HHMMSS.mmm>-<zone>.crop.jpg` and
   `.sighting.jpg` for sightings, indexed in SQLite (`/data/watch.db`), 30
   days.
7. **Shown** (`web.py`, `static/index.html`): the last change with its
   targets, the sightings (confirmed, or the rejected ones) with each
   verdict's alternatives, an event log, the day's subjects, and the
   archive, searchable by kind. The zones and the verifier leave most
   snapshots with no detections, so a snapshot is tagged with the targets
   sighted in the interval up to it (`sighted` in the API), or "no targets".
   The day's subjects and the search count those sightings too: a capture is
   "of" a bird if it detected one or a bird was sighted in its minute.

The models are on the GPU in one worker thread: candidates as they come, the
snapshot on the minute. Motion runs on the stream's thread, about 11 ms a
frame on bricktop.

## Settings (environment)

| Name | Default | |
| --- | --- | --- |
| `STREAM` | `rtsp://lidlesseye:8554/cam` | the camera |
| `CONFIG` | `/config/watch.yaml` | zones and classes (a ConfigMap) |
| `DATA` | `/data` | frames, sightings and `watch.db` |
| `WEIGHTS` | `/models/yolov8x-oiv7.pt` | the detector, in the image |
| `CLIP_WEIGHTS` | `/models/clip-vit-l-14-laion2b.bin` | the verifier, in the image |
| `INTERVAL` | `60` | seconds between snapshots |
| `THRESHOLD` | `0.05` | share of the view that must change for a snapshot |
| `NOISE` | `24` | grey levels a cell must move to count |
| `MIN_CONFIDENCE` | `0.25` | the detector's floor, below every zone's own |
| `IMAGE_SIZE` | `1280` | the long side the model sees |
| `TILE` | `640` | tiles' side in frame pixels; `0` turns tiling off |
| `TILE_OVERLAP` | `160` | pixels neighbouring tiles share at least |
| `TILE_IMAGE_SIZE` | `1280` | the side the model sees a tile at |
| `MOTION_SCALE` | `0.5` | motion works on frames shrunk by this |
| `MOTION_VAR` | `25` | how far a pixel must stray from the background, by day |
| `MOTION_DARK_VAR` | `50` | the same in the dark |
| `NIGHT_STACK` | `50` | at night the snapshot averages about this many frames (~10 s); `0` turns it off |
| `NIGHT_BELOW` | `40` | it's night below this mean grey level |
| `NIGHT_CLAHE` | `2.0` | how hard the stacked frame's shadows are lifted; `0`: not at all |
| `KEEP_DAYS` | `30` | |
| `PORT` | `8080` | |

The verifier was checked (2026-12-01) on real crops of this view and on
photos of a plane, a sparrow and a squirrel pasted into its frames at
distant sizes: planes named right down to 15 pixels wide (89% and up),
squirrels and birds down to about 20, and none of 12 crops of sky, branches
and roof passed. The old false finds (a vent "Airplane", a "Dairy Product")
come out as Roof at 99%. A bird of 12 pixels in open sky is called an
airplane: the track's straightness and speed are kept to tell them apart
later (lidlesseye-watch#10).

Motion was tuned on a night clip (2026-12-01): at 25 the night's 16x gain gave about
37 blobs a frame and 3,000 false tracks in three minutes; erasing one-pixel
specks and 50 in the dark left two, both too short to be candidates.

## Does tiling help?

`python -m lidless_watch.compare [DAY ...]` runs the whole frame alone and
the whole frame plus tiles on frames already kept, and prints what tiling
added or lost on each, with the totals and the time per frame. Run it in the
pod, where the model and the GPU are:

    kubectl -n lidlesseye-watch exec deploy/lidlesseye-watch -- python -m lidless_watch.compare 2026-12-01

## Metrics

| Metric | Labels | |
| --- | --- | --- |
| `lidless_watch_frames_total` | `outcome`: processed, unchanged, unavailable, failed | snapshots |
| `lidless_watch_change_ratio` | | the last frame's change (0-1) |
| `lidless_watch_objects` | `label` | objects of each kind in the last processed frame |
| `lidless_watch_detections_total` | `label` | |
| `lidless_watch_detect_seconds` | | histogram |
| `lidless_watch_last_taken_timestamp_seconds`, `lidless_watch_last_processed_timestamp_seconds` | | |
| `lidless_watch_stream_up`, `lidless_watch_stream_frames_total` | | the stream open; frames read |
| `lidless_watch_night_stack_frames` | | frames averaged into the last snapshot (0: a single frame, by day) |
| `lidless_watch_motion_seconds` | | histogram, a frame |
| `lidless_watch_candidates_total` | `zone` | tracks worth a look |
| `lidless_watch_sightings_total` | `label` | candidates the verifier named |
| `lidless_watch_dropped_total` | `reason`: outside, class, zone, confidence, verifier, busy | |
| `lidless_watch_verify_seconds` | | histogram |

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
poetry run pytest        # stand-ins for both models, synthetic frames
```

The image (`Dockerfile`) installs the `detect` group and fetches both
models' weights at a fixed sha256. Built by brick-cicd-config's Jenkins
(`build-image`); deployed by Argo CD from `k8s_config/` (brick-k8s-config's
`argocd/apps/lidlesseye-watch.yaml`). The store is a hostPath on bricktop,
`/srv/ssd2/lidlesseye-watch`, owned by uid 1000.

## License

AGPL-3.0-only, as Ultralytics (which it uses) requires. open_clip and the
CLIP weights (LAION) are MIT. The Terminus font
in the page is under the SIL Open Font License (`static/OFL-terminus.txt`).
