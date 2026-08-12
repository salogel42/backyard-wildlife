# backyard-wildlife

Uses [PyTorch-Wildlife](https://github.com/microsoft/CameraTraps) (MegaDetector v6)
and [BirdNET](https://github.com/birdnet-team/birdnet) to process images and
videos from backyard trail cams: it detects visible animals and birdsong, sorts
each file into the appropriate output folder, writes annotated visual detections,
and logs detections to a CSV.

## Setup

Local use (recommended — this tool runs against your own image/video library,
so you normally run it on your own machine):

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
./setup.sh
```

`setup.sh` installs PyTorch, the `PytorchWildlife` stack (see `requirements.txt`),
and pre-downloads the MegaDetector v6 (`MDV6-yolov9-c`) weights into the torch
hub cache. It is idempotent and safe to re-run, and it adapts to where it runs:

- If a virtualenv is active, it installs into that venv; otherwise it installs
  into your Python user site (used on the Cursor Cloud Agent VM).
- If `torch` is already installed it is left untouched. Otherwise it installs
  **CPU-only** wheels by default. For an NVIDIA GPU (much faster on large
  batches), install a CUDA build first or point setup at a CUDA index:

  ```bash
  TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 ./setup.sh
  ```

In a Cursor Cloud Agent, `setup.sh` runs automatically via
`.cursor/environment.json` (handy for working on the code, though you'll usually
run detection locally to avoid uploading thousands of files).

## Usage

Drop trail-cam files into per-camera folders under the archive directory, then
run the processor:

```
~/BackyardWildlifeArchive/
  incoming/
    cam1/   <- drop .jpg/.jpeg/.png/.mp4/.avi/.mov here
    cam2/
```

```bash
python3 process_wildlife.py
```

### Model startup (every run)

Each time you run the script it **loads the detector from disk into memory**
(~5–15 seconds on a modern laptop). That is expected: the process exits after
each batch, so the model is not kept in RAM between runs.

You should **not** see a full ~51 MB download on every run. Weights are cached
under `~/.cache/torch/hub/checkpoints/` (for the default model,
`MDV6b-yolov9-c.pt`). Run `./setup.sh` once to pre-download them, or let the
first run download and cache them. If you still see a progress bar filling to
~51 MB every time, pull the latest script or re-run `./setup.sh`; either will
reuse an older `MDV6-yolov9-c.pt` file under the name the library expects.

To avoid the per-run load pause entirely you would need a long-running worker
that keeps the model loaded (not supported yet).

### Batches (important if the camera can move)

Repeat-detection elimination assumes the camera didn't move within the set of
photos it analyzes. If swapping the SD card can nudge the camera, process one
card offload at a time so the background stays fixed. Two ways to keep batches
separate:

- Simple: drop one offload into `cam1/`, run, then repeat for the next offload.
- Explicit: give each offload its own subfolder and they're processed as
  independent batches in a single run (each with its own RDE):

  ```
  incoming/
    cam1/
      2026-08-05/   <- one SD-card offload (camera fixed)
      2026-08-12/   <- next offload (camera may have shifted)
  ```

  A camera folder with no subfolders is treated as one batch (the simple case).
  Archived files and the CSV `camera` column are labeled `cam1_2026-08-05`, etc.

  Nested SD-card folders (e.g. `DCIM/100MEDIA/*.jpg`) are scanned recursively
  inside each batch folder, so you can copy a card offload without flattening it.

For each file the processor:

- runs MegaDetector v6 (on video it samples ~1 frame/second),
- analyzes video audio with BirdNET V3 and moves positive clips to
  that camera's `birdsong/` folder,
- **moves the file immediately** after it is processed (you do not have to wait
  for the whole batch to finish detecting),
- routes it by camera and confidence, with date-first filenames such as
  `2026-08-10_09-14-52-871800_conf068_cam1.jpg`,
- saves direct-photo annotations separately from video stills,
- queues visual and birdsong rows independently and flushes them to capture-date
  CSV files every 50 detections (plus a final partial batch).

New output uses this layout (existing archived files are left where they are):

```
output/
  cam1/
    high_confidence/
    med_confidence/
    low_confidence/
    empties/
    false_positives/
    birdsong/
    annotated/
      photos/
      video_stills/
```

CSV logs are separate and date-labelled:

```
camera_detections_2026-08-10.csv
birdsong_detections_2026-08-10.csv
```

Birdsong CSVs contain one row per detected species. If a video has both a visual
animal detection and birdsong, its visual result is written to the camera CSV
and its species results are written to the birdsong CSV.
The primary `filename` column is the new date-first archive name; the original
camera name (such as `DSCF0171.MP4`) is retained as `source_filename`. Existing
daily CSVs using `archived_filename`/`original_filename` are migrated
automatically the next time the script appends to them.

For videos with birdsong, the processor also checks adjacent frames for a short,
spatially coherent motion event. When MegaDetector localizes the wrong object
(for example, a camouflaged bird against a tree), the annotated video still
prefers an orange `motion candidate` box. This is deliberately a review label,
not a species claim. Widespread camera shake and isolated one-frame changes are
rejected.

Repeat-detection elimination learns background spots from photos already
processed in the current batch, so the first ~`RDE_MIN_REPEATS` photos route on
raw detections; later photos in the same batch get static-box filtering.

### Birdsong detection

Birdsong analysis runs only for videos and uses their embedded audio track.
Videos with a bird call at or above the threshold are routed to
that camera's `birdsong/` folder; videos without birdsong continue through the
existing visual confidence routing. The first video run downloads and caches the BirdNET model.
The bundled ffmpeg dependency extracts audio, so no separate Homebrew install is
required.

Acoustic results are filtered through BirdNET's geographic model for Berkeley,
California (`37.8715, -122.2730`) and the capture period. This removes
out-of-range guesses such as Tawny Owl while retaining locally plausible species
such as Great Horned Owl. Override the coordinates if the camera moves.

```bash
WILDLIFE_LATITUDE=37.9 WILDLIFE_LONGITUDE=-122.5 python3 process_wildlife.py
```

### Tuning detections

All knobs live at the top of `process_wildlife.py` and can be overridden with
environment variables (no code edit needed):

| Setting | Env var | Default | Purpose |
| --- | --- | --- | --- |
| `DETECTION_CONF_THRESHOLD` | `WILDLIFE_CONF_THRESHOLD` | `0.1` | Lowest confidence recorded. Lower = catch more faint animals (fewer false empties); raise toward `0.2` to cut low-confidence noise. |
| `BIRDSONG_CONF_THRESHOLD` | `WILDLIFE_BIRD_CONF_THRESHOLD` | `0.60` | Lowest BirdNET acoustic confidence routed to `output/birdsong/`. |
| `BIRDSONG_LATITUDE` | `WILDLIFE_LATITUDE` | `37.8715` | Camera latitude used to filter locally plausible species. |
| `BIRDSONG_LONGITUDE` | `WILDLIFE_LONGITUDE` | `-122.2730` | Camera longitude used to filter locally plausible species. |
| `BIRDSONG_GEO_CONF_THRESHOLD` | `WILDLIFE_GEO_CONF_THRESHOLD` | `0.03` | Minimum BirdNET geographic occurrence score. |
| `CSV_BATCH_SIZE` | `WILDLIFE_CSV_BATCH_SIZE` | `50` | Number of detection rows buffered before appending to the CSV. |
| `MOTION_CANDIDATES_ENABLED` | `WILDLIFE_MOTION_CANDIDATES` | `1` | Enables video motion-review boxes (`0` disables). |
| `MOTION_DIFF_THRESHOLD` | `WILDLIFE_MOTION_THRESHOLD` | `24` | Pixel-change threshold for video motion candidates. |
| `MOTION_MIN_AREA` | `WILDLIFE_MOTION_MIN_AREA` | `120` | Minimum coherent motion area at analysis resolution. |
| `MODEL_VERSION` | `WILDLIFE_MODEL_VERSION` | `MDV6-yolov9-c` | Detector variant (e.g. `MDV6-yolov9-e` is larger/slower). Note: a bigger model does **not** reliably remove static-background false positives. |
| `RDE_ENABLED` | `WILDLIFE_RDE` | `1` | Repeat-detection elimination on/off (`0` disables). |
| `RDE_MIN_REPEATS` | `WILDLIFE_RDE_MIN_REPEATS` | `10` | A box location must recur in this many photos from a camera to count as background. |
| `RDE_IOU_THRESHOLD` | `WILDLIFE_RDE_IOU` | `0.6` | How overlapping two boxes must be to be "the same location". |
| `RDE_KEEP_CONF` | `WILDLIFE_RDE_KEEP_CONF` | `0.7` | Detections at/above this confidence are never removed by RDE (protects a real animal that uses a false-positive-prone spot). |

### False positives on fixed scenery (repeat-detection elimination)

A fixed trail cam will repeatedly flag the same static object — a branch, trunk,
or rock — as an "animal" in nearly the same spot across many photos. **Repeat-
detection elimination (RDE)** handles this: within a single run it clusters the
animal boxes from each camera's photos and, for any location that recurs in at
least `RDE_MIN_REPEATS` photos, treats it as background and removes those boxes.
Affected photos are archived to `output/false_positives/` (and logged with
status `Repeat Detection (filtered)`) instead of being mislabeled as animals.
A real animal that merely passes through that spot once is kept, because it does
not recur in the same box across many frames.

RDE needs a batch of photos from the same camera to learn what's static, so run
it over a chunk of images at once rather than one at a time. It is
non-destructive: filtered files are *moved* to `output/false_positives/` and
logged, never deleted, so you can always review them.

Animals sometimes use the very spot that produces false positives (e.g. a
squirrel on the same oak trunk). Two things protect them: RDE only removes a box
that closely matches the recurring one (`RDE_IOU_THRESHOLD`), so a smaller
animal box usually survives; and any detection at/above `RDE_KEEP_CONF` (default
`0.7`) is kept regardless. Videos are never run through RDE. If it ever hides a
real animal, lower `RDE_KEEP_CONF`, raise `RDE_MIN_REPEATS`, or disable it with
`WILDLIFE_RDE=0`.

To sanity-check tuning on your own images without moving anything, copy a
representative batch into a scratch camera folder and compare runs, e.g.:

```bash
WILDLIFE_RDE=0 python3 process_wildlife.py   # see raw detections first
python3 process_wildlife.py                  # then with RDE, compare false_positives/
```
