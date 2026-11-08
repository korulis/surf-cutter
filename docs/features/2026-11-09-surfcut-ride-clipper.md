# surfcut: automatic ride clipper for Citywave sessions

Date: 2026-11-09

## Context
The user films surf sessions at Citywave Vilnius from a tripod and wants a CLI app: give it a video
(and optionally an output folder) and it produces one clip per ride. Each clip runs from 2 s before
the surfer drops in (pushes off the wall or jumps in) until 2 s after they fall and get flushed away.
Clips are sorted into one folder per surfer. It must run cheaply on a CPU-only laptop
(8 cores, 15 GB RAM, no GPU), and every tuning parameter must be settable from a config file or a CLI flag.
The repo is empty (only an empty `CLAUDE.md`), so this is greenfield; there is no existing code to reuse.

Sample video: `/home/karolis/Downloads/20261006_203058.mp4` (31 min, 1280x720, HEVC, 30 fps).
In it, waiting surfers stand on the back ledge and the right deck, and one surfer rides the wave at a time.

## Approach
Detect people in a "wave zone" polygon → turn presence into ride intervals → let the user review →
cut clips with ffmpeg → group clips by surfer using clothing colour.

### CLI (`surfcut`)
- `surfcut run VIDEO [-o OUT] [-c config.yaml] [--pre 2 --post 2 --sample-fps 5 --surfers 6 ...]`:
  runs the full pipeline. Default OUT = `<video_stem>_rides/` next to the video.
- `surfcut zone VIDEO [-c config.yaml]`: an OpenCV window on one frame; click to draw the wave-zone
  polygon, which is saved to the config. Also writes `zone_preview.jpg` with the polygon overlaid.
- `surfcut cut VIDEO --rides OUT/rides.csv`: re-cuts and re-sorts from a hand-edited CSV with no re-detection.
- Detection results are cached in `OUT/detections.json`, so re-running `run` with different
  ride parameters skips the slow step (`--redetect` forces it).

### Config
`config.example.yaml` holds all defaults. Precedence: CLI flag > `--config` file > built-in defaults.
Each key maps to a flag (e.g. `ride.min_duration` → `--min-duration`).
- detection: `model` (yolo11n.pt), `sample_fps` 5, `conf` 0.35, `imgsz` 640, `zone` polygon
  (normalised 0–1 coords, so any resolution works)
- ride: `pre_roll` 2.0, `post_roll` 2.0, `gap_merge` 1.0, `min_duration` 1.5
- surfers: `count` 6 (0 = auto), `enabled` true
- cut: `mode` reencode|copy, `crf` 20, `preset` veryfast

### Modules (`surfcut/`)
- `config.py`: dataclass defaults, YAML loading, merging argparse overrides.
- `frames.py`: an ffmpeg subprocess decodes at `sample_fps` and scales to 640 px, piping raw BGR frames.
  This is much cheaper than OpenCV seeking on HEVC. It yields (timestamp, frame).
- `detect.py`: Ultralytics YOLO `track()` (ByteTrack, person class only) on the sampled frames. A person
  counts as in the zone when their **foot point** (bottom-centre of the bounding box) is inside the polygon.
  This excludes people standing on the ledge or deck. For each frame it stores the track id, bounding box and timestamp.
- `rides.py`: pure logic, unit-tested.
  1. Per track id, take the times it is in the zone; join gaps up to `gap_merge`.
  2. Stitch track fragments when one id ends and another starts within `gap_merge` near the same spot,
     because the tracker loses a surfer in spray.
  3. Drop rides shorter than `min_duration`. Apply pre/post roll, clamped to the video length.
  This handles back-to-back riders correctly, unlike a simple "anyone in zone" count.
- `identify.py`: for each ride, take up to 8 detection crops, use the torso and upper-leg region
  (rash vest and shorts), and compute an HSV histogram. Average the histograms, then group rides with
  agglomerative clustering (scikit-learn) into `count` clusters. It writes `surfers.jpg`, a contact sheet
  with one row of thumbnails per cluster, so the user can name the folders.
- `cut.py`: ffmpeg per ride. In reencode mode it uses `-ss` before `-i`, `-t`, libx264 veryfast and AAC
  for frame-accurate cuts; copy mode uses `-c copy`. Up to 2 cuts run in parallel.
- `cli.py`: argparse subcommands that wire the stages together, with a progress bar (tqdm).

### Outputs in OUT/
`rides.csv` (id, start, end, surfer, confidence), `rides_preview.jpg` (thumbnail grid with ride ids
for quick review), `surfer_1/ … surfer_N/ride_007_12m34s.mp4`, `surfers.jpg`, and `detections.json`.

### Packaging
`pyproject.toml` with a `surfcut` console script. Dependencies: ultralytics, opencv-python, scikit-learn,
pyyaml, tqdm. Install CPU-only torch into a `.venv` from the PyTorch CPU index, so CUDA libraries are not
downloaded. The yolo11n weights (~5 MB) download automatically on first run. `CLAUDE.md` gets filled
with setup, commands and architecture, and a `README.md` gets written with usage.

## Expected performance (sample video)
31 min at 5 fps is about 9,300 frames; yolo11n at 640 px on CPU takes about 40–60 ms per frame, so
roughly 7–10 min. Re-encoding clips takes a few more minutes. A 1-hour video should take about 20 min in total.

## Verification
1. `pytest` unit tests for `rides.py` using synthetic detections: gap merging, min duration, track
   stitching, back-to-back riders, and clamping at the video edges.
2. Run `surfcut zone` on the sample video and check `zone_preview.jpg`. The polygon must cover the water
   but not the back ledge or the right deck where people wait.
3. Run `surfcut run` on the sample video. Check that the ride count is plausible, then extract the
   first and last frames of several clips and look at them. The first frame should show the surfer about
   to drop in and the last should show water after the fall.
4. Inspect `surfers.jpg`: the clusters should be visually consistent. Spot-check a few clips per folder.
5. Edit `rides.csv` (delete a row, change a time), run `surfcut cut`, and confirm the output updates.
6. Run with `--pre 3 --post 1 --mode copy` to confirm the CLI overrides work.
