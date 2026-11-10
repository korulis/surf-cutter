# surfcut

CLI that cuts a tripod-filmed wave-pool session (Citywave Vilnius) into one clip per ride,
sorted per surfer. CPU-only; uses YOLO person tracking + ffmpeg.

## Commands
- Setup: `python3 -m venv .venv && .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && .venv/bin/pip install -e ".[dev]"`
- Tests: `.venv/bin/pytest -q`
- Run: `.venv/bin/surfcut run VIDEO [-o OUT] [--no-cut]`, `surfcut cut VIDEO`, `surfcut zone VIDEO [--preview-only]`
- Sample video: `/home/karolis/Downloads/20261006_203058.mp4` (31 min, 1280x720 HEVC)

## Architecture (`surfcut/`)
Pipeline: `video.iter_frames` (ffmpeg decode at sample_fps) → `detect.detect` (YOLO predict via
OpenVINO, caches ALL person boxes to `detections.json` + per-box colour signatures from `signature.py`
to `detections_signatures.npy`) → `rides.find_rides` (foot point in zone polygon, nearest-neighbour
linking, duplicate-box suppression, pre/post roll; pure + unit-tested) → `identify.assign_surfers`
(median signature per ride; ward clustering, or with `surfers.people` name → example
times, groups grown from those example rides) → `cut.write_csv` → `cut.cut_clips`.
- Don't reintroduce a tracker (ByteTrack): at low sample fps it silently drops fast-moving riders.
- Models are cached in `~/.cache/surfcut` (override with `SURFCUT_MODEL_DIR`).
- `config.py`: dataclasses; precedence CLI flag > YAML (`-c`, else ./surfcut.yaml or ./config.yaml) > defaults.
  Flags are generated from dataclass fields; add a field and it gets a flag automatically.
- Zone coordinates are normalised 0..1.

## Conventions
- Feature plans go in `docs/features/YYYY-MM-DD-<slug>.md` with a `Date:` line under the title.
- Keep `rides.py` free of I/O so it stays unit-testable.
