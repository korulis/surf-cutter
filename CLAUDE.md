# surfcut

CLI that cuts a tripod-filmed wave-pool session (Citywave Vilnius) into one clip per ride,
sorted per surfer. CPU-only; uses YOLO person tracking + ffmpeg.

## Commands
- Setup: `python3 -m venv .venv && .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && .venv/bin/pip install -e ".[dev]"`
- Tests: `.venv/bin/pytest -q`
- Run: `.venv/bin/surfcut run VIDEO [-o OUT] [--no-cut]`, `surfcut cut VIDEO`, `surfcut zone VIDEO [--preview-only]`
- Sample videos: `/home/karolis/Downloads/20261006_203058 plaukimas su Edma/20261006_203058.mp4` (31 min, 1280x720 HEVC),
  `/home/karolis/Downloads/20261128_Citywave/20261128_212925333.mp4` (17.5 min, H.264, hand-drawn zone, 5 surfers in strict rotation)

## Architecture (`surfcut/`)
Pipeline: `video.iter_frames` (ffmpeg decode at sample_fps) → `detect.detect` (YOLO predict via
OpenVINO, caches ALL person boxes to `detections.json` + per-box colour signatures from `signature.py`
to `detections_signatures.npy` + re-ID embeddings to `detections_reid.npy`) → zone (`detection.zone`, default `auto`: `autozone.py` finds walls/near edge in a median frame and the back line where the ride count levels off; an explicit polygon wins) → `rides.find_rides` (box height / frame-bottom filters, foot point in zone polygon, nearest-neighbour
linking with `gap_merge` dropout bridging, duplicate-box suppression, pre/post roll; pure + unit-tested) → `identify.assign_surfers`
(ride feature = median re-ID embedding from `reid.py`, colour fallback; surfers = groups
with ≥ min_rides rides, every ride to the nearest surfer or `unsorted` if far from all;
with `surfers.people` name → example times, groups grown from those example rides) → `cut.write_csv` → `cut.cut_clips`.
- Don't try tracking the board: COCO "surfboard" is found in ~1% of pop-up frames (see docs/features/2026-11-12-popups-reid.md).
- Don't reintroduce a tracker (ByteTrack): at low sample fps it silently drops fast-moving riders.
- Don't raise `ride.gap_merge` to 2.0+: on the 2026-11-28 video real dropouts were 1.4-1.8 s, but at 2.0 a stray
  detection links one surfer's ride into the next one's drop-in (see commit c585ea4).
- Models are cached in `~/.cache/surfcut` (override with `SURFCUT_MODEL_DIR`).
- `config.py`: dataclasses; precedence CLI flag > YAML (`-c`, else surfcut.yaml/config.yaml next to the video, then in the cwd) > defaults.
  Flags are generated from dataclass fields; add a field and it gets a flag automatically.
- Zone coordinates are normalised 0..1.

## Conventions
- Feature plans go in `docs/features/YYYY-MM-DD-<slug>.md` with a `Date:` line under the title.
- Keep `rides.py` free of I/O so it stays unit-testable.
