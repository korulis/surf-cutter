# Pop-up rides: keep them whole and with the right surfer

Date: 2026-11-12

## Context
The user suggested tracking the **board** a surfer starts with, instead of the surfer. When someone practises pop-ups their body shape changes completely (lying ↔ standing). That rides get split, and they also land with the wrong surfer.

Measured on Joana's pop-up practice (2026-11-09, 48:55–49:45), every 0.5 s, against normal standing rides:

| | pop-up practice | standing rides |
|---|---|---|
| board found by YOLO (COCO "surfboard") | **1%** of frames | 24–34% |
| person found (today: 480 px, conf 0.3) | **47%** | 76–92% |
| person found (640 px, conf 0.2) | **66%** | 96% |

- **Board tracking isn't workable with the model we have.** A board lying flat in foam, often edge-on, is almost never detected. It would need a custom-trained board detector: hundreds of hand-labelled frames and a training run. That's not cheap, and it's out of scope.
- **The split rides come from the person detector missing a lying surfer in half the frames.** A larger inference size plus a lower confidence threshold recovers a good part of that, with few extra false boxes; the zone and duplicate suppression handle those.
- **The wrong surfer** comes from the colour signature. The re-ID experiment showed that a re-ID embedding puts all of Joana's lying/foam rides with her (0 wrong vs 3 with colour). It also cleanly separates junk on Virgis (junk ≥ 4.7 vs real ≤ 3.5).

So the user's goal is reached through a better person detector plus re-ID identity.

## Changes

### 1. More sensitive person detection (`surfcut/config.py`, `config.example.yaml`)
- `detection.imgsz` 480 → 640 and `detection.conf` 0.3 → 0.2.
- Expected cost: inference about 1.8× slower, roughly +5–8 min per hour of video. Measure it on the first re-detection.
- The 640 px OpenVINO export already exists in `~/.cache/surfcut`, a side effect of the test above.

### 2. Re-ID identity computed at detection time (`surfcut/reid.py` new, `surfcut/detect.py`, `surfcut/identify.py`)
- `reid.py`:
  - downloads `person-reidentification-retail-0288` (FP16, ~1 MB) on first use to `~/.cache/surfcut/reid/`, like the YOLO weights;
  - `embed(frame_crop) -> 256-d L2-normalised` via OpenVINO.
- `detect.detect`:
  - per box: crop from the frame we already decode and embed it, alongside `box_signature`;
  - cache it as `detections_reid.npy` (float16) next to `detections_signatures.npy`;
  - bump `CACHE_VERSION` so old caches re-detect;
  - decode stays at `decode_width` 640: crops are upscaled to 256×128. If ride-level accuracy drops vs the experiment, which used 1280 px crops, raise `decode_width` to 960.
- `identify`:
  - the ride feature is the median of the box re-ID embeddings, renormalised;
  - colour is kept as a fallback when no re-ID file exists (old caches, or the model unavailable);
  - `surfers.feature: reid | colour` (default `reid`).

### 3. Grouping = the user's approach (`surfcut/identify.py`, `surfcut/config.py`)
- Find the established surfers: ward into `count + 2` groups and keep the groups with ≥ `min_rides` (5) rides.
- Give every ride to the nearest established surfer: mean distance to its 3 nearest rides in that group.
- If that distance is more than `junk_distance` (4.3) × the median ride's distance → `unsorted`.
- Named-people mode (`surfers.people`) uses the same feature and the same junk threshold.
- New config keys: `surfers.min_rides`, `surfers.extra_groups`, `surfers.junk_distance`. They get flags automatically.
- `surfers_sheet`: the `unsorted` row goes last.
- Tests in `tests/test_identify.py` on synthetic features:
  - outliers go to unsorted, and 5 groups stay 5;
  - a far ride with `count=6` doesn't take a group;
  - named mode still works;
  - the colour fallback works.

### 4. Re-detect and compare all five videos (background, sequential, ~1.5 h total)
- Videos: 2026-11-08, 2026-11-09, 2026-11-10 Karolis 10:30, Virgis 9:30, Karolis 19:00.
- Use `--no-cut` first. For each video, report:
  - ride count vs before;
  - the pop-up segment on 2026-11-09: how many rides 48:55–49:45 became, before vs after;
  - `surfers.jpg` groups and the unsorted list.
- Recut only after the user has looked at them.
- Warn first that recuts rebuild folders from `rides.csv`, so hand-renamed folders like `20261110_surfer_2_karolis` are lost unless the names go into `surfers.people`.

## Docs
- `docs/features/2026-11-12-popups-reid.md`: this plan plus the measurements, and the board-tracking finding so it isn't retried blindly.
- README: speed table, the `unsorted/` folder, re-ID.
- `CLAUDE.md`: architecture line.

## Verification
1. `.venv/bin/pytest -q`.
2. 2026-11-09 pop-up segment:
   - fewer, longer rides;
   - all of them in Joana's folder;
   - spot-check by playing the clips.
3. Virgis: the junk rides #2, #3, #4 and #6 are in `unsorted` automatically, matching the hand fix without editing `rides.csv`.
4. Karolis 10:30: #35 and #69 stay with surfer_2.
5. Detection time per video is reported, before vs after.
6. Commit after each step: detection defaults, re-ID caching, grouping.

## Dry run before re-detection (2026-11-12)
New grouping on the old detections + the experiment's re-ID embeddings:
- Virgis (auto): junk #2, #3, #4, #6 → unsorted automatically (matches the hand fix).
- 2026-11-09 (named): 0 rides differ from the labels; all pop-up rides with Joana; only #119 (walking out) unsorted.
- 2026-11-09 (auto): 5 surfers; Joana's pop-up rides #108, #111–114 unsorted.
- Karolis 10:30 (auto): 3 surfers, 2 rides differ.
Change from the plan: decode_width 640 → 1280, because the re-ID experiment was validated on 1280 px crops.
