# surfcut

Cuts a fixed-camera (tripod) wave-pool session video into one clip per ride, sorted
into a folder per surfer. Built for Citywave Vilnius but works for any standing wave
with a fixed camera. Runs locally on a CPU, so it costs nothing to run.

Each clip starts `pre_roll` seconds (default 1) before the surfer enters the wave and
ends `post_roll` seconds (default 2) after they fall and get flushed out.

## TL;DR

```bash
# 1. Optional, for more precise cuts: draw the pool area (wave zone) by hand.
#    Skip it and the zone is found automatically. Saved to ~/Videos/surfcut.yaml.
.venv/bin/surfcut zone ~/Videos/session.mp4

# 2. Cut the whole session (detection is the slow part: about a third to half of the video length)
.venv/bin/surfcut run ~/Videos/session.mp4
#    -> ~/Videos/session_rides/<date>_surfer_1/..._ride_001.mp4, ... one folder per surfer

# 3. Optional: name the surfers. Look at session_rides/surfers.jpg, then put one ride
#    time per person in ~/Videos/surfcut.yaml and rerun:
#      surfers:
#        people:
#          Karolis: ["03:10"]
#          Benas: ["05:00"]
.venv/bin/surfcut run ~/Videos/session.mp4

# 4. Optional: fix single rides by editing session_rides/rides.csv (delete a row,
#    change times, join a split ride), then cut exactly what it says
.venv/bin/surfcut cut ~/Videos/session.mp4
```

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[dev]"
```

Requires `ffmpeg` and `ffprobe` on the PATH. The YOLO weights (~5 MB) download on first run.

## Use

```bash
# Optional, for more precise cuts: draw the wave zone by hand first
# (saved to surfcut.yaml next to the video; without it the zone is found automatically)
.venv/bin/surfcut zone ~/Videos/session.mp4

# Full pipeline: detect -> sort by surfer -> cut
.venv/bin/surfcut run ~/Videos/session.mp4            # output: ~/Videos/session_rides/
.venv/bin/surfcut run ~/Videos/session.mp4 -o ~/clips --pre 3 --post 2 --surfers 6

# Review before cutting
.venv/bin/surfcut run ~/Videos/session.mp4 --no-cut   # writes rides.csv + preview images only
#   edit ~/Videos/session_rides/rides.csv (delete false rides, adjust times, rename surfers)
.venv/bin/surfcut cut ~/Videos/session.mp4            # cuts exactly what rides.csv says
```

### The wave zone

A person counts as riding while their feet are inside the zone. By default it is found
automatically for every video (`detection.zone: auto`), following the rules below:
the pool walls and the near pool edge come from a person-free median frame, and the
back line goes where the ride count stops falling as the line moves forward from the
back wall (behind the crest, the people standing in the flat water add "rides").
`surfcut run` prints where it put the back line, and `zone.jpg` shows the zone.
If it looks wrong, run `surfcut zone`: the editor opens on the automatic zone, and
whatever you save is used from then on instead.

The zone editor opens on one frame with the current zone in yellow. Drag a red corner
to move it; click anywhere else to add a corner (it joins the nearest side); right-click
a corner to delete it; `r` clears everything so you can click a new outline from scratch.
Enter or `s` saves (to the video's `surfcut.yaml`); Esc or closing the window cancels.

How to draw it by hand (Citywave Vilnius), which is also what the automatic zone does:

1. Start at the bottom corners of the pool: the frame's bottom corners if the pool
   reaches the bottom of the frame, otherwise the near pool edge, so the grey floor
   where people walk in front of the camera is left out.
2. Go up each side to where the pool ledge meets the edge of the frame.
3. Follow the ledges up and back to the back line, keeping a little inside the pool
   edge: people hold on to the walls, climb out and sit on them, and with the walls
   in the zone one surfer's ride runs on into the next.
4. Close the back line along the top of the wave crest. Not further back: the flat
   water behind the wave is where waiting and fallen surfers stand all session. Not
   lower: riders' feet reach a few percent below the crest. Jumps above the line are
   fine, since a ride only ends after 1.8 s outside the zone.

Detection is cached in `<output>/detections.json`, so re-running `run` with different
ride, zone or surfer settings takes seconds. Pass `--redetect` to force it.

## Output

```
session_rides/
  rides.csv            id, surfer, clip_start, clip_end (seconds or mm:ss), duration, at
  zone.jpg             a frame with the wave zone outlined in red
  rides_preview.jpg    one thumbnail per ride, for spotting false detections
  surfers.jpg          one row per surfer group, so you can see who is who
  20261109_surfer_1/2026-11-09-18-30-12_ride_001.mp4
  20261109_surfer_2/...
  unsorted/            rides that match no surfer (passers-by, guests, camera setup)
  detections.json      detection cache (+ detections_signatures.npy, detections_reid.npy)
```

The `surfer` column in `rides.csv` is the folder name. Change it to a real name
(e.g. `Karolis`) or fix a wrong grouping, then run `surfcut cut`. Folders are prefixed
with the date the video was recorded (from its metadata, else the file date), e.g.
`20261109_Karolis`; turn that off with `--date-prefix false`. Clip files are named by
the wall-clock time the clip starts (recording start + time into the video). The
recording start is read from the file name (Android: `20261110_103119664.mp4`), else
the video's metadata; if it's wrong, set `cut.recording_start: "2026-11-09 18:30:00"`.

Re-cutting removes only clips with the tool's own names, so a clip you renamed
(`..._ride_019_best_snap.mp4`) is kept. To join a ride that was split in two (the
detector lost the surfer for a moment), set the first row's `clip_end` to the second
row's, delete the second row, and run `surfcut cut`.

## Who is who

Each detected person gets a re-identification fingerprint (Intel's
`person-reidentification-retail-0288`, ~1 MB, downloaded once into `~/.cache/surfcut`).
Unlike clothing colours it still recognises someone lying on the board or half hidden
in foam. The surfers are the groups with at least `min_rides` (5) rides; every ride
goes to the most similar surfer. Rides that look like nobody (people walking past the
camera, camera setup, one-off guests, the end of the previous session) go to
`unsorted/` instead of taking a surfer's folder. `--feature colour` uses the old
clothing-colour grouping.

## Naming surfers

Optional: without names, surfers still get their own folders (`surfer_1`, `surfer_2`, ...),
which you can rename by hand afterwards.

Automatic grouping gets most rides right but can't know names, and it can still mix up
someone who looks different on some rides (lying on the board, hidden in spray) or
two people dressed alike. Put the names in the video's `surfcut.yaml`, each with one
or more times (mm:ss) that fall inside one of that person's rides:

```yaml
surfers:
  people:
    Joana: ["03:10", "49:00"]   # standing, and lying on the board
    Mantas: ["01:30"]
    Helmet: ["00:10", "02:45"]
```

Rerun `surfcut run` (cached, seconds). Groups grow out from these examples: each ride
joins whoever its most similar already-named ride belongs to. Check `surfers.jpg`; if a
ride is still wrong, add its time to the right person and rerun. Folders get the names
(`20261109_Joana/`), and since they come from the config they survive re-cuts, which
renaming folders by hand does not.

## Configuration

All settings live in `config.example.yaml` with comments. Copy it to `surfcut.yaml`
next to the video (or in the current directory; next to the video wins) or pass
`-c file.yaml`. Each command prints which config file it used. Every key also
has a flag (`surfcut run --help`); precedence is flag > file > built-in default.

## Speed

Measured on a 4-core i7-8550U laptop (no GPU) with a 31-minute 720p HEVC video:

| step | time |
|---|---|
| detection at `--sample-fps 5` | ~11 min (measured before re-ID was added); a 17.5-min 720p H.264 video took ~7 min (2026-11-28) |
| detection at 30 fps | roughly real time (~30 min) |
| re-running with other ride/zone/surfer settings (cached) | ~20 s |
| cutting 56 clips, `--mode reencode` | ~9 min |
| cutting, `--mode copy` | seconds (cuts snap to keyframes) |

HEVC decoding is a large part of the detection time, so `--sample-fps 5` is the
main speed knob.
