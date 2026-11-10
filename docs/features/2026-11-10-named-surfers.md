# Fix ride splits and wrong surfer groups (named surfers)

Date: 2026-11-10

## Context
On the 2026-11-09 video (`/home/karolis/Downloads/20261109joana/`) the user named the folders and found 3 problems:
1. A man in a black helmet rode a few waves at the start; he was put in Joana's folder and should get his own.
2. `surfer_1` and `surfer_6` are both Joana. In `surfer_6` she is practising pop-ups lying on the board, so the colour signature (upper/lower body bands of a standing person) doesn't match.
3. Rides 6 and 7 are one ride.

Read-only analysis of the cached detections:
- **Splits:** 6→7 is a 1.2 s detection gap, just over `gap_merge = 1.0`. The same happens for 12→13, 19→20, 65→66, 71→72, 77→78, 91→92 and 117→118. Every pair with a gap of 1.4 s or less was clustered as the same surfer. The shortest gap between *different* surfers was 1.6 s (51→52, 0.5 frame-widths apart).
- **Zone:** the zone already reaches the bottom of the frame. The lying rides (114–120) are detected; rides 117 and 118 even have feet at y = 1.00, meaning Joana is cut off by the camera frame, not by the zone. So extending the zone won't help; only the grouping is wrong.
- **Lying rides** have short, wide boxes (w/h ≈ 1.2, h ≈ 0.11). Their colours can't be matched to standing Joana automatically.

Also: the user renamed the folders by hand. Any recut deletes `*/ride_*.mp4` and recreates folders from `rides.csv`, so those hand names would be lost. Names should live in config instead.

## Changes

### 1. Ride splits: `ride.gap_merge` 1.0 → 1.5 (`surfcut/config.py`, `config.example.yaml`)
- To avoid linking a different surfer across a long gap, cap the allowed link distance in `surfcut/rides.py::find_rides` with a new `ride.max_link_distance = 0.5`:
  `allowed = min(max_jump + max_speed*dt, max_link_distance)`.
  Same-ride pairs above were all ≤ 0.20 apart; different-surfer pairs were 0.3–0.55.
- Add a test in `tests/test_rides.py`: a 1.2 s detection gap stays one ride; a far-away rider after a 1.4 s gap stays separate.

### 2 + 1. Named surfers from example rides (`surfcut/config.py`, `surfcut/identify.py`, `surfcut/cli.py`)
- New `surfers.people`: a mapping name → list of times (`mm:ss` or seconds) inside rides of that person, set in the per-video `surfcut.yaml`. Example:
  ```yaml
  surfers:
    people:
      Joana: ["02:40", "48:55"]      # standing + lying on the board
      Helmet: ["00:05"]
      Ruta: ["00:30"]
      Mantas: ["01:20"]
      KarolisX: ["01:53"]
      KarolisB: ["04:24"]
  ```
- Times are used, not ride ids, because ids shift when rides merge or split.
- `identify.assign_surfers`:
  - With `people` set, each time is resolved to the ride containing it (`clip_start <= t <= clip_end`, reusing `cut.parse_time`). That ride becomes a seed.
  - Every other ride gets the name of the person whose nearest seed signature (`ride_signature`, euclidean) is closest. A person can list several seeds (e.g. standing and lying Joana).
  - An unmatched time is an error that names the time.
  - Without `people`, the current ward clustering is kept.
- Names go into `rides.csv`, so folders become `20261109_Joana` etc. (date prefix unchanged), and they survive recuts.
- `surfers.people` is YAML-only: add it to `NOT_CLI` like `zone`.
- Tests in `tests/test_config_cut.py` or a new `tests/test_identify.py`, on synthetic signatures:
  - seeds pull rides to the nearest person;
  - two seeds per person both work;
  - an unknown time raises.

### Docs
- README: a "Naming surfers" section with the workflow: run → look at `surfers.jpg` / `rides_preview.jpg` → put names and example times in `surfcut.yaml` → rerun (cached, seconds).
- `docs/features/2026-11-10-named-surfers.md`: this plan.
- `CLAUDE.md`: architecture line for seeds.

## Apply to the 2026-11-09 video
- Write `surfers.people` into `/home/karolis/Downloads/20261109joana/surfcut.yaml`.
  - The seed times for Joana, Ruta, Mantas and the two Karolises come from the user's folder names (map `surfer_N` → name via current `rides.csv`).
  - Joana gets one standing and one lying seed (ride 117).
  - The helmet man gets ride 1 (00:00–00:22): its thumbnail shows a man in black.
  - Look at the frames to confirm which early rides are his before writing the seeds.
- Rerun from cache and recut.
- The hand-renamed folders get replaced by `20261109_<Name>` folders.

## Verification
1. `.venv/bin/pytest -q`: all tests pass, including the new ones.
2. On 2026-11-09:
   - Rides 6+7 (and 12+13, …) are single rides.
   - `surfers.jpg` shows one row per name.
   - The helmet man has his own few rides.
   - Joana's row includes the lying rides.
   - Spot-check mid-ride frames of the helmet rows.
3. Rerun 2026-11-08 from cache with the new `gap_merge`/`max_link_distance`. Check that no rides of different surfers got merged: compare ride counts, and check that every merged pair was the same surfer before.
4. Commit after each step (splits fix, named surfers).

## Outcome (2026-11-10)
- `gap_merge` became 1.3, not 1.5: on 2026-11-08 at 24:46 the next surfer jumps in at the
  exact corner the previous one left 1.4 s earlier, so 1.5 merged two surfers.
- Nearest-example matching left lying/foam rides with the wrong person; replaced with
  growing groups from the examples (closest unnamed ride to any named ride first).
- 2026-11-09 needed two extra Joana examples (49:28 face in foam, 49:40 kneeling).
