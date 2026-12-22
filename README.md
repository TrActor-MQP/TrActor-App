# TrActor

**Desktop-side software for TrActor: UWB anchor self-calibration and real-time actor tracking.**

Four UWB anchors stand around the stage and every actor wears a UWB wearable on their belt. The radios (Qorvo DW3000) don't compute distances. They exchange packets and record raw timestamps, and the master anchor forwards those timestamps (plus each wearable's IMU readings) to the laptop over USB-C. Everything else happens in this Python package:

- decoding the USB-C stream from the master anchor
- turning raw timestamps into distances
- working out where the anchors stand (calibration)
- tracking every wearable's position with one Kalman filter each

| Node | Role |
| ---- | ---- |
| **MA** | Master anchor. Plugged into the laptop over USB-C; origin of the coordinate frame. |
| **A1, A2, A3** | Secondary anchors. A1 defines the +x axis. |
| **W1, W2, ...** | Wearables, named in the order they join a session (`W1` = first to join, not a particular belt). |

## Current status (December 2026)

| Area | State |
| ---- | ----- |
| USB-C protocol (`UsbSource`) | Implemented and tested against the firmware team's recorded streams. The message layouts are the PACKETS sheet's **proposed** layouts (rev 09); the firmware doesn't send them yet. |
| Anchor calibration | Implemented and tested on recorded and synthetic surveys. |
| Tracking (UWB only) | Implemented and tested on recorded and simulated data (about 2–6 cm RMS in tests). |
| Tracking with IMU | Implemented, **off by default** (`use_imu = false`). Needs board axes, IMU noise / bias and a starting heading before it helps on hardware (see [Before trusting real hardware](#before-trusting-real-hardware)). |
| Noise / tuning values | Placeholders. Nothing has been tuned on real hardware. |
| Hardware test script | Works (`scripts/hw_test.py`), tested against recorded data; not yet run on real boards. |
| User interface | Not in this repo. The package is a library plus the hardware test script. |

## Setup

Requires Python 3.12 or newer.

```sh
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"      # Windows
.venv/bin/python -m pip install -e ".[dev]"          # macOS / Linux
```

Run the tests from the repo root:

```sh
.venv\Scripts\python -m pytest
```

All tests run without hardware: they feed recorded USB byte streams through a fake serial port and simulate walking wearables. If pytest picks up unrelated plugins from your environment (for example ROS), set `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.

## How it works

```mermaid
flowchart TD
    A["UsbSource (sources.py)<br/>master anchor over USB-C"]
    B["twr.py<br/>raw DW3000 times → meters"]
    C["calibration/<br/>Survey → AnchorCoordinates"]
    D["tracking/<br/>TrackerReport + AnchorCoordinates → PositionEstimate"]
    E[("anchors.toml")]

    A -- "run_survey() → Survey" --> B
    A -- "range_records() → TrackerReport" --> B
    B --> C
    B --> D
    C -- "save_layout" --> E
    E -- "load_layout" --> D
```

Every startup has two phases.

### 1. Calibration (`tractor.calibration`)

The anchors range to **each other** (the "survey": each anchor initiates 20 exchanges with the other three). From the six anchor-to-anchor distances the app works out where the anchors stand, so nobody has to tape-measure the stage. All of it is in [`calibrate.py`](tractor/calibration/calibrate.py):

1. Convert every exchange to meters (via `twr.py`), grouped by direction (A→B and B→A).
2. Remove outliers per direction (median ± 3 robust sigmas) and average into one distance per pair.
3. Check that every pair is present and every triangle closes.
4. Solve the positions: classical MDS for a closed-form first guess, then robust least squares.
5. Fix the frame: MA at (0, 0), A1 on +x, and the mirror image chosen so MA → A1 → A2 → A3 runs counter-clockwise (or clockwise, per `winding` in `config.toml`).
   <!-- TODO(frame): rewrite for the per-show coordinate system (FRAME PLAN in tractor/calibration/calibrate.py): MA on the show's origin mark, A1 on the +x stage edge, mirror chosen so every anchor is inside the stage rectangle; no winding. Also update the "Calibration" hardware-check bullet below. -->

6. Validate: the solved layout must reproduce the measured distances (5 cm RMS, 10 cm per pair by default).

A bad survey doesn't raise: `calibrate` returns a `CalibrationResult` with `finished=False` and a list of `reasons` to show the user. The result can be saved with `save_layout` (TOML) and the raw survey with `save_survey` (JSON) for re-running later with different settings.

### 2. Tracking (`tractor.tracking`)

Once per 100 ms superframe, each wearable ranges to all four anchors and the master anchor sends one RANGE RECORD (ranges + IMU) per wearable. [`Tracker`](tractor/tracking/tracker.py) keeps one [`EKF`](tractor/tracking/ekf.py) per wearable. For each `TrackerReport` it:

1. works out the time step from superframe numbers (never the PC clock) and drops a repeat of the same superframe,
2. converts the raw times into floor distances (subtracting antenna delays and the anchor-to-belt height),
3. runs one EKF step: predict, then **one joint correction** with every range and (if enabled) the IMU from that report,
4. returns a `PositionEstimate` (`x`, `y` in meters, heading `theta`, which anchors were used, whether the track restarted).

The filter state is `[x, y, theta, vx, vy, ax, ay, w]`: position and velocity in the stage frame, and acceleration and yaw rate in the wearable's own frame (what the IMU measures). UWB ranges only measure position; heading comes from the IMU.

Track management, all automatic:

- A track starts from a trilateration fix once 3 or more anchors are heard.
- A range more than `nlos_threshold_m` (0.9 m) from what the filter expects is treated as blocked (NLOS) and skipped.
- After a gap longer than `max_gap_s` (1 s) the track restarts from a fresh fix.
- If fewer than 2 ranges are accepted for `reset_after_bad_frames` (10) frames in a row, the filter is lost and restarts.

Processing takes well under 1 ms per report, so 23 wearables fit easily inside one superframe.

## Using the package

```python
from tractor.calibration import calibrate_from_source
from tractor.config import load_config
from tractor.sources import UsbSource
from tractor.tracking.tracker import Tracker

config = load_config("config.toml")

with UsbSource(UsbSource.find_port(), 115200) as usb:   # baud rate is ignored over USB CDC
    usb.wait_for_anchors()

    result = calibrate_from_source(usb, config,
                                   survey_path="surveys/latest.json",
                                   layout_path="anchors.toml")
    if not result.finished:
        raise SystemExit("\n".join(result.reasons))

    tracker = Tracker(result.coords, config)
    for estimate in tracker.run(usb.range_records()):
        print(estimate.wearable, estimate.x, estimate.y)
```

To skip calibration and use a saved or tape-measured layout instead:

```python
from tractor.startup import load_tracker

tracker = load_tracker("config.toml", "anchors.toml")
```

`UsbSource` errors (no master anchor, cable unplugged, no data, refused command, ...) all derive from `TractorError` in [`exceptions.py`](tractor/exceptions.py), and each message says what the user can do about it. Corrupt frames are counted in `usb.badFrames` and skipped rather than raised.

### USB-C messages handled

Framing: `COBS(type u8 | length u16 LE | payload | CRC-16/CCITT-FALSE u16 LE)`, then `0x00`.

| Type | Message | Direction | Handled by |
| ---- | ------- | --------- | ---------- |
| `0x01` | START CALIBRATION | laptop → MA | `run_survey` (resent until ACKed) |
| `0x80` | ACK | MA → laptop | `send_with_ack` |
| `0x81` | ANCHORS READY | MA → laptop | `wait_for_anchors` (checks protocol version and anchor addresses) |
| `0x82` | SURVEY RAW | MA → laptop | `run_survey` |
| `0x83` | WEARABLE FOUND | MA → laptop | stored in `usb.wearableIds` (address → device ID) |
| `0x84` | RANGE RECORD | MA → laptop | `range_records` → `TrackerReport` |
| `0x88` | SURVEY DONE | MA → laptop | `run_survey` (survey still ends if it is lost) |
| `0x8F` | ERROR | MA → laptop | printed; a survey gap is counted |

Other messages on the PACKETS sheet (for example STOP SEARCH) aren't sent or handled yet.

## Configuration

| File | What it holds |
| ---- | ------------- |
| [`config.toml`](config.toml) | Tunable settings: `[ranging]` (antenna delays, anchor-to-belt height), `[calibration]` (outlier and validation thresholds, `winding`), `[ekf]` (noise, gating, restart rules, `use_imu`). Anything left out uses the default documented in [`config.py`](tractor/config.py). Unknown keys and wrong types are rejected so typos can't go unnoticed. |
| `anchors.toml` | Anchor positions written by `save_layout` after calibration. Not in the repo; created per venue. |
| [`anchors_measured.toml`](anchors_measured.toml) | Tape-measured anchor positions for hardware tests (same format). **The values in it are examples**: replace them with real measurements. |

Fixed facts that never change per venue (tick length, anchor addresses, IMU scale factors) are in [`constants.py`](tractor/constants.py), not the config.

## Hardware testing

[`scripts/hw_test.py`](scripts/hw_test.py) runs one test session against the master anchor and saves every record to `logs/<time>.jsonl`, so a session can be replayed later with different settings. It uses tape-measured anchor positions (`--anchors`, default `anchors_measured.toml`) so calibration errors don't mix into tracking results.

```sh
# tag on a tape-measured spot: per-anchor range bias / noise and position error, PASS or FAIL
python scripts/hw_test.py static --truth 4.0 3.0 --seconds 30

# print positions while walking (about 2 Hz)
python scripts/hw_test.py live

# wearable lying still: IMU mean (-> imu_bias_*) and std (-> imu_*_sigma)
python scripts/hw_test.py imu-still --seconds 60

# replay a saved session
python scripts/hw_test.py static --replay logs/20261221-140000.jsonl --truth 4.0 3.0
```

The master anchor is found by its USB ID; pass `--port COM5` to choose one. A run ends after `--seconds`, on Ctrl-C, or when the master anchor stops sending, and prints its results in every case. Exit code: 0 = completed (and PASS in static mode), 1 = static FAIL, 2 = couldn't start. `python scripts/hw_test.py --help` lists every option.

## Before trusting real hardware

Every assumption about the real boards, firmware, packet layout or physical setup is marked in the code with a comment starting `HARDWARE CHECK`:

```sh
git grep -n "HARDWARE CHECK"
```

The main ones:

- **Packet layouts.** Re-check every USB message against the firmware once it actually sends them.
- **Distances.** Run `hw_test.py static`. A constant bias per anchor means antenna delay (`antenna_delay_m`); an error that grows with distance points at the TWR formula or the clock-offset sign in `twr.py`.
- **Calibration.** Compare a couple of tape-measured anchor distances with the calibrated ones, and set `winding` to match how the anchors are actually placed (if it's wrong, the layout comes out mirrored and nothing warns you).
- **Noise values.** Measure `range_sigma_m` (static test) and the IMU noise and bias (`imu-still`). The tests show the filter is only well-behaved when its noise settings match the real noise.
- **IMU, before turning on `use_imu`:**
  1. Map the board axes in `tracker.imu_from_report`: which way is forward on the belt, and the gyro sign. A rotated mapping is absorbed into the heading, but a mirrored one (for example a flipped gyro sign) throws tracking off by metres.
  2. Measure the IMU bias and noise.
  3. Give tracks a real starting heading. Tracks currently start at heading 0, and with a wrong starting heading the IMU makes tracking worse than UWB-only. This is the one expected-failure test (`test_imu_with_unknown_starting_heading_is_no_worse`).

  With all three in place, the simulated tests show the IMU roughly halving the position error and holding a track when only one anchor is heard.

## Repository map

| Path | Contents |
| ---- | -------- |
| [`tractor/constants.py`](tractor/constants.py) | Fixed physical / protocol numbers: DW3000 tick, anchor addresses, wearable naming, IMU scale factors |
| [`tractor/types.py`](tractor/types.py) | Data containers: `AnchorMessage`, `Survey`, `TrackerReport`, `AnchorCoordinates`, `CalibrationResult`, `PositionEstimate`, ... |
| [`tractor/config.py`](tractor/config.py) | Every tunable setting with its default, plus the `config.toml` loader and validation |
| [`tractor/exceptions.py`](tractor/exceptions.py) | `TractorError` and every error below it |
| [`tractor/sources.py`](tractor/sources.py) | `UsbSource`: framing, parsing, and conversion to `types.py` |
| [`tractor/twr.py`](tractor/twr.py) | Raw DW3000 times → distance (the only place this is done) |
| [`tractor/calibration/calibrate.py`](tractor/calibration/calibrate.py) | The whole calibration pipeline, plus saving / loading surveys and layouts |
| [`tractor/tracking/tracker.py`](tractor/tracking/tracker.py) | `Tracker`: one filter per wearable, time steps, ranges |
| [`tractor/tracking/ekf.py`](tractor/tracking/ekf.py) | `EKF`: motion / range / IMU models, joint update, track management |
| [`tractor/startup.py`](tractor/startup.py) | `load_tracker(config, anchors)` |
| [`scripts/hw_test.py`](scripts/hw_test.py) | Hardware test runner |
| [`tests/fixtures/usb_samples.json`](tests/fixtures/) | The firmware team's recorded USB streams with ground truth (copied from tractor-common; see its README) |

### Tests

| File | Covers |
| ---- | ------ |
| `test_sources_survey.py` | Surveys from the recorded USB streams: framing, ordering, gaps, lost SURVEY DONE, full calibration against the true layout |
| `test_sources_ranging.py` | RANGE RECORDs from the recorded streams: decoding, distance accuracy, IMU units, corrupt frames, ERROR frames, joining / lost wearables |
| `test_calibration.py` | Calibration on synthetic surveys: outliers, direction gaps, collinear anchors, bad pairs, saving / replaying surveys |
| `test_config.py` | Config loading and validation, anchor-file checks, config reaching the filter |
| `test_ekf_math.py` | The EKF against the textbook equations: Jacobians, predict / update, process and sensor noise, statistical consistency |
| `test_tracker_sim.py` | Ranging maths and the tracker on simple simulated walks |
| `test_tracking_realtime.py` | Real-time tracking on a physically consistent simulated walker: accuracy with and without IMU, dropouts, NLOS, restarts, many wearables, timing budget, recorded stream end to end |
| `test_hw_test.py` | The hardware test script: logs, replay modes, and a live session over the recorded USB stream |

## Known gaps

- `CalibrationError` exists but nothing raises it; a stopped survey raises `RuntimeError`.
- A restart after a gap resets the heading to 0 (a restart after being lost keeps it).
- `filterpy` is listed as a dependency but isn't used.
- Unused leftovers: `WearableAttributes` (types.py), `DW_DISTANCE_PER_TICK` and `EXPECTED_*_BYTES` (constants.py).
- Some calibration edge cases are untested; each is marked `TODO(test)` in `calibrate.py`.

---

*Author: Delia Jasper*
