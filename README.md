# TrActor

**UWB anchor calibration and real-time actor tracking — desktop app.**

## Big picture

Four UWB anchors stand around the stage:

| Anchor | Role |
| ------ | ---- |
| **MA** | Master anchor (connected to the desktop over USB-C) |
| **A1**, **A2**, **A3** | Secondary anchors |

Actors wear a UWB **wearable** on their belt.

The radios (Qorvo DW3000) **do not compute any distances themselves**. They only exchange packets and record raw timestamps. The master anchor forwards those raw timestamps to this desktop app over USB-C, and everything else happens here, in Python:

- distance math
- anchor calibration
- position tracking

## Startup phases

Every startup runs two phases:

1. **Calibration** (`tractor.calibration`)
   The anchors range to each other ("the survey") so the app can work out where they are standing. The result is an `AnchorLayout` (2D positions in meters).

2. **Tracking** (`tractor.tracking`)
   Each wearable ranges to every anchor once per 100 ms superframe. An adaptive Extended Kalman Filter turns those ranges into a smoothed position + velocity per wearable.

## Data flow

```mermaid
flowchart TD
    A["DataSource<br/>(sources.py: USB / simulator / saved log)"]
    B["twr.py<br/>raw DW3000 ticks → meters"]
    C["calibration/<br/>survey → AnchorLayout"]
    D["tracking/<br/>RangeRecord + AnchorLayout → PositionEstimate"]

    A -- "raw CalSample / RangeRecord objects (types.py)" --> B
    B --> C
    B --> D
    C -. "AnchorLayout" .-> D
```

## Package map

| Module | Purpose |
| ------ | ------- |
| [`constants.py`](tractor/constants.py) | Fixed physical / protocol numbers (speed of light, tick size, …) |
| [`types.py`](tractor/types.py) | Data containers passed between stages |
| [`config.py`](tractor/config.py) | Every tunable number, plus the `config.toml` loader |
| [`sources.py`](tractor/sources.py) | Where raw data comes from (USB-C, simulator, saved log) |
| [`twr.py`](tractor/twr.py) | Raw DW3000 times → distance |
| [`sim.py`](tractor/sim.py) | Simulated stage for testing without hardware |
| [`calibration/`](tractor/calibration/) | Anchor self-calibration |
| [`tracking/`](tractor/tracking/) | Adaptive EKF, one per wearable |

## Calibration (`tractor.calibration`)

Anchor self-calibration. Most callers only need `calibrate`.

At startup the four anchors range to **each other** (the "survey"). From the six anchor-to-anchor distances this package works out where the anchors stand, so nobody has to tape-measure the stage.

**Files, in pipeline order:**

| File | Purpose |
| ---- | ------- |
| [`clean.py`](tractor/calibration/clean.py) | Raw samples → six clean pair distances, plus sanity checks |
| [`solve.py`](tractor/calibration/solve.py) | Six distances → 2D anchor positions in a fixed frame |
| [`calibrate.py`](tractor/calibration/calibrate.py) | Runs the whole pipeline, validates the result, and saves / loads the layout to a TOML file |

**Public functions** (re-exported from `tractor.calibration`):

```python
calibrate(samples, config)             # -> CalibrationResult
calibrate_from_source(source, config)  # -> CalibrationResult
save_layout(layout, path)
load_layout(path)
```

## Tracking (`tractor.tracking`)

Real-time tracking: an Adaptive EKF per wearable. Most callers only need `Tracker`.

**Files:**

| File | Purpose |
| ---- | ------- |
| [`tracker.py`](tractor/tracking/tracker.py) | `Tracker`: raw range records in, `PositionEstimate`s out. Keeps one filter per wearable and works out `dt`. |
| [`ekf.py`](tractor/tracking/ekf.py) | `AdaptiveEKF`: the Kalman filter for **one** wearable (motion model, range model, start / restart logic) |
| [`adaptation.py`](tractor/tracking/adaptation.py) | The adaptive rules the EKF runs every frame (noise learning, NLOS gate, motion adaptation) |

**Public names** (re-exported from `tractor.tracking`): `Tracker`, `AdaptiveEKF`, `AdaptationRule`, `NoiseLearning`, `NlosGate`, `MotionAdaptation`, `NoAdaptation`, `default_rules`.

**Typical use:**

```python
tracker = Tracker(layout, config)
for record in source.range_records():
    estimate = tracker.process(record)   # None until the track can start
    if estimate is not None:
        draw(estimate.wearable, estimate.x, estimate.y)
```

**To compare against a plain (non-adaptive) EKF:**

```python
Tracker(layout, config, rules_factory=lambda: [NoAdaptation()])
```

## Checking against the real hardware

> [!IMPORTANT]
> Every place where the code makes an assumption about the real boards, firmware, packet layout or physical setup is marked with a comment that starts with `HARDWARE CHECK:`.
>
> Search the repo for that string to get the full list of things to confirm before trusting results from real hardware:
>
> ```sh
> git grep -n "HARDWARE CHECK:"
> ```

---

*Author: Delia Jasper*
