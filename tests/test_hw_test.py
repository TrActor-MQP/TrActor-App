"""scripts/hw_test.py, the hardware test runner, exercised without hardware.

Replay runs use logs built from simulated reports (test_tracker_sim.make_report);
the live run plays the firmware team's recorded USB stream through FakeSerial,
so the whole path (find port -> open -> ANCHORS READY -> RANGE RECORDs -> log
-> tracker -> printout) runs as it will on the bench.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tractor.calibration import save_layout
from tractor.calibration.calibrate import align
from tractor.constants import ANCHOR_IDS
from tractor.exceptions import DeviceNotFound, NoDataError
from tractor.types import AnchorCoordinates

from test_tracker_sim import ANCHORS, make_report
from usb_fakes import CONNECT, SCENARIOS, source_for, stream

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "hw_test.py"


def load_script():
    spec = importlib.util.spec_from_file_location("hw_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # type: ignore[union-attr]
    return mod


hw = load_script()


@pytest.fixture
def files(tmp_path):
    """Anchor file for ANCHORS, and a default config."""
    anchors = tmp_path / "anchors.toml"
    save_layout(ANCHORS, anchors)
    config = tmp_path / "config.toml"
    config.write_text("[ekf]\nuse_imu = false\n", encoding="utf-8")
    return ["--anchors", str(anchors), "--config", str(config)]


def write_log(path, n=100, pos=(4.0, 3.0), imu=(0.0, 0.0, 0.0), imu_noise=0.0, seed=0, wearables=("W1",)):
    """A replay log of a still tag, n superframes per wearable."""
    rng = np.random.default_rng(seed)
    reports = []
    for k in range(n):
        for w in wearables:
            noisy = tuple(v + rng.normal(0, imu_noise) for v in imu)
            reports.append(make_report(k, pos, rng, 0.03, wearable=w, imu=noisy))
    list(hw.save_records(reports, path))
    return path


# ---------------------------------------------------------------- the script itself

def test_script_imports_and_shows_help():
    """Run as a real subprocess: catches import errors like a removed helper."""
    out = subprocess.run([sys.executable, str(SCRIPT), "--help"], cwd=REPO,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "static" in out.stdout and "imu-still" in out.stdout


def test_static_needs_truth(files):
    with pytest.raises(SystemExit):
        hw.parse_args(["static", "--replay", "x.jsonl"])


# ---------------------------------------------------------------- logs

def test_log_round_trip_keeps_every_field(tmp_path):
    src = source_for(CONNECT + stream("tracking"))
    src.wait_for_anchors()
    recs = []
    with pytest.raises(NoDataError):
        for r in src.range_records(idle_timeout=0.2, first_record_timeout=0.2):
            recs.append(r)
    path = tmp_path / "logs" / "session.jsonl"
    assert list(hw.save_records(recs, path)) == recs          # passes records through
    assert list(hw.replay_records(path)) == recs              # and reads them back exactly
    assert len(path.read_text(encoding="utf-8").splitlines()) == len(recs)


def test_log_is_flushed_record_by_record(tmp_path):
    path = tmp_path / "s.jsonl"
    gen = hw.save_records((make_report(k, (4, 3)) for k in range(5)), path)
    next(gen), next(gen)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2   # on disk before the run ends


# ---------------------------------------------------------------- replay modes

def test_static_replay_passes(tmp_path, files, capsys):
    log = write_log(tmp_path / "still.jsonl")
    assert hw.main(["static", "--replay", str(log), "--truth", "4", "3", *files]) == 0
    out = capsys.readouterr().out
    assert "100 records" in out and "PASS" in out
    for a in ANCHOR_IDS:
        assert out.count(f"\n{a} ") == 1                      # one table row per anchor


def test_static_replay_fails_on_wrong_truth(tmp_path, files, capsys):
    log = write_log(tmp_path / "still.jsonl")
    assert hw.main(["static", "--replay", str(log), "--truth", "4.5", "3", *files]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_seconds_counts_superframes_of_the_chosen_wearable(tmp_path, files, capsys):
    log = write_log(tmp_path / "two.jsonl", wearables=("W1", "W2"))
    hw.main(["static", "--replay", str(log), "--truth", "4", "3", "--seconds", "2",
             "--wearable", "W2", *files])
    out = capsys.readouterr().out
    assert "20 records" in out                                # 2 s = 20 superframes of W2 only


def test_imu_still_reports_bias_and_noise(tmp_path, files, capsys):
    log = write_log(tmp_path / "imu.jsonl", n=300, imu=(0.12, -0.05, 0.01), imu_noise=0.02)
    assert hw.main(["imu-still", "--replay", str(log), *files]) == 0
    out = capsys.readouterr().out
    assert "300 samples" in out
    means = [float(line.split("mean")[1].split()[0]) for line in out.splitlines()
             if line.lstrip().startswith(("accel", "gyro"))]
    assert means == pytest.approx([0.12, -0.05, 0.01], abs=0.005)


def test_live_replay_prints_about_2_hz(tmp_path, files, capsys):
    log = write_log(tmp_path / "walk.jsonl", n=50)
    assert hw.main(["live", "--replay", str(log), *files]) == 0
    assert capsys.readouterr().out.count(" sf=") == 10        # every 5th of 50


# ---------------------------------------------------------------- live (recorded USB stream)

@pytest.fixture
def fixture_files(tmp_path):
    """The recorded stream's anchor layout (in calibration's frame) and height offset."""
    truth = SCENARIOS["tracking"]["truth"]["anchor_positions_m"]
    X = align(np.array([truth[a][:2] for a in ANCHOR_IDS]))
    anchors = tmp_path / "fixture_anchors.toml"
    save_layout(AnchorCoordinates({a: tuple(X[i]) for i, a in enumerate(ANCHOR_IDS)}), anchors)
    config = tmp_path / "fixture_config.toml"
    config.write_text("[ranging]\nheight_offset_m = 0.8\n", encoding="utf-8")   # 2.0 m anchors, 1.2 m belt
    return ["--anchors", str(anchors), "--config", str(config)]


def fake_usb(monkeypatch, data, opened):
    """Make hw_test's UsbSource play ``data`` and remember the source it built."""
    class FakeUsbSource:
        @staticmethod
        def find_port():
            return "FAKE"

        def __new__(cls, port, baudrate):
            src = source_for(data)
            opened.append(src)
            return src

    monkeypatch.setattr(hw, "UsbSource", FakeUsbSource)


def test_live_session_logs_everything_and_ends_when_data_stops(tmp_path, fixture_files, monkeypatch, capsys):
    opened = []
    fake_usb(monkeypatch, CONNECT + stream("tracking"), opened)
    code = hw.main(["live", "--idle-timeout", "0.2", "--log-dir", str(tmp_path / "logs"), *fixture_files])
    out = capsys.readouterr().out
    assert code == 0
    assert "master anchor on FAKE" in out and "wearable: W1" in out
    assert "stream ended" in out                              # NoDataError ends the run, no traceback
    assert out.count(" sf=") > 5
    assert not opened[0].ser.is_open                          # port closed afterwards
    (log,) = (tmp_path / "logs").glob("*.jsonl")
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 119                                  # every record, both wearables
    assert {hw.report_from_json(l).wearableName for l in lines} == {"W1", "W2"}


def test_live_static_session_on_recorded_stream(tmp_path, fixture_files, monkeypatch, capsys):
    """Static mode end to end over USB (the tag walks, so expect FAIL, but a full report)."""
    opened = []
    fake_usb(monkeypatch, CONNECT + stream("tracking"), opened)
    code = hw.main(["static", "--truth", "5", "5", "--seconds", "3", "--idle-timeout", "0.2",
                    "--log-dir", str(tmp_path / "logs"), *fixture_files])
    out = capsys.readouterr().out
    assert code == 1 and "30 records" in out and "FAIL" in out


def test_no_master_anchor_exits_cleanly(tmp_path, files, monkeypatch, capsys):
    class NoDevice:
        @staticmethod
        def find_port():
            raise DeviceNotFound(0x2FE3, 0x0100)

    monkeypatch.setattr(hw, "UsbSource", NoDevice)
    assert hw.main(["live", "--log-dir", str(tmp_path / "logs"), *files]) == 2
    assert "No master anchor found" in capsys.readouterr().out


def test_anchors_never_ready_exits_cleanly_and_closes_port(tmp_path, files, monkeypatch, capsys):
    opened = []
    fake_usb(monkeypatch, b"", opened)                        # silent master anchor
    monkeypatch.setattr(type(source_for(b"")), "wait_for_anchors",
                        lambda self, timeout=5.0: (_ for _ in ()).throw(hw.TractorError("anchors not ready")))
    assert hw.main(["live", "--log-dir", str(tmp_path / "logs"), *files]) == 2
    assert "could not start" in capsys.readouterr().out
    assert not opened[0].ser.is_open
