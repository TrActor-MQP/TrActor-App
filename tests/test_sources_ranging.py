"""UsbSource.range_records against the firmware team's recorded USB streams."""

import math
import threading

import pytest

from tractor.constants import ACCEL_LSB_PER_G, GRAVITY_MPS2, GYRO_LSB_PER_DPS
from tractor.exceptions import NoDataError
from tractor.sources import UsbSource
from tractor.twr import message_distance_m

from usb_fakes import CONNECT, SCENARIOS, FakeSerial, source_for, stream


def records(scenario_id: str):
    """Every TrackerReport in a scenario, plus the source (for badFrames etc.)."""
    src = source_for(CONNECT + stream(scenario_id))
    src.wait_for_anchors()
    out = []
    with pytest.raises(NoDataError):          # the recording ends: silence after records
        for report in src.range_records(idle_timeout=0.2, first_record_timeout=0.2):
            out.append(report)
    return src, out


def range_fields(scenario_id: str):
    """Decoded RANGE RECORD fields the fixture lists (skipping deliberately damaged frames)."""
    return [m["fields"] for m in SCENARIOS[scenario_id]["messages"]
            if m.get("type") == "0x84" and "flipped" not in m.get("note", "")]


def test_tracking_records_decode():
    _, recs = records("tracking")
    fields = range_fields("tracking")
    assert len(recs) == len(fields) == 119
    for r, f in zip(recs, fields):
        assert r.superframe == f["superframe"]
        assert r.wearableName == f["addr_name"]               # "W1", "W2"
        assert [a.anchorName for a in r.anchors] == ["A1", "A2", "A3", "MA"]
        assert r.battery == f["battery"]


def test_tracking_ranges_match_truth():
    _, recs = records("tracking")
    truth = {(t["superframe"], t["name"]): t["true_distance_m"]
             for t in SCENARIOS["tracking"]["truth"]["wearables"]}
    errors, missed = [], []
    for r in recs:
        for a in r.anchors:
            d = message_distance_m(a)
            if d is None:
                missed.append((r.superframe, r.wearableName, a.anchorName))
                continue
            errors.append(d - truth[(r.superframe, r.wearableName)][a.anchorName])
    assert missed == [(117, "W2", "MA")]                     # W2's R1 from MA was missed
    rms = math.sqrt(sum(e * e for e in errors) / len(errors))
    assert abs(sum(errors) / len(errors)) < 0.01             # no bias
    assert rms < 0.05                                         # fixture noise is 3 cm


def test_tracking_imu_is_converted_to_si():
    _, recs = records("tracking")
    f = range_fields("tracking")[0]
    ax, ay, az = recs[0].accel
    gx, gy, gz = recs[0].gyro
    assert ax == pytest.approx(f["accel_x"] * GRAVITY_MPS2 / ACCEL_LSB_PER_G)
    assert az == pytest.approx(f["accel_z"] * GRAVITY_MPS2 / ACCEL_LSB_PER_G)
    assert gy == pytest.approx(math.radians(f["gyro_y"] / GYRO_LSB_PER_DPS))
    assert math.isnan(ay) and math.isnan(gx) and math.isnan(gz)   # not sent by the firmware
    assert recs[0].mag == (f["mag_x_mG"], f["mag_y_mG"], f["mag_z_mG"])


def test_faults_are_survived():
    """Garbage, an empty frame, a bad CRC, an unknown type and every ERROR code."""
    src, recs = records("faults")
    assert src.badFrames == SCENARIOS["faults"]["expected"]["bad_frames"] == 2
    assert [r.superframe for r in recs] == [65534, 0, 1]      # 65535 had the flipped byte
    assert recs[-1].battery == 0xFF                            # unknown, passed through


def test_wearable_lost_keeps_other_wearable(capsys):
    _, recs = records("wearable_lost")
    assert len(recs) == 26
    assert "wearable lost" in capsys.readouterr().out


def test_wearable_found_records_device_ids():
    src = source_for(CONNECT + stream("wearables_join"))
    with pytest.raises(NoDataError):
        for _ in src.read_frames(idle_timeout=0.2):
            pass
    found = {m["fields"]["addr"]: m["fields"]["device_id"]
             for m in SCENARIOS["wearables_join"]["messages"] if m.get("type") == "0x83"}
    assert src.wearableIds == found


def test_waits_for_first_wearable_until_stopped():
    """No wearables yet: range_records waits (no NoDataError) until stop()."""
    src = source_for(CONNECT)
    threading.Timer(0.5, src.stop).start()
    assert list(src.range_records(idle_timeout=0.1)) == []


def test_bad_range_payload_and_empty_error_are_skipped(capsys):
    src = source_for(b"")
    junk = (src.build_frame(UsbSource.RANGE_RECORD, bytes(64))
            + src.build_frame(UsbSource.ERROR, b""))
    src.ser = FakeSerial(CONNECT + junk + stream("tracking"))
    src.wait_for_anchors()
    recs = []
    with pytest.raises(NoDataError):
        for r in src.range_records(idle_timeout=0.2):
            recs.append(r)
    assert src.badFrames == 1
    assert len(recs) == 119
    assert "no code" in capsys.readouterr().out


def test_wrong_protocol_version_is_refused():
    src = source_for(b"")
    ready = bytearray(bytes.fromhex(next(m["payload_hex"] for m in SCENARIOS["connect"]["messages"]
                                         if m.get("type") == "0x81")))
    ready[0] = 2
    assert not src.parse_anchors_ready(bytes(ready))
    assert not src.anchors_ready
    ready[0] = UsbSource.PROTOCOL_VERSION
    assert src.parse_anchors_ready(bytes(ready))
    assert src.anchors_ready


def test_anchor_enum_matches_firmware_addresses():
    """Every anchor address in the recordings is the Anchor enum's value for that name."""
    from tractor.constants import Anchor
    seen = {}
    for sc in SCENARIOS.values():
        for m in sc["messages"]:
            f = m.get("fields") or {}
            for e in f.get("anchors", []) + f.get("responders", []):
                seen[e["addr_name"]] = e["addr"]
    assert seen == {a.name: a.value for a in Anchor}


def test_anchor_names_work_before_anchors_ready():
    src = source_for(b"")
    assert not src.anchors_ready
    assert src.name(0x3141) == "A1" and src.name(0x414D) == "MA"
    assert src.name(0x0001) == "0x0001"                         # a wearable, not an anchor


def test_anchors_ready_with_unexpected_address_is_refused(capsys):
    src = source_for(b"")
    ready = bytearray(bytes.fromhex(next(m["payload_hex"] for m in SCENARIOS["connect"]["messages"]
                                         if m.get("type") == "0x81")))
    ready[2:4] = (0x1234).to_bytes(2, "little")                 # first entry should be A1 = 0x3141
    assert not src.parse_anchors_ready(bytes(ready))
    assert not src.anchors_ready
    assert "expected A1=0x3141" in capsys.readouterr().out
