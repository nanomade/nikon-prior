"""Sluggish-GUI fixes (2026-12-10): no serial and no repeated frame work on
the GUI thread.

- Prior stage: readouts read a cache filled by a background P poll, never the
  serial port; the poll refreshes the same cache moves use.
- Preview: the temporal average is a running sum equal to the old mean over
  the last N frames; the camera's display path numbers frames so repeated
  ticks can be skipped, and read() still returns raw frames.
"""
import collections
import os
import threading
import time
import types

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _FakeSerial:
    """ProScan-like: answers P with a position after a 25 ms round trip."""
    def __init__(self):
        self.is_open = True
        self.queries = 0
        self.pos = (1000, -2000, 300)
        self._last = b""

    def write(self, data):
        self._last = data

    def flush(self):
        pass

    def read_until(self, _term):
        time.sleep(0.025)
        if self._last.startswith(b"P"):
            self.queries += 1
            return ("%d,%d,%d\r" % self.pos).encode()
        return b"0\r"

    def reset_input_buffer(self):
        pass

    def close(self):
        self.is_open = False


@pytest.fixture
def prior():
    from motors.prior_motor_manager import PriorMotorManager
    mm = PriorMotorManager()
    mm.step_config = {ax: {"step": 0.0001, "invert": 1} for ax in "XYZ"}
    mm.ser = _FakeSerial()
    yield mm
    mm.stop_position_poll()


def test_cached_read_never_touches_serial(prior):
    assert prior.get_position_units_cached("X") is None      # nothing polled yet
    prior._refresh_positions()
    n = prior.ser.queries
    t0 = time.perf_counter()
    for _ in range(100):
        assert prior.get_position_units_cached("X") == pytest.approx(0.1)
    assert prior.ser.queries == n
    assert time.perf_counter() - t0 < 0.05


def test_poll_tracks_stage_and_updates_move_cache(prior):
    prior.start_position_poll(interval_s=0.02)
    time.sleep(0.2)
    assert prior.get_position_units_cached("Y") == pytest.approx(-0.2)
    prior.ser.pos = (5000, 6000, 700)                          # stage moved
    time.sleep(0.2)
    assert prior.get_position_units_cached("X") == pytest.approx(0.5)
    assert prior._pos == {"X": 5000, "Y": 6000, "Z": 700}    # moves see it too
    prior.stop_position_poll()
    n = prior.ser.queries
    time.sleep(0.1)
    assert prior.ser.queries == n                              # poll stopped


def _proc_host(n, flat=None):
    return types.SimpleNamespace(
        _proc_lock=threading.Lock(), _avg_n=n, _avg_buf=collections.deque(),
        _avg_sum=None, flat_field_panel=flat)


def test_running_average_matches_mean_of_last_n():
    pytest.importorskip("PyQt5")
    from ui.preview import PreviewWindow
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (20, 30, 3), dtype=np.uint8) for _ in range(12)]
    host = _proc_host(4)
    for i, f in enumerate(frames):
        out = PreviewWindow._process_frame(host, f)
        last = frames[max(0, i - 3):i + 1]
        ref = np.mean([x.astype(np.float32) for x in last], axis=0).astype(np.uint8)
        assert np.array_equal(out, ref), i
    assert len(host._avg_buf) == 4


def test_process_applies_flat_after_average():
    pytest.importorskip("PyQt5")
    from ui.preview import PreviewWindow
    flat = types.SimpleNamespace(apply_correction=lambda f: f // 2)
    f = np.full((4, 4, 3), 100, np.uint8)
    assert (PreviewWindow._process_frame(_proc_host(1, flat), f) == 50).all()


def test_mock_camera_display_path():
    from camera_manager import MockCameraManager
    cam = MockCameraManager()
    cam.set_live_binning(4)
    cam.frame_processor = lambda f: np.zeros_like(f)
    s1, f1 = cam.read_display()
    s2, _ = cam.read_display()
    assert s2 == s1 + 1 and not f1.any()
    ok, raw = cam.read()                         # read() stays unprocessed
    assert ok and raw.any()


def test_zero_is_not_undone_by_a_poll_reply_from_before_it(prior):
    """'Zero position here' while the poller's P is in flight: the old
    position from that reply must not overwrite the zero."""
    real_send = prior._send
    fired = []

    def send(cmd):
        resp = real_send(cmd)
        if cmd == "P" and not fired:
            fired.append(1)
            prior.home()                     # zero lands between reply and parse
        return resp
    prior._send = send
    prior._refresh_positions()
    assert prior._pos == {"X": 0, "Y": 0, "Z": 0}
    assert prior.get_position_units_cached("X") == 0.0
    prior._send = real_send
    prior._refresh_positions()               # later polls apply as normal
    assert prior._pos["X"] == 1000


def test_mock_zero_here_zeroes_all_axes():
    from motors.mock_manager import MockMotorManager
    mm = MockMotorManager()
    mm.move_units("X", 1.5)
    mm.move_units("Y", -2.0)
    mm.home()                                # as StageControlWindow._zero_here calls it
    assert mm.get_position_units_cached("X") == 0.0
    assert mm.get_position_units_cached("Y") == 0.0
