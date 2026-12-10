"""Exposure limits (2026-12-10): auto exposure is capped at 1 s on the camera
(ExposureAutoMax); manual exposure goes to 10 s, clamped to the camera's own
range; typed/preset exposures reach the camera exactly, not as a slider step;
a single-frame grab waits longer than the exposure."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _Feature:
    def __init__(self, cam, name):
        self.cam, self.name = cam, name

    def set(self, v):
        self.cam.sets.append((self.name, v))
        self.cam.values[self.name] = v

    def get(self):
        return self.cam.values.get(self.name, 0)

    def get_range(self):
        if self.name != "ExposureTime":
            raise AttributeError
        return self.cam.exp_range


class _Cam:
    def __init__(self, exp_range=(13.0, 10_000_000.0)):
        self.exp_range, self.sets, self.values = exp_range, [], {}

    def get_feature_by_name(self, name):
        return _Feature(self, name)


def _manager(cam):
    from camera_manager import AlviumCameraManager
    m = AlviumCameraManager()
    m._cam = cam
    return m


def test_auto_exposure_capped_at_one_second():
    cam = _Cam()
    _manager(cam).set_auto_exposure(True)
    assert cam.sets == [("ExposureAutoMax", 1_000_000.0), ("ExposureAuto", "Continuous")]


def test_auto_cap_respects_a_shorter_camera_maximum():
    cam = _Cam(exp_range=(13.0, 500_000.0))
    _manager(cam).set_auto_exposure(True)
    assert ("ExposureAutoMax", 500_000.0) in cam.sets


def test_auto_off_leaves_the_cap_alone():
    cam = _Cam()
    _manager(cam).set_auto_exposure(False)
    assert cam.sets == [("ExposureAuto", "Off")]


def test_manual_exposure_beyond_one_second_and_clamped_to_camera():
    cam = _Cam(exp_range=(13.0, 5_000_000.0))
    m = _manager(cam)
    m.set_exposure_us(3_000_000)
    assert cam.values["ExposureTime"] == 3_000_000.0
    m.set_exposure_us(9_000_000)
    assert cam.values["ExposureTime"] == 5_000_000.0


def test_slider_spans_10us_to_10s():
    pytest.importorskip("PyQt5")
    from ui.controls import _EXP_STEPS, _exp_from_pos, _pos_from_exp
    assert _exp_from_pos(0) == 10 and _exp_from_pos(_EXP_STEPS) == 10_000_000
    for us in (40_000, 1_000_000, 4_000_000):          # within ~0.3 % of a step
        assert abs(_exp_from_pos(_pos_from_exp(us)) - us) / us < 0.003


def test_typed_exposure_reaches_camera_exactly():
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication
    global _APP                                   # keep it alive past this line
    _APP = QApplication.instance() or QApplication([])
    import types
    from PyQt5.QtWidgets import QLineEdit, QSlider
    from ui.controls import ControlWindow, _EXP_STEPS
    sent = []
    host = types.SimpleNamespace(
        _exp_slider=QSlider(), _exp_text=QLineEdit(),
        controller=types.SimpleNamespace(
            exposure_changed=types.SimpleNamespace(emit=sent.append)))
    host._exp_slider.setRange(0, _EXP_STEPS)
    ControlWindow._set_exposure_us(host, 40_000)
    assert sent == [40_000.0] and host._exp_us == 40_000
    assert host._exp_text.text() == "40.000"
    ControlWindow._set_exposure_us(host, 25_000_000)         # clamped to 10 s
    assert host._exp_us == 10_000_000
