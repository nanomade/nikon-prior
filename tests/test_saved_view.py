"""Save View = full-resolution frame + every annotation visible on screen
(vision/saved_view.py). Pins: output is frame-sized, the scaled-up annotation
lands where it sits on screen, image pixels away from annotations keep full
resolution (not the display's downsampled copy), and 12-bit frames are shown
>> 4 as the preview does."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from vision import saved_view   # noqa: E402


def _scene(frame_w=400, frame_h=200, label_w=300, label_h=100):
    """A frame with fine detail, shown fitted in a letterboxed label (bars
    left and right), and one annotation drawn on the image near its right edge."""
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 200, (frame_h, frame_w, 3), dtype=np.uint8)
    new_h, new_w = label_h, label_h * frame_w // frame_h        # 100 x 200
    ox, oy = (label_w - new_w) // 2, 0
    base = np.zeros((label_h, label_w, 3), np.uint8)
    base[oy:oy + new_h, ox:ox + new_w] = cv2.resize(frame, (new_w, new_h),
                                                    interpolation=cv2.INTER_AREA)
    final = base.copy()
    # a "scale bar" 10 px in from the image's right edge, 10 px up from its bottom
    cv2.rectangle(final, (ox + new_w - 40, 85), (ox + new_w - 10, 88),
                  (255, 255, 255), -1)
    return frame, base, final, (ox, oy, new_w, new_h)


def test_full_resolution_with_annotation():
    frame, base, final, img_rect = _scene()
    out = saved_view.render(frame, (0, 0, 400, 200), None, base, final, img_rect)
    assert out.shape == frame.shape and out.dtype == np.uint8
    # the bar, scaled ×2: display x 160..190, y 85..88 -> frame x 320..380, y 170..176
    assert out[172:175, 325:375].min() > 240
    # far from the bar the pixels are the frame's own, not the downsampled display
    assert np.array_equal(out[:100, :200], frame[:100, :200])


def test_letterbox_annotation_not_carried_but_frame_intact():
    frame, base, final, img_rect = _scene()
    final[:, :5] = 255                         # drawn in the left bar only
    out = saved_view.render(frame, (0, 0, 400, 200), None, base, final, img_rect)
    assert np.array_equal(out[:150, :300], frame[:150, :300])


def test_crop_and_lut_and_uint16():
    frame8 = np.random.default_rng(1).integers(0, 256, (60, 80, 3), dtype=np.uint8)
    frame16 = frame8.astype(np.uint16) << 4
    lut = (255 - np.arange(256)).astype(np.uint8)
    rect = (10, 5, 40, 30)
    out = saved_view.render(frame16, rect, lut, None, None, None)
    assert np.array_equal(out, 255 - frame8[5:35, 10:50])


def test_one_to_one_view_copies_annotation_exactly():
    frame = np.full((50, 60, 3), 30, np.uint8)
    base = frame.copy()
    final = base.copy()
    final[20, 10:30] = (0, 255, 0)
    out = saved_view.render(frame, (0, 0, 60, 50), None, base, final, (0, 0, 60, 50))
    assert (out[20, 10:30] == (0, 255, 0)).all()
    assert (out[40, :] == 30).all()
