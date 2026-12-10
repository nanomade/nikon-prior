"""Full-resolution "Save View": what the preview shows, at sensor resolution,
with every visible annotation.

The live preview draws its annotations (scale bar, HUD, crosshair, measurements,
overlay layers) on a window-sized image. Saving that pixmap gave a window-sized
file, and cropping its letterbox bars cut away annotations drawn there (the
scale bar, whenever the window's aspect differed from the camera's).

Here the image pixels come from the camera frame itself (the shown region, at
full resolution, through the display LUT), and the annotations come from the
screen rendering: every display pixel the annotation passes changed is scaled up
to frame resolution and laid over the frame. Annotations therefore look exactly
as on screen (scaled, so text is softer); the image underneath keeps its
full resolution. A layer that tints the whole image is itself display-
resolution, so it brings display resolution with it where it is drawn.

Pure numpy/cv2 — no Qt — so it is unit-testable.
"""
from __future__ import annotations

import numpy as np


def frame_to_display_bgr(frame, lut=None):
    """Camera frame -> BGR uint8 as the preview shows it: uint16 frames hold
    12-bit counts (shown >> 4, as the preview does); then the display LUT."""
    import cv2
    img = (frame >> 4).astype(np.uint8) if frame.dtype == np.uint16 else frame
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.LUT(img, lut) if lut is not None else img.copy()


def render(frame, src_rect, lut, base, final, img_rect):
    """Full-resolution saved view.

    frame:    camera frame the preview rendered (full resolution).
    src_rect: (x, y, w, h) of `frame` that the preview shows.
    lut:      the display LUT (256 entries) or None.
    base:     the display image before any annotation (window-sized).
    final:    the same image with every annotation drawn (window-sized).
    img_rect: (x, y, w, h) where the frame region sits inside base/final;
              annotations outside it (in letterbox bars) are not saved.
    Returns BGR uint8 of size (h, w) of src_rect, or None without a frame.
    """
    if frame is None:
        return None
    import cv2
    sx, sy, sw, sh = (int(v) for v in src_rect)
    full = frame_to_display_bgr(frame[sy:sy + sh, sx:sx + sw], lut)
    sh, sw = full.shape[:2]
    if base is None or final is None or base.shape != final.shape:
        return np.ascontiguousarray(full)
    ix, iy, iw, ih = (int(v) for v in img_rect)
    b = base[iy:iy + ih, ix:ix + iw]
    f = final[iy:iy + ih, ix:ix + iw]
    if b.size == 0:
        return np.ascontiguousarray(full)
    mask = np.any(b != f, axis=2).astype(np.uint8)
    if not mask.any():
        return np.ascontiguousarray(full)
    # One display pixel of margin keeps the soft rim of anti-aliased text,
    # whose outermost pixels can match the base by chance.
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    if (iw, ih) == (sw, sh):            # 1:1 view — nothing to scale
        a = mask[..., None].astype(np.float32)
        up = f
    else:
        a = cv2.resize(mask.astype(np.float32), (sw, sh),
                       interpolation=cv2.INTER_LINEAR)[..., None]
        up = cv2.resize(f, (sw, sh), interpolation=cv2.INTER_LINEAR)
    out = full.astype(np.float32) * (1.0 - a) + up.astype(np.float32) * a
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)
