# camera_stage_refactor/ui/preview.py

import collections
import threading
import cv2
import numpy as np
import time
from PyQt5.QtWidgets import QWidget, QLabel, QVBoxLayout, QHBoxLayout, QProgressBar, QSizePolicy, QSlider
from PyQt5.QtCore import QTimer, Qt, QPoint, QEvent, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QMouseEvent

from camera_manager import create_camera_manager
from vision.camera_params import px_per_um

class PreviewWindow(QWidget):
    _warned_calibrations = set()  # suppress repeated per-frame warnings
    color_sampled = pyqtSignal(int, int, int)  # r, g, b — emitted after eyedropper pick

    def __init__(self, controller, cap=None):
        super().__init__()
        self.setWindowTitle("Camera Preview")
        self.controller = controller
    
        # px/µm calibration lives in vision/camera_params.py (single source of
        # truth, shared with the detection pipeline). Keyed by (mag, frame
        # width) — the frame width encodes the binning level, so no separate
        # binning correction is needed at lookup time.

        # main.py opens the camera on a worker thread and hands it in, so the
        # GUI thread stays responsive during the multi-second Vimba start-up.
        self.cap = cap if cap is not None else create_camera_manager()
        self.native_width  = self.cap.native_width
        self.native_height = self.cap.native_height
        print(f"Camera ready: {self.native_width}×{self.native_height}")

        self.image_label = QLabel()
        self.image_label.setMinimumSize(320, 240)
        self.image_label.setScaledContents(False)
        self.image_label.setMouseTracking(True)
        self.image_label.mousePressEvent = self.handle_click
        self.image_label.mouseDoubleClickEvent = self.handle_double_click
        self.image_label.mouseMoveEvent = self.track_mouse
        self.image_label.wheelEvent = self.handle_wheel

        # Keyboard navigation is active only while the cursor is over the
        # preview (eventFilter tracks Enter/Leave and grabs focus).
        self.setFocusPolicy(Qt.StrongFocus)
        self._cursor_over_preview = False
        self.image_label.installEventFilter(self)

        self.motor_manager = None    # injected by stagecontrol after construction
        self.stage_controls = None   # injected by stagecontrol after construction
        self.manip_controls = None   # injected by stagecontrol after construction
        self.autofocus_panel = None  # injected by main.py (Enter-key autofocus)
        self.layer_panel      = None    # injected by LayerContrastPanel on construction
        self.mark_panel       = None    # injected by IndexMarkPanel on construction
        self.flat_field_panel = None    # injected by FlatFieldPanel on construction

        self._pick_mode = False
        self._last_raw_frame = None
        self._avg_n = 1                  # 1 = off; set via set_temporal_average()
        self._avg_buf = collections.deque()
        self._avg_sum = None             # running float32 sum of _avg_buf
        self._proc_lock = threading.Lock()
        self._last_seq = None            # read_display sequence of the shown frame
        self._last_render_t = 0.0
        # Averaging + flat-field run on the camera thread (camera_manager
        # read_display); the GUI timer only renders new frames.
        if hasattr(self.cap, "frame_processor"):
            self.cap.frame_processor = self._process_frame

        self.display_offset = (0, 0)
        self.display_scale = (1.0, 1.0)
        self.last_mouse_pos = QPoint(self.native_width // 2, self.native_height // 2)

        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.resize(self.native_width, self.native_height)

        # Laplacian bar — lives below the image, outside the image area
        self._lap_bar = QProgressBar()
        self._lap_bar.setRange(0, 1000)
        self._lap_bar.setTextVisible(False)
        self._lap_bar.setFixedHeight(10)
        self._lap_label = QLabel("Focus: —")
        self._lap_label.setFixedHeight(16)

        lap_row = QHBoxLayout()
        lap_row.setContentsMargins(0, 0, 0, 0)
        lap_row.addWidget(self._lap_bar)
        lap_row.addWidget(self._lap_label)

        # View-zoom slider: vertical, right of the image; 0=fit, 30=8×
        # (ported from standa_stacker). Drives the software crop in update_frame.
        self._display_zoom = 1.0
        self._zoom_slider = QSlider(Qt.Vertical)
        self._zoom_slider.setRange(0, 30)
        self._zoom_slider.setValue(0)
        self._zoom_slider.setFixedWidth(18)
        self._zoom_slider.setInvertedAppearance(True)  # high zoom at top
        self._zoom_slider.setToolTip("View zoom\n0 = fit\n10 = 2×\n20 = 4×\n30 = 8×")
        self._zoom_slider.valueChanged.connect(
            lambda v: setattr(self, '_display_zoom', 2.0 ** (v / 10.0)))

        img_row = QHBoxLayout()
        img_row.setContentsMargins(0, 0, 0, 0)
        img_row.setSpacing(2)
        img_row.addWidget(self.image_label)
        img_row.addWidget(self._zoom_slider)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(img_row)
        layout.addLayout(lap_row)
        self.setLayout(layout)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

        self.measure_points = []
        self.show_crosshair = False
        self.show_full_crosshair = False
        self.show_center_crosshair = True
        self.show_hud = False
        self.measure_mode = False
        self.measure_area_mode = False
        self.area_points = []
        self.area_closed = False

        # Top-left native-frame pixel shown at display (0,0) — the view-zoom
        # crop origin. (0,0) when unzoomed. See _disp_to_frame/_frame_to_disp.
        self.display_crop = (0, 0)

        # Display-only brightness/contrast/gamma LUT (None = neutral, skipped).
        self._ip_brightness = 0
        self._ip_contrast   = 32
        self._ip_gamma      = 100
        self._ip_lut = None
        self._hud_cache = []
        self._hud_tick = 0
        self._mag_flash_text = None
        self._mag_flash_until = 0.0

        self.zoom_window = ZoomWindow()
        self.zoom_window.hide()
        self.zoom_window.double_clicked.connect(self._on_zoom_double_clicked)
        self._zoom_center_frame = (0, 0)  # updated each frame

        self.last_time = time.time()
        self.frame_count = 0
        self.measured_fps = 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

        # Imaging state — mirrored here so the info overlay can read them back.
        self._info_exposure_us = 6000.0
        self._info_gain_db     = 0.0
        self._info_wb_red      = 1.0
        self._info_wb_blue     = 1.0
        self._info_auto_exp    = False
        self._info_binning     = 1

        # controls.py emits exposure in µs (after the µs refactor).
        controller.exposure_changed.connect(self._on_exposure_changed)
        controller.gain_changed.connect(self._on_gain_changed)
        controller.auto_exposure_changed.connect(self._set_auto_exposure)
        controller.wb_red_changed.connect(self._set_wb_red)
        controller.wb_blue_changed.connect(self._set_wb_blue)
        controller.magnification_changed.connect(self.set_magnification)
        controller.show_scale_bar_changed.connect(self.set_show_scale_bar)
        controller.color_changed.connect(self.set_color)
        controller.measure_mode_changed.connect(self.set_measure_mode)
        controller.measure_area_mode_changed.connect(self.set_measure_area_mode)
        controller.crosshair_visible_changed.connect(self.set_crosshair_visible)
        controller.center_crosshair_changed.connect(
            lambda v: setattr(self, 'show_center_crosshair', v))
        controller.full_crosshair_changed.connect(self.set_full_crosshair)
        controller.brightness_changed.connect(self._set_brightness)
        controller.contrast_changed.connect(self._set_contrast)
        controller.gamma_changed.connect(self._set_gamma)
        controller.sharpness_changed.connect(lambda v: None)  # not implemented on the Alvium
        controller.hud_changed.connect(self.set_hud)
        controller.native_zoom_toggled.connect(self.set_native_zoom)
        controller.binning_changed.connect(self._on_binning_changed)
        controller.zoom_under_cursor_changed.connect(self.set_zoom_under_cursor)

        self.scale_bar_color = "White"
        self.show_scale_bar = True
        self.magnification = "5x"
        self.native_zoom = False
        self._binning_factor = 1
        self.zoom_under_cursor = False

    def track_mouse(self, event: QMouseEvent):
        self.last_mouse_pos = event.pos()

    # Wheel Z-focus step per click, in µm, scaled to depth of field at each mag.
    # 100x (~0.6 µm) is the reference; lower mags step proportionally more so the
    # focus change per click stays perceptible. Shift = fine (1 µm).
    _WHEEL_Z_UM = {"5x": 10.0, "10x": 5.0, "20x": 2.0, "50x": 1.0, "100x": 0.6}

    def handle_wheel(self, event):
        """Mouse wheel on the preview: jog Z focus, step proportional to magnification."""
        if self.stage_controls is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        mag = getattr(self, "magnification", "10x") or "10x"
        if event.modifiers() & Qt.ShiftModifier:
            step_um = 1.0   # fine
        else:
            step_um = self._WHEEL_Z_UM.get(mag, 1.0)
        direction = 1 if delta > 0 else -1
        self.stage_controls.jog_axis("Z", direction * step_um)

    def eventFilter(self, obj, event):
        if obj is self.image_label:
            if event.type() == QEvent.Enter:
                self._cursor_over_preview = True
                self.setFocus()
            elif event.type() == QEvent.Leave:
                self._cursor_over_preview = False
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        """Keyboard navigation — active only while the cursor is over the preview.

        Arrows: pan the stage by 90% of the FOV.  Numpad 1–9: XY jog (10% FOV;
        Shift = 1% precision, Ctrl = 50% turbo).  Numpad +/−: Z jog (5 µm;
        Shift = 50 µm).  Enter: run autofocus.
        """
        if not self._cursor_over_preview:
            super().keyPressEvent(event)
            return

        key  = event.key()
        mods = event.modifiers()
        shift = bool(mods & Qt.ShiftModifier)
        ctrl  = bool(mods & Qt.ControlModifier)
        mag   = getattr(self, "magnification", "10x") or "10x"

        sc = self.stage_controls
        mm = self.motor_manager

        sb = self.get_scale_bar_pixels(mag)
        ppm = sb[2] if sb else None
        fov_x_mm = self.native_width  / ppm / 1000.0 if ppm else None
        fov_y_mm = self.native_height / ppm / 1000.0 if ppm else None

        # ── Arrow keys: pan by 90 % of FOV ──────────────────────────────────
        if key in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
            if mm is None or fov_x_mm is None:
                return
            dx = dy = 0.0
            if key == Qt.Key_Right: dx = +fov_x_mm * 0.9
            if key == Qt.Key_Left:  dx = -fov_x_mm * 0.9
            if key == Qt.Key_Up:    dy = +fov_y_mm * 0.9
            if key == Qt.Key_Down:  dy = -fov_y_mm * 0.9
            mm.move_relative_xy_units(dx, dy, wait=False)
            if sc is not None:
                sc._last_cmd_time = time.time()
                sc._sync_sliders_to_motors()
            return

        # ── Numpad 1–9: stage XY jog, FOV-proportional ──────────────────────
        # numpad-6 pans right (stage +X), numpad-8 pans up (+Y).
        if (mods & Qt.KeypadModifier) and fov_x_mm is not None:
            frac = 0.01 if shift else (0.5 if ctrl else 0.1)
            jx = fov_x_mm * frac * 1000.0   # µm
            jy = fov_y_mm * frac * 1000.0
            numpad_xy = {
                Qt.Key_6: (+jx, 0), Qt.Key_4: (-jx, 0),
                Qt.Key_8: (0, +jy), Qt.Key_2: (0, -jy),
                Qt.Key_9: (+jx, +jy), Qt.Key_7: (-jx, +jy),
                Qt.Key_3: (+jx, -jy), Qt.Key_1: (-jx, -jy),
            }
            if key in numpad_xy and sc is not None:
                dx_um, dy_um = numpad_xy[key]
                if dx_um: sc.jog_axis("X", int(round(dx_um)))
                if dy_um: sc.jog_axis("Y", int(round(dy_um)))
                return

        # ── Numpad + / -: Z focus ────────────────────────────────────────────
        if (mods & Qt.KeypadModifier) and key in (Qt.Key_Plus, Qt.Key_Minus):
            if sc is None:
                return
            step_um = 50.0 if shift else 5.0
            sc.jog_axis("Z", +step_um if key == Qt.Key_Plus else -step_um)
            return

        # ── Enter / Return: quick autofocus ──────────────────────────────────
        if key in (Qt.Key_Return, Qt.Key_Enter):
            af = self.autofocus_panel
            if af is not None:
                af._start()
            return

        super().keyPressEvent(event)
        
    def get_frame(self):
        """
        Return the latest displayed frame as a numpy array (BGR).
        Falls back to grabbing a fresh frame if needed.
        """
        try:
            if hasattr(self, "last_output_frame") and self.last_output_frame is not None:
                import numpy as np
                return self.last_output_frame.copy()
            # Fallback: grab directly from camera
            if self.cap is not None and self.cap.connected():
                ok, frame = self.cap.read()
                return frame if ok else None
        except Exception:
            pass
        return None

    def get_scale_bar_pixels(self, magnification):
        """Return (bar_px, label_str, ppm) or None if uncalibrated.

        The camera_params lookup is keyed by frame width, which already encodes
        the binning level (a 2× binned frame is 1232 px wide), so no separate
        binning correction is applied here.
        """
        ppm = px_per_um(magnification, self.native_width)
        if ppm is None:
            key = f"{magnification}@{self.native_width}"
            if key not in PreviewWindow._warned_calibrations:
                print(f"[WARN] No calibration for {key} — add it to vision/camera_params.py")
                PreviewWindow._warned_calibrations.add(key)
            return None

        bar_um = {"5x": 200, "10x": 100, "20x": 50, "50x": 20, "100x": 5}.get(magnification, 100)
        return int(ppm * bar_um), f"{bar_um} um", ppm

    def _on_exposure_changed(self, v):
        self.cap.set_exposure_us(v)
        self._info_exposure_us = v
        self._hud_cache = []

    def _on_gain_changed(self, v):
        self.cap.set_gain_db(v)
        self._info_gain_db = v
        self._hud_cache = []

    def set_magnification(self, mag):
        self.magnification = mag
        self._hud_cache = []

    def set_show_scale_bar(self, show):
        self.show_scale_bar = show

    def set_color(self, color):
        self.scale_bar_color = color

    def set_measure_mode(self, mode):
        self.measure_mode = mode
        self._update_zoom_visibility()

    def set_crosshair_visible(self, visible):
        self.show_crosshair = visible
        self._update_zoom_visibility()

    def set_full_crosshair(self, visible):
        self.show_full_crosshair = visible

    def set_hud(self, visible):
        self.show_hud = visible

    def flash_mag(self, mag_str, duration=1.5):
        self._mag_flash_text = mag_str
        self._mag_flash_until = time.time() + duration

    # ------------------------------------------------------------------
    # HUD helpers
    # ------------------------------------------------------------------

    _TICK_INTERVALS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]

    def _draw_full_crosshair(self, draw, disp_w, disp_h, ppm, sx):
        cx, cy = disp_w // 2, disp_h // 2
        line_color = (0, 160, 0)
        tick_color = (0, 255, 0)
        cv2.line(draw, (0, cy), (disp_w - 1, cy), line_color, 1)
        cv2.line(draw, (cx, 0), (cx, disp_h - 1), line_color, 1)

        if ppm is None or sx is None or sx == 0:
            return

        ppm_disp = ppm / sx           # pixels per µm in display space
        half_w_um = cx / ppm_disp
        interval_um = next(
            (v for v in self._TICK_INTERVALS if half_w_um / v <= 10),
            self._TICK_INTERVALS[-1],
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        fs, ft = 0.35, 1

        def _tick(px, py, horiz, major):
            arm = 12 if major else 6
            if horiz:
                cv2.line(draw, (px, cy - arm), (px, cy + arm), tick_color, 1)
                if major:
                    um = abs(int(round((px - cx) / ppm_disp)))
                    lbl = f"{um}um"
                    (tw, th), _ = cv2.getTextSize(lbl, font, fs, ft)
                    cv2.putText(draw, lbl, (px - tw // 2, cy + arm + th + 2),
                                font, fs, tick_color, ft)
            else:
                cv2.line(draw, (cx - arm, py), (cx + arm, py), tick_color, 1)
                if major:
                    um = abs(int(round((py - cy) / ppm_disp)))
                    lbl = f"{um}um"
                    (tw, th), _ = cv2.getTextSize(lbl, font, fs, ft)
                    cv2.putText(draw, lbl, (cx + arm + 3, py + th // 2),
                                font, fs, tick_color, ft)

        n_h = int(half_w_um / interval_um) + 1
        for i in range(-n_h, n_h + 1):
            if i == 0:
                continue
            px = cx + int(i * interval_um * ppm_disp)
            if 0 <= px < disp_w:
                _tick(px, cy, horiz=True, major=(abs(i) % 5 == 0))

        half_h_um = cy / ppm_disp
        n_v = int(half_h_um / interval_um) + 1
        for i in range(-n_v, n_v + 1):
            if i == 0:
                continue
            py = cy + int(i * interval_um * ppm_disp)
            if 0 <= py < disp_h:
                _tick(cx, py, horiz=False, major=(abs(i) % 5 == 0))

    def _draw_hud(self, draw):
        # Refresh cached lines every 10 frames (~3 Hz at 30 fps).
        # Imaging params are cheap; motor queries need the serial bus so we
        # throttle them at the same rate.
        self._hud_tick += 1
        if self._hud_tick % 10 == 1 or not self._hud_cache:
            # --- Exposure: read actual value from camera when auto-exp is on ---
            exp_us = self._info_exposure_us
            if self._info_auto_exp:
                try:
                    ae = self.cap.get_exposure_us()
                    if ae and ae > 0:
                        exp_us = ae
                except Exception:
                    pass
            exp_ms = exp_us / 1000.0
            exp_str = (f"{exp_ms:.2f} ms  AUTO" if self._info_auto_exp
                       else f"{exp_ms:.3f} ms")

            lines = [
                f"Mag: {self.magnification}   Bin: {self._info_binning}x",
                f"Exp: {exp_str}",
                f"Gain: {self._info_gain_db:.1f} dB   WB R/B: {self._info_wb_red:.2f}/{self._info_wb_blue:.2f}",
                f"FPS: {self.measured_fps:.1f}",
            ]

            mm = self.motor_manager
            if mm:
                for axis, fmt, unit in [
                    ("X", ".3f", "mm"), ("Y", ".3f", "mm"), ("Z", ".4f", "mm"),
                ]:
                    try:
                        v = mm.get_position_units_cached(axis)   # no serial on the GUI thread
                        lines.append(f"{axis}: {v:{fmt}} {unit}" if v is not None
                                     else f"{axis}: N/A")
                    except Exception:
                        lines.append(f"{axis}: err")

            if self.manip_controls is not None:
                ht = self.manip_controls.height_display.text()
                lines.append(ht)

            self._hud_cache = lines

        font, fs, ft = cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        lh, pad = 18, 8
        max_w = max(cv2.getTextSize(l, font, fs, ft)[0][0] for l in self._hud_cache)
        bw = max_w + 2 * pad
        bh = len(self._hud_cache) * lh + 2 * pad
        x0, y0 = 8, 8
        roi = draw[y0:y0 + bh, x0:x0 + bw]
        dark = np.zeros_like(roi)
        cv2.addWeighted(dark, 0.55, roi, 0.45, 0, roi)
        draw[y0:y0 + bh, x0:x0 + bw] = roi
        for i, line in enumerate(self._hud_cache):
            cv2.putText(draw, line, (x0 + pad, y0 + pad + (i + 1) * lh - 2),
                        font, fs, (255, 255, 255), ft)

    def _update_zoom_visibility(self):
        if self.show_crosshair or self.zoom_under_cursor or (self.measure_mode and len(self.measure_points) < 2):
            self.zoom_window.show()
        else:
            self.zoom_window.hide()

    def set_zoom_under_cursor(self, enabled: bool):
        self.zoom_under_cursor = enabled
        self._update_zoom_visibility()

    def set_native_zoom(self, flag):
        self.native_zoom = flag
        if flag:
            # Snap the window to exact 1:1 pixel size; user can resize after.
            self.image_label.resize(self.native_width, self.native_height)
            self.adjustSize()

    def _on_binning_changed(self, factor: int):
        self.cap.set_live_binning(factor)
        # camera_manager always delivers full-FOV output at the binned resolution
        # (hardware binning or software downsample), so each output pixel always
        # covers factor×factor sensor pixels → ppm divides by factor.
        self._binning_factor = factor
        self._info_binning   = factor
        self.native_width  = self.cap.native_width
        self.native_height = self.cap.native_height
        self._hud_cache = []
        # Do not resize the label — it is freely resizable by the user.
        # update_frame always scales the camera frame to fill whatever size
        # the window currently is, so scale-bar and double-click stay correct.

    def _set_auto_exposure(self, enabled):
        self.cap.set_auto_exposure(enabled)
        self._info_auto_exp = enabled
        self._hud_cache = []

    def _set_wb_red(self, ratio):
        if hasattr(self.cap, 'set_balance_ratio'):
            self.cap.set_balance_ratio('Red', ratio)
        self._info_wb_red = ratio
        self._hud_cache = []

    def _set_wb_blue(self, ratio):
        if hasattr(self.cap, 'set_balance_ratio'):
            self.cap.set_balance_ratio('Blue', ratio)
        self._info_wb_blue = ratio
        self._hud_cache = []

    # ── Display-only brightness/contrast/gamma LUT (ported from standa) ────

    def _set_brightness(self, value: int):
        self._ip_brightness = int(value)
        self._rebuild_ip_lut()

    def _set_contrast(self, value: int):
        self._ip_contrast = int(value)
        self._rebuild_ip_lut()

    def _set_gamma(self, value: int):
        self._ip_gamma = int(value)
        self._rebuild_ip_lut()

    def _rebuild_ip_lut(self):
        b = self._ip_brightness         # additive offset, -64 … +64
        c = self._ip_contrast / 32.0    # multiplier; 1.0 = neutral
        g = self._ip_gamma / 100.0      # actual γ; 1.0 = neutral
        if b == 0 and abs(c - 1.0) < 0.01 and abs(g - 1.0) < 0.01:
            self._ip_lut = None         # all at defaults → skip LUT
            return
        x = np.arange(256, dtype=np.float32) / 255.0
        # gamma → contrast (around midpoint) → brightness
        y = np.power(np.clip(x, 1e-6, 1.0), g)
        y = (y - 0.5) * c + 0.5
        corrected = y * 255.0 + b
        self._ip_lut = np.clip(corrected, 0, 255).astype(np.uint8)

    def set_measure_area_mode(self, mode):
        self.measure_area_mode = mode
        if not mode:
            self.area_points.clear()
            self.area_closed = False

    def get_camera_info(self):
        """Return current camera state dict for controls.py display, or None."""
        cap = self.cap
        if cap is None or not cap.connected():
            return None
        try:
            info = {
                'exposure_ms':   cap.get_exposure_us() / 1000.0,
                'gain_db':       cap.get_gain_db(),
                'auto_exposure': self._info_auto_exp,
                'width':         self.native_width,
                'height':        self.native_height,
            }
            if hasattr(cap, 'get_balance_ratio'):
                info['balance_red']  = cap.get_balance_ratio('Red')
                info['balance_blue'] = cap.get_balance_ratio('Blue')
            return info
        except Exception:
            return None

    # ── Display↔frame coordinate mapping (zoom/crop aware) ─────────────────

    def _disp_to_frame(self, dx, dy):
        """Convert display pixel coords → native frame pixel coords."""
        ox, oy = self.display_offset
        sx, sy = self.display_scale
        cx, cy = self.display_crop
        return (dx - ox) * sx + cx, (dy - oy) * sy + cy

    def _frame_to_disp(self, fx, fy):
        ox, oy = self.display_offset
        sx, sy = self.display_scale
        cx, cy = self.display_crop
        return (fx - cx) / sx + ox, (fy - cy) / sy + oy

    def start_color_pick(self):
        """Activate eyedropper: next click samples the colour at that position."""
        self._pick_mode = True
        self.image_label.setCursor(Qt.CrossCursor)

    def handle_click(self, event: QMouseEvent):
        if self._pick_mode:
            self._pick_mode = False
            self.image_label.setCursor(Qt.ArrowCursor)
            if self._last_raw_frame is not None:
                x, y = event.pos().x(), event.pos().y()
                fxf, fyf = self._disp_to_frame(x, y)
                fx = int(max(0, min(fxf, self._last_raw_frame.shape[1] - 1)))
                fy = int(max(0, min(fyf, self._last_raw_frame.shape[0] - 1)))
                # Average a 5×5 neighbourhood for noise robustness
                h, w = self._last_raw_frame.shape[:2]
                x1, x2 = max(0, fx - 2), min(w, fx + 3)
                y1, y2 = max(0, fy - 2), min(h, fy + 3)
                patch = self._last_raw_frame[y1:y2, x1:x2]   # BGR
                b, g, r = [int(v) for v in patch.reshape(-1, 3).mean(axis=0)]
                self.color_sampled.emit(r, g, b)
            return

        x, y = event.pos().x(), event.pos().y()
        ox, oy = self.display_offset
        in_bounds = (ox <= x <= self.image_label.width() - ox
                     and oy <= y <= self.image_label.height() - oy)

        if self.measure_mode and event.button() == Qt.LeftButton:
            if not in_bounds:
                return
            cx, cy = self._disp_to_frame(x, y)
            if len(self.measure_points) < 2:
                self.measure_points.append((cx, cy))
            else:
                self.measure_points.clear()
            return

        if self.measure_area_mode:
            if not in_bounds:
                return
            if event.button() == Qt.RightButton:
                # Right-click: close polygon (if ≥3 pts) or clear if already closed
                if self.area_closed:
                    self.area_points.clear()
                    self.area_closed = False
                elif len(self.area_points) >= 3:
                    self.area_closed = True
                return
            if event.button() == Qt.LeftButton:
                if self.area_closed:
                    # Start fresh on first click after closing
                    self.area_points.clear()
                    self.area_closed = False
                cx, cy = self._disp_to_frame(x, y)
                self.area_points.append((cx, cy))
            return

    def handle_double_click(self, event: QMouseEvent):
        """Move stage so the double-clicked feature is centred in the frame."""
        if self.motor_manager is None or event.button() != Qt.LeftButton:
            return
        px, py = event.pos().x(), event.pos().y()
        ox, oy = self.display_offset
        sx, sy = self.display_scale

        # Ignore clicks outside the image area
        lw, lh = self.image_label.width(), self.image_label.height()
        if not (ox <= px < lw - ox and oy <= py < lh - oy):
            return

        # Offset from frame centre in native pixels (zoom/crop aware)
        fx, fy = self._disp_to_frame(px, py)
        dpx = fx - self.native_width  / 2.0
        dpy = fy - self.native_height / 2.0

        result = self.get_scale_bar_pixels(self.magnification)
        if result is None:
            return
        _, _, ppm = result   # pixels per µm

        dx_mm =  dpx / ppm / 1000.0
        dy_mm = -dpy / ppm / 1000.0   # image +Y is down; stage +Y is up

        self.motor_manager.move_relative_xy_units(dx_mm, dy_mm, wait=False)

        if self.stage_controls is not None:
            self.stage_controls._sync_sliders_to_motors()

    def _on_zoom_double_clicked(self, px, py):
        """Move stage so the double-clicked point in the zoom window is centred."""
        if self.motor_manager is None:
            return
        result = self.get_scale_bar_pixels(self.magnification)
        if result is None:
            return
        _, _, ppm = result
        # Zoom window is 500×500 showing a ±20 px crop of the original frame.
        # Each display pixel = 40/500 = 0.08 original frame pixels.
        zs = 20
        frame_scale = 500.0 / (2 * zs)
        dpx = (px - 250) / frame_scale   # offset from zoom centre in frame px
        dpy = (py - 250) / frame_scale
        dx_mm =  dpx / ppm / 1000.0
        dy_mm = -dpy / ppm / 1000.0
        self.motor_manager.move_relative_xy_units(dx_mm, dy_mm, wait=False)

    def set_temporal_average(self, n):
        """Set rolling-average depth. n=1 disables averaging."""
        with self._proc_lock:
            self._avg_n = max(1, int(n))
            self._avg_buf.clear()
            self._avg_sum = None

    def _process_frame(self, frame):
        """Temporal average, then flat-field: the frame the preview shows and
        _last_raw_frame holds. Runs on the camera thread when the camera
        streams (cap.frame_processor), else on the GUI thread.

        The average is a running sum (add the new frame, subtract the one
        leaving the window) rather than a mean over N buffers per frame;
        the inputs are integers, so the float32 sum stays exact."""
        with self._proc_lock:
            n = self._avg_n
            if n > 1:
                f32 = frame.astype(np.float32)
                if self._avg_sum is None or self._avg_sum.shape != f32.shape:
                    self._avg_buf.clear()
                    self._avg_sum = np.zeros_like(f32)
                self._avg_buf.append(f32)
                self._avg_sum += f32
                while len(self._avg_buf) > n:
                    self._avg_sum -= self._avg_buf.popleft()
                frame = (self._avg_sum / len(self._avg_buf)).astype(frame.dtype)
        fp = self.flat_field_panel
        if fp is not None:
            frame = fp.apply_correction(frame)
        return frame

    def update_frame(self):
        # Newest processed frame from the camera thread; a repeated sequence
        # number means nothing new arrived since the last tick, so skip.
        read_display = getattr(self.cap, "read_display", None)
        seq, frame = read_display() if read_display else (None, None)
        if frame is None:
            # Not streaming (capture mode, or a camera without read_display):
            # read and process here, as before.
            ret, frame = self.cap.read()
            if not ret:
                return
            frame = self._process_frame(frame)
        elif seq == self._last_seq and time.monotonic() - self._last_render_t < 0.1:
            # Same frame: redraw at most every 100 ms so the HUD, stage
            # readout and measure rubber band stay live on slow exposures.
            return
        self._last_seq = seq
        self._last_render_t = time.monotonic()

        orig_h, orig_w = frame.shape[:2]
        lw, lh = self.image_label.width(), self.image_label.height()

        # Display-only brightness/contrast/gamma LUT. _last_raw_frame (and hence
        # Capture Frame / eyedropper / autofocus) stays unprocessed.
        disp_src = cv2.LUT(frame, self._ip_lut) if self._ip_lut is not None else frame

        cx0 = cy0 = 0
        if self.native_zoom and orig_w <= lw and orig_h <= lh:
            new_w, new_h = orig_w, orig_h
            ox, oy, sx, sy = 0, 0, 1, 1
            display = disp_src.copy()
        elif self.native_zoom:
            # Centre crop: a label-sized window of native pixels from the frame centre
            cx0 = (orig_w - lw) // 2
            cy0 = (orig_h - lh) // 2
            display = disp_src[cy0:cy0 + lh, cx0:cx0 + lw].copy()
            ox, oy, sx, sy = 0, 0, 1, 1
        else:
            # Software view zoom (slider): crop around the frame centre, then fit.
            z = self._display_zoom
            if z > 1.0:
                crop_w = max(1, int(orig_w / z))
                crop_h = max(1, int(orig_h / z))
                cx0 = max(0, (orig_w - crop_w) // 2)
                cy0 = max(0, (orig_h - crop_h) // 2)
                src = disp_src[cy0:cy0 + crop_h, cx0:cx0 + crop_w]
            else:
                src = disp_src
            aspect = src.shape[1] / src.shape[0]
            if lw / lh > aspect:
                new_h, new_w = lh, int(lh * aspect)
            else:
                new_w, new_h = lw, int(lw / aspect)
            interp = cv2.INTER_LINEAR if z > 1.0 else cv2.INTER_AREA
            display = cv2.resize(src, (new_w, new_h), interpolation=interp)
            ox, oy = (lw - new_w)//2, (lh - new_h)//2
            sx, sy = src.shape[1] / new_w, src.shape[0] / new_h
            canvas = np.zeros((lh, lw, 3), dtype=np.uint8)
            canvas[oy:oy+new_h, ox:ox+new_w] = display
            display = canvas

        self.display_offset = (ox, oy)
        self.display_scale = (sx, sy)
        self.display_crop = (cx0, cy0)
        self._last_raw_frame = frame
        # Save View (vision/saved_view.py): the frame region shown, where it
        # sits in the display, and the display before any annotation.
        if self.native_zoom:
            dh_, dw_ = display.shape[:2]
            self._view_img_rect = (0, 0, dw_, dh_)
            self._view_src_rect = (max(0, cx0), max(0, cy0), dw_, dh_)
        else:
            self._view_img_rect = (ox, oy, new_w, new_h)
            self._view_src_rect = (cx0, cy0, src.shape[1], src.shape[0])
        self._view_base = display.copy()

        if self.layer_panel is not None:
            display = self.layer_panel.apply_overlay(display)
        if self.mark_panel is not None:
            display = self.mark_panel.apply_overlay(display)

        draw = display.copy()
        disp_h, disp_w = draw.shape[:2]

        # Scale bar, crosshair, HUD and flashes go on the image, not on the
        # letterbox bars around it: in a bar they are off the picture, and Save
        # View (full-resolution frame) cannot carry them.
        ix, iy, img_w, img_h = self._view_img_rect
        img = draw[iy:iy + img_h, ix:ix + img_w]

        sb = self.get_scale_bar_pixels(self.magnification)
        if sb and self.show_scale_bar:
            bar_px, label, ppm = sb
            try:
                disp_bar = int(bar_px / sx)
            except:
                disp_bar = bar_px
            offset = 20
            bar_h = 4
            color = (255,255,255) if self.scale_bar_color=='White' else (0,0,0)
            x1 = max(0, img_w - disp_bar - offset)
            y1 = img_h - offset
            x2 = img_w - offset
            y2 = img_h - offset
            cv2.rectangle(img, (x1, y1-bar_h), (x2, y2), color, -1)
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.putText(img, label, (x1 + (disp_bar-tw)//2, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Crosshair — full-screen with ticks, or small marker
        cx_disp = img_w // 2
        cy_disp = img_h // 2
        if self.show_full_crosshair:
            sb = self.get_scale_bar_pixels(self.magnification)
            _ppm = sb[2] if sb else None
            self._draw_full_crosshair(img, img_w, img_h, _ppm, sx)
        elif self.show_center_crosshair:
            cv2.drawMarker(img, (cx_disp, cy_disp), (0, 255, 0),
                           markerType=cv2.MARKER_CROSS, markerSize=20, thickness=1)

        if self.show_hud:
            self._draw_hud(img)

        # Mag flash (triggered by gamepad X button)
        if self._mag_flash_text and time.time() < self._mag_flash_until:
            font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 3.0, 6
            (tw, th), bl = cv2.getTextSize(self._mag_flash_text, font, scale, thick)
            tx = (img_w - tw) // 2
            ty = (img_h + th) // 2
            cv2.putText(img, self._mag_flash_text, (tx + 2, ty + 2),
                        font, scale, (0, 0, 0), thick + 2)
            cv2.putText(img, self._mag_flash_text, (tx, ty),
                        font, scale, (0, 255, 0), thick)


        for pt in self.measure_points:
            dx, dy = (int(v) for v in self._frame_to_disp(*pt))
            cv2.drawMarker(draw, (dx, dy), (0,255,255), markerType=cv2.MARKER_CROSS, markerSize=10, thickness=1)

        if len(self.measure_points) == 1:
            # Live rubber-band line from placed point to current cursor
            p1_disp = tuple(int(v) for v in self._frame_to_disp(*self.measure_points[0]))
            mx, my = self.last_mouse_pos.x(), self.last_mouse_pos.y()
            cv2.line(draw, p1_disp, (mx, my), (0, 255, 255), 1)

        if len(self.measure_points) == 2:
            p1, p2 = self.measure_points
            dx_n = p2[0] - p1[0]
            dy_n = p2[1] - p1[1]
            dist_px = (dx_n**2 + dy_n**2)**0.5
            mid_x, mid_y = (int(v) for v in self._frame_to_disp((p1[0]+p2[0])/2, (p1[1]+p2[1])/2))
            pt1_disp = tuple(int(v) for v in self._frame_to_disp(*p1))
            pt2_disp = tuple(int(v) for v in self._frame_to_disp(*p2))
            cv2.line(draw, pt1_disp, pt2_disp, (0,255,255), 1)
            angle = np.degrees(np.arctan2(dy_n, dx_n))
            # ±1 px positional error → angle uncertainty via error propagation
            angle_err = np.degrees(np.arctan2(1, dist_px)) if dist_px != 0 else 0
            sb = self.get_scale_bar_pixels(self.magnification)
            if sb:
                dist_um = dist_px / sb[2]
                # +/-1 px positional error -> distance uncertainty in um
                dist_err_um = 1.0 / sb[2]
                dist_label = f"{dist_px:.1f} +/- 1 px  /  {dist_um:.1f} +/- {dist_err_um:.1f} um"
            else:
                dist_label = f"{dist_px:.1f} +/- 1 px  (uncalibrated)"
            cv2.putText(draw, dist_label, (mid_x, mid_y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            cv2.putText(draw, f"{angle:.2f} +/- {angle_err:.2f} deg", (mid_x, mid_y+10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        # --- Measure Area (polygon, shoelace area in px² and µm²) ---
        if self.measure_area_mode and self.area_points:
            disp_pts = [tuple(int(v) for v in self._frame_to_disp(*pt)) for pt in self.area_points]

            for dp in disp_pts:
                cv2.drawMarker(draw, dp, (0, 255, 128), markerType=cv2.MARKER_CROSS, markerSize=10, thickness=1)
            for i in range(len(disp_pts) - 1):
                cv2.line(draw, disp_pts[i], disp_pts[i+1], (0, 255, 128), 1)

            if self.area_closed and len(disp_pts) >= 3:
                cv2.line(draw, disp_pts[-1], disp_pts[0], (0, 255, 128), 1)
                # Shoelace area in native pixel coords
                pts_n = self.area_points
                n = len(pts_n)
                area_px2 = abs(sum(
                    pts_n[i][0] * pts_n[(i+1) % n][1] - pts_n[(i+1) % n][0] * pts_n[i][1]
                    for i in range(n)
                )) / 2.0
                cx_d = sum(dp[0] for dp in disp_pts) // n
                cy_d = sum(dp[1] for dp in disp_pts) // n
                sb_area = self.get_scale_bar_pixels(self.magnification)
                if sb_area is not None:
                    _, _, ppm_a = sb_area
                    area_um2 = area_px2 / (ppm_a ** 2)
                    area_label = f"{area_px2:.0f} px2 / {area_um2:.2f} um2"
                else:
                    area_label = f"{area_px2:.0f} px2"
                cv2.putText(draw, area_label, (cx_d, cy_d - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(draw, "Right-click to clear", (cx_d, cy_d + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
            else:
                # Live rubber-band line from last placed point to cursor
                mx, my = self.last_mouse_pos.x(), self.last_mouse_pos.y()
                cv2.line(draw, disp_pts[-1], (mx, my), (0, 255, 128), 1)

        self.last_output_frame = draw.copy()
        rgb = cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, draw.shape[1], draw.shape[0], 3*draw.shape[1], QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qimg))

        center_x, center_y = orig_w//2, orig_h//2
        if (self.zoom_under_cursor
                or (self.measure_mode and len(self.measure_points) < 2)
                or (self.measure_area_mode and not self.area_closed)):
            mx, my = self.last_mouse_pos.x(), self.last_mouse_pos.y()
            try:
                fx, fy = self._disp_to_frame(mx, my)
                center_x, center_y = int(fx), int(fy)
            except Exception:
                pass
        self._zoom_center_frame = (center_x, center_y)
        zs = 20
        x1 = max(center_x - zs, 0)
        x2 = min(center_x + zs, orig_w)
        y1 = max(center_y - zs, 0)
        y2 = min(center_y + zs, orig_h)
        zoom_crop = frame[y1:y2, x1:x2]

        if zoom_crop.size == 0 or x2 <= x1 or y2 <= y1:
            return

        zoom_resized = cv2.resize(zoom_crop, (500, 500), interpolation=cv2.INTER_NEAREST)

        # Draw scale bar on zoom window
        sb = self.get_scale_bar_pixels(self.magnification)
        if sb and self.show_scale_bar:
            _, _, ppm = sb
            zoom_display_scale = 500.0 / (2 * zs)   # display px per frame px
            ppm_zoom = ppm * zoom_display_scale       # display px per µm
            # Largest nice bar that fits in ≤200 display px
            _nice = [1, 2, 5, 10, 20, 50, 100, 200]
            bar_um = next((u for u in _nice if ppm_zoom * u >= 30), _nice[0])
            bar_um = next((u for u in reversed(_nice) if ppm_zoom * u <= 200), bar_um)
            bar_px_z = int(ppm_zoom * bar_um)
            bar_color = (255, 255, 255) if self.scale_bar_color == 'White' else (0, 0, 0)
            bx1, by = 10, 488
            cv2.rectangle(zoom_resized, (bx1, by - 4), (bx1 + bar_px_z, by), bar_color, -1)
            cv2.putText(zoom_resized, f"{bar_um} um",
                        (bx1, by - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bar_color, 1)

        if self.show_crosshair or self.zoom_under_cursor or (self.measure_mode and len(self.measure_points) < 2):
            self.zoom_window.update_image(zoom_resized)
            self.zoom_window.show()
        else:
            self.zoom_window.hide()

        self.frame_count += 1
        elapsed = time.time() - self.last_time
        if elapsed >= 1.0:
            self.measured_fps = self.frame_count / elapsed
            self.last_time = time.time()
            self.frame_count = 0

        # Update Laplacian bar (log10 scale: 1→0%, 5→~44%, 40→100%).
        # On a 200×200 centre crop, as standa_stacker does: the full 5 MP
        # frame cost ~20 ms per frame on the GUI thread. Laplacian variance
        # is a per-pixel statistic, so the thresholds keep their meaning.
        try:
            fh, fw = frame.shape[:2]
            cy, cx = fh // 2, fw // 2
            crop = frame[max(0, cy - 100):cy + 100, max(0, cx - 100):cx + 100]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            bar_val = int(np.log10(max(1.0, lap)) / 1.6 * 1000)
            self._lap_bar.setValue(min(1000, bar_val))
            self._lap_label.setText(f"Focus: {lap:.0f}")
            color = "#dddddd" if lap > 20 else "#ee7733" if lap > 5 else "#0077bb"
            if color != getattr(self, "_lap_color", None):   # restyle only on change
                self._lap_color = color
                self._lap_bar.setStyleSheet(
                    f"QProgressBar::chunk {{ background-color: {color}; }}")
        except Exception:
            pass
            
    def render_saved_view(self):
        """Save View: the region shown, at full frame resolution, with every
        annotation visible on the image (vision/saved_view.py). BGR uint8, or
        None before the first frame."""
        from vision import saved_view
        rect = getattr(self, '_view_src_rect', None)
        frame = getattr(self, '_last_raw_frame', None)
        if rect is None or frame is None:
            return None
        return saved_view.render(frame, rect, self._ip_lut,
                                 getattr(self, '_view_base', None),
                                 getattr(self, 'last_output_frame', None),
                                 self._view_img_rect)

    def get_clean_frame(self):
        """Return the latest frame without any UI annotations (scale bar, crosshair, etc).
        Flat-field correction is applied but overlays are not.  Full sensor resolution."""
        frame = getattr(self, '_last_raw_frame', None)
        if frame is not None:
            return frame.copy()
        # Fallback: grab directly from camera
        if self.cap is not None and self.cap.connected():
            ok, frame = self.cap.read()
            return frame if ok else None
        return None

    def get_latest_frame(self):
        # Returns a copy of the last output frame, or None if not yet available
        return getattr(self, 'last_output_frame', None)

    def closeEvent(self, event):
        self.cap.close()
        event.accept()

class ZoomWindow(QWidget):
    # Emits (px, py) in the 500×500 zoom display when the user double-clicks
    double_clicked = pyqtSignal(int, int)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Zoom View")
        self.setFixedSize(500, 500)
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.Tool)

        self.label = QLabel(self)
        self.label.setGeometry(0, 0, 500, 500)
        self.label.setScaledContents(True)
        self.label.mouseDoubleClickEvent = self._on_double_click

    def _on_double_click(self, event):
        if event.button() == Qt.LeftButton:
            self.double_clicked.emit(event.pos().x(), event.pos().y())

    def update_image(self, zoom_img):
        cv2.drawMarker(zoom_img, (zoom_img.shape[1]//2, zoom_img.shape[0]//2), (0, 0, 255),
                       markerType=cv2.MARKER_CROSS, markerSize=10, thickness=1)
        rgb = cv2.cvtColor(zoom_img, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3*rgb.shape[1], QImage.Format_RGB888)
        self.label.setPixmap(QPixmap.fromImage(qimg))
