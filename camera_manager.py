"""Allied Vision Alvium USB3 camera manager.

Wraps the Vimba X / VmbPy SDK and exposes two operating modes:

  Live mode   — free-running, BayerRG8, reduced resolution via decimation
                for real-time preview in the Qt UI.
  Capture mode — software-triggered, BayerRG12 (or Mono12), full resolution
                 for high-quality image acquisition.

The public API is intentionally close to what preview.py expects from
cv2.VideoCapture, so the existing UI requires minimal changes:

    cam = AlviumCameraManager()
    cam.connect()

    # Live (replaces cap.read()):
    cam.set_live_mode()
    ok, frame = cam.read()          # returns (True, H×W×3 uint8 BGR numpy array)

    # Capture (replaces a triggered grab):
    cam.set_capture_mode()
    ok, frame = cam.read()          # returns (True, H×W×3 uint16 BGR numpy array)

    cam.close()

Requires: pip install vmbpy
Install the USB transport layer first (Linux):
    sudo ./VimbaX_<ver>/cti/VimbaUSBTL_Install.sh
"""

import logging
import threading
import numpy as np
import cv2

logger = logging.getLogger(__name__)

# Sensor native resolution
SENSOR_WIDTH  = 2464
SENSOR_HEIGHT = 2056

# Default live-feed reduction factor
# Exposure limits (µs). Auto exposure stops at 1 s; manual may go to the
# camera's maximum (read at runtime; EXPOSURE_MAX_US is only the fallback).
AUTO_EXPOSURE_MAX_US = 1_000_000
EXPOSURE_MIN_US = 10
EXPOSURE_MAX_US = 10_000_000
DEFAULT_LIVE_FACTOR = 1   # 1× → full resolution 2464×2056 (max detail)

try:
    import vmbpy
    VMBPY_AVAILABLE = True
except ImportError:
    VMBPY_AVAILABLE = False
    logger.warning("vmbpy not available — AlviumCameraManager will not function")


class AlviumCameraManager:
    """Interface to an Allied Vision Alvium 1800 U-508c via Vimba X."""

    def __init__(self):
        self._vmb: "vmbpy.VmbSystem | None" = None
        self._cam: "vmbpy.Camera | None" = None
        self._mode: str = "live"
        self._live_factor: int = DEFAULT_LIVE_FACTOR

        # Thread-safe frame buffer for streaming live mode
        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._streaming: bool = False

        # Display path (read_display): an optional processor (temporal average
        # + flat-field, registered by the preview) runs here on Vimba's
        # thread, and each new frame gets a sequence number so the preview
        # skips timer ticks with nothing new instead of reprocessing a copy.
        # read() keeps returning raw frames (the flat-field build needs them).
        self.frame_processor = None
        self._seq: int = 0
        self._latest_display: np.ndarray | None = None

        # Software downscale applied after debayering when hardware binning is not
        # available (camera implements BinningHorizontal as a sensor ROI crop).
        # Factor 1 = no scaling.  Set by _apply_live_resolution.
        self._software_scale: int = 1

        # Expose resolution so preview.py can read native_width / native_height
        self.native_width  = SENSOR_WIDTH  // DEFAULT_LIVE_FACTOR
        self.native_height = SENSOR_HEIGHT // DEFAULT_LIVE_FACTOR

        # True when live mode uses genuine pixel binning / decimation (full FOV,
        # each output pixel covers a larger physical area).  False when the camera
        # implements "binning" as a sensor ROI crop (smaller FOV, same pixel density).
        # preview.py uses this to decide whether to divide ppm by the binning factor.
        self.live_is_true_binning: bool = True

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """Open the Vimba system and the first detected Alvium camera."""
        if not VMBPY_AVAILABLE:
            raise RuntimeError("vmbpy is not installed")

        self._vmb = vmbpy.VmbSystem.get_instance()
        self._vmb.__enter__()

        cameras = self._vmb.get_all_cameras()
        if not cameras:
            raise RuntimeError("No Allied Vision cameras found")

        self._cam = cameras[0]
        self._cam.__enter__()

        logger.info(
            "Alvium connected: %s  firmware %s",
            self._cam.get_id(),
            self._cam.get_feature_by_name('DeviceFirmwareVersion').get(),
        )

        # Disable auto white-balance so that exposure changes do not alter colour.
        # Many cameras default to Continuous auto-WB; fix it to Off immediately.
        try:
            self._cam.get_feature_by_name("BalanceWhiteAuto").set("Off")
            logger.info("BalanceWhiteAuto set to Off")
        except Exception as exc:
            logger.warning("Could not disable BalanceWhiteAuto: %s", exc)

        self._write_camera_info()
        self.set_live_mode()
        return True

    def connected(self) -> bool:
        return self._cam is not None

    def close(self):
        self._stop_streaming()
        if self._cam:
            try:
                self._cam.__exit__(None, None, None)
            except Exception:
                pass
            self._cam = None
        if self._vmb:
            try:
                self._vmb.__exit__(None, None, None)
            except Exception:
                pass
            self._vmb = None

    # ------------------------------------------------------------------
    # Mode switching
    # ------------------------------------------------------------------

    def set_live_mode(self, factor: int | None = None):
        """Free-running, 8-bit Bayer, reduced resolution for preview.

        factor: reduction factor (1=full, 2=2×, 4=4×).
                If None, reuse the last-set factor.
        """
        cam = self._cam
        if cam is None:
            return

        self._stop_streaming()

        if factor is not None:
            self._live_factor = factor

        cam.get_feature_by_name("TriggerMode").set("Off")

        # This Alvium has no Rgb8 format, so stream 8-bit Bayer and demosaic in
        # software (_debayer). Requesting Rgb8 only produced a startup error.
        cam.get_feature_by_name("PixelFormat").set("BayerRG8")

        self._apply_live_resolution(cam, self._live_factor)

        # Start continuous streaming for maximum FPS
        self._latest_frame = None
        try:
            cam.start_streaming(self._frame_callback, buffer_count=10)
            self._streaming = True
            logger.info(
                "Live mode: %dx%d streaming (factor=%d)",
                self.native_width, self.native_height, self._live_factor,
            )
        except Exception as exc:
            logger.warning(
                "start_streaming failed (%s) — falling back to get_frame()", exc
            )
            self._streaming = False

        self._mode = "live"

    def set_live_binning(self, factor: int):
        """Change the live preview reduction factor on the fly."""
        if self._mode == "live":
            self.set_live_mode(factor=factor)
        else:
            self._live_factor = factor

    def set_capture_mode(self):
        """Software-triggered, 12-bit Bayer, full resolution for acquisition."""
        cam = self._cam
        if cam is None:
            return

        self._stop_streaming()

        # Reset binning to full resolution; clear any ROI offset first.
        for feat in ("OffsetX", "OffsetY"):
            try:
                cam.get_feature_by_name(feat).set(0)
            except Exception:
                pass
        for feat in ("BinningHorizontal", "BinningVertical"):
            try:
                cam.get_feature_by_name(feat).set(1)
            except Exception:
                pass
        for feat, val in (("Width", SENSOR_WIDTH), ("Height", SENSOR_HEIGHT)):
            try:
                cam.get_feature_by_name(feat).set(val)
            except Exception:
                pass

        self.native_width  = SENSOR_WIDTH
        self.native_height = SENSOR_HEIGHT

        # 12-bit Bayer
        try:
            cam.get_feature_by_name("PixelFormat").set("BayerRG12")
        except Exception:
            logger.warning("BayerRG12 not available, falling back to BayerRG8")
            cam.get_feature_by_name("PixelFormat").set("BayerRG8")

        # Software trigger
        cam.get_feature_by_name("TriggerSelector").set("FrameStart")
        cam.get_feature_by_name("TriggerMode").set("On")
        cam.get_feature_by_name("TriggerSource").set("Software")

        self._mode = "capture"
        logger.info(
            "Capture mode: %dx%d BayerRG12 software-triggered",
            self.native_width, self.native_height,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _write_camera_info(self):
        """Write a JSON snapshot of camera capabilities to autofocus_logs/."""
        import json
        import datetime
        import os

        log_dir = os.path.join(os.path.dirname(__file__), 'autofocus_logs')
        try:
            os.makedirs(log_dir, exist_ok=True)
            cam = self._cam

            def _get(name):
                try:
                    val = cam.get_feature_by_name(name).get()
                    # Enum features return EnumEntry objects — not JSON serializable
                    return val if isinstance(val, (int, float, str, bool)) else str(val)
                except Exception as e:
                    return f'<unavailable: {e}>'

            info = {'timestamp': datetime.datetime.now().isoformat()}
            for k in ('DeviceModelName', 'DeviceFirmwareVersion', 'DeviceSerialNumber',
                      'Width', 'Height', 'OffsetX', 'OffsetY',
                      'PixelFormat', 'BinningHorizontal', 'BinningVertical',
                      'BalanceWhiteAuto', 'ExposureTime', 'Gain'):
                info[k] = _get(k)

            # Available pixel formats
            try:
                pf = cam.get_feature_by_name('PixelFormat')
                info['AvailablePixelFormats'] = [str(e) for e in pf.get_available_entries()]
            except Exception as e:
                info['AvailablePixelFormats'] = f'<unavailable: {e}>'

            path = os.path.join(log_dir, 'camera_info.json')
            with open(path, 'w') as f:
                json.dump(info, f, indent=2)
            print(f"[Camera] Info written to {path}")
        except Exception as exc:
            logger.warning("Could not write camera_info.json: %s", exc)

    def _stop_streaming(self):
        if self._streaming and self._cam:
            try:
                self._cam.stop_streaming()
            except Exception:
                pass
            self._streaming = False

    def _apply_live_resolution(self, cam, factor: int):
        """Reduce live resolution with real hardware binning.

        Sets BinningHorizontal/Vertical to `factor` (1/2/4).  On the Alvium the
        binning modes pool charge across binned pixels — the full sensor field of
        view is preserved and each output pixel is correspondingly brighter, so no
        software downscale, decimation or ROI trickery is needed.  (The previous
        decimation-first / ROI-probe workaround defeated binning entirely on this
        model, forcing full-resolution capture and very long exposures.)
        """
        self._software_scale = 1

        # Clear any leftover ROI offset before (re)binning. (This Alvium model has
        # no Decimation feature, so there is nothing to reset there.)
        for feat in ("OffsetX", "OffsetY"):
            try:
                cam.get_feature_by_name(feat).set(0)
            except Exception:
                pass

        try:
            cam.get_feature_by_name("BinningHorizontal").set(factor)
            cam.get_feature_by_name("BinningVertical").set(factor)
        except Exception as exc:
            logger.warning("Binning %dx not supported (%s) — staying at full resolution", factor, exc)
            factor = 1
            for feat in ("BinningHorizontal", "BinningVertical"):
                try:
                    cam.get_feature_by_name(feat).set(1)
                except Exception:
                    pass

        # After binning the Width/Height maxima shrink — set each to its new
        # maximum so the frame covers the whole (binned) sensor.
        for feat in ("Width", "Height"):
            try:
                f = cam.get_feature_by_name(feat)
                f.set(f.get_range()[1])
            except Exception:
                pass

        try:
            self.native_width  = int(cam.get_feature_by_name("Width").get())
            self.native_height = int(cam.get_feature_by_name("Height").get())
        except Exception:
            self.native_width  = SENSOR_WIDTH  // factor
            self.native_height = SENSOR_HEIGHT // factor

        self.live_is_true_binning = True
        logger.info("Live mode: binning %dx → %dx%d", factor, self.native_width, self.native_height)

    def _apply_software_scale(self, img: np.ndarray) -> np.ndarray:
        """Downsample img by self._software_scale using area averaging."""
        s = self._software_scale
        if s <= 1:
            return img
        h, w = img.shape[:2]
        return cv2.resize(img, (w // s, h // s), interpolation=cv2.INTER_AREA)

    def _frame_callback(self, cam, stream, frame):
        """Vimba streaming callback — runs in Vimba's internal thread."""
        if frame.get_status() == vmbpy.FrameStatus.Complete:
            try:
                debayered = self._apply_software_scale(self._debayer(frame))
                shown = debayered
                proc = self.frame_processor
                if proc is not None:
                    try:
                        shown = proc(debayered)
                    except Exception as exc:     # never lose the live image
                        logger.warning("Frame processor error: %s", exc)
                with self._frame_lock:
                    self._latest_frame = debayered
                    self._latest_display = shown
                    self._seq += 1
            except Exception as exc:
                logger.warning("Frame callback error: %s", exc)
        cam.queue_frame(frame)

    # ------------------------------------------------------------------
    # Frame acquisition
    # ------------------------------------------------------------------

    def read_display(self) -> tuple[int | None, np.ndarray | None]:
        """(sequence number, processed frame) of the newest streamed frame.

        The frame is the frame_processor's output (or the raw frame without
        one), shared, not copied: callers must not modify it in place. A
        repeated sequence number means no new frame since the last call.
        (None, None) when not streaming in live mode — fall back to read()."""
        if self._mode != "live" or not self._streaming:
            return None, None
        with self._frame_lock:
            if self._latest_display is None:
                return None, None
            return self._seq, self._latest_display

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Grab one frame and return (success, BGR numpy array).

        Live mode:   uint8,  shape (H, W, 3)
        Capture mode: uint16, shape (H, W, 3)  — scaled from 12-bit
        """
        if self._cam is None:
            return False, None

        if self._mode == "live" and self._streaming:
            with self._frame_lock:
                if self._latest_frame is not None:
                    return True, self._latest_frame.copy()
            return False, None

        # Capture mode (or live fallback without streaming)
        try:
            # The grab must outlast the exposure (manual exposure can run to
            # several seconds), plus readout and transfer.
            timeout = 5000 if self._mode == "capture" else 2000
            try:
                timeout = max(timeout, int(self.get_exposure_us() / 1000) + 2000)
            except Exception:
                pass
            frame = self._cam.get_frame(timeout_ms=timeout)
            img = self._debayer(frame)
            if self._mode == "live":
                img = self._apply_software_scale(img)
            return True, img
        except Exception as exc:
            logger.warning("Frame grab failed: %s", exc)
            return False, None

    def _debayer(self, frame: "vmbpy.Frame") -> np.ndarray:
        """Convert a raw Bayer frame to a BGR numpy array."""
        raw = frame.as_numpy_ndarray()

        fmt = frame.get_pixel_format()

        if fmt == vmbpy.PixelFormat.BayerRG8:
            # GenICam BayerRG maps to OpenCV's *BG* code — using RG here swaps R↔B
            # (OpenCV's Bayer naming is offset from GenICam's). Edge-aware to reduce
            # colour fringing.
            bgr = cv2.cvtColor(raw, cv2.COLOR_BayerBG2BGR_EA)
            return bgr

        elif fmt == vmbpy.PixelFormat.BayerRG12:
            # raw arrives as uint16 with values in [0, 4095]
            # Debayer at 16-bit then scale to full uint16 range for consistency.
            # BG (not RG): GenICam BayerRG → OpenCV BayerBG, else R↔B swap.
            bgr16 = cv2.cvtColor(raw, cv2.COLOR_BayerBG2BGR)
            bgr16 = (bgr16 * 16).astype(np.uint16)   # 12-bit → 16-bit
            return bgr16

        elif fmt in (vmbpy.PixelFormat.Rgb8, vmbpy.PixelFormat.Bgr8):
            # Already debayered by camera
            if fmt == vmbpy.PixelFormat.Rgb8:
                return cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
            return raw

        else:
            logger.warning("Unhandled pixel format %s — returning raw", fmt)
            return raw

    # ------------------------------------------------------------------
    # Exposure / gain helpers
    # ------------------------------------------------------------------

    def exposure_range_us(self) -> tuple[float, float]:
        """(min, max) ExposureTime the camera accepts, in µs."""
        if self._cam:
            try:
                lo, hi = self._cam.get_feature_by_name("ExposureTime").get_range()
                return float(lo), float(hi)
            except Exception:
                pass
        return float(EXPOSURE_MIN_US), float(EXPOSURE_MAX_US)

    def set_exposure_us(self, exposure_us: float):
        """Set exposure time in microseconds, clamped to the camera's range."""
        if self._cam:
            lo, hi = self.exposure_range_us()
            us = min(max(float(exposure_us), lo), hi)
            if us != float(exposure_us):
                logger.info("Exposure %.0f µs clamped to %.0f µs (camera range)", exposure_us, us)
            self._cam.get_feature_by_name("ExposureTime").set(us)

    def get_exposure_us(self) -> float:
        if self._cam:
            return self._cam.get_feature_by_name("ExposureTime").get()
        return 0.0

    def set_gain_db(self, gain_db: float):
        """Set analogue gain in dB (clamped to the Alvium's 0–48 dB range)."""
        if self._cam:
            self._cam.get_feature_by_name("Gain").set(float(max(0.0, min(48.0, gain_db))))

    def get_gain_db(self) -> float:
        if self._cam:
            return self._cam.get_feature_by_name("Gain").get()
        return 0.0

    def set_auto_exposure(self, enabled: bool):
        """Continuous auto exposure, capped at AUTO_EXPOSURE_MAX_US (1 s).
        Manual exposure may go longer (up to the camera's own maximum)."""
        mode = "Continuous" if enabled else "Off"
        if self._cam:
            if enabled:
                cap = min(AUTO_EXPOSURE_MAX_US, self.exposure_range_us()[1])
                try:
                    self._cam.get_feature_by_name("ExposureAutoMax").set(float(cap))
                    logger.info("ExposureAutoMax → %.0f µs", cap)
                except Exception as exc:
                    logger.warning("Could not set ExposureAutoMax: %s", exc)
            self._cam.get_feature_by_name("ExposureAuto").set(mode)

    def set_balance_ratio(self, channel: str, value: float):
        """Set a manual white-balance gain for 'Red' or 'Blue' (Green fixed at 1.0).

        Continuous auto-WB is forced Off first so the manual ratio sticks.
        """
        if not self._cam:
            return
        try:
            self._cam.get_feature_by_name("BalanceWhiteAuto").set("Off")
            self._cam.get_feature_by_name("BalanceRatioSelector").set(channel)
            self._cam.get_feature_by_name("BalanceRatio").set(float(value))
            logger.info("WB %s ratio → %.3f", channel, value)
        except Exception as exc:
            logger.warning("Could not set %s balance ratio: %s", channel, exc)

    def get_balance_ratio(self, channel: str) -> float:
        """Read back the current 'Red'/'Blue' white-balance gain."""
        if not self._cam:
            return 1.0
        try:
            self._cam.get_feature_by_name("BalanceRatioSelector").set(channel)
            return float(self._cam.get_feature_by_name("BalanceRatio").get())
        except Exception:
            return 1.0

    def trigger_auto_wb(self):
        """Fire BalanceWhiteAuto='Once' — one-shot white-reference calibration.

        Only meaningful with a neutral target (white card/tissue) filling the
        frame: the sample itself is never neutral in microscopy, so this must
        never run against a live scene or continuously. The camera converges
        over the next few frames and reverts to Off; read the resulting ratios
        back with get_balance_ratio().
        """
        if not self._cam:
            return
        try:
            self._cam.get_feature_by_name("BalanceWhiteAuto").set("Once")
            logger.info("One-shot auto-WB triggered (white-reference calibration)")
        except Exception as exc:
            logger.warning("Auto-WB trigger failed: %s", exc)

    # ------------------------------------------------------------------
    # Convenience: save a capture-mode frame to disk
    # ------------------------------------------------------------------

    def capture_to_file(self, path: str) -> bool:
        """Switch to capture mode, grab one frame, save as 16-bit TIFF."""
        was_live = self._mode == "live"
        if was_live:
            self.set_capture_mode()

        ok, frame = self.read()
        if ok and frame is not None:
            cv2.imwrite(path, frame)
            logger.info("Saved capture to %s", path)

        if was_live:
            self.set_live_mode()

        return ok


class MockCameraManager:
    """Drop-in replacement when no Alvium camera is available.

    Generates a synthetic noise frame so the rest of the UI can run offline.
    """

    def __init__(self):
        self._live_factor = DEFAULT_LIVE_FACTOR
        self.native_width  = SENSOR_WIDTH  // DEFAULT_LIVE_FACTOR
        self.native_height = SENSOR_HEIGHT // DEFAULT_LIVE_FACTOR
        self._mode = "live"
        self.live_is_true_binning = True
        self._wb = {'Red': 1.0, 'Blue': 1.0}
        self.frame_processor = None
        self._seq = 0

    def connect(self) -> bool:
        logger.info("MockCameraManager active (no hardware)")
        return True

    def connected(self) -> bool:
        return True

    def close(self):
        pass

    def set_live_mode(self, factor: int | None = None):
        if factor is not None:
            self._live_factor = factor
        self.native_width  = SENSOR_WIDTH  // self._live_factor
        self.native_height = SENSOR_HEIGHT // self._live_factor
        self._mode = "live"

    def set_live_binning(self, factor: int):
        self._live_factor = factor
        if self._mode == "live":
            self.native_width  = SENSOR_WIDTH  // factor
            self.native_height = SENSOR_HEIGHT // factor

    def set_capture_mode(self):
        self.native_width  = SENSOR_WIDTH
        self.native_height = SENSOR_HEIGHT
        self._mode = "capture"

    def read_display(self) -> tuple[int, np.ndarray]:
        """As AlviumCameraManager.read_display; the mock has no camera thread,
        so it makes and processes a frame on the caller's thread."""
        ok, frame = self.read()
        proc = self.frame_processor
        if proc is not None:
            frame = proc(frame)
        self._seq += 1
        return self._seq, frame

    def read(self) -> tuple[bool, np.ndarray]:
        h, w = self.native_height, self.native_width
        dtype = np.uint8 if self._mode == "live" else np.uint16
        frame = np.random.randint(80, 180, (h, w, 3), dtype=dtype)
        return True, frame

    def set_exposure_us(self, _): pass
    def exposure_range_us(self): return float(EXPOSURE_MIN_US), float(EXPOSURE_MAX_US)
    def get_exposure_us(self): return 10000.0
    def set_gain_db(self, _): pass
    def get_gain_db(self): return 0.0
    def set_auto_exposure(self, _): pass
    def set_balance_ratio(self, channel, value): self._wb[channel] = float(value)
    def get_balance_ratio(self, channel): return self._wb.get(channel, 1.0)
    def trigger_auto_wb(self): pass
    def capture_to_file(self, path): return False


def create_camera_manager():
    """Return a real AlviumCameraManager if hardware is found, else Mock."""
    try:
        cam = AlviumCameraManager()
        cam.connect()
        return cam
    except Exception as exc:
        logger.warning("Alvium camera not available (%s) — using mock camera", exc)
        return MockCameraManager()
