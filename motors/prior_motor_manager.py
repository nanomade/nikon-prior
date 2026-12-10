"""Prior Scientific ProScan III motor manager.

Speaks the ProScan III ASCII serial protocol and exposes the same API as
MockMotorManager so all UI panels work without modification.

ProScan III serial defaults: 9600 baud, 8N1, no flow control.
connect() finds the controller's current rate and moves it to TARGET_BAUD
(38400; env NIKON_PRIOR_BAUD) with BAUD — see _BAUD_CODES.

Key commands used:
  P            — query position → "x,y,z"  (encoder counts)
  G x,y,z      — absolute move (all axes)
  GR dx,dy,dz  — relative move (all axes)
  VS n         — set speed (1–100, percent of configured max)
  V            — query speed
  H            — hard halt (immediate stop)
  K            — soft stop (decelerate to stop)
  Z            — zero current position (set 0,0,0)
  !            — busy? → "R" if moving, "0" if idle
  STAT         — status byte

All positions are in encoder counts internally; the step_config
calibration (mm per count) converts to physical mm for the UI.
"""

import json
import os
import time
import re
import threading

import serial
import serial.tools.list_ports

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "step_config.json")
_AXES = ("X", "Y", "Z")

# Serial speed.  The controller ships at 9600; "BAUD b" changes the rate of
# the port that sends it and the controller keeps it across power cycles (it
# falls back to 9600 only after two power cycles with no command in between).
# So the rate at connect is unknown: scan, as Prior advises, then switch to
# TARGET_BAUD and verify.  At 9600 one P round trip is ~25 ms on the wire.
# NIKON_PRIOR_BAUD=9600 keeps the controller where it is.
_BAUD_CODES = {9600: "96", 19200: "19", 38400: "38"}   # switch targets
_SCAN_BAUDS = (9600, 19200, 38400, 115200)             # rates tried at connect
TARGET_BAUD = int(os.environ.get("NIKON_PRIOR_BAUD", "38400"))


class PriorMotorManager:
    """Interface to a Prior ProScan III XYZ stage."""

    def __init__(self, port: str | None = None, baudrate: int = 9600,
                 timeout: float = 0.5):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser: serial.Serial | None = None
        self._lock = threading.Lock()

        self.step_config = self._load_config()
        # Cached positions (counts) — updated from hardware on connect
        self._pos = {ax: 0 for ax in _AXES}

        # Background position poll (start_position_poll): the GUI reads the
        # cache (get_position_units_cached) instead of a serial round trip
        # per readout — at 9600 baud one P query is ~25 ms, and the stage
        # panel, readout and HUD used to send ~9 of them every 200 ms on the
        # GUI thread.
        self._poll_thread: threading.Thread | None = None
        self._poll_stop = threading.Event()
        self._pos_time: float = 0.0          # time.monotonic() of the last P reply
        # A P reply sent before a zero must not land after it: home() bumps
        # the generation, and a reply from an older generation is dropped.
        self._pos_lock = threading.Lock()
        self._pos_gen = 0

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    def _load_config(self) -> dict:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH) as fh:
                return json.load(fh)
        # Fallback defaults: 0.1 µm per encoder count (Prior standard)
        return {
            "X": {"step": 0.0001, "invert": 1,  "unit": "mm",
                  "min_mm": -50.0, "max_mm": 50.0},
            "Y": {"step": 0.0001, "invert": -1, "unit": "mm",
                  "min_mm": -37.0, "max_mm": 37.0},
            "Z": {"step": 0.0001, "invert": 1,  "unit": "mm",
                  "min_mm":   0.0, "max_mm": 25.0},
        }

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    _serial_factory = staticmethod(serial.Serial)   # tests substitute a fake

    def connect(self, target_baud: int | None = None) -> bool:
        """Open the serial connection at whatever rate the controller is
        using, then move it to target_baud (default TARGET_BAUD) and verify.
        Raises if the controller answers at no rate."""
        port = self.port or self._autodetect_port()
        if port is None:
            raise RuntimeError("ProScan III: no serial port found")
        self.port = port
        target = TARGET_BAUD if target_baud is None else int(target_baud)

        rate = self._find_baud(port, first=target)
        if rate is None:
            self.close()
            raise RuntimeError(f"ProScan III: no reply on {port} at any of {_SCAN_BAUDS} baud")
        if rate != target:
            if target in _BAUD_CODES:
                self._switch_baud(port, rate, target)
            else:
                print(f"[ProScan] {target} baud is not a switch target "
                      f"({sorted(_BAUD_CODES)}); staying at {rate}")
        self._refresh_positions()
        print(f"[ProScan] connected on {port} at {self.baudrate} baud")
        return True

    def _open(self, port: str, baud: int):
        """(Re)open the port at baud with an empty input buffer."""
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
        self.ser = self._serial_factory(
            port=port, baudrate=baud,
            bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=self.timeout, write_timeout=1.0,
        )
        self.baudrate = baud
        self.ser.reset_input_buffer()

    def _probe(self) -> bool:
        """True if the controller answers P with three integers. Sends only a
        bare CR (ends any half-received junk from a wrong-rate attempt) and
        P — never a motion command."""
        try:
            self.ser.write(b"\r")
            self.ser.flush()
            time.sleep(0.05)
            self.ser.reset_input_buffer()
        except Exception:
            return False
        resp = self._send("P")
        if not resp:
            return False
        parts = resp.split(",")
        if len(parts) < 3:
            return False
        try:
            [int(p) for p in parts[:3]]
        except ValueError:
            return False
        return True

    def _find_baud(self, port: str, first: int | None = None) -> int | None:
        """Open port at the rate the controller answers on; None if none."""
        order = ([first] if first else []) + [b for b in _SCAN_BAUDS if b != first]
        for baud in order:
            try:
                self._open(port, baud)
            except Exception as exc:
                print(f"[ProScan] cannot open {port} at {baud}: {exc}")
                return None
            if self._probe():
                return baud
        return None

    def _switch_baud(self, port: str, old: int, new: int):
        """Send BAUD at the old rate, reopen at the new one and verify; if the
        controller does not answer there, go back (or rescan)."""
        print(f"[ProScan] switching {old} -> {new} baud")
        try:
            with self._lock:
                self.ser.write(f"BAUD {_BAUD_CODES[new]}\r".encode("ascii"))
                self.ser.flush()
                time.sleep(0.2)          # its reply, at either rate, is discarded
        except Exception as exc:
            print(f"[ProScan] BAUD command failed: {exc}")
        self._open(port, new)
        if self._probe():
            return
        print(f"[ProScan] no reply at {new} baud after BAUD; looking for the controller")
        rate = self._find_baud(port, first=old)
        if rate is None:
            self.close()
            raise RuntimeError(f"ProScan III: lost on {port} after BAUD {new}")
        print(f"[ProScan] controller answers at {rate} baud; staying there")

    def _autodetect_port(self) -> str | None:
        """Prefer ports whose description mentions Prior or FTDI/USB-serial."""
        for p in serial.tools.list_ports.comports():
            desc = f"{p.description or ''} {p.manufacturer or ''}".lower()
            if "prior" in desc or "proscan" in desc:
                return p.device
        # Broader fallback: any USB-serial adapter
        for p in serial.tools.list_ports.comports():
            desc = f"{p.description or ''} {p.manufacturer or ''}".lower()
            if "usb serial" in desc or "ftdi" in desc or "cp210" in desc:
                return p.device
        ports = [p.device for p in serial.tools.list_ports.comports()]
        return ports[0] if ports else None

    def close(self):
        self.stop_position_poll()
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass
        self.ser = None

    def connected(self) -> bool:
        return self.ser is not None and self.ser.is_open

    # ------------------------------------------------------------------
    # Low-level serial
    # ------------------------------------------------------------------

    def _send(self, cmd: str) -> str | None:
        if not self.connected():
            return None
        with self._lock:
            try:
                self.ser.write((cmd.strip() + "\r").encode("ascii"))
                self.ser.flush()
                raw = self.ser.read_until(b'\r')
                if not raw:
                    return None
                return raw.decode("ascii", errors="ignore").strip()
            except Exception as exc:
                print(f"[ProScan] serial error on '{cmd}': {exc}")
                return None

    def _wait_idle(self, poll_ms: int = 50, timeout_s: float = 60.0):
        """Block until the stage reports idle or timeout expires."""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            resp = self._send("!")
            if resp == "0":
                return
            time.sleep(poll_ms / 1000.0)

    # ------------------------------------------------------------------
    # Position
    # ------------------------------------------------------------------

    def _refresh_positions(self):
        """Read hardware position and update internal cache."""
        gen = self._pos_gen
        resp = self._send("P")
        if resp is None:
            return
        parts = resp.split(",")
        if len(parts) >= 3:
            try:
                x, y, z = int(parts[0]), int(parts[1]), int(parts[2])
            except ValueError:
                return
            with self._pos_lock:
                if gen != self._pos_gen:          # a zero happened meanwhile
                    return
                self._pos["X"], self._pos["Y"], self._pos["Z"] = x, y, z
                self._pos_time = time.monotonic()

    def get_position(self, axis: str) -> int:
        """Return current position in encoder counts."""
        self._refresh_positions()
        return self._pos.get(axis.upper(), 0)

    def get_position_units(self, axis: str) -> float:
        """Return current position in mm."""
        ax = axis.upper()
        cfg = self.step_config.get(ax, {})
        step = cfg.get("step", 0.0001)
        invert = cfg.get("invert", 1)
        return self.get_position(ax) * step * invert

    def get_position_units_cached(self, axis: str) -> float | None:
        """Last polled position in mm — no serial traffic, safe on the GUI
        thread. For readouts only: never base an absolute move on it (the
        cache is up to one poll period old)."""
        if self._pos_time == 0.0:
            return None
        ax = axis.upper()
        cfg = self.step_config.get(ax, {})
        return self._pos.get(ax, 0) * cfg.get("step", 0.0001) * cfg.get("invert", 1)

    def start_position_poll(self, interval_s: float = 0.15):
        """Refresh the position cache from a daemon thread every interval_s.

        Refreshes the same cache the GUI readouts used to refresh on every
        call (and that moves use for the axes they leave unchanged), so move
        behaviour is as before — the queries just leave the GUI thread. The
        serial lock interleaves them with commands."""
        if self._poll_thread is not None and self._poll_thread.is_alive():
            return
        self._poll_stop.clear()

        def _run():
            while not self._poll_stop.wait(interval_s):
                if self.connected():
                    self._refresh_positions()

        self._poll_thread = threading.Thread(
            target=_run, name="prior-position-poll", daemon=True)
        self._poll_thread.start()

    def stop_position_poll(self):
        self._poll_stop.set()
        t = self._poll_thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=1.0)
        self._poll_thread = None

    # ------------------------------------------------------------------
    # Movement — internal (counts)
    # ------------------------------------------------------------------

    def _move_absolute_counts(self, x: int | None = None,
                               y: int | None = None,
                               z: int | None = None,
                               wait: bool = True):
        """Send G command for absolute moves in counts."""
        if x is None:
            x = self._pos["X"]
        if y is None:
            y = self._pos["Y"]
        if z is None:
            z = self._pos["Z"]
        # Optimistically update cache so back-to-back no-wait moves don't
        # revert each other (Y move would otherwise use stale X from cache).
        self._pos["X"] = x
        self._pos["Y"] = y
        self._pos["Z"] = z
        self._send(f"G {x},{y},{z}")
        if wait:
            self._wait_idle()
        self._refresh_positions()

    def _move_relative_counts(self, dx: int = 0, dy: int = 0, dz: int = 0,
                               wait: bool = True):
        self._send(f"GR {dx},{dy},{dz}")
        if wait:
            self._wait_idle()
        self._refresh_positions()

    # ------------------------------------------------------------------
    # Public movement API  (mirrors MotorManager / MockMotorManager)
    # ------------------------------------------------------------------

    def move(self, axis: str, steps: int, wait: bool = True):
        """Relative move in encoder counts."""
        ax = axis.upper()
        if ax == "X":
            self._move_relative_counts(dx=steps, wait=wait)
        elif ax == "Y":
            self._move_relative_counts(dy=steps, wait=wait)
        elif ax == "Z":
            self._move_relative_counts(dz=steps, wait=wait)

    def move_absolute(self, axis: str, steps: int, wait: bool = True):
        """Absolute move in encoder counts."""
        ax = axis.upper()
        if ax == "X":
            self._move_absolute_counts(x=steps, wait=wait)
        elif ax == "Y":
            self._move_absolute_counts(y=steps, wait=wait)
        elif ax == "Z":
            self._move_absolute_counts(z=steps, wait=wait)

    def move_units(self, axis: str, amount_mm: float, wait: bool = True):
        """Relative move in mm."""
        ax = axis.upper()
        cfg = self.step_config.get(ax, {})
        step = cfg.get("step", 0.0001)
        invert = cfg.get("invert", 1)
        counts = int(round(amount_mm / step * invert))
        self.move(ax, counts, wait=wait)

    def move_absolute_units(self, axis: str, pos_mm: float, wait: bool = True):
        """Absolute move in mm."""
        ax = axis.upper()
        cfg = self.step_config.get(ax, {})
        step = cfg.get("step", 0.0001)
        invert = cfg.get("invert", 1)
        counts = int(round(pos_mm / step * invert))
        self.move_absolute(ax, counts, wait=wait)

    def move_absolute_xy_units(self, x_mm: float, y_mm: float, wait: bool = False):
        """Combined XY absolute move in mm — single G command to avoid axis desync."""
        x_cfg = self.step_config.get("X", {})
        y_cfg = self.step_config.get("Y", {})
        x_counts = int(round(x_mm / x_cfg.get("step", 0.001) * x_cfg.get("invert", 1)))
        y_counts = int(round(y_mm / y_cfg.get("step", 0.001) * y_cfg.get("invert", 1)))
        self._move_absolute_counts(x=x_counts, y=y_counts, wait=wait)

    def move_relative_xy_units(self, dx_mm: float, dy_mm: float, wait: bool = False):
        """Combined XY relative move in mm — single GR command so both axes move together."""
        x_cfg = self.step_config.get("X", {})
        y_cfg = self.step_config.get("Y", {})
        dx_counts = int(round(dx_mm / x_cfg.get("step", 0.0001) * x_cfg.get("invert", 1)))
        dy_counts = int(round(dy_mm / y_cfg.get("step", 0.0001) * y_cfg.get("invert", 1)))
        self._move_relative_counts(dx=dx_counts, dy=dy_counts, wait=wait)

    def home(self, axis: str | None = None):
        """Zero position without moving (set current as origin).
        Prior 'Z' command sets current position as 0,0,0.
        Physical homing (move to hardware limit) is not supported here.
        """
        self._send("Z")
        with self._pos_lock:
            self._pos = {ax: 0 for ax in _AXES}
            self._pos_gen += 1
            self._pos_time = time.monotonic()

    def stop(self):
        """Soft stop (decelerate)."""
        self._send("K")

    def halt(self):
        """Hard stop (immediate)."""
        self._send("H")

    # ------------------------------------------------------------------
    # Speed
    # ------------------------------------------------------------------

    def get_speed(self, axis: str | None = None) -> int:
        """Return current speed (1–100 percent)."""
        resp = self._send("V")
        if resp:
            m = re.search(r"\d+", resp)
            if m:
                return int(m.group())
        return 50  # default

    def set_speed(self, speed_pct: int, axis: str | None = None):
        """Set speed as a percentage of maximum (1–100).
        ProScan III applies the same speed to all axes simultaneously.
        """
        speed_pct = max(1, min(100, int(speed_pct)))
        self._send(f"VS {speed_pct}")
