"""ProScan baud handling (2026-12-10): connect finds the controller's rate,
switches to the target with BAUD and verifies, recovers if the switch does
not take, refuses a silent port — and only ever sends CR, P and BAUD."""
import pytest


class Controller:
    """Simulated ProScan: answers at its own rate; bytes sent at another rate
    arrive as junk, and its replies at another rate read as junk."""
    def __init__(self, rate=9600, honour_baud=True, silent=False):
        self.rate, self.honour_baud, self.silent = rate, honour_baud, silent
        self.buf, self.lines = b"", []

    def feed(self, data, host_rate, port):
        if self.silent:
            return
        if host_rate != self.rate:
            data = b"\xfe\x80" * len(data)
        self.buf += data
        while b"\r" in self.buf:
            line, self.buf = self.buf.split(b"\r", 1)
            self.lines.append(line)
            text = line.decode("ascii", "replace").strip()
            if text == "P":
                port.reply(b"1000,-2000,300\r", self.rate)
            elif text.startswith("BAUD "):
                port.reply(b"0\r", self.rate)
                if self.honour_baud:
                    self.rate = {"96": 9600, "19": 19200, "38": 38400}[text.split()[1]]
            elif text:
                port.reply(b"E,1\r", self.rate)


def make_factory(ctrl):
    class FakePort:
        def __init__(self, port, baudrate, **_):
            self.baudrate, self.is_open, self.rx = baudrate, True, b""

        def reply(self, data, rate):
            self.rx += data if rate == self.baudrate else b"\x80" * len(data)

        def write(self, data):
            ctrl.feed(data, self.baudrate, self)

        def flush(self):
            pass

        def reset_input_buffer(self):
            self.rx = b""

        def read_until(self, term):
            if term in self.rx:
                i = self.rx.index(term) + len(term)
                out, self.rx = self.rx[:i], self.rx[i:]
                return out
            out, self.rx = self.rx, b""
            return out

        def close(self):
            self.is_open = False
    return FakePort


@pytest.fixture
def mgr(monkeypatch):
    from motors.prior_motor_manager import PriorMotorManager
    monkeypatch.setattr("time.sleep", lambda s: None)

    def build(ctrl):
        m = PriorMotorManager(port="/dev/fake")
        m._serial_factory = make_factory(ctrl)
        return m
    return build


def _sent(ctrl):
    return {line for line in ctrl.lines if line and not line.startswith(b"\xfe")}


def test_switches_from_factory_9600_to_target(mgr):
    ctrl = Controller(rate=9600)
    m = mgr(ctrl)
    assert m.connect(target_baud=38400)
    assert ctrl.rate == 38400 and m.baudrate == 38400
    assert m._pos == {"X": 1000, "Y": -2000, "Z": 300}
    assert _sent(ctrl) <= {b"P", b"BAUD 38"}             # no motion command, ever


def test_already_at_target_sends_no_baud(mgr):
    ctrl = Controller(rate=38400)
    m = mgr(ctrl)
    m.connect(target_baud=38400)
    assert m.baudrate == 38400 and b"BAUD 38" not in ctrl.lines


def test_finds_controller_left_at_another_rate(mgr):
    ctrl = Controller(rate=19200)          # e.g. set by another program
    m = mgr(ctrl)
    m.connect(target_baud=38400)
    assert ctrl.rate == 38400 and m.baudrate == 38400


def test_switch_that_does_not_take_stays_at_old_rate(mgr):
    ctrl = Controller(rate=9600, honour_baud=False)
    m = mgr(ctrl)
    m.connect(target_baud=38400)
    assert m.baudrate == 9600 and m._probe()


def test_target_9600_moves_controller_back(mgr):
    ctrl = Controller(rate=38400)
    m = mgr(ctrl)
    m.connect(target_baud=9600)
    assert ctrl.rate == 9600 and m.baudrate == 9600


def test_silent_port_raises(mgr):
    m = mgr(Controller(silent=True))
    with pytest.raises(RuntimeError):
        m.connect(target_baud=38400)
    assert m.ser is None
