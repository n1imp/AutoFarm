import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from types import ModuleType
from typing import Literal
from unittest.mock import Mock

import pytest

from autofarm import fishing_bench, foreground_bench
from autofarm.actions import SafetyController, SimulatedActionExecutor
from autofarm.fishing_agent import (
    Calibration,
    FishingController,
    FishingIntent,
    FishingSettings,
    WindowGeometry,
)
from autofarm.foreground import Delivery, ForegroundExecutor, MousePacket, Point
from autofarm.foreground_bench import Bench, BenchError, Received
from autofarm.runtime import MonotonicClock
from autofarm.win32_mouse import Win32Mouse


@pytest.mark.parametrize(
    ("bench", "runner", "options", "status"),
    [
        (fishing_bench, "run", ["--native"], "PASS_CONTROLLED"),
        (foreground_bench, "run_benchmark", [], "PASS_GUARDS"),
    ],
)
def test_bench_preserves_existing_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bench: ModuleType,
    runner: str,
    options: list[str],
    status: str,
) -> None:
    output = tmp_path / "report.json"
    output.write_text("previous", encoding="utf-8")
    run = Mock(return_value={"status": status})
    monkeypatch.setattr(bench, runner, run)
    monkeypatch.setattr(sys, "argv", ["bench", *options, "--output", str(output)])
    assert bench.main() == 1
    assert output.read_text(encoding="utf-8") == "previous"
    run.assert_not_called()


def test_fishing_bench_physical_escape_pass_returns_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "bench" / "report.json"
    monkeypatch.setattr(
        fishing_bench, "run", Mock(return_value={"status": "PASS_OPERATOR_EVENT"})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["bench", "--native", "--physical-esc", "5", "--output", str(output)],
    )
    assert fishing_bench.main() == 0
    assert "PASS_OPERATOR_EVENT" in output.read_text(encoding="utf-8")

DOWN = FishingIntent("left_down")
UP = FishingIntent("left_up")
CLICK = FishingIntent("left_click")


class Mouse:
    def __init__(self) -> None:
        self.error: str | None = None
        self.calls: list[tuple[MousePacket, ...]] = []
        self.check_hook: Callable[[], None] | None = None
        self.send_hook: Callable[[], None] | None = None
        self.partial: Delivery | None = None

    def validate(self, point: Point | None) -> str | None:
        if self.check_hook:
            self.check_hook()
        return self.error

    def send(self, packets: tuple[MousePacket, ...], point: Point | None) -> Delivery:
        self.calls.append(packets)
        if self.send_hook:
            self.send_hook()
        delivery, self.partial = self.partial, None
        return delivery or Delivery(len(packets))


def test_consumes_controller_output_without_changing_the_simulation_contract() -> None:
    window = WindowGeometry(
        left=10, top=20, width=320, height=180, frame_width=320, frame_height=180
    )
    safety = SafetyController()
    controller = FishingController(
        FishingSettings(bite_timeout_ms=4000),
        Calibration(window=window, x=160, y=90),
        MonotonicClock(),
        safety,
    )
    mouse = Mouse()
    native = ForegroundExecutor(mouse, safety)
    actions = controller.step(window).actions
    assert SimulatedActionExecutor(safety).execute(actions) == native.execute(actions)
    assert mouse.calls == [("move",), ("left_down",)]
    assert [event.status for event in native.events] == [
        "requested",
        "submitted",
        "requested",
        "submitted",
    ]
    assert controller.stop("operator").actions == (UP,)
    assert native.execute((UP, CLICK)) == ()
    assert mouse.calls == [("move",), ("left_down",), ("left_up",)]
    assert native.pending_release == ()


def test_focus_loss_defers_held_release_and_latches_stop() -> None:
    mouse = Mouse()
    safety = SafetyController()
    native = ForegroundExecutor(mouse, safety)
    assert native.execute((DOWN,)) == (DOWN,)
    mouse.error = "focus_lost"
    assert native.execute((UP,)) == ()
    assert safety.reason == "focus_lost"
    assert mouse.calls == [("left_down",)]
    assert native.pending_release == ("left_up",)
    assert any(event.status == "cleanup_deferred" for event in native.events)
    mouse.error = None
    native.emergency_stop()
    native.cancel()
    assert native.execute((CLICK,)) == ()
    assert len(native.pending_release) == 0
    assert mouse.calls == [("left_down",), ("left_up",)]


def test_partial_click_releases_only_the_inserted_down_and_records_error() -> None:
    mouse = Mouse()
    mouse.partial = Delivery(1, "SendInput:1/2:error=5")
    safety = SafetyController()
    native = ForegroundExecutor(mouse, safety)
    assert native.execute((CLICK, DOWN)) == ()
    assert mouse.calls == [("left_down", "left_up"), ("left_up",)]
    assert safety.reason == "delivery_error"
    assert native.pending_release == ()
    assert any(
        event.status == "rejected" and event.packets == 1 for event in native.events
    )


@pytest.mark.parametrize(
    ("first", "second", "reason", "packets"),
    [
        ("left_up", None, "unpaired_release", []),
        ("left_down", "left_down", "already_held", [("left_down",), ("left_up",)]),
        ("left_down", "left_click", "already_held", [("left_down",), ("left_up",)]),
    ],
)
def test_left_button_ownership_blocks_unpaired_release_or_overlapping_press(
    first: Literal["left_up", "left_down"],
    second: Literal["left_down", "left_click"] | None,
    reason: str,
    packets: list[tuple[MousePacket, ...]],
) -> None:
    mouse = Mouse()
    safety = SafetyController()
    native = ForegroundExecutor(mouse, safety)
    action = FishingIntent(first)
    if second is None:
        assert native.execute((action,)) == ()
    else:
        assert native.execute((action, FishingIntent(second))) == (action,)
    assert safety.reason == reason
    assert mouse.calls == packets
    assert native.pending_release == ()


def test_rejected_cleanup_stays_pending_without_retry() -> None:
    mouse = Mouse()
    native = ForegroundExecutor(mouse, SafetyController())
    assert native.execute((DOWN,)) == (DOWN,)
    mouse.partial = Delivery(0, "SendInput:0/1:error=5")
    native.cancel()
    native.execute(())
    assert mouse.calls == [("left_down",), ("left_up",)]
    assert native.pending_release == ("left_up",)
    assert native.deferred_release == ()
    assert native.events[-1].status == "cleanup_rejected"


def test_cancellation_during_target_check_prevents_submission() -> None:
    mouse = Mouse()
    safety = SafetyController()
    native = ForegroundExecutor(mouse, safety)
    checking = Event()
    resume = Event()

    def wait_at_check() -> None:
        checking.set()
        assert resume.wait(3)

    mouse.check_hook = wait_at_check
    with ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(native.execute, (CLICK,))
        try:
            assert checking.wait(3)
            safety.stop("cancelled")
        finally:
            resume.set()
        assert request.result(timeout=3) == ()
    assert mouse.calls == []
    assert [event.status for event in native.events] == ["requested", "cancelled"]


def test_emergency_stop_waits_for_inflight_send_and_releases_once() -> None:
    mouse = Mouse()
    safety = SafetyController()
    native = ForegroundExecutor(mouse, safety)
    sending = Event()
    resume = Event()

    def wait_at_send() -> None:
        mouse.send_hook = None
        sending.set()
        assert resume.wait(3)

    mouse.send_hook = wait_at_send
    with ThreadPoolExecutor(max_workers=2) as pool:
        request = pool.submit(native.execute, (DOWN, CLICK))
        try:
            assert sending.wait(3)
            stopping = pool.submit(native.emergency_stop)
            deadline = monotonic() + 2
            while safety.reason is None and monotonic() < deadline:
                sleep(0.001)
            assert safety.reason == "emergency"
        finally:
            resume.set()
        assert request.result(timeout=3) == (DOWN,)
        stopping.result(timeout=3)
    assert mouse.calls == [("left_down",), ("left_up",)]
    assert native.pending_release == ()
    assert [
        event.status for event in native.events if event.action == "left_click"
    ] == ["requested", "cancelled"]


@pytest.mark.parametrize(
    ("desktop_name", "elevated", "reason"),
    [("Default", True, "elevated"), ("Temporary", False, "desktop_mismatch")],
)
def test_benchmark_rejects_unsafe_session_before_opening_a_window(
    monkeypatch: pytest.MonkeyPatch, desktop_name: str, elevated: bool, reason: str
) -> None:
    from autofarm import foreground_bench

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        foreground_bench,
        "desktops",
        lambda: {
            "station": "WinSta0",
            "thread": desktop_name,
            "input": desktop_name,
            "thread_receives_input": True,
        },
    )
    monkeypatch.setattr(foreground_bench, "token", lambda: {"elevated": elevated})

    def unexpected(*args: object) -> None:
        pytest.fail("A sessão recebeu uma janela de teste")

    monkeypatch.setattr(foreground_bench, "_run_window", unexpected)
    report = foreground_bench.run_benchmark(samples=2, interval_ms=5)
    assert report["status"] == "PRECONDITION_BLOCKED"
    assert report["error"] == reason


@pytest.mark.parametrize(
    ("observed", "error"),
    [
        ([(0, (163, 251)), (101, (162, 251))], None),
        ([(101, (162, 251)), (0, (163, 251))], None),
        ([(0, (163, 251))], "faltou"),
        ([(100, (163, 251))], "faltou"),
        ([(101, (163, 251)), (101, (162, 251))], "sequência"),
        ([(101, (161, 251))], "posição solicitada"),
    ],
)
def test_native_move_requires_the_matching_packet(
    observed: list[tuple[int, Point]],
    error: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench = Bench.__new__(Bench)
    bench.target = Mock()
    bench.interrupt = Event()
    bench.mouse = Mock(first_packet_tag=99, last_packet_tag=100)
    bench.received = []
    bench.confirmed = []
    bench.native_events = []
    bench.confirmed_packet_tags = []
    monkeypatch.setattr(
        bench, "wait", Mock(side_effect=lambda ready, _timeout: ready())
    )
    executor = ForegroundExecutor(Mouse(), SafetyController())

    def submit() -> None:
        bench.submit(executor, FishingIntent("position", (163, 251)))
        bench.mouse.last_packet_tag = 101
        for index, (tag, point) in enumerate(observed):
            event = Received("move", 10_000_000_000 + 506_500 * index, point)
            bench.received.append(event)
            assert bench.native_events is not None
            bench.native_events.append((tag, event))

    if error:
        with pytest.raises(BenchError, match=error):
            bench.expect("normal", executor, submit, ("move",), point=(163, 251))
        assert bench.confirmed == []
    else:
        _, _, error_px = bench.expect(
            "normal", executor, submit, ("move",), point=(163, 251)
        )
        assert error_px == 1
        assert bench.confirmed[0]["received"][0]["point"] == (162, 251)
        assert bench.confirmed_packet_tags == [101]


@pytest.mark.parametrize(
    ("kind", "tag"), [("move", 101), ("right_down", 0), ("right_up", 100)]
)
def test_native_audit_rejects_late_or_untagged_button_events(
    kind: str, tag: int
) -> None:
    bench = Bench.__new__(Bench)
    bench.target = Mock()
    bench.mouse = Mock(first_packet_tag=99, last_packet_tag=101)
    intended = Received("move", 0, (163, 251))
    bench.native_events = [(101, intended), (0, intended)]
    bench.confirmed_packet_tags = [101]
    bench.verify_native_events()
    bench.native_events.append((tag, Received(kind, 1, (163, 251))))
    with pytest.raises(BenchError, match="Eventos nativos sem confirmação"):
        bench.verify_native_events()


@pytest.mark.parametrize("interference", [None, "packet", "button", "sentinel", "send"])
def test_focus_loss_distinguishes_unattributed_motion_from_input(
    interference: str | None,
) -> None:
    bench = Bench.__new__(Bench)
    bench.mouse = Mock(first_packet_tag=99, last_packet_tag=101)
    move = Received("move", 0, (283, 251))
    bench.native_events = [(101, move), (0, move)]
    bench.outside = []
    if interference == "packet":
        bench.native_events.append((101, move))
    elif interference == "button":
        bench.native_events.append((0, Received("right_up", 1, move.point)))
    elif interference == "sentinel":
        bench.outside.append(move)
    elif interference == "send":
        bench.mouse.last_packet_tag += 1

    if interference:
        with pytest.raises(BenchError, match="Evento durante perda de foco"):
            bench.verify_focus_loss(1, 0, 101)
    else:
        bench.verify_focus_loss(1, 0, 101)
        assert bench.native_trace()[-1]["packet_tag"] == 0


@pytest.mark.skipif(sys.platform != "win32", reason="receptor Win32")
def test_native_receiver_reads_message_tag_and_detaches() -> None:
    import ctypes as ct
    import tkinter as tk
    from ctypes import wintypes as w

    from autofarm.foreground_bench import prepare_tcl
    from autofarm.win32_context import bind
    from autofarm.win32_mouse import Win32Mouse

    prepare_tcl()
    window = tk.Tk()
    try:
        window.withdraw()
        canvas = tk.Canvas(window)
        canvas.pack()
        window.update_idletasks()
        hwnd = canvas.winfo_id()
        mouse = Win32Mouse(window.winfo_id(), tag_packets=True)
        events: list[tuple[str, Point, int]] = []
        user = ct.WinDLL("user32", use_last_error=True)
        set_extra = bind(user, "SetMessageExtraInfo", [w.LPARAM], w.LPARAM)
        send = bind(
            user, "SendMessageW", [w.HWND, w.UINT, w.WPARAM, w.LPARAM], ct.c_ssize_t
        )
        close = mouse.observe(
            hwnd, lambda kind, point, tag: events.append((kind, point, tag))
        )
        tag = mouse.first_packet_tag + 1
        previous = set_extra(tag)
        try:
            # Entrega à própria janela, sem mover o cursor do desktop.
            send(hwnd, 0x0200, 0, (251 << 16) | ((-162) & 0xFFFF))
        finally:
            set_extra(previous)
            close()
        assert events == [
            ("move", (canvas.winfo_rootx() - 162, canvas.winfo_rooty() + 251), tag)
        ]
        send(hwnd, 0x0200, 0, 0)
        assert len(events) == 1
    finally:
        window.destroy()


@pytest.mark.parametrize("reason", ["focus_lost", "point_outside_target"])
def test_native_send_rejects_focus_or_pointer_change_before_submission(
    reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    mouse = Win32Mouse.__new__(Win32Mouse)
    mouse.hwnd = 10
    mouse._thread, mouse._pid = 20, 30
    mouse._process = None
    mouse.last_packet_tag = 100
    user = Mock()
    mouse._user = user
    user.GetAsyncKeyState.return_value = 0
    user.GetForegroundWindow.return_value = 11 if reason == "focus_lost" else 10
    user.WindowFromPoint.return_value = 11
    monkeypatch.setattr(mouse, "_identity", lambda: (20, 30))
    monkeypatch.setattr(mouse, "_root", lambda hwnd: hwnd)

    assert mouse.send(("left_down", "left_up"), None) == Delivery(0, reason)
    user.SendInput.assert_not_called()
    assert mouse.last_packet_tag == 100


@pytest.mark.parametrize(
    ("cursor", "expected"),
    [((238, 361), "already_satisfied"), ((237, 361), "move_required")],
)
def test_native_position_request_distinguishes_satisfied_from_move(
    cursor: Point, expected: str
) -> None:
    bench = Bench.__new__(Bench)
    bench.mouse = Mock(cursor_pos=Mock(return_value=cursor))
    before, status = bench.position_status((238, 361))
    assert before == cursor
    assert status == expected


def test_native_position_without_a_tagged_move_cannot_be_confirmed() -> None:
    bench = Bench.__new__(Bench)
    bench.mouse = Mock(first_packet_tag=100, last_packet_tag=101)
    event = Received("move", 1, (238, 361))
    bench.native_events = [(0, event)]
    bench.confirmed_packet_tags = []
    assert bench.native_action_tags() == []
    assert event.point == (238, 361)


@pytest.mark.parametrize("rejection", [None, "focus_lost"])
def test_fishing_bench_satisfied_position_sends_no_packet(
    rejection: str | None,
) -> None:
    from autofarm.fishing_bench import Lab

    lab = Lab.__new__(Lab)
    point = (238, 361)
    lab.case = "cycles"
    lab.geometry = Mock(left=38, top=61)
    lab.calibration = Mock(x=200, y=300)
    lab.executor = Mock()
    lab.bench = Mock()
    lab.bench.position_status.return_value = (point, "already_satisfied")
    lab.bench.mouse.validate.return_value = rejection
    lab.bench.mouse.cursor_pos.return_value = point
    lab.position_trace = []
    action = FishingIntent("position", point)

    if rejection:
        with pytest.raises(BenchError, match=rejection):
            lab.dispatch(action)
        assert lab.position_trace == []
    else:
        lab.dispatch(action)
        assert lab.position_trace == [
            {
                "requested": point,
                "before": point,
                "after": point,
                "status": "already_satisfied",
                "packet_tags": [],
            }
        ]
    lab.bench.submit.assert_not_called()
    lab.bench.expect.assert_not_called()
