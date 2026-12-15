import sys
from collections.abc import Callable
from itertools import count
from typing import Any
from unittest.mock import Mock

import pytest

from autofarm import foreground_diagnostics as diagnostics
from autofarm.actions import SafetyController
from autofarm.fishing_agent import FishingIntent
from autofarm.foreground import Delivery, ForegroundExecutor, MousePacket, Point
from autofarm.foreground_bench import Received


def test_preflight_refuses_other_desktop_before_opening_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(diagnostics, "desktops", lambda: {"thread": "Isolated"})
    token = Mock(side_effect=AssertionError("token consultado fora do desktop"))
    window = Mock(side_effect=AssertionError("janela criada fora do desktop"))
    monkeypatch.setattr(diagnostics, "token", token)
    monkeypatch.setattr(diagnostics, "run_window", window)
    assert diagnostics.run_diagnostics()["status"] == "PRECONDITION_BLOCKED"
    token.assert_not_called()
    window.assert_not_called()


def test_raw_right_button_flags_preserve_observed_metadata() -> None:
    packet = diagnostics.RawMouseInput()
    packet.header.device = 44
    packet.mouse.buttons = (12 << 16) | 0x0008
    packet.mouse.extra = 79
    assert diagnostics.raw_right_events(packet, 91) == [
        diagnostics.RawButton("right_up", 91, 44, 79)
    ]
    packet.mouse.buttons = 0x0005
    packet.header.device = None
    assert diagnostics.raw_right_events(packet, 92) == [
        diagnostics.RawButton("right_down", 92, None, 79)
    ]


def test_duration_requires_one_ordered_pair() -> None:
    down = diagnostics.RawButton("right_down", 50_000_000, 1, 0)
    up = diagnostics.RawButton("right_up", 200_000_000, 1, 0)
    assert diagnostics.hold_ms([down, up]) == 150
    assert diagnostics.hold_ms([up, down]) is None
    assert diagnostics.hold_ms([down, down, up]) is None


def test_comparison_confirms_tags_and_releases_on_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = count(0, 25_000_000)
    monkeypatch.setattr(diagnostics, "perf_counter_ns", lambda: next(clock))
    native: list[tuple[int, Received]] = []
    raw: list[diagnostics.RawButton] = []
    pressed = False
    mouse = Mock(last_packet_tag=20)
    mouse.validate.return_value = None
    mouse.is_foreground.return_value = True
    mouse.pressed_buttons.side_effect = lambda: ("right",) if pressed else ()

    def send(packets: tuple[MousePacket, ...], _point: Point | None) -> Delivery:
        nonlocal pressed
        assert len(packets) == 1
        kind = packets[0]
        pressed = kind == "right_down"
        mouse.last_packet_tag += 1
        native.append((mouse.last_packet_tag, Received(kind, next(clock), (90, 90))))
        return Delivery(1)

    def wait(ready: Callable[[], bool], _timeout: float) -> bool:
        return any(ready() for _ in range(20))

    def submit(executor: ForegroundExecutor, action: FishingIntent) -> None:
        assert executor.execute((action,)) == (action,)

    def show(message: str) -> None:
        if message.startswith("Com o ponteiro"):
            down = next(clock)
            up = down + 200_000_000
            native.extend(
                [
                    (0, Received("right_down", down, (90, 90))),
                    (0, Received("right_up", up, (90, 90))),
                ]
            )
            raw.extend(
                [
                    diagnostics.RawButton("right_down", down, 1, 0),
                    diagnostics.RawButton("right_up", up, 1, 0),
                ]
            )

    mouse.send.side_effect = send
    bench = Mock(native_events=native, mouse=mouse)
    bench.begin.side_effect = lambda: ForegroundExecutor(mouse, SafetyController())
    bench.submit.side_effect = submit
    bench.wait.side_effect = wait
    report: dict[str, Any] = {"samples": {}}

    diagnostics.compare(bench, show, report, raw)

    samples = report["samples"]
    assert samples["physical"]["raw_hold_ms"] == 200
    assert samples["sendinput"]["conventional_hold_ms"] >= diagnostics.HOLD_MS
    assert samples["sendinput"]["expected_tags"] == [21, 22]
    assert samples["cancel"]["expected_tags"] == [23, 24]
    assert samples["cancel"]["executor"][-1]["status"] == "cancelled"
    assert samples["cancel"]["pending_release"] == ()
    assert not pressed and mouse.send.call_count == 4
