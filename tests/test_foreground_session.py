from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from typing import cast
from unittest.mock import Mock

import pytest

from autofarm import gui_controller
from autofarm.actions import SafetyController
from autofarm.fishing_agent import (
    AgentState,
    AgentTick,
    Calibration,
    FishingController,
    FishingIntent,
    FishingSettings,
    WindowGeometry,
)
from autofarm.fishing_foreground import ForegroundProgress, session_counts
from autofarm.fishing_patterns import AdaptiveFishingPerception
from autofarm.foreground import Delivery, ForegroundExecutor
from autofarm.gui_controller import (
    SessionSignals,
    Target,
    calibrate_target,
    foreground_options,
    run_session,
    wait_for_focus,
)
from autofarm.models import FishingObservation, FishingPhase
from autofarm.win32_mouse import MOUSE_FLAGS, Win32Mouse


def test_calibration_detects_mouse_and_revalidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = Target(42, 32, Path("RobloxPlayerBeta.exe"))
    mouse = Mock()
    mouse.foreground_error.return_value = None
    mouse.escape_pressed.return_value = False
    mouse.cursor_in_client.return_value = ((10, 20), (0, 0, 640, 360))
    mouse.client_box.return_value = (100, 200, 640, 360)
    mouse.validate.return_value = None
    mouse.pressed_buttons.return_value = ()
    detect = Mock(return_value=target)
    revalidate = Mock(return_value=mouse)
    monkeypatch.setattr(gui_controller, "detect_target", detect)
    monkeypatch.setattr(gui_controller, "revalidate_target", revalidate)
    clock = iter(range(100))
    monkeypatch.setattr(gui_controller, "monotonic", lambda: next(clock))
    monkeypatch.setattr(gui_controller, "sleep", lambda _: None)
    events: list[dict[str, object]] = []
    assert calibrate_target(30, Event().is_set, events.append) == (
        target,
        mouse,
        (10, 20),
        (640, 360),
    )
    detect.assert_called_once()
    assert revalidate.call_count >= 2
    assert [event["state"] for event in events if event["event"] == "session_state"][
        :2
    ] == ["preparing", "calibrating"]
    mouse.pressed_buttons.assert_called_once_with(include_middle=True)
    mouse.validate.assert_called_once_with((110, 220))


def test_wait_for_focus_has_deadline_and_honors_escape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mouse = Mock()
    mouse.foreground_error.return_value = "focus_lost"
    mouse.escape_pressed.return_value = False
    now = 0.0

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    monkeypatch.setattr(gui_controller, "monotonic", lambda: now)
    monkeypatch.setattr(gui_controller, "sleep", advance)
    assert wait_for_focus(cast(Win32Mouse, mouse), 2, lambda: None) == "focus_timeout"
    assert now == pytest.approx(2.0)
    mouse.escape_pressed.return_value = True
    assert wait_for_focus(cast(Win32Mouse, mouse), 5, lambda: None) == "emergency"


def test_click_and_owned_release_move_to_anchor_in_the_same_submission() -> None:
    mouse = Mock()
    mouse.validate.return_value = None
    mouse.send.side_effect = lambda packets, _point: Delivery(len(packets))
    executor = ForegroundExecutor(mouse, SafetyController(), anchor=lambda: (10, 20))
    for intent, packets in (
        (FishingIntent("left_click"), ("move", "left_down", "left_up")),
        (FishingIntent("left_down"), ("move", "left_down")),
    ):
        assert executor.execute((intent,))
        mouse.send.assert_called_with(packets, (10, 20))
    executor.cancel()
    mouse.send.assert_called_with(("move", "left_up"), (10, 20))
    assert not executor.pending_release


def test_focus_change_during_anchored_send_can_defer_cleanup() -> None:
    mouse = Mock()
    mouse.validate.return_value = None
    mouse.send.side_effect = [Delivery(2), Delivery(0, "focus_lost"), Delivery(2)]
    executor = ForegroundExecutor(mouse, SafetyController(), anchor=lambda: (10, 20))
    assert executor.execute((FishingIntent("left_down"),))
    executor.cancel()
    assert executor.deferred_release == ("left_up",)
    executor.execute(())
    assert not executor.pending_release


def test_win32_submits_move_before_both_click_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    if sys.platform != "win32":
        pytest.skip("Win32")
    mouse = Win32Mouse.__new__(Win32Mouse)
    user = Mock()
    mouse._user = user
    mouse.last_packet_tag = 100
    monkeypatch.setattr(mouse, "validate", Mock(return_value=None))
    user.GetAsyncKeyState.return_value = 0
    user.GetSystemMetrics.side_effect = [0, 0, 640, 360]
    user.SendInput.return_value = 3
    assert mouse.send(("move", "left_down", "left_up"), (320, 180)) == Delivery(3)
    count, events, _size = user.SendInput.call_args.args
    assert count == 3
    assert [event.mi.dwFlags for event in events] == [
        MOUSE_FLAGS["move"],
        MOUSE_FLAGS["left_down"],
        MOUSE_FLAGS["left_up"],
    ]
    assert events[0].mi.dx > 0 and events[0].mi.dy > 0
    assert [(event.mi.dx, event.mi.dy) for event in events[1:]] == [(0, 0), (0, 0)]


@pytest.mark.parametrize(
    ("pause_reason", "requested", "pending", "terminal_reason", "exit_code"),
    [
        ("operator_pause", "resume", (), "cycle_limit", 0),
        ("focus_lost", "resume", (), "cycle_limit", 0),
        ("focus_lost", "stop", (), "cancelled", 130),
        ("focus_lost", "escape", (), "emergency", 130),
        ("focus_lost", "resume", ("left_up",), "focus_lost", 1),
    ],
)
def test_session_pauses_and_resumes_only_after_safe_release(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pause_reason: str,
    requested: str,
    pending: tuple[str, ...],
    terminal_reason: str,
    exit_code: int,
) -> None:
    config = tmp_path / "config.json"
    config.write_text('{"execution_mode":"foreground","bite_timeout_ms":4000}')
    signals = SessionSignals(Event())
    mouse = Mock()
    mouse.escape_pressed.return_value = False
    mouse.foreground_error.return_value = None
    mouse.pressed_buttons.return_value = ()
    target = Target(7, 6, Path("RobloxPlayerBeta.exe"))
    detector = Mock()
    monkeypatch.setattr(AdaptiveFishingPerception, "load", detector)
    monkeypatch.setattr(
        gui_controller, "desktops", lambda: {"thread_receives_input": True}
    )
    monkeypatch.setattr(gui_controller, "MSS", lambda: nullcontext())
    calib = Mock(return_value=(target, mouse, (10, 20), (640, 360)))
    monkeypatch.setattr(gui_controller, "calibrate_target", calib)
    monkeypatch.setattr(gui_controller, "revalidate_target", Mock(return_value=mouse))
    focus = Mock(return_value=None)
    monkeypatch.setattr(gui_controller, "wait_for_focus", focus)
    segments: list[ForegroundProgress] = []

    def segment(
        _mouse: object,
        _capture: object,
        _detector: object,
        _settings: object,
        _point: object,
        publish: Callable[[dict[str, object]], None],
        *,
        progress: ForegroundProgress,
        **kwargs: object,
    ) -> int:
        segments.append(progress)
        first = len(segments) == 1
        if first and pause_reason == "operator_pause":
            ask_pause = cast(Callable[[], bool], kwargs["pause_requested"])
            assert not ask_pause()
            signals.pause.set()
            assert ask_pause()
        completed = len(segments)
        publish(
            {
                "event": "summary",
                "reason": pause_reason if first else "cycle_limit",
                "attempts": completed,
                "completed": completed,
                "failed": 0,
                "aborted": 0,
                "pending_release": pending if first else (),
                "rewards": {"Recompensa genérica": completed},
            }
        )
        return 1 if first else 0

    monkeypatch.setattr(gui_controller, "run_foreground", segment)
    events: list[dict[str, object]] = []

    def emit(event: dict[str, object]) -> None:
        events.append(event)
        if event.get("state") == "paused":
            if requested == "resume":
                signals.resume.set()
            elif requested == "stop":
                signals.stop.set()
            else:
                mouse.escape_pressed.return_value = True

    options = foreground_options(config=config, patterns=config, focus_wait="9")
    assert run_session(options, signals, emit) == exit_code, events
    calib.assert_called_once()
    assert calib.call_args.args[0] == 9
    assert [event["reason"] for event in events if event["event"] == "summary"] == [
        terminal_reason
    ]
    if exit_code == 0:
        assert segments[0] is segments[1]
        assert focus.call_args.args[1] == 9
        assert focus.call_args.kwargs == {"buttons_up": True}
        assert events[-1]["rewards"] == {"Recompensa genérica": 2}
    else:
        assert len(segments) == 1
        focus.assert_not_called()


def test_resuming_preserves_counts_and_waits_for_an_idle_observation() -> None:
    window = WindowGeometry(
        left=0, top=0, width=40, height=40, frame_width=40, frame_height=40
    )
    calibration = Calibration(window=window, x=10, y=20)
    controller = FishingController(
        FishingSettings(bite_timeout_ms=4000),
        calibration,
        Mock(now_ns=lambda: 0),
        SafetyController(),
        require_visual_cues=True,
    )
    ready = FishingObservation(FishingPhase.IDLE, "test", ())
    assert controller.step(window, ready).state == AgentState.CHARGING
    assert controller.stop("operator_pause").aborted == 1
    controller.resume_foreground(calibration, SafetyController())
    reward = FishingObservation(FishingPhase.REWARD, "test", ())
    assert controller.step(window, reward).actions == ()
    assert controller.step(window, ready).state == AgentState.READY
    tick = controller.step(window, ready)
    assert (tick.cycle, tick.completed, tick.aborted) == (2, 0, 1)
    completed = AgentTick(
        0,
        AgentState.REELING,
        AgentState.REWARD,
        3,
        False,
        2,
        0,
        1,
        0,
        "reward_confirmed",
        (),
    )
    assert session_counts(completed) == {
        "attempts": 3,
        "completed": 2,
        "without_reward": 0,
        "rewards": {"Recompensa genérica": 2},
    }
