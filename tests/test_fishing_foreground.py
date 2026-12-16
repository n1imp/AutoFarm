import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import median
from threading import Event
from time import monotonic, perf_counter_ns, sleep
from typing import cast
from unittest.mock import Mock

import numpy as np
import psutil
import pytest
from mss import MSS

from autofarm import fishing_foreground
from autofarm.fishing_agent import FishingSettings
from autofarm.fishing_bench import scene_images
from autofarm.fishing_foreground import (
    ForegroundFishingSettings,
    ForegroundProgress,
    run_foreground,
)
from autofarm.fishing_patterns import AdaptiveFishingPerception
from autofarm.foreground import Delivery, Point
from autofarm.foreground_desktop import run_on_test_desktop
from autofarm.frames import Frame
from autofarm.models import FishingObservation, FishingPhase
from autofarm.win32_context import desktops, token
from autofarm.win32_mouse import Win32Mouse

ROOT = Path(__file__).resolve().parents[1]
NATIVE_ARGS = [
    "--hwnd",
    "0x10",
    "--pid",
    "42",
    "--exe",
    "target.exe",
    "--authorized",
    "--point",
    "10",
    "10",
]
NATIVE_CONFIG = ROOT / "examples/fishing_foreground.json"


@pytest.mark.parametrize("mode", [None, "simulation", "live", "default"])
def test_cli_refuses_configs_without_explicit_foreground_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str | None,
) -> None:
    config = tmp_path / "settings.json"
    settings: dict[str, object] = {"bite_timeout_ms": 500}
    if mode is not None:
        settings["execution_mode"] = mode
    config.write_text(json.dumps(settings), encoding="utf-8")
    desktop = Mock()
    monkeypatch.setattr(fishing_foreground, "desktops", desktop)
    monkeypatch.chdir(ROOT)
    args = NATIVE_ARGS if mode == "default" else [*NATIVE_ARGS, "--config", str(config)]
    assert fishing_foreground.main(args) == 1
    desktop.assert_not_called()
    assert "execution_mode" in json.loads(capsys.readouterr().out)["message"]


@pytest.mark.parametrize(
    "invalid",
    [
        ["--hwnd", "0"],
        ["--pid", "0"],
        ["--point", "-1", "10"],
        ["--cycles", "0"],
        ["--timeout", "0"],
        ["--focus-wait", "0"],
    ],
)
def test_cli_rejects_invalid_native_arguments(invalid: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        fishing_foreground.main([*NATIVE_ARGS, *invalid])
    assert error.value.code == 2


@pytest.mark.parametrize("legacy_flag", [False, True])
@pytest.mark.parametrize("continue_without_reward", [False, True])
def test_cli_arms_only_the_explicit_native_profile(
    hardware: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    legacy_flag: bool,
    continue_without_reward: bool,
) -> None:
    args = [
        *NATIVE_ARGS,
        "--config",
        str(NATIVE_CONFIG),
        "--patterns",
        str(ROOT / "examples/fishing_patterns.json"),
    ]
    mouse, capture = hardware
    mouse.hwnd = 16
    open_mouse = Mock(return_value=mouse)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        fishing_foreground, "desktops", lambda: {"thread_receives_input": True}
    )
    monkeypatch.setattr(fishing_foreground, "Win32Mouse", open_mouse)
    monkeypatch.setattr(fishing_foreground, "MSS", lambda: nullcontext(capture))
    run = Mock(return_value=0)
    monkeypatch.setattr(fishing_foreground, "run_foreground", run)
    if not legacy_flag:
        args.remove("--authorized")
    if continue_without_reward:
        args.append("--continue-without-reward")

    assert fishing_foreground.main(args) == 0
    open_mouse.assert_called_once_with(16, external=(42, Path("target.exe")))
    assert run.call_args.args[3].execution_mode == "foreground"
    assert run.call_args.args[3].cast_hold_ms == 1050
    assert run.call_args.args[3].continue_without_reward is continue_without_reward
    session = json.loads(capsys.readouterr().out)
    assert session["execution_mode"] == "foreground"
    assert session["authorization_reported"] is legacy_flag


def test_runtime_rejects_simulation_settings_before_using_hardware() -> None:
    settings = cast(ForegroundFishingSettings, FishingSettings(bite_timeout_ms=500))
    mouse = Mock()
    capture = Mock()
    with pytest.raises(ValueError, match="execution_mode"):
        run_foreground(
            mouse,
            capture,
            Mock(),
            settings,
            (10, 10),
            Mock(),
            cycles=1,
            timeout=1,
            cancelled=lambda: False,
        )
    assert not mouse.mock_calls
    assert not capture.mock_calls


def run_test(
    mouse: Mock,
    capture: Mock,
    phase: FishingPhase = FishingPhase.IDLE,
) -> tuple[int, list[dict[str, object]]]:
    records: list[dict[str, object]] = []
    detector = Mock()
    detector.scan.return_value = FishingObservation(phase, "test", ())
    result = run_foreground(
        mouse,
        capture,
        detector,
        ForegroundFishingSettings(execution_mode="foreground", bite_timeout_ms=500),
        (10, 10),
        records.append,
        cycles=1,
        timeout=1,
        cancelled=lambda: False,
    )
    return result, records


@pytest.fixture
def hardware() -> tuple[Mock, Mock]:
    mouse = Mock()
    mouse.foreground_error.return_value = None
    mouse.is_foreground.return_value = True
    mouse.client_box.return_value = (50, 80, 32, 32)
    mouse.validate.return_value = None
    mouse.escape_pressed.return_value = False
    mouse.pressed_buttons.return_value = ()
    mouse.cursor_pos.return_value = (60, 90)
    mouse.send.side_effect = lambda packets, _point: Delivery(len(packets))
    capture = Mock()
    capture.grab.return_value = np.zeros((32, 32, 4), dtype=np.uint8)
    return mouse, capture


@pytest.mark.parametrize("continue_without_reward", [False, True])
def test_gui_segment_repositions_and_counts_confirmed_reward(
    hardware: tuple[Mock, Mock],
    continue_without_reward: bool,
) -> None:
    mouse, capture = hardware
    mouse.cursor_pos.return_value = (500, 600)
    phase = FishingPhase.IDLE

    def send(packets: tuple[str, ...], point: Point | None) -> Delivery:
        nonlocal phase
        assert point == (60, 90)
        assert packets[0] == "move"
        phase = {
            ("move", "left_down"): FishingPhase.CHARGING,
            ("move", "left_up"): FishingPhase.REELING,
            ("move", "left_down", "left_up"): FishingPhase.REWARD,
        }[packets]
        return Delivery(len(packets))

    mouse.send.side_effect = send
    detector = Mock()
    detector.scan.side_effect = lambda _frame: FishingObservation(phase, "test", ())
    records: list[dict[str, object]] = []
    code = run_foreground(
        mouse,
        capture,
        detector,
        ForegroundFishingSettings(
            execution_mode="foreground",
            bite_timeout_ms=1000,
            cast_hold_ms=20,
            continue_without_reward=continue_without_reward,
        ),
        (10, 10),
        records.append,
        cycles=1,
        timeout=3,
        cancelled=lambda: False,
        progress=ForegroundProgress((32, 32)),
    )
    assert code == 0, records[-5:]
    mouse.cursor_pos.assert_not_called()
    assert [
        record["completed"]
        for record in records
        if record["event"] == "session_progress"
    ] == [0, 1]
    assert records[-1]["rewards"] == {"Recompensa genérica": 1}
    assert records[-1]["without_reward"] == 0


@pytest.mark.parametrize("continue_without_reward", [False, True])
@pytest.mark.parametrize("timed_out", [False, True])
def test_gui_segment_counts_attempts_without_reward_and_honors_cycle_limit(
    hardware: tuple[Mock, Mock],
    continue_without_reward: bool,
    timed_out: bool,
) -> None:
    mouse, capture = hardware
    phase = FishingPhase.IDLE

    def send(packets: tuple[str, ...], _point: Point | None) -> Delivery:
        nonlocal phase
        phase = {
            ("move", "left_down"): FishingPhase.CHARGING,
            ("move", "left_up"): FishingPhase.REELING,
            ("move", "left_down", "left_up"): (
                FishingPhase.UNKNOWN if timed_out else FishingPhase.IDLE
            ),
        }[packets]
        return Delivery(len(packets))

    records: list[dict[str, object]] = []

    def publish(record: dict[str, object]) -> None:
        nonlocal phase
        records.append(record)
        if record["event"] == "attempt_without_reward":
            phase = FishingPhase.IDLE

    mouse.send.side_effect = send
    detector = Mock()
    detector.scan.side_effect = lambda _frame: FishingObservation(phase, "test", ())
    code = run_foreground(
        mouse,
        capture,
        detector,
        ForegroundFishingSettings(
            execution_mode="foreground",
            bite_timeout_ms=1000,
            cast_hold_ms=20,
            reeling_duration_ms=150 if timed_out else 1000,
            max_consecutive_failures=1,
            continue_without_reward=continue_without_reward,
        ),
        (10, 10),
        publish,
        cycles=3,
        timeout=4,
        cancelled=lambda: False,
        progress=ForegroundProgress((32, 32)),
    )
    attempts = 3 if continue_without_reward else 1
    summary = records[-1]
    assert code == (0 if continue_without_reward else 1)
    assert summary["reason"] == (
        "cycle_limit" if continue_without_reward else "failure_limit"
    )
    assert summary["attempts"] == summary["without_reward"] == attempts
    assert summary["completed"] == summary["aborted"] == 0
    assert summary["rewards"] == {}
    misses = [
        record for record in records if record["event"] == "attempt_without_reward"
    ]
    assert [record["cycle"] for record in misses] == list(range(1, attempts + 1))
    expected = "reward_timeout" if timed_out else "ready_without_reward"
    assert all(record["reason"] == expected for record in misses)


@pytest.mark.parametrize("reason", ["identity_changed", "focus_lost"])
def test_stops_after_capture_before_any_dispatch(
    hardware: tuple[Mock, Mock], reason: str
) -> None:
    mouse, capture = hardware

    def grab(_region: object) -> object:
        mouse.foreground_error.return_value = reason
        return np.zeros((32, 32, 4), dtype=np.uint8)

    capture.grab.side_effect = grab
    result, records = run_test(mouse, capture)
    assert result == 1
    assert records[-1]["reason"] == reason
    mouse.send.assert_not_called()


def test_geometry_change_stops_dispatch(hardware: tuple[Mock, Mock]) -> None:
    mouse, capture = hardware
    mouse.client_box.side_effect = [
        (50, 80, 32, 32),
        (50, 80, 32, 32),
        (51, 80, 32, 32),
    ]
    result, records = run_test(mouse, capture)
    assert result == 1
    assert records[-1]["reason"] == "geometry_changed"
    mouse.send.assert_not_called()


def test_escape_during_press_releases_owned_button(
    hardware: tuple[Mock, Mock],
) -> None:
    mouse, capture = hardware

    def send(packets: tuple[str, ...], _point: object) -> Delivery:
        if packets == ("left_down",):
            mouse.escape_pressed.return_value = True
        return Delivery(len(packets))

    mouse.send.side_effect = send
    result, records = run_test(mouse, capture)
    assert result == 130
    assert records[-1]["reason"] == "emergency"
    assert records[-1]["pending_release"] == ()
    assert [call.args[0] for call in mouse.send.call_args_list] == [
        ("move",),
        ("left_down",),
        ("left_up",),
    ]


def test_unconfirmed_move_never_presses_button(hardware: tuple[Mock, Mock]) -> None:
    mouse, capture = hardware
    mouse.cursor_pos.return_value = (70, 95)
    result, records = run_test(mouse, capture)
    assert result == 1
    assert records[-1]["reason"] == "position_unconfirmed"
    mouse.send.assert_called_once_with(("move",), (60, 90))


def test_full_cycle_uses_visual_cues_and_stops_after_reward(
    hardware: tuple[Mock, Mock],
) -> None:
    mouse, capture = hardware
    frames = scene_images()
    scene = "ready"
    height, width = frames[scene].shape[:2]
    mouse.client_box.return_value = (50, 80, width, height)

    def grab(region: dict[str, int]) -> object:
        assert region == {"left": 50, "top": 80, "width": width, "height": height}
        return np.dstack([frames[scene], np.zeros((height, width), dtype=np.uint8)])

    def send(packets: tuple[str, ...], _point: object) -> Delivery:
        nonlocal scene
        scene = {
            ("left_down",): "blank",
            ("left_up",): "reeling",
            ("left_down", "left_up"): "reward",
        }.get(packets, scene)
        return Delivery(len(packets))

    capture.grab.side_effect = grab
    mouse.send.side_effect = send
    records: list[dict[str, object]] = []
    detector = AdaptiveFishingPerception.load(ROOT / "examples/fishing_patterns.json")
    result = run_foreground(
        mouse,
        capture,
        detector,
        ForegroundFishingSettings(
            execution_mode="foreground", bite_timeout_ms=2000, cast_hold_ms=5
        ),
        (10, 10),
        records.append,
        cycles=1,
        timeout=5,
        cancelled=lambda: False,
    )
    assert result == 0, records[-4:]
    assert records[-1]["reason"] == "cycle_limit"
    assert records[-1]["completed"] == 1
    assert records[-1]["pending_release"] == ()
    packets = [call.args[0] for call in mouse.send.call_args_list]
    assert packets[:3] == [("move",), ("left_down",), ("left_up",)]
    assert packets[3:] and all(pair == ("left_down", "left_up") for pair in packets[3:])
    reward = next(
        i for i, record in enumerate(records) if record.get("phase") == "REWARD"
    )
    assert not any(record.get("status") == "submitted" for record in records[reward:])


@pytest.mark.parametrize(
    ("analysis_ms", "capture_ms"), [(20, 45), (460, 140)], ids=["light", "slow"]
)
def test_cast_timing_and_confirmed_second_cycle(
    hardware: tuple[Mock, Mock],
    analysis_ms: int,
    capture_ms: int,
) -> None:
    mouse, capture = hardware
    phases = (
        FishingPhase.IDLE,
        FishingPhase.CHARGING,
        FishingPhase.REELING,
        FishingPhase.REWARD,
        FishingPhase.UNKNOWN,
    )
    phase = FishingPhase.IDLE
    ready_at = 0
    down: list[int] = []
    up: list[int] = []
    records: list[dict[str, object]] = []

    def grab(_region: object) -> object:
        current = (
            FishingPhase.IDLE
            if phase is FishingPhase.UNKNOWN and (perf_counter_ns() >= ready_at)
            else phase
        )
        if current is FishingPhase.CHARGING:
            sleep(capture_ms / 1000)
        return np.full((32, 32, 4), phases.index(current), dtype=np.uint8)

    def scan(frame: Frame) -> FishingObservation:
        captured_phase = phases[int(frame.image[0, 0, 0])]
        if captured_phase is FishingPhase.CHARGING:
            done_at = perf_counter_ns() + analysis_ms * 1_000_000
            while perf_counter_ns() < done_at:
                pass
        return FishingObservation(captured_phase, "controlled", ())

    def send(packets: tuple[str, ...], _point: object) -> Delivery:
        nonlocal phase
        if packets == ("move",):
            sleep(0.12)
        elif packets == ("left_down",):
            down.append(perf_counter_ns())
            phase = FishingPhase.CHARGING
        elif packets == ("left_up",):
            up.append(perf_counter_ns())
            phase = FishingPhase.REELING
        else:
            phase = FishingPhase.REWARD
        return Delivery(len(packets))

    def publish(record: dict[str, object]) -> None:
        nonlocal phase, ready_at
        records.append(record)
        if record.get("reason") == "reward_confirmed" and record.get("completed") == 1:
            ready_at = perf_counter_ns() + 320_000_000
            phase = FishingPhase.UNKNOWN

    capture.grab.side_effect = grab
    mouse.send.side_effect = send
    mouse.pressed_buttons.side_effect = lambda: ("left",) if len(down) > len(up) else ()
    detector = Mock()
    detector.scan.side_effect = scan
    settings = ForegroundFishingSettings(
        execution_mode="foreground",
        bite_timeout_ms=3000,
        cast_hold_ms=1350,
        post_reward_delay_ms=100,
    )
    result = run_foreground(
        mouse,
        capture,
        detector,
        settings,
        (10, 10),
        publish,
        cycles=2,
        timeout=12,
        cancelled=lambda: False,
    )
    assert result == 0, records[-4:]
    assert len(down) == len(up) == 2
    durations = [
        (release - press) / 1e6 for press, release in zip(down, up, strict=True)
    ]
    transitions = [
        (record["previous_state"], record["state"], record["phase"])
        for record in records
        if record.get("event") == "tick" and record["previous_state"] != record["state"]
    ]
    print(
        json.dumps(
            {
                "analysis_ms": analysis_ms,
                "capture_ms": capture_ms,
                "cast_ms": durations,
                "transitions": transitions,
            }
        ),
        flush=True,
    )
    assert all(1300 <= duration <= 1400 for duration in durations)
    restart = next(
        i
        for i, (previous, state, _) in enumerate(transitions)
        if (previous, state) == ("REWARD", "COOLDOWN")
    )
    assert transitions[restart + 1 : restart + 3] == [
        ("COOLDOWN", "READY", "IDLE"),
        ("READY", "CHARGING", "IDLE"),
    ]
    assert down[1] >= ready_at
    assert records[-1]["completed"] == 2 and records[-1]["pending_release"] == ()
    assert records[-1]["pressed_buttons"] == ()


@pytest.mark.parametrize("virtual", [True, False], ids=["clock", "wall"])
def test_reeling_cadence_with_slow_visual_processing(
    hardware: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
    virtual: bool,
) -> None:
    mouse, capture = hardware
    scene = FishingPhase.IDLE
    clicks: list[int] = []
    first_reeling_capture: int | None = None
    reward_ready: int | None = None
    records: list[dict[str, object]] = []
    now_ns = perf_counter_ns
    virtual_ns = 0
    analysis_ns = 105_000_000

    def virtual_time() -> int:
        nonlocal virtual_ns
        virtual_ns += 10_000
        return virtual_ns

    def virtual_sleep(seconds: float) -> None:
        nonlocal virtual_ns
        virtual_ns += round(seconds * 1e9)

    def submit(scan: Callable[[Frame], FishingObservation], frame: Frame) -> Mock:
        ready_at = now_ns() + analysis_ns
        return Mock(done=lambda: now_ns() >= ready_at, result=lambda: scan(frame))

    if virtual:
        now_ns = virtual_time
        worker = Mock()
        worker.submit.side_effect = submit
        monkeypatch.setattr(
            fishing_foreground, "ThreadPoolExecutor", Mock(return_value=worker)
        )
        monkeypatch.setattr(
            fishing_foreground, "MonotonicClock", lambda: Mock(now_ns=now_ns)
        )
        monkeypatch.setattr(fishing_foreground, "perf_counter_ns", now_ns)
        monkeypatch.setattr(fishing_foreground, "monotonic", lambda: now_ns() / 1e9)
        monkeypatch.setattr(fishing_foreground, "sleep", virtual_sleep)

    def send(packets: tuple[str, ...], _point: object) -> Delivery:
        nonlocal scene
        if packets == ("left_up",):
            scene = FishingPhase.REELING
        if packets == ("left_down", "left_up"):
            clicks.append(now_ns())
        return Delivery(len(packets))

    def scan(frame: Frame) -> FishingObservation:
        nonlocal first_reeling_capture, reward_ready
        phase = scene
        if phase is FishingPhase.REELING:
            if first_reeling_capture is None:
                first_reeling_capture = frame.timestamp_ns
            if not virtual:
                sleep(analysis_ns / 1e9)
            if clicks and now_ns() - clicks[0] >= 2_000_000_000:
                phase = FishingPhase.REWARD
                reward_ready = now_ns()
        return FishingObservation(phase, "controlled", ())

    mouse.send.side_effect = send
    detector = Mock()
    detector.scan.side_effect = scan
    assert (
        run_foreground(
            mouse,
            capture,
            detector,
            ForegroundFishingSettings(
                execution_mode="foreground", bite_timeout_ms=2000, cast_hold_ms=20
            ),
            (10, 10),
            records.append,
            cycles=1,
            timeout=6,
            cancelled=lambda: False,
        )
        == 0
    )
    assert first_reeling_capture is not None and reward_ready is not None
    intervals = [
        (end - start) / 1e6 for start, end in zip(clicks, clicks[1:], strict=False)
    ]
    cps = 1000 * len(intervals) / sum(intervals)
    print(
        json.dumps(
            {
                "clock": "controlled" if virtual else "wall",
                "clicks": len(clicks),
                "cps": cps,
                "interval_ms": {
                    "min": min(intervals),
                    "median": median(intervals),
                    "max": max(intervals),
                },
                "first_click_ms": (clicks[0] - first_reeling_capture) / 1e6,
                "last_click_before_reward_ms": (reward_ready - clicks[-1]) / 1e6,
            }
        )
    )
    if virtual:
        assert cps == pytest.approx(12, abs=0.03)
    else:
        assert cps >= 10
    assert min(intervals) >= 1000 / 12
    assert clicks[-1] <= reward_ready
    assert records[-1]["reason"] == "cycle_limit"


@pytest.mark.parametrize("expire_in_validation", [False, True])
def test_stale_reeling_pauses_and_resumes_without_backfill(
    hardware: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
    expire_in_validation: bool,
) -> None:
    age_limit = 180_000_000
    monkeypatch.setattr(fishing_foreground, "MAX_REELING_FRAME_AGE_NS", age_limit)
    mouse, capture = hardware
    reeling = False
    scans = 0
    first_capture = resumed_at = 0
    clicks: list[int] = []
    expired = False

    def validate(_point: object) -> None:
        nonlocal expired
        if expire_in_validation and first_capture and not expired:
            expired = True
            sleep(age_limit / 1e9)

    def send(packets: tuple[str, ...], _point: object) -> Delivery:
        nonlocal reeling
        if packets == ("left_up",):
            reeling = True
        if packets == ("left_down", "left_up"):
            clicks.append(perf_counter_ns())
        return Delivery(len(packets))

    def scan(frame: Frame) -> FishingObservation:
        nonlocal scans, first_capture, resumed_at
        if not reeling:
            return FishingObservation(FishingPhase.IDLE, "controlled", ())
        scans += 1
        if scans == 1:
            first_capture = frame.timestamp_ns
        elif scans == 2:
            sleep(0.42)
        elif scans == 3:
            resumed_at = perf_counter_ns()
        elif clicks and clicks[-1] >= resumed_at:
            return FishingObservation(FishingPhase.REWARD, "controlled", ())
        return FishingObservation(FishingPhase.REELING, "controlled", ())

    mouse.validate.side_effect = validate
    mouse.send.side_effect = send
    detector = Mock()
    detector.scan.side_effect = scan
    assert (
        run_foreground(
            mouse,
            capture,
            detector,
            ForegroundFishingSettings(
                execution_mode="foreground", bite_timeout_ms=2000, cast_hold_ms=20
            ),
            (10, 10),
            Mock(),
            cycles=1,
            timeout=5,
            cancelled=lambda: False,
        )
        == 0
    )
    expires_at = first_capture + age_limit
    if expire_in_validation:
        assert expired and clicks[0] >= resumed_at
    else:
        assert clicks[0] < expires_at < resumed_at <= clicks[-1]
    assert not any(expires_at <= click < resumed_at for click in clicks)
    assert all(
        b - a >= 1_000_000_000 / 12 for a, b in zip(clicks, clicks[1:], strict=False)
    )


@pytest.mark.parametrize(("reason", "code"), [("cancelled", 130), ("focus_lost", 1)])
def test_reeling_stops_before_inflight_perception_returns(
    hardware: tuple[Mock, Mock],
    reason: str,
    code: int,
) -> None:
    mouse, capture = hardware
    cancelled, summary = Event(), Event()
    reeling = False
    clicks: list[int] = []
    stop_at = 0
    records: list[dict[str, object]] = []

    def send(packets: tuple[str, ...], _point: object) -> Delivery:
        nonlocal reeling
        if packets == ("left_up",):
            reeling = True
        if packets == ("left_down", "left_up"):
            clicks.append(perf_counter_ns())
        return Delivery(len(packets))

    def scan(_frame: Frame) -> FishingObservation:
        nonlocal stop_at
        if clicks:
            stop_at = perf_counter_ns()
            if reason == "cancelled":
                cancelled.set()
            else:
                mouse.foreground_error.return_value = reason
            assert summary.wait(1.0), "A parada dependeu da conclusão do detector"
        phase = FishingPhase.REELING if reeling else FishingPhase.IDLE
        return FishingObservation(phase, "controlled", ())

    def publish(record: dict[str, object]) -> None:
        records.append(record)
        if record["event"] == "summary":
            summary.set()

    mouse.send.side_effect = send
    detector = Mock()
    detector.scan.side_effect = scan
    assert (
        run_foreground(
            mouse,
            capture,
            detector,
            ForegroundFishingSettings(
                execution_mode="foreground", bite_timeout_ms=2000, cast_hold_ms=20
            ),
            (10, 10),
            publish,
            cycles=1,
            timeout=5,
            cancelled=cancelled.is_set,
        )
        == code
    )
    assert len(clicks) == 1 and clicks[0] < stop_at
    assert records[-1]["reason"] == reason
    assert records[-1]["pending_release"] == ()


@pytest.mark.parametrize("closed", [False, True])
def test_defers_release_when_target_loses_focus_or_closes(
    hardware: tuple[Mock, Mock], closed: bool
) -> None:
    mouse, capture = hardware
    reason = "identity_changed" if closed else "focus_lost"
    records: list[dict[str, object]] = []

    def send(packets: tuple[str, ...], _point: object) -> Delivery:
        assert mouse.foreground_error() is None
        if packets == ("left_down",):
            mouse.foreground_error.return_value = reason
        return Delivery(len(packets))

    def publish(record: dict[str, object]) -> None:
        records.append(record)
        if record["event"] == "release_pending" and not closed:
            mouse.foreground_error.return_value = None

    mouse.send.side_effect = send
    mouse.validate.side_effect = lambda _point: mouse.foreground_error()
    detector = Mock()
    detector.scan.return_value = FishingObservation(FishingPhase.IDLE, "ready", ())
    result = run_foreground(
        mouse,
        capture,
        detector,
        ForegroundFishingSettings(execution_mode="foreground", bite_timeout_ms=500),
        (10, 10),
        publish,
        cycles=1,
        timeout=1,
        cancelled=lambda: False,
    )
    assert result == 1
    assert records[-1]["reason"] == reason
    assert records[-1]["pending_release"] == (("left_up",) if closed else ())
    assert any(record["event"] == "release_target_lost" for record in records) == closed
    sent = [call.args[0] for call in mouse.send.call_args_list]
    assert sent == [("move",), ("left_down",)] + ([] if closed else [("left_up",)])


def test_close_request_cancels_before_destroying_target(
    hardware: tuple[Mock, Mock], tmp_path: Path
) -> None:
    mouse, capture = hardware
    close_request = tmp_path / "close-request"

    def send(packets: tuple[str, ...], _point: object) -> Delivery:
        if packets == ("left_down",):
            close_request.touch()
        return Delivery(len(packets))

    mouse.send.side_effect = send
    records: list[dict[str, object]] = []
    detector = Mock()
    detector.scan.return_value = FishingObservation(FishingPhase.IDLE, "ready", ())
    result = run_foreground(
        mouse,
        capture,
        detector,
        ForegroundFishingSettings(execution_mode="foreground", bite_timeout_ms=500),
        (10, 10),
        records.append,
        cycles=1,
        timeout=1,
        cancelled=lambda: False,
        close_requested=close_request.is_file,
    )
    assert result == 130
    assert records[-1]["reason"] == "target_close_requested"
    assert records[-1]["pending_release"] == ()
    mouse.send.assert_called_with(("left_up",), None)


@contextmanager
def target(
    directory: Path, desktop: str, *, startup_timeout: float = 15
) -> Iterator[tuple[int, int, Path, subprocess.Popen[bytes]]]:
    with subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import runpy; runpy.run_path('tests/fishing_external_target.py',"
            " run_name='__main__')",
            str(directory),
            desktop,
        ],
        cwd=ROOT,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ) as child:
        try:
            ready = directory / "window.json"
            deadline = monotonic() + startup_timeout
            while (
                not ready.is_file() and child.poll() is None and monotonic() < deadline
            ):
                sleep(0.025)
            assert ready.is_file(), f"Janela de teste indisponível: {child.poll()}"
            hwnd, pid = json.loads(ready.read_text(encoding="utf-8"))
            executable = Path(psutil.Process().exe())
            assert pid != os.getpid()
            yield hwnd, pid, executable, child
        finally:
            if child.poll() is None:
                (directory / "command").write_text("quit", encoding="utf-8")
                try:
                    child.wait(5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(5)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows HWND")
def test_external_identity_with_independent_hidden_window(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with target(tmp_path, "hidden", startup_timeout=45) as (hwnd, pid, exe, child):
        with pytest.raises(ValueError, match="PID"):
            Win32Mouse(hwnd)
        with pytest.raises(ValueError, match="PID"):
            Win32Mouse(hwnd, external=(os.getpid(), exe))
        with pytest.raises(ValueError, match="Executável"):
            Win32Mouse(
                hwnd, external=(pid, Path(os.environ["SystemRoot"]) / "explorer.exe")
            )
        with pytest.raises(ValueError, match="HWND"):
            Win32Mouse(0, external=(pid, exe))
        mouse = Win32Mouse(hwnd, external=(pid, exe))
        assert mouse.pressed_buttons() == (), "Solte os botões antes do teste de foco"
        assert mouse.validate(None) == "focus_lost"
        assert mouse.send(("left_down", "left_up"), None) == Delivery(0, "focus_lost")
        with pytest.raises(ValueError, match="Receptor"):
            mouse.observe(hwnd, Mock())
        assert (
            fishing_foreground.main(
                [
                    "--hwnd",
                    str(hwnd),
                    "--pid",
                    str(pid),
                    "--exe",
                    str(exe),
                    "--authorized",
                    "--point",
                    "10",
                    "10",
                    "--focus-wait",
                    "1",
                    "--config",
                    str(NATIVE_CONFIG),
                    "--patterns",
                    str(ROOT / "examples/fishing_patterns.json"),
                ]
            )
            == 1
        )
        records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert [record["event"] for record in records[:2]] == [
            "session",
            "awaiting_focus",
        ]
        assert records[-1]["event"] == "summary"
        assert records[-1]["reason"] == "focus_lost"
        assert records[-1]["pending_release"] == []
        assert sum(record.get("packets", 0) for record in records) == 0
        (tmp_path / "command").write_text("quit", encoding="utf-8")
        assert child.wait(5) == 0
        assert mouse.pressed_buttons() == (), (
            "Solte os botões antes do teste de identidade"
        )
        assert mouse.validate(None) == "identity_changed"
        assert mouse.send(("left_down",), None) == Delivery(0, "identity_changed")
        assert (tmp_path / "events.jsonl").read_text(encoding="utf-8") == ""


def measure_scheduling_acceptance(
    mouse: Mock, reason: str, blur: Callable[[], None]
) -> dict[str, object]:
    detector = AdaptiveFishingPerception.load(ROOT / "examples/fishing_patterns.json")
    scene = "ready"
    clicks: list[int] = []
    records: list[dict[str, object]] = []
    analysis_ms: list[float] = []
    triggered = processed = detected = 0
    visual_stop = {"reward": "reward_confirmed", "escape": "minigame_escaped"}
    frames = {
        name: np.dstack([image, np.zeros(image.shape[:2], dtype=np.uint8)])
        for name, image in scene_images().items()
    }
    capture = Mock()
    capture.grab.side_effect = lambda _region: frames[scene]
    perception = Mock()

    def scan(frame: Frame) -> FishingObservation:
        nonlocal detected
        start = perf_counter_ns()
        observation = detector.scan(frame)
        if observation.phase is FishingPhase.REELING:
            # Usa o piso medido na FISH-027 quando a fixture processa mais rápido.
            remaining = 0.18 - (perf_counter_ns() - start) / 1e9
            if remaining > 0:
                sleep(remaining)
            analysis_ms.append((perf_counter_ns() - start) / 1e6)
        if not detected and observation.phase in (
            FishingPhase.REWARD,
            FishingPhase.RECOVERY,
        ):
            detected = perf_counter_ns()
        return observation

    def publish(record: dict[str, object]) -> None:
        nonlocal scene, triggered, processed
        records.append(record)
        if record.get("status") == "submitted":
            action = record["action"]
            if action == "left_down":
                scene = "blank"
            elif action == "left_up" and not triggered:
                scene = "reeling"
            elif action == "left_click":
                clicks.append(cast(int, record["time_ns"]))
                dwell = 2.5 if reason == "reward" else 0.8
                if not triggered and clicks[-1] - clicks[0] >= dwell * 1e9:
                    triggered = perf_counter_ns()
                    if reason in visual_stop:
                        scene = reason
                    elif reason == "focus_lost":
                        blur()
        if not processed and triggered:
            if reason in visual_stop and record.get("reason") == visual_stop[reason]:
                processed = cast(int, record["timestamp_ns"])
            elif (
                record.get("status") == "stop_requested"
                and record.get("reason") == reason
            ):
                processed = cast(int, record["time_ns"])

    def cancelled() -> bool:
        return (reason == "cancelled" and triggered > 0) or (
            reason == "escape"
            and processed > 0
            and perf_counter_ns() - processed >= 250_000_000
        )

    perception.scan.side_effect = scan
    settings = ForegroundFishingSettings(
        execution_mode="foreground", bite_timeout_ms=6000, cast_hold_ms=160
    )
    assert settings.reeling_clicks_per_second == 12
    status = run_foreground(
        mouse,
        capture,
        perception,
        settings,
        (100, 120),
        publish,
        cycles=1,
        timeout=15,
        cancelled=cancelled,
    )
    assert (
        status
        == {"reward": 0, "escape": 130, "cancelled": 130, "focus_lost": 1}[reason]
    ), records[-1]
    assert 0 < triggered <= processed and len(clicks) >= 2
    assert records[-1]["pending_release"] == () and mouse.pressed_buttons() == ()
    intervals = [
        (right - left) / 1e6 for left, right in zip(clicks, clicks[1:], strict=False)
    ]
    report = {
        "reason": reason,
        "cps": (len(clicks) - 1) * 1000 / sum(intervals),
        "clicks": len(clicks),
        "min_interval_ms": min(intervals),
        "median_interval_ms": median(intervals),
        "max_interval_ms": max(intervals),
        "median_reeling_analysis_ms": median(analysis_ms),
        "stop_latency_ms": (processed - triggered) / 1e6,
        "detected_to_processed_ms": (processed - detected) / 1e6 if detected else None,
        "clicks_submitted_before_detection": sum(
            triggered <= click < (detected or processed) for click in clicks
        ),
        "clicks_between_detection_and_processing": sum(
            detected <= click < processed for click in clicks
        )
        if detected
        else 0,
        "clicks_after_stop": sum(click >= processed for click in clicks),
        "pressed_buttons": mouse.pressed_buttons(),
        "pending_release": records[-1]["pending_release"],
    }
    assert report["clicks_after_stop"] == 0
    assert min(intervals) >= 1000 / 12
    return report


@pytest.mark.parametrize("reason", ["reward", "escape", "cancelled", "focus_lost"])
@pytest.mark.skipif(
    os.environ.get("AUTOFARM_TEST_SCHEDULING_LOAD") != "1",
    reason="wall-clock performance measurement opt-in",
)
def test_scheduling_acceptance_with_reference_detector(
    hardware: tuple[Mock, Mock], reason: str
) -> None:
    mouse, _ = hardware
    mouse.client_box.return_value = (50, 80, 960, 540)
    mouse.cursor_pos.return_value = (150, 200)
    pressed = False

    def send(packets: tuple[str, ...], _point: object) -> Delivery:
        nonlocal pressed
        for packet in packets:
            if packet == "left_down":
                pressed = True
            elif packet == "left_up":
                pressed = False
        return Delivery(len(packets))

    mouse.send.side_effect = send
    mouse.pressed_buttons.side_effect = lambda: ("left",) if pressed else ()

    def blur() -> None:
        mouse.foreground_error.return_value = "focus_lost"
        mouse.is_foreground.return_value = False

    report = measure_scheduling_acceptance(mouse, reason, blur)
    print(json.dumps(report), flush=True)
    if reason == "reward":
        assert 10 <= cast(float, report["cps"]) <= 12


@pytest.mark.desktop
@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("AUTOFARM_TEST_SCHEDULING_NATIVE") != "1",
    reason="explicit opt-in for the conventional desktop",
)
def test_scheduling_acceptance_with_native_window(tmp_path: Path) -> None:
    assert desktops() == {
        "station": "WinSta0",
        "thread": "Default",
        "input": "Default",
        "thread_receives_input": True,
    }
    assert not token()["elevated"]
    with target(tmp_path, "conventional") as (hwnd, pid, exe, _):
        native = Win32Mouse(hwnd, external=(pid, exe), tag_packets=True)
        print(
            "Selecione a barra de título AutoFarm FISH-010 e solte os botões.",
            flush=True,
        )
        until = monotonic() + 75
        while (
            not native.is_foreground() or native.pressed_buttons()
        ) and monotonic() < until:
            sleep(0.025)
        assert native.is_foreground() and not native.pressed_buttons(), (
            native.foreground_error()
        )

        def blur() -> None:
            (tmp_path / "command").write_text("blur", encoding="utf-8")

        reports = []
        for reason in ("reward", "escape", "cancelled", "focus_lost"):
            report = measure_scheduling_acceptance(
                Mock(wraps=native),
                reason,
                blur,
            )
            reports.append(report)
            print(json.dumps(report), flush=True)
        expected = sum(cast(int, report["clicks"]) + 1 for report in reports)
        received: list[tuple[str, str, int]] = []
        until = monotonic() + 2
        while monotonic() < until:
            received = [
                tuple(json.loads(line))
                for line in (tmp_path / "events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            if sum(kind == "left_up" for _, kind, _ in received) >= expected:
                break
            sleep(0.025)
        assert all(window == "target" for window, _, _ in received)
        assert [kind for _, kind, _ in received if kind != "move"] == [
            "left_down",
            "left_up",
        ] * expected
        assert 10 <= cast(float, reports[0]["cps"]) <= 12


@pytest.mark.desktop
@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("AUTOFARM_TEST_NATIVE") != "1",
    reason="controlled Win32 desktop opt-in",
)
def test_external_runtime_on_isolated_desktop(tmp_path: Path) -> None:
    run_on_test_desktop(
        lambda interrupt: exercise_external(
            tmp_path, str(desktops()["thread"]), interrupt
        )
    )


@pytest.mark.desktop
@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("AUTOFARM_TEST_EXTERNAL_DEFAULT") != "1",
    reason="explicit opt-in for the conventional desktop",
)
def test_external_runtime_on_conventional_desktop(tmp_path: Path) -> None:
    context = desktops()
    assert context == {
        "station": "WinSta0",
        "thread": "Default",
        "input": "Default",
        "thread_receives_input": True,
    }, context
    exercise_external(tmp_path, "conventional", Event())


def exercise_external(tmp_path: Path, desktop: str, interrupt: Event) -> None:
    conventional = desktop == "conventional"
    with target(tmp_path, desktop) as (hwnd, pid, exe, child):
        mouse = Win32Mouse(hwnd, external=(pid, exe), tag_packets=True)
        contexts = {
            "runtime": {"desktop": desktops(), "token": token()},
            "receiver": json.loads((tmp_path / "environment.json").read_text()),
        }
        print(json.dumps(contexts), flush=True)
        if conventional and not mouse.is_foreground():
            print(
                "Selecione a barra de título AutoFarm FISH-010 em até 30 s.", flush=True
            )
        deadline = monotonic() + (30 if conventional else 8)
        while not mouse.is_foreground() and monotonic() < deadline:
            sleep(0.025)
        assert mouse.is_foreground(), {
            "reason": mouse.foreground_error(),
            "receiver_events": (tmp_path / "events.jsonl").read_text().splitlines(),
        }
        detector = AdaptiveFishingPerception.load(
            ROOT / "examples/fishing_patterns.json"
        )
        records: list[dict[str, object]] = []
        settings = ForegroundFishingSettings(
            execution_mode="foreground",
            cast_hold_ms=300,
            bite_timeout_ms=6000,
            reeling_clicks_per_second=2,
        )
        command = tmp_path / "command"

        def publish(record: dict[str, object]) -> None:
            records.append(record)

        with MSS() as capture:
            result = run_foreground(
                mouse,
                capture,
                detector,
                settings,
                (200, 300),
                publish,
                cycles=1,
                timeout=12,
                cancelled=interrupt.is_set,
            )
            assert result == 0, json.dumps(records[-8:])
            assert records[-1]["completed"] == 1
            assert records[-1]["pressed_buttons"] == ()

            command.write_text("ready", encoding="utf-8")
            cancelled = False

            def cancel_on_press(record: dict[str, object]) -> None:
                nonlocal cancelled
                records.append(record)
                if record.get("action") == "left_down" and (
                    record.get("status") == "submitted"
                ):
                    cancelled = True

            result = run_foreground(
                mouse,
                capture,
                detector,
                settings,
                (200, 300),
                cancel_on_press,
                cycles=1,
                timeout=12,
                cancelled=lambda: cancelled or interrupt.is_set(),
            )
            assert result == 130, records[-8:]
            summary = records[-1]
            assert summary["reason"] == "cancelled"
            assert summary["pressed_buttons"] == ()
            assert summary["pending_release"] == ()

            def blur_on_press(record: dict[str, object]) -> None:
                records.append(record)
                if record["event"] == "release_pending":
                    command.write_text("ready", encoding="utf-8")
                if record.get("action") == "left_down" and (
                    record.get("status") == "submitted"
                ):
                    command.write_text("blur", encoding="utf-8")
                    until = monotonic() + 2
                    while mouse.is_foreground() and monotonic() < until:
                        sleep(0.025)
                    assert mouse.foreground_error() == "focus_lost"

            command.write_text("reset", encoding="utf-8")
            until = monotonic() + 2
            while command.exists() and monotonic() < until:
                sleep(0.025)
            assert not command.exists()
            result = run_foreground(
                mouse,
                capture,
                detector,
                settings,
                (200, 300),
                blur_on_press,
                cycles=1,
                timeout=12,
                cancelled=interrupt.is_set,
            )
            assert result == 1
            summary = records[-1]
            assert summary["reason"] == "focus_lost"
            assert summary["pending_release"] == ()
            assert summary["pressed_buttons"] == ()

            if conventional:
                close_request = tmp_path / "close-request"

                def request_close_on_press(record: dict[str, object]) -> None:
                    records.append(record)
                    if record.get("action") == "left_down" and (
                        record.get("status") == "submitted"
                    ):
                        command.write_text("close", encoding="utf-8")
                        until = monotonic() + 2
                        while not close_request.is_file() and monotonic() < until:
                            sleep(0.025)
                        assert close_request.is_file()

                command.write_text("reset", encoding="utf-8")
                until = monotonic() + 2
                while command.exists() and monotonic() < until:
                    sleep(0.025)
                assert not command.exists()
                result = run_foreground(
                    mouse,
                    capture,
                    detector,
                    settings,
                    (200, 300),
                    request_close_on_press,
                    cycles=1,
                    timeout=12,
                    cancelled=interrupt.is_set,
                    close_requested=close_request.is_file,
                )
                assert result == 130, records[-8:]
                summary = records[-1]
                assert summary["reason"] == "target_close_requested"
                assert summary["pending_release"] == ()
                assert summary["pressed_buttons"] == ()

        received = []
        deadline = monotonic() + 2
        expected_releases = 5 if conventional else 4
        while monotonic() < deadline:
            received = [
                json.loads(line)
                for line in (tmp_path / "events.jsonl").read_text().splitlines()
            ]
            if sum(kind == "left_up" for _, kind, _ in received) == expected_releases:
                break
            sleep(0.025)
        assert all(window == "target" for window, _, _ in received)
        assert [kind for _, kind, _ in received if kind != "move"] == [
            "left_down",
            "left_up",
        ] * expected_releases
        if conventional:
            command.write_text("quit", encoding="utf-8")
            assert child.wait(5) == 0
            assert mouse.foreground_error() == "identity_changed"

        print(
            json.dumps(
                {
                    "received": received,
                    "summaries": [
                        record for record in records if record["event"] == "summary"
                    ],
                }
            ),
            flush=True,
        )
