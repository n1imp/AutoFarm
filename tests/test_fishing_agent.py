import hashlib
import json
from pathlib import Path

import cv2
import pytest
from pydantic import ValidationError

from autofarm.actions import SafetyController
from autofarm.fishing import FishingPerception
from autofarm.fishing_agent import (
    AgentState,
    Calibration,
    FishingController,
    FishingSettings,
    StochasticFishingController,
    WindowGeometry,
)
from autofarm.fishing_simulation import make_simulation
from autofarm.frames import Frame
from autofarm.models import FishingObservation, FishingPhase

NS = 1_000_000
WINDOW = WindowGeometry(
    left=-100, top=30, width=640, height=360, frame_width=1280, frame_height=720
)
POINT = Calibration(window=WINDOW, x=340, y=180)


class FakeClock:
    now = 0

    def now_ns(self) -> int:
        return self.now

    def sleep_ns(self, duration_ns: int) -> None:
        self.now += duration_ns


def signal(phase: FishingPhase, *, bite: bool = False) -> FishingObservation:
    return FishingObservation(phase, "visual_cue", (), bite=bite)


def test_settings_and_calibration_round_trip(tmp_path: Path) -> None:
    settings = FishingSettings.model_validate_json('{"bite_timeout_ms":8000}')
    assert settings.cast_hold_ms == 1000 and settings.execution_mode == "simulation"
    for data in (
        "{}",
        '{"bite_timeout_ms":0}',
        '{"bite_timeout_ms":"100"}',
        '{"bite_timeout_ms":100,"execution_mode":"live"}',
        '{"bite_timeout_ms":100,"reeling_clicks_per_second":0}',
        '{"bite_timeout_ms":100,"reeling_duration_ms":-1}',
        '{"bite_timeout_ms":100,"cast_hold_ms":false}',
    ):
        with pytest.raises(ValidationError):
            FishingSettings.model_validate_json(data)
    path = tmp_path / "calibration.json"
    POINT.save(path)
    assert Calibration.load(path) == POINT
    replacement = Calibration(window=WINDOW, x=20, y=10)
    replacement.save(path)
    assert Calibration.load(path) == replacement
    with pytest.raises(ValidationError):
        Calibration(window=WINDOW, x=WINDOW.width, y=0)


@pytest.mark.parametrize("controller", [FishingController, StochasticFishingController])
def test_cast_wait_visual_reel_reward_and_restart(
    controller: type[FishingController],
) -> None:
    clock = FakeClock()
    settings = FishingSettings(bite_timeout_ms=4000, reeling_clicks_per_second=4)
    agent = controller(settings, POINT, clock, SafetyController())
    first = agent.step(WINDOW)
    assert first.state is AgentState.CHARGING and first.cycle == 1 and first.active
    assert [action.kind for action in first.actions] == ["position", "left_down"]
    assert first.actions[0].point == (240, 210)
    clock.now = 1000 * NS - 1
    assert agent.step(WINDOW).actions == ()
    clock.now += 1
    cast = agent.step(WINDOW)
    assert cast.state is AgentState.CASTING and cast.timestamp_ns == 1000 * NS
    assert [action.kind for action in cast.actions] == ["left_up"]
    assert agent.step(WINDOW).state is AgentState.WAITING_FOR_BITE
    clock.now += 1500 * NS
    ambiguous = signal(FishingPhase.UNKNOWN, bite=True)
    assert agent.step(WINDOW, ambiguous).state is AgentState.WAITING_FOR_BITE
    reel = agent.step(WINDOW, signal(FishingPhase.REELING))
    assert reel.state is AgentState.REELING and reel.actions[0].kind == "left_click"
    clock.now = reel.timestamp_ns + 250 * NS - 1
    assert agent.step(WINDOW).actions == ()
    clock.now += 1
    assert [action.kind for action in agent.step(WINDOW).actions] == ["left_click"]
    # A skipped interval emits at most one click, with no backfill.
    clock.now += 800 * NS
    assert [action.kind for action in agent.step(WINDOW).actions] == ["left_click"]
    assert agent.step(WINDOW).actions == ()
    reward = agent.step(WINDOW, signal(FishingPhase.REWARD))
    assert reward.state is AgentState.REWARD and reward.completed == 1
    assert not reward.active and reward.actions == ()
    assert agent.step(WINDOW).state is AgentState.COOLDOWN
    clock.now = reward.timestamp_ns + 500 * NS - 1
    assert agent.step(WINDOW).state is AgentState.COOLDOWN
    clock.now += 1
    assert agent.step(WINDOW, signal(FishingPhase.REWARD)).state is AgentState.COOLDOWN
    assert agent.step(WINDOW).state is AgentState.READY
    second = agent.step(WINDOW)
    assert second.actions == first.actions and second.cycle == 2


def test_foreground_restart_requires_two_consecutive_idle_frames() -> None:
    clock = FakeClock()
    settings = FishingSettings(bite_timeout_ms=4000, cast_hold_ms=1350)
    agent = FishingController(
        settings, POINT, clock, SafetyController(), require_visual_cues=True
    )
    idle, unknown = signal(FishingPhase.IDLE), signal(FishingPhase.UNKNOWN)
    reward = signal(FishingPhase.REWARD)
    assert agent.step(WINDOW, idle).state is AgentState.CHARGING
    clock.now += settings.cast_hold_ms * NS
    assert agent.step(WINDOW, unknown).state is AgentState.CASTING
    assert agent.step(WINDOW, signal(FishingPhase.REELING)).state is AgentState.REELING
    assert agent.step(WINDOW, reward).state is AgentState.REWARD
    assert agent.step(WINDOW, reward).state is AgentState.COOLDOWN
    clock.now += settings.post_reward_delay_ms * NS
    assert agent.step(WINDOW, reward).state is AgentState.COOLDOWN
    assert agent.step(WINDOW, unknown).state is AgentState.COOLDOWN
    first_idle = agent.step(WINDOW, idle)
    assert first_idle.state is AgentState.READY and first_idle.actions == ()
    interrupted = agent.step(WINDOW, unknown)
    assert interrupted.state is AgentState.COOLDOWN and interrupted.actions == ()
    ready = agent.step(WINDOW, idle)
    assert ready.state is AgentState.READY and ready.actions == ()
    charge = agent.step(WINDOW, idle)
    assert charge.state is AgentState.CHARGING and charge.cycle == 2
    assert [action.kind for action in charge.actions] == ["position", "left_down"]


def test_visual_cues_gate_cast_and_clicks_and_confirm_escape() -> None:
    clock = FakeClock()
    settings = FishingSettings(bite_timeout_ms=2000, reeling_clicks_per_second=10)
    agent = FishingController(
        settings, POINT, clock, SafetyController(), require_visual_cues=True
    )
    unknown = signal(FishingPhase.UNKNOWN)
    assert agent.step(WINDOW, unknown).actions == ()
    assert agent.step(WINDOW, signal(FishingPhase.IDLE)).state is AgentState.CHARGING
    clock.now += 1000 * NS
    assert agent.step(WINDOW, unknown).actions[0].kind == "left_up"
    assert (
        agent.step(WINDOW, signal(FishingPhase.REELING)).actions[0].kind == "left_click"
    )
    clock.now += 200 * NS
    assert agent.step(WINDOW, unknown).actions == ()
    assert (
        agent.step(WINDOW, signal(FishingPhase.REELING)).actions[0].kind == "left_click"
    )
    escaped = agent.step(WINDOW, signal(FishingPhase.RECOVERY))
    assert (escaped.reason, escaped.failed, escaped.completed) == (
        "minigame_escaped",
        1,
        0,
    )
    assert escaped.actions == ()


def test_foreground_replay_of_late_visual_cast_and_bite() -> None:
    window = WindowGeometry(
        left=0, top=0, width=1920, height=1080, frame_width=1920, frame_height=1080
    )
    clock = FakeClock()
    agent = FishingController(
        FishingSettings(bite_timeout_ms=20_000),
        Calibration(window=window, x=1162, y=449),
        clock,
        SafetyController(),
        require_visual_cues=True,
    )
    start = agent.step(window, signal(FishingPhase.IDLE))
    assert [action.kind for action in start.actions] == ["position", "left_down"]
    release_ns = 1_204_405_000
    clock.now = release_ns
    release = agent.step(window, signal(FishingPhase.UNKNOWN))
    assert [action.kind for action in release.actions] == ["left_up"]
    clock.now = release_ns + 100 * NS
    unconfirmed = agent.step(window, signal(FishingPhase.UNKNOWN))
    clock.now = release_ns + 13_010 * NS
    cast = agent.step(window, signal(FishingPhase.CASTING))
    clock.now = release_ns + 20_010 * NS
    old_timeout = agent.step(window, signal(FishingPhase.UNKNOWN))
    clock.now = release_ns + 24_190 * NS
    bite = agent.step(window, signal(FishingPhase.REELING))

    assert (bite.state, old_timeout.reason, bite.failed) == (
        AgentState.REELING,
        None,
        0,
    )
    assert [action.kind for action in bite.actions] == ["left_click"]
    assert unconfirmed.state is AgentState.CASTING
    assert (cast.reason, cast.actions) == ("cast_confirmed", ())
    stopped = agent.stop("focus_lost")
    assert (stopped.reason, stopped.completed, stopped.actions) == ("focus_lost", 0, ())


@pytest.mark.parametrize("cast_at_ms", [None, 600])
def test_foreground_cast_and_bite_windows_are_bounded(cast_at_ms: int | None) -> None:
    clock = FakeClock()
    agent = FishingController(
        FishingSettings(bite_timeout_ms=1000),
        POINT,
        clock,
        SafetyController(),
        require_visual_cues=True,
    )
    agent.step(WINDOW, signal(FishingPhase.IDLE))
    clock.now = 1000 * NS
    agent.step(WINDOW, signal(FishingPhase.UNKNOWN))
    if cast_at_ms is not None:
        clock.now += cast_at_ms * NS
        agent.step(WINDOW, signal(FishingPhase.CASTING))
        clock.now += 900 * NS
        agent.step(WINDOW, signal(FishingPhase.CASTING))
    clock.now = (2000 + (cast_at_ms or 0)) * NS
    expired = agent.step(WINDOW, signal(FishingPhase.CASTING))
    assert (expired.state, expired.reason, expired.actions) == (
        AgentState.RECOVERY,
        "cast_confirmation_timeout" if cast_at_ms is None else "bite_timeout",
        (),
    )
    for _ in range(12):
        clock.now += 100 * NS
        late = agent.step(WINDOW, signal(FishingPhase.REELING))
        assert (late.state, late.failed, late.actions) == (AgentState.RECOVERY, 1, ())


def test_bite_and_reward_timeouts_require_recovery_and_pause_at_limit() -> None:
    clock = FakeClock()
    safety = SafetyController()
    settings = FishingSettings(
        bite_timeout_ms=200, reeling_duration_ms=400, max_consecutive_failures=2
    )
    agent = FishingController(settings, POINT, clock, safety)
    agent.step(WINDOW)
    clock.now = 1000 * NS
    agent.step(WINDOW)
    clock.now += 200 * NS
    timeout = agent.step(WINDOW)
    assert timeout.state is AgentState.RECOVERY and timeout.reason == "bite_timeout"
    assert not timeout.active and timeout.failed == 1
    assert agent.step(WINDOW, signal(FishingPhase.UNKNOWN)).state is AgentState.RECOVERY
    assert agent.step(WINDOW, recover=True).state is AgentState.READY
    agent.step(WINDOW)
    clock.now += 1000 * NS
    agent.step(WINDOW)
    bite = agent.step(WINDOW, signal(FishingPhase.WAITING_FOR_BITE, bite=True))
    assert bite.state is AgentState.REELING
    clock.now += 400 * NS
    paused = agent.step(WINDOW)
    assert paused.state is AgentState.PAUSED and paused.reason == "reward_timeout"
    assert not paused.active and paused.failed == 2 and paused.actions == ()
    assert safety.reason == "failure_limit"
    assert agent.step(WINDOW, recover=True).actions == ()


@pytest.mark.parametrize(
    "event", ["window", "resolution", "stop", "interrupt", "bad_clock"]
)
def test_invalidation_and_emergency_release_are_sticky(event: str) -> None:
    clock = FakeClock()
    safety = SafetyController()
    agent = FishingController(FishingSettings(bite_timeout_ms=50), POINT, clock, safety)
    clock.now = 100
    agent.step(WINDOW)
    if event in ("window", "resolution"):
        changes = {"left": 15} if event == "window" else {"frame_width": 640}
        stopped = agent.step(WINDOW.model_copy(update=changes))
        assert stopped.state is AgentState.UNCALIBRATED
    elif event == "interrupt":
        stopped = agent.stop("operator")
        assert stopped.state is AgentState.PAUSED
    else:
        if event == "stop":
            safety.stop("operator")
        else:
            clock.now = 0
        stopped = agent.step(WINDOW)
        assert stopped.state is AgentState.PAUSED
    assert [action.kind for action in stopped.actions] == ["left_up"]
    assert not stopped.active and agent.step(WINDOW).actions == ()


def test_same_geometry_scene_change_invalidates_calibration() -> None:
    clock = FakeClock()
    agent = FishingController(
        FishingSettings(bite_timeout_ms=50), POINT, clock, SafetyController()
    )
    assert agent.step(WINDOW).state is AgentState.CHARGING
    changed = agent.step(WINDOW, scene_changed=True)
    assert (
        changed.state is AgentState.UNCALIBRATED and changed.reason == "scene_changed"
    )
    assert changed.aborted == 1 and [action.kind for action in changed.actions] == [
        "left_up"
    ]
    retry = agent.step(WINDOW, signal(FishingPhase.IDLE), recover=True)
    assert retry.state is AgentState.UNCALIBRATED and retry.actions == ()


def test_thousand_cycles_are_deterministic_and_do_not_overlap() -> None:
    from autofarm.fishing_agent import AgentTick
    from autofarm.fishing_agent_cli import SimulationClock, simulate

    def check_run() -> str:
        clock = SimulationClock()
        agent = FishingController(
            FishingSettings(bite_timeout_ms=8000), POINT, clock, SafetyController()
        )
        digest = hashlib.sha256()
        active: int | None = None
        pressed_at: int | None = None
        clicks = 0

        def check(tick: AgentTick) -> None:
            nonlocal active, pressed_at, clicks
            for action in tick.actions:
                assert action.kind in ("position", "left_down", "left_up", "left_click")
                if action.kind == "position":
                    assert active is None and action.point == (240, 210)
                    active = tick.cycle
                elif action.kind == "left_down":
                    assert active == tick.cycle and pressed_at is None
                    pressed_at = tick.timestamp_ns
                elif action.kind == "left_up":
                    assert (
                        pressed_at is not None
                        and tick.timestamp_ns - pressed_at == 1000 * NS
                    )
                    pressed_at = None
                else:
                    assert active == tick.cycle and pressed_at is None
                    clicks += 1
            if tick.reason == "reward_confirmed":
                assert active == tick.cycle and clicks == 144
                active, clicks = None, 0
            digest.update(repr(tick).encode())

        simulate(agent, clock, WINDOW, 1000, check)
        assert (agent.cycle, agent.completed, agent.failed, agent.aborted) == (
            1000,
            1000,
            0,
            0,
        )
        assert (
            active is None and pressed_at is None and clicks == 0 and not agent.active
        )
        return digest.hexdigest()

    assert check_run() == check_run()


def test_stochastic_simulation_evidence_and_timing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from autofarm.fishing_agent_cli import main

    calibration = tmp_path / "point.json"
    POINT.save(calibration)
    config = tmp_path / "settings.json"
    config.write_text(
        '{"bite_timeout_ms":500,"reeling_duration_ms":300,"post_reward_delay_ms":6000}'
    )
    args = [
        "simulate",
        "--window",
        "-100",
        "30",
        "640",
        "360",
        "1280",
        "720",
        "--config",
        str(config),
        "--calibration",
        str(calibration),
        "--cycles",
        "50",
        "--simulation-profile",
        "stochastic",
        "--seed",
        "35",
    ]

    assert main(args) == 0
    output = capsys.readouterr().out
    assert main(args) == 0
    assert capsys.readouterr().out == output
    rows = [json.loads(line) for line in output.splitlines()]
    draws = [row for row in rows if row["event"] == "simulation_draw"]
    assert [row["cycle"] for row in draws] == list(range(1, 51))
    assert {row["perfect"] for row in draws} == {False, True}
    assert {row["interval_seconds"] for row in draws} == {1, 2, 3, 4, 5}
    assert {row["seed"] for row in draws} == {35}
    released = {
        row["cycle"]: row["timestamp_ns"]
        for row in rows
        if row.get("reason") == "cast_released"
    }
    bitten = {
        row["cycle"]: row["timestamp_ns"]
        for row in rows
        if row.get("reason") == "bite_confirmed"
    }
    started = {
        row["cycle"]: row["timestamp_ns"]
        for row in rows
        if row.get("reason") == "cycle_started"
    }
    completed = {
        row["cycle"]: row["timestamp_ns"]
        for row in rows
        if row.get("reason") == "reward_confirmed"
    }
    first_click: dict[int, int] = {}
    for row in rows:
        if any(action["kind"] == "left_click" for action in row.get("actions", ())):
            first_click.setdefault(row["cycle"], row["timestamp_ns"])
    assert started[1] == 0
    assert all(
        first_click[row["cycle"]] - bitten[row["cycle"]]
        == row["bite_delay_ms"] * NS
        == (100 if row["perfect"] else 200) * NS
        for row in draws
    )
    assert bitten == released
    assert all(
        released[row["cycle"]] - started[row["cycle"]]
        == (1000 if row["perfect"] else 950) * NS
        for row in draws
    )
    assert all(
        started[row["cycle"] + 1] - completed[row["cycle"]]
        == row["interval_seconds"] * 1000 * NS
        for row in draws[:-1]
    )
    assert rows[-1]["completed"] == 50
    assert rows[-1]["timestamp_ns"] == completed[50]


def test_stochastic_timeout_preempts_pending_click() -> None:
    clock = FakeClock()
    settings = FishingSettings(
        bite_timeout_ms=500, reeling_duration_ms=50, max_consecutive_failures=1
    )
    agent = StochasticFishingController(
        settings,
        None,
        clock,
        SafetyController(),
        manual=True,
        stochastic_enabled=True,
        custom_seed=0,
    )
    triggered = agent.step(WINDOW, signal(FishingPhase.REELING))
    assert triggered.reason == "bite_confirmed" and triggered.actions == ()
    assert agent.next_due_ns == 50 * NS
    clock.now = agent.next_due_ns
    timed_out = agent.step(WINDOW, signal(FishingPhase.REELING))
    assert timed_out.reason == "reward_timeout" and timed_out.actions == ()
    assert timed_out.state is AgentState.PAUSED
    assert timed_out.failed == timed_out.consecutive_failures == 1


def test_cli_reuses_visual_profile_in_offline_replay(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autofarm.fishing_agent_cli import main

    demo = tmp_path / "demo"
    make_simulation(demo)
    config = tmp_path / "settings.json"
    config.write_text('{"bite_timeout_ms":300,"cast_hold_ms":50}', encoding="utf-8")
    calibration = tmp_path / "point.json"
    window = ["0", "0", "640", "360", "640", "360"]
    assert (
        main(
            [
                "calibrate",
                str(calibration),
                "--window",
                *window,
                "--point",
                "320",
                "260",
            ]
        )
        == 0
    )
    capsys.readouterr()
    video = tmp_path / "hybrid.mp4"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter.fourcc(*"mp4v"), 20, (640, 360)
    )
    assert writer.isOpened()
    try:
        for index in (0, 0, 0, 9, 9, 12, 15):
            image = cv2.imread(str(demo / f"frame-{index:06d}.png"))
            assert image is not None
            writer.write(image)
    finally:
        writer.release()
    args = [
        "replay",
        str(video),
        "--profile",
        str(demo / "profile.json"),
        "--config",
        str(config),
        "--calibration",
        str(calibration),
        "--window",
        *window,
    ]
    assert main(args) == 0
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    transitions = {row.get("reason") for row in records}
    assert {
        "cycle_started",
        "cast_released",
        "bite_confirmed",
        "reward_confirmed",
    } <= transitions
    assert (
        records[-1]["completed"] == 1 and records[-1]["execution_mode"] == "simulation"
    )
    scan = FishingPerception.scan
    for error, code in (
        (KeyboardInterrupt(), 130),
        (OSError("offline frame error"), 1),
    ):

        def interrupted(
            detector: FishingPerception,
            frame: Frame,
            failure: BaseException = error,
        ) -> FishingObservation:
            if frame.index == 1:
                raise failure
            return scan(detector, frame)

        monkeypatch.setattr(FishingPerception, "scan", interrupted)
        assert main(args) == code
        terminal = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert terminal["event"] == "agent_summary" and terminal["state"] == "PAUSED"
        assert terminal["aborted"] == 1 and terminal["actions"] == [
            {"kind": "left_up", "point": None},
        ]
