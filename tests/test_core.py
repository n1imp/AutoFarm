from itertools import permutations
from pathlib import Path
from time import perf_counter_ns

import pytest
from pydantic import ValidationError

from autofarm.actions import ActionScheduler, SafetyController, SimulatedActionExecutor
from autofarm.config import Config, Scenario, load_config
from autofarm.frames import FrameSource
from autofarm.models import ActionIntent, ActionKind, Observation, WorldState
from autofarm.runtime import MonotonicClock, RateLimiter, replay


@pytest.mark.parametrize(
    "bad_json",
    [
        '{"target_fps":"20"}',
        '{"target_fps":0}',
        '{"target_fps":NaN}',
        '{"extra":true}',
        '{"regions":[{"name":"a","x":0.7,"y":0,"width":0.4,"height":1}]}',
        '{"regions":[{"name":"a","x":0,"y":0,"width":1,"height":0}]}',
        '{"regions":[{"name":"a","x":0,"y":0,"width":1,"height":1},'
        '{"name":"a","x":0,"y":0,"width":1,"height":1}]}',
    ],
)
def test_invalid_config_is_rejected_on_load(tmp_path: Path, bad_json: str) -> None:
    path = tmp_path / "config.json"
    path.write_text(bad_json, encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


def test_scenario_rejects_duplicate_steps_and_non_symbolic_action_targets() -> None:
    with pytest.raises(ValidationError):
        Scenario.model_validate_json('{"steps":[{"frame":1},{"frame":1}]}')
    with pytest.raises(ValidationError):
        ActionIntent(kind=ActionKind.MOVE, target="east & echo payload")


def test_scheduler_resolves_conflicts_in_any_input_order() -> None:
    east = ActionIntent(kind=ActionKind.MOVE, target="east", priority=3)
    west = ActionIntent(kind=ActionKind.MOVE, target="west", priority=3)
    slow = ActionIntent(kind=ActionKind.MOVE, target="a", priority=2)
    attack = ActionIntent(kind=ActionKind.ATTACK, target="dummy", priority=3)
    equip = ActionIntent(kind=ActionKind.SWITCH_WEAPON, target="slot-1", priority=4)
    scheduler = ActionScheduler()
    for ordering in permutations((east, west, slow, attack, equip)):
        assert scheduler.resolve(ordering) == (east, equip)
    assert scheduler.resolve((attack, east, east)) == (east, attack)


def test_emergency_stop_latches_and_discards_pending_simulated_actions() -> None:
    safety = SafetyController()
    executor = SimulatedActionExecutor(safety)
    move = ActionIntent(kind=ActionKind.MOVE, target="east")
    assert executor.execute((move,)) == (move,)
    assert safety.stop("operator") == "operator"
    assert safety.stop("later") == "operator"
    assert executor.execute((move,)) == ()


def test_world_state_rejects_stale_observations_without_changing_snapshot() -> None:
    state = WorldState()
    latest = Observation(1, 200, 2, 2, ())
    state.update(
        latest, (ActionIntent(kind=ActionKind.SWITCH_WEAPON, target="slot-3"),)
    )
    for stale in (Observation(1, 300, 2, 2, ()), Observation(2, 100, 2, 2, ())):
        with pytest.raises(ValueError):
            state.update(stale, ())
    assert state.observation == latest and state.active_weapon == "slot-3"


class FakeClock:
    def __init__(self) -> None:
        self.now = 0
        self.sleeps: list[int] = []

    def now_ns(self) -> int:
        return self.now

    def sleep_ns(self, duration_ns: int) -> None:
        self.sleeps.append(duration_ns)
        self.now += duration_ns


def test_runtime_uses_high_resolution_monotonic_clock() -> None:
    clock = MonotonicClock()
    before = perf_counter_ns()
    now = clock.now_ns()
    assert before <= now <= perf_counter_ns()


def test_cpu_sampler_uses_a_window_to_avoid_short_interval_spikes() -> None:
    from autofarm.runtime import CpuSampler

    cpu = CpuSampler(0, 0)
    assert cpu.sample(500_000, 15_625_000) is None
    assert cpu.sample(250_000_000, 25_000_000) == 10.0
    assert cpu.sample(251_000_000, 40_625_000) == 10.0
    assert cpu.sample(520_000_000, 79_000_000) == 20.0


def test_rate_limiter_skips_missed_ticks_without_releasing_a_burst() -> None:
    clock = FakeClock()
    limiter = RateLimiter(10, clock)
    limiter.wait()
    clock.now = 30_000_000
    limiter.wait()
    clock.now = 450_000_000
    limiter.wait()
    limiter.wait()
    assert clock.sleeps == [70_000_000, 50_000_000, 100_000_000]


class BrokenSource(FrameSource):
    def read(self) -> None:
        raise OSError("simulated capture failure")

    def close(self) -> None:
        pass


def test_capture_error_triggers_emergency_stop() -> None:
    safety = SafetyController()
    with pytest.raises(OSError, match="capture failure"):
        replay(
            BrokenSource(),
            Config(),
            safety,
            lambda tick: pytest.fail(str(tick)),
            paced=False,
        )
    assert safety.reason == "runtime_error"
