from collections.abc import Callable
from dataclasses import dataclass, replace
from time import perf_counter_ns, process_time_ns, sleep
from typing import Protocol

import psutil

from autofarm.actions import ActionScheduler, SafetyController, SimulatedActionExecutor
from autofarm.config import Config, Scenario
from autofarm.frames import Frame, FrameSource, observe
from autofarm.models import ActionIntent, FishingObservation, Observation, WorldState


class Clock(Protocol):
    def now_ns(self) -> int: ...

    def sleep_ns(self, duration_ns: int) -> None: ...


class MonotonicClock:
    def now_ns(self) -> int:
        return perf_counter_ns()

    def sleep_ns(self, duration_ns: int) -> None:
        sleep(duration_ns / 1_000_000_000)


class RateLimiter:
    def __init__(self, fps: float, clock: Clock) -> None:
        self._period_ns = round(1_000_000_000 / fps)
        self._clock = clock
        self._deadline_ns: int | None = None

    def wait(self) -> None:
        now = self._clock.now_ns()
        deadline = now if self._deadline_ns is None else self._deadline_ns
        if now > deadline:
            skipped = (now - deadline + self._period_ns - 1) // self._period_ns
            deadline += skipped * self._period_ns
        if deadline > now:
            self._clock.sleep_ns(deadline - now)
        self._deadline_ns = max(deadline, self._clock.now_ns()) + self._period_ns


class CpuSampler:
    def __init__(self, wall_ns: int, cpu_ns: int) -> None:
        self._wall_ns = wall_ns
        self._cpu_ns = cpu_ns
        self._percent: float | None = None

    def sample(self, wall_ns: int, cpu_ns: int) -> float | None:
        elapsed_ns = wall_ns - self._wall_ns
        if elapsed_ns >= 250_000_000:
            self._percent = 100 * (cpu_ns - self._cpu_ns) / elapsed_ns
            self._wall_ns, self._cpu_ns = wall_ns, cpu_ns
        return self._percent


@dataclass(frozen=True, slots=True)
class TickTelemetry:
    observation: Observation
    actions: tuple[ActionIntent, ...]
    fps: float
    latency_ms: float
    cpu_percent: float | None
    rss_bytes: int


def replay(
    source: FrameSource,
    config: Config,
    safety: SafetyController,
    emit: Callable[[TickTelemetry], None],
    *,
    scenario: Scenario | None = None,
    paced: bool = True,
    max_frames: int | None = None,
    perceive_fishing: Callable[[Frame], FishingObservation] | None = None,
    diagnose_fishing: Callable[[Frame, FishingObservation], None] | None = None,
) -> WorldState:
    world = WorldState()
    clock = MonotonicClock()
    limiter = RateLimiter(config.target_fps, clock)
    scheduler = ActionScheduler()
    executor = SimulatedActionExecutor(safety)
    steps = {} if scenario is None else {step.frame: step for step in scenario.steps}
    try:
        if perceive_fishing is not None and scenario is not None:
            raise ValueError("O replay de pesca aceita apenas observações visuais")
        process = psutil.Process()
        last_wall = clock.now_ns()
        cpu = CpuSampler(last_wall, process_time_ns())
        count = 0
        while safety.reason is None and (max_frames is None or count < max_frames):
            if paced:
                limiter.wait()
            if safety.reason is not None:
                break
            started = clock.now_ns()
            frame = source.read()
            if frame is None:
                break
            observation = observe(frame, config.regions)
            if perceive_fishing is not None:
                observation = replace(observation, fishing=perceive_fishing(frame))
            step = steps.get(frame.index)
            if step is not None and step.stop:
                safety.stop("scenario")
            scheduled = scheduler.resolve(step.intents) if step is not None else ()
            actions = executor.execute(scheduled)
            world.update(observation, actions)
            snapshot = world.observation
            assert snapshot is not None
            finished = clock.now_ns()
            wall_ns = max(1, finished - last_wall)
            tick = TickTelemetry(
                observation=snapshot,
                actions=actions,
                fps=1_000_000_000 / wall_ns,
                latency_ms=(finished - started) / 1_000_000,
                cpu_percent=cpu.sample(finished, process_time_ns()),
                rss_bytes=process.memory_info().rss,
            )
            if diagnose_fishing is not None and snapshot.fishing is not None:
                diagnose_fishing(frame, snapshot.fishing)
            emit(tick)
            last_wall = finished
            count += 1
    except KeyboardInterrupt:
        safety.stop("operator")
        raise
    except Exception:
        safety.stop("runtime_error")
        raise
    return world
