from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from random import Random, SystemRandom
from tempfile import NamedTemporaryFile
from typing import Literal, Self, TypedDict

from pydantic import Field, model_validator

from autofarm.actions import SafetyController, SimulatedActionExecutor
from autofarm.fishing_simulation_core import draw_cast
from autofarm.models import (
    AMBIGUOUS_FISHING_PATTERN,
    FishingObservation,
    FishingPhase,
    StrictModel,
)
from autofarm.runtime import Clock

NS_PER_MS = 1_000_000
NS_PER_SECOND = 1_000_000_000


class FishingParameters(StrictModel):
    bite_timeout_ms: int = Field(gt=0)
    cast_hold_ms: int = Field(default=1000, gt=0)
    reeling_clicks_per_second: int = Field(default=12, ge=1, le=1000)
    reeling_duration_ms: int = Field(default=12000, gt=0)
    post_reward_delay_ms: int = Field(default=500, ge=0)
    max_consecutive_failures: int = Field(default=3, gt=0)
    continue_without_reward: bool = False


class FishingSettings(FishingParameters):
    execution_mode: Literal["simulation"] = "simulation"


class WindowGeometry(StrictModel):
    left: int
    top: int
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    frame_width: int = Field(gt=0)
    frame_height: int = Field(gt=0)


class Calibration(StrictModel):
    window: WindowGeometry
    x: int = Field(ge=0)
    y: int = Field(ge=0)

    @model_validator(mode="after")
    def point_fits_window(self) -> Self:
        if not (self.x < self.window.width and self.y < self.window.height):
            raise ValueError("O ponto de lançamento está fora da janela")
        return self

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.model_validate_json(path.read_bytes())

    def save(self, path: Path) -> None:
        stream = NamedTemporaryFile(dir=path.parent, delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                stream.write(self.model_dump_json(indent=2).encode("utf-8") + b"\n")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class AgentState(StrEnum):
    UNCALIBRATED = "UNCALIBRATED"
    READY = "READY"
    CHARGING = "CHARGING"
    CASTING = "CASTING"
    WAITING_FOR_BITE = "WAITING_FOR_BITE"
    REELING = "REELING"
    REWARD = "REWARD"
    COOLDOWN = "COOLDOWN"
    RECOVERY = "RECOVERY"
    PAUSED = "PAUSED"


@dataclass(frozen=True, slots=True)
class FishingIntent:
    kind: Literal[
        "position", "left_down", "left_up", "left_click", "right_down", "right_up"
    ]
    point: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class AgentTick:
    timestamp_ns: int
    previous_state: AgentState
    state: AgentState
    cycle: int
    active: bool
    completed: int
    failed: int
    aborted: int
    consecutive_failures: int
    reason: str | None
    actions: tuple[FishingIntent, ...]


BUSY_CUES = frozenset(
    {
        FishingPhase.CHARGING,
        FishingPhase.CASTING,
        FishingPhase.WAITING_FOR_BITE,
        FishingPhase.REELING,
        FishingPhase.REWARD,
        FishingPhase.RECOVERY,
    }
)


class FishingController:
    def __init__(
        self,
        settings: FishingParameters,
        calibration: Calibration | None,
        clock: Clock,
        safety: SafetyController,
        *,
        manual: bool = False,
        require_visual_cues: bool = False,
    ) -> None:
        self.settings = settings
        self._calibration = calibration
        self._manual = manual
        self._require_visual_cues = require_visual_cues
        self._manual_window: WindowGeometry | None = None
        self._clock = clock
        self._safety = safety
        self._executor = SimulatedActionExecutor(safety)
        self.state = (
            AgentState.READY if calibration or manual else AgentState.UNCALIBRATED
        )
        self._now = clock.now_ns()
        self._deadline = self._now
        self._click_due = self._now
        rate = settings.reeling_clicks_per_second
        self._click_period = (NS_PER_SECOND + rate - 1) // rate
        self.cycle = self.completed = self.failed = self.aborted = 0
        self.without_reward = 0
        self._consecutive_failures = 0
        self._left_held = False
        self._restart_pending = False

    @property
    def active(self) -> bool:
        return self.cycle > self.completed + self.failed + self.aborted

    @property
    def next_due_ns(self) -> int:
        if self.state is AgentState.REELING:
            return min(self._click_due, self._deadline)
        if self.state in (
            AgentState.CHARGING,
            AgentState.WAITING_FOR_BITE,
            AgentState.COOLDOWN,
        ):
            return self._deadline
        return self._now

    def _tick(
        self,
        previous: AgentState,
        reason: str | None,
        actions: list[FishingIntent],
    ) -> AgentTick:
        return AgentTick(
            self._now,
            previous,
            self.state,
            self.cycle,
            self.active,
            self.completed,
            self.failed,
            self.aborted,
            self._consecutive_failures,
            reason,
            tuple(actions),
        )

    def _release(self, actions: list[FishingIntent]) -> None:
        # Limpeza do botão virtual também vale com a parada já travada.
        if self._left_held:
            self._left_held = False
            actions.append(FishingIntent("left_up"))

    def _abort(self, actions: list[FishingIntent]) -> None:
        self._release(actions)
        if self.active:
            self.aborted += 1

    def stop(self, reason: str = "operator") -> AgentTick:
        previous = self.state
        reason = self._safety.stop(reason)
        actions: list[FishingIntent] = []
        self._abort(actions)
        self.state = AgentState.PAUSED
        return self._tick(previous, reason, actions)

    def resume_foreground(
        self, calibration: Calibration, safety: SafetyController
    ) -> None:
        if self.state is not AgentState.PAUSED or self.active or self._left_held:
            raise ValueError(
                "O controlador precisa estar pausado com o ciclo encerrado"
            )
        self._calibration = calibration
        self._safety = safety
        self._executor = SimulatedActionExecutor(safety)
        self._restart_pending = False
        self.state = AgentState.RECOVERY

    def step(
        self,
        window: WindowGeometry,
        observation: FishingObservation | None = None,
        *,
        recover: bool = False,
        scene_changed: bool = False,
    ) -> AgentTick:
        previous = self.state
        now = self._clock.now_ns()
        if now < self._now:
            return self.stop("clock_regression")
        self._now = now
        actions: list[FishingIntent] = []
        phase = observation.phase if observation else None
        if phase is FishingPhase.PAUSED:
            self._safety.stop("visual_pause")
        reason = None
        if self._safety.reason is None:
            bite = phase is FishingPhase.REELING or bool(
                observation
                and observation.bite
                and phase is FishingPhase.WAITING_FOR_BITE
            )
            busy = phase in BUSY_CUES or bool(
                observation and observation.reason == AMBIGUOUS_FISHING_PATTERN
            )
            if scene_changed:
                self._calibration = None
                if self._manual:
                    self._manual_window = window
                self._abort(actions)
                self.state = (
                    AgentState.RECOVERY if self._manual else AgentState.UNCALIBRATED
                )
                reason = "scene_changed"
            else:
                reason = self._advance(window, phase, bite, recover, busy, actions)
        if (stopped := self._safety.reason) is not None:
            self._abort(actions)
            self.state = AgentState.PAUSED
            reason = reason or stopped
        return self._tick(previous, reason, actions)

    def _fail(
        self, reason: str, *, rearm: bool = False, without_reward: bool = False
    ) -> str:
        self.failed += 1
        self.state = AgentState.READY if rearm else AgentState.RECOVERY
        if without_reward:
            self.without_reward += 1
            if self.settings.continue_without_reward:
                self._consecutive_failures = 0
                return reason
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.settings.max_consecutive_failures:
            self._safety.stop("failure_limit")
        return reason

    def _click(self, actions: list[FishingIntent]) -> None:
        actions.extend(self._executor.execute((FishingIntent("left_click"),)))
        self._click_due = self._now + self._click_period

    def note_reeling_click_submission(self, submitted_ns: int) -> None:
        self._click_due = max(self._click_due, submitted_ns + self._click_period)

    def note_cast_press_submission(self, submitted_ns: int) -> None:
        self._deadline = submitted_ns + self.settings.cast_hold_ms * NS_PER_MS

    def _start_reeling(self, actions: list[FishingIntent]) -> str:
        self.state = AgentState.REELING
        self._deadline = self._now + self.settings.reeling_duration_ms * NS_PER_MS
        self._click(actions)
        return "bite_confirmed"

    def _advance(
        self,
        window: WindowGeometry,
        phase: FishingPhase | None,
        bite: bool,
        recover: bool,
        busy: bool,
        actions: list[FishingIntent],
    ) -> str | None:
        calibration = self._calibration
        follow_visuals = self._manual or self._require_visual_cues
        if self._manual:
            previous_window, self._manual_window = self._manual_window, window
            if previous_window is not None and previous_window != window:
                self._abort(actions)
                self.state = AgentState.RECOVERY
                return "geometry_changed"
        elif calibration is None:
            return None
        elif window != calibration.window:
            self._calibration = None
            self._abort(actions)
            self.state = AgentState.UNCALIBRATED
            return "geometry_changed"
        match self.state:
            case AgentState.READY:
                if self._restart_pending and (busy or phase is not FishingPhase.IDLE):
                    self.state = AgentState.COOLDOWN
                    return None
                if self._manual:
                    if bite:
                        self.cycle += 1
                        return self._start_reeling(actions)
                    if phase is FishingPhase.CASTING:
                        self.cycle += 1
                        self.state = AgentState.WAITING_FOR_BITE
                        self._deadline = (
                            self._now + self.settings.bite_timeout_ms * NS_PER_MS
                        )
                        return "manual_cast_observed"
                elif (
                    not busy
                    and calibration is not None
                    and (not self._require_visual_cues or phase is FishingPhase.IDLE)
                ):
                    point = window.left + calibration.x, window.top + calibration.y
                    receipts = self._executor.execute(
                        (
                            FishingIntent("position", point),
                            FishingIntent("left_down"),
                        )
                    )
                    if receipts:
                        actions.extend(receipts)
                        self._left_held = True
                        self._restart_pending = False
                        self.cycle += 1
                        self.state = AgentState.CHARGING
                        self._deadline = (
                            self._now + self.settings.cast_hold_ms * NS_PER_MS
                        )
                        return "cycle_started"
            case AgentState.CHARGING:
                if self._now >= self._deadline:
                    self._release(actions)
                    self.state = AgentState.CASTING
                    self._deadline = (
                        self._now + self.settings.bite_timeout_ms * NS_PER_MS
                    )
                    return "cast_released"
            case AgentState.CASTING | AgentState.WAITING_FOR_BITE:
                awaiting_cast = (
                    self._require_visual_cues and self.state is AgentState.CASTING
                )
                if follow_visuals and phase is FishingPhase.RECOVERY:
                    return self._fail("minigame_escaped", rearm=True)
                if self._now >= self._deadline:
                    return self._fail(
                        "cast_confirmation_timeout" if awaiting_cast else "bite_timeout"
                    )
                if bite:
                    return self._start_reeling(actions)
                if awaiting_cast:
                    if phase is not FishingPhase.CASTING:
                        return None
                    self.state = AgentState.WAITING_FOR_BITE
                    self._deadline = (
                        self._now + self.settings.bite_timeout_ms * NS_PER_MS
                    )
                    return "cast_confirmed"
                self.state = AgentState.WAITING_FOR_BITE
            case AgentState.REELING:
                if phase is FishingPhase.REWARD and self._now <= self._deadline:
                    self.completed += 1
                    self._consecutive_failures = 0
                    self.state = AgentState.REWARD
                    self._restart_pending = (
                        self._require_visual_cues and not self._manual
                    )
                    self._deadline = (
                        self._now + self.settings.post_reward_delay_ms * NS_PER_MS
                    )
                    return "reward_confirmed"
                if follow_visuals:
                    if phase is FishingPhase.RECOVERY:
                        return self._fail("minigame_escaped", rearm=True)
                    if phase is FishingPhase.IDLE:
                        return self._fail(
                            "ready_without_reward", rearm=True, without_reward=True
                        )
                if self._now >= self._deadline:
                    return self._fail("reward_timeout", without_reward=True)
                if self._now >= self._click_due and (not follow_visuals or bite):
                    self._click(actions)
            case AgentState.REWARD:
                self.state = AgentState.COOLDOWN
            case AgentState.COOLDOWN:
                if (
                    self._now >= self._deadline
                    and not busy
                    and (not self._restart_pending or phase is FishingPhase.IDLE)
                ):
                    self.state = AgentState.READY
            case AgentState.RECOVERY:
                if (
                    recover
                    or phase is FishingPhase.IDLE
                    or (self._manual and phase is FishingPhase.RECOVERY)
                ):
                    self.state = AgentState.READY
                    return "recovery_confirmed"
        return None


class SimulationDraw(TypedDict):
    event: Literal["simulation_draw"]
    execution_mode: Literal["simulation"]
    profile: Literal["stochastic"]
    seed: int
    cycle: int
    perfect: bool
    interval_seconds: int
    bite_delay_ms: int


class StochasticFishingController(FishingController):
    """Apply seeded timing variations to the simulated controller."""

    def __init__(
        self,
        settings: FishingParameters,
        calibration: Calibration | None,
        clock: Clock,
        safety: SafetyController,
        *,
        manual: bool = False,
        require_visual_cues: bool = False,
        stochastic_enabled: bool = False,
        custom_seed: int | None = None,
    ) -> None:
        super().__init__(
            settings,
            calibration,
            clock,
            safety,
            manual=manual,
            require_visual_cues=require_visual_cues,
        )
        self._seed: int | None = None
        self._rng: Random | None = None
        self._simulation_draw: SimulationDraw | None = None
        if stochastic_enabled:
            self._seed = (
                custom_seed
                if custom_seed is not None
                else SystemRandom().getrandbits(64)
            )
            self._rng = Random(self._seed)

    @property
    def simulation_draw(self) -> SimulationDraw | None:
        draw = self._simulation_draw
        return draw.copy() if draw is not None else None

    def _draw_for_cycle(self) -> SimulationDraw:
        draw = self._simulation_draw
        if draw is None or draw["cycle"] != self.cycle:
            assert self._rng is not None and self._seed is not None
            perfect, interval_seconds = draw_cast(self._rng)
            draw = {
                "event": "simulation_draw",
                "execution_mode": "simulation",
                "profile": "stochastic",
                "seed": self._seed,
                "cycle": self.cycle,
                "perfect": perfect,
                "interval_seconds": interval_seconds,
                "bite_delay_ms": 100 if perfect else 200,
            }
            self._simulation_draw = draw
        return draw

    def note_cast_press_submission(self, submitted_ns: int) -> None:
        super().note_cast_press_submission(submitted_ns)
        draw = self._simulation_draw
        if draw is not None and draw["cycle"] == self.cycle and not draw["perfect"]:
            self._deadline -= self.settings.cast_hold_ms * NS_PER_MS // 20

    def _start_reeling(self, actions: list[FishingIntent]) -> str:
        if self._rng is None:
            return super()._start_reeling(actions)
        # A chamada original executaria o primeiro clique antes de agendá-lo.
        self.state = AgentState.REELING
        self._deadline = self._now + self.settings.reeling_duration_ms * NS_PER_MS
        delay_ms = self._draw_for_cycle()["bite_delay_ms"]
        self._click_due = self._now + delay_ms * NS_PER_MS
        return "bite_confirmed"

    def _advance(
        self,
        window: WindowGeometry,
        phase: FishingPhase | None,
        bite: bool,
        recover: bool,
        busy: bool,
        actions: list[FishingIntent],
    ) -> str | None:
        previous_cycle = self.cycle
        reason = super()._advance(window, phase, bite, recover, busy, actions)
        if self._rng is None:
            return reason
        if self.cycle != previous_cycle:
            self._draw_for_cycle()
            if self.state is AgentState.CHARGING:
                self.note_cast_press_submission(self._now)
        elif reason == "reward_confirmed":
            interval = self._draw_for_cycle()["interval_seconds"]
            self._deadline = self._now + interval * NS_PER_SECOND
        return reason
