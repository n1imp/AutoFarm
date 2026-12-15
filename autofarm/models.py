from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Symbol = Annotated[str, Field(max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )


class ActionKind(StrEnum):
    MOVE = "move"
    ATTACK = "attack"
    SWITCH_WEAPON = "switch_weapon"


class ActionIntent(StrictModel):
    kind: ActionKind
    target: Symbol
    priority: int = 0


@dataclass(frozen=True, slots=True)
class RegionObservation:
    name: str
    mean_bgr: tuple[float, float, float]


class FishingPhase(StrEnum):
    IDLE = "IDLE"
    CHARGING = "CHARGING"
    CASTING = "CASTING"
    WAITING_FOR_BITE = "WAITING_FOR_BITE"
    REELING = "REELING"
    REWARD = "REWARD"
    RECOVERY = "RECOVERY"
    UNKNOWN = "UNKNOWN"
    PAUSED = "PAUSED"


PixelBox = tuple[int, int, int, int]
AMBIGUOUS_FISHING_PATTERN = "conflicting_patterns"


@dataclass(frozen=True, slots=True)
class FishingSignal:
    name: str
    score: float | None
    threshold: float
    box: PixelBox | None


@dataclass(frozen=True, slots=True)
class FishingObservation:
    phase: FishingPhase
    reason: str
    signals: tuple[FishingSignal, ...]
    perfect: bool = False
    bite: bool = False
    charge_percent: float | None = None
    charge_target_percent: tuple[float, float] | None = None
    reeling_percent: float | None = None
    charge_box: PixelBox | None = None
    target_box: PixelBox | None = None
    reeling_box: PixelBox | None = None
    returned_to_idle: bool = False


@dataclass(frozen=True, slots=True)
class Observation:
    frame_index: int
    timestamp_ns: int
    width: int
    height: int
    regions: tuple[RegionObservation, ...]
    fishing: FishingObservation | None = None


class WorldState:
    def __init__(self) -> None:
        self._observation: Observation | None = None
        self._active_weapon: str | None = None
        self._fishing_in_progress = False

    @property
    def observation(self) -> Observation | None:
        return self._observation

    @property
    def active_weapon(self) -> str | None:
        return self._active_weapon

    def update(
        self, observation: Observation, simulated: tuple[ActionIntent, ...]
    ) -> None:
        previous = self._observation
        if previous is not None and (
            observation.frame_index <= previous.frame_index
            or observation.timestamp_ns < previous.timestamp_ns
        ):
            raise ValueError("Observação fora da ordem temporal")
        for intent in simulated:
            if intent.kind is ActionKind.SWITCH_WEAPON:
                self._active_weapon = intent.target
        fishing = observation.fishing
        if fishing is not None:
            if fishing.phase is FishingPhase.IDLE:
                if self._fishing_in_progress:
                    observation = replace(
                        observation, fishing=replace(fishing, returned_to_idle=True)
                    )
                self._fishing_in_progress = False
            elif fishing.phase not in (FishingPhase.UNKNOWN, FishingPhase.PAUSED):
                self._fishing_in_progress = True
        self._observation = observation
