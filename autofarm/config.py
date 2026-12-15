from pathlib import Path
from typing import Self

from pydantic import Field, model_validator

from autofarm.models import ActionIntent, StrictModel, Symbol


class Region(StrictModel):
    name: Symbol
    x: float = Field(ge=0, lt=1)
    y: float = Field(ge=0, lt=1)
    width: float = Field(gt=0, le=1)
    height: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def fits_frame(self) -> Self:
        if self.x + self.width > 1 or self.y + self.height > 1:
            raise ValueError("A região ultrapassa a extensão do quadro")
        return self


class Config(StrictModel):
    target_fps: float = Field(default=30, ge=1, le=240)
    monitor: int = Field(default=1, ge=1)
    regions: tuple[Region, ...] = ()

    @model_validator(mode="after")
    def unique_region_names(self) -> Self:
        if len({region.name for region in self.regions}) != len(self.regions):
            raise ValueError("Os nomes das regiões devem ser únicos")
        return self


class ScenarioStep(StrictModel):
    frame: int = Field(ge=0)
    intents: tuple[ActionIntent, ...] = ()
    stop: bool = False


class Scenario(StrictModel):
    steps: tuple[ScenarioStep, ...] = ()

    @model_validator(mode="after")
    def unique_frame_indices(self) -> Self:
        if len({step.frame for step in self.steps}) != len(self.steps):
            raise ValueError("O cenário deve ter no máximo uma etapa por quadro")
        return self


def load_config(path: Path) -> Config:
    return Config.model_validate_json(path.read_bytes())
