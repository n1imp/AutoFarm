from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Literal, Self, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from autofarm.frames import Frame, FrameSource
from autofarm.models import (
    FishingObservation,
    FishingPhase,
    FishingSignal,
    PixelBox,
    StrictModel,
)

SignalName = Literal[
    "idle",
    "charging",
    "casting",
    "perfect",
    "waiting",
    "bite",
    "reeling",
    "reward",
    "recovery",
    "paused",
]
Unit = Annotated[float, Field(ge=0, le=1)]
Channel = Annotated[int, Field(ge=0, le=255)]
Offset = Annotated[float, Field(ge=-100, le=100)]
Extent = Annotated[float, Field(gt=0, le=100)]
Bgr = tuple[Channel, Channel, Channel]
Image = NDArray[np.uint8]

PHASES: dict[SignalName, FishingPhase] = {
    "idle": FishingPhase.IDLE,
    "charging": FishingPhase.CHARGING,
    "casting": FishingPhase.CASTING,
    "perfect": FishingPhase.CASTING,
    "waiting": FishingPhase.WAITING_FOR_BITE,
    "bite": FishingPhase.WAITING_FOR_BITE,
    "reeling": FishingPhase.REELING,
    "reward": FishingPhase.REWARD,
    "recovery": FishingPhase.RECOVERY,
    "paused": FishingPhase.PAUSED,
}


class ColorRange(StrictModel):
    low: Bgr
    high: Bgr

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if any(low > high for low, high in zip(self.low, self.high, strict=True)):
            raise ValueError("Intervalo BGR invertido")
        return self

    def mask(self, image: Image) -> Image:
        return cast(Image, cv2.inRange(image, self.low, self.high))


class BarProfile(StrictModel):
    box: tuple[Offset, Offset, Extent, Extent]
    direction: Literal["right", "left", "up", "down"]
    fill: ColorRange
    empty: ColorRange
    target: ColorRange | None = None

    @model_validator(mode="after")
    def distinct_colors(self) -> Self:
        if all(
            max(self.fill.low[i], self.empty.low[i])
            <= min(self.fill.high[i], self.empty.high[i])
            for i in range(3)
        ):
            raise ValueError("Intervalos de carga cheia e vazia se sobrepõem")
        return self


class SignalProfile(StrictModel):
    template: str = Field(min_length=1)
    search: tuple[Unit, Unit, Unit, Unit] = (0, 0, 1, 1)
    threshold: float = Field(default=0.85, gt=0, le=1)
    bar: BarProfile | None = None

    @model_validator(mode="after")
    def search_fits(self) -> Self:
        x, y, width, height = self.search
        if width <= 0 or height <= 0 or x + width > 1 or y + height > 1:
            raise ValueError("Área de busca fora do quadro")
        return self


class FishingProfile(StrictModel):
    width: int = Field(ge=16, le=4096)
    height: int = Field(ge=16, le=4096)
    signals: dict[SignalName, SignalProfile] = Field(min_length=1)

    @model_validator(mode="after")
    def bars_fit_signals(self) -> Self:
        for name, signal in self.signals.items():
            bar = signal.bar
            if (bar is not None) != (name in ("charging", "reeling")):
                raise ValueError("Configure a barra apenas para charging ou reeling")
            if (
                bar is not None
                and name == "reeling"
                and (bar.direction not in ("left", "right") or bar.target is not None)
            ):
                raise ValueError(
                    "A barra de Clique Rápido deve ser horizontal e sem alvo"
                )
        return self


def read_image(path: Path) -> Image:
    data = path.read_bytes()
    image = (
        cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    )
    if image is None:
        raise OSError(f"Imagem inválida: {path}")
    return cast(Image, image)


def write_png(path: Path, image: Image) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Falha ao codificar imagem: {path}")
    path.write_bytes(encoded.tobytes())


def write_diagnostic(folder: Path, frame: Frame, fishing: FishingObservation) -> None:
    image = frame.image.copy()

    def outline(box: PixelBox | None, label: str, color: tuple[int, int, int]) -> None:
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), color, 1)
            cv2.putText(image, label, (x, max(12, y - 3)), 0, 0.4, color, 1)

    for signal in fishing.signals:
        if signal.score is not None:
            outline(signal.box, f"{signal.name} {signal.score:.2f}", (255, 220, 80))
    for box, label, value in (
        (fishing.charge_box, "charge", fishing.charge_percent),
        (fishing.reeling_box, "reeling", fishing.reeling_percent),
        (fishing.target_box, "target", fishing.charge_target_percent),
    ):
        outline(box, f"{label} {value if value is not None else '?'}", (80, 255, 100))
    status = f"{fishing.phase} {fishing.reason}"
    if fishing.returned_to_idle:
        status += " returned_to_idle"
    cv2.putText(image, status, (6, 16), 0, 0.45, (255, 255, 255), 1)
    write_png(folder / f"frame-{frame.index:06d}.png", image)


class ImageFrameSource(FrameSource):
    def __init__(self, paths: Iterable[Path]) -> None:
        self._paths = enumerate(paths)
        self._closed = False

    def read(self) -> Frame | None:
        if self._closed:
            raise RuntimeError("Fonte de imagens fechada")
        item = next(self._paths, None)
        if item is None:
            return None
        index, path = item
        return Frame(index, 0, read_image(path))

    def close(self) -> None:
        self._closed = True


def measure_bar(
    image: Image,
    anchor: PixelBox,
    profile: BarProfile,
) -> tuple[float | None, tuple[float, float] | None, PixelBox | None, PixelBox | None]:
    x, y, width, height = anchor
    dx, dy, w, h = profile.box
    left, top = round(x + dx * width), round(y + dy * height)
    right, bottom = round(x + (dx + w) * width), round(y + (dy + h) * height)
    if not (
        0 <= left < right <= image.shape[1] and 0 <= top < bottom <= image.shape[0]
    ):
        return None, None, None, None
    bar_box = left, top, right - left, bottom - top
    bar = image[top:bottom, left:right]
    vertical = profile.direction in ("up", "down")
    reverse = profile.direction in ("up", "left")
    axis = 1 if vertical else 0
    # shortcut: barras contínuas de duas cores; calibrar segmentação para gradientes.
    fill = (profile.fill.mask(bar) != 0).mean(axis=axis) >= 0.6
    empty = (profile.empty.mask(bar) != 0).mean(axis=axis) >= 0.6
    length = len(fill)
    filled = int(fill.sum())
    expected = np.arange(length) < filled
    if reverse:
        expected = expected[::-1]
    percent = None
    if np.array_equal(fill, expected) and np.array_equal(empty, ~expected):
        percent = round(100 * filled / length, 3)

    if profile.target is None:
        return percent, None, bar_box, None
    mask = profile.target.mask(bar)
    positions = np.flatnonzero((mask != 0).mean(axis=axis) >= 0.2)
    if len(positions) == 0:
        return percent, None, bar_box, None
    start, end = int(positions[0]), int(positions[-1]) + 1
    if end - start != len(positions):
        return percent, None, bar_box, None
    target = mask[start:end, :] if vertical else mask[:, start:end]
    tx, ty, tw, th = cv2.boundingRect(target)
    target_box = (
        (left + tx, top + start + ty, tw, th)
        if vertical
        else (left + start + tx, top + ty, tw, th)
    )
    if reverse:
        start, end = length - end, length - start
    interval = round(100 * start / length, 3), round(100 * end / length, 3)
    return percent, interval, bar_box, target_box


class FishingPerception:
    def __init__(self, profile: FishingProfile, folder: Path) -> None:
        self._profile = profile
        self._templates: dict[SignalName, Image] = {}
        for name, signal in sorted(profile.signals.items()):
            template = cv2.cvtColor(
                read_image(folder / signal.template), cv2.COLOR_BGR2GRAY
            )
            if min(template.shape) < 2 or float(template.std()) <= 1:
                raise ValueError(f"Modelo visual sem contraste suficiente: {name}")
            self._templates[name] = cast(Image, template)

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls(FishingProfile.model_validate_json(path.read_bytes()), path.parent)

    def scan(self, frame: Frame) -> FishingObservation:
        width, height = self._profile.width, self._profile.height
        source_height, source_width = frame.image.shape[:2]
        image = cast(
            Image,
            cv2.resize(frame.image, (width, height), interpolation=cv2.INTER_AREA),
        )
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        def native(box: PixelBox | None) -> PixelBox | None:
            if box is None:
                return None
            x, y, w, h = box
            left, top = x * source_width // width, y * source_height // height
            right = min(source_width, ((x + w) * source_width + width - 1) // width)
            bottom = min(
                source_height, ((y + h) * source_height + height - 1) // height
            )
            return left, top, right - left, bottom - top

        found: dict[SignalName, PixelBox] = {}
        signals = []
        for name, template in self._templates.items():
            settings = self._profile.signals[name]
            x, y, w, h = settings.search
            left, top = round(x * width), round(y * height)
            search = gray[top : round((y + h) * height), left : round((x + w) * width)]
            th, tw = template.shape
            score = None
            if search.shape[0] >= th and search.shape[1] >= tw:
                response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
                _, score, _, (sx, sy) = cv2.minMaxLoc(response)
                if score >= settings.threshold:
                    found[name] = left + sx, top + sy, tw, th
            signals.append(
                FishingSignal(name, score, settings.threshold, native(found.get(name)))
            )

        candidates = {PHASES[name] for name in found}
        if "perfect" in found:
            candidates.discard(FishingPhase.CHARGING)
        if "bite" in found and "waiting" not in found and "reeling" in found:
            candidates.discard(FishingPhase.WAITING_FOR_BITE)
        if "paused" in found:
            phase, reason = FishingPhase.PAUSED, "visual_cue"
        elif len(candidates) == 1:
            phase, reason = next(iter(candidates)), "visual_cue"
        else:
            phase = FishingPhase.UNKNOWN
            reason = "conflicting_cues" if candidates else "no_cue"

        charge = progress = target = charge_box = target_box = reeling_box = None
        if "charging" in found:
            bar = self._profile.signals["charging"].bar
            assert bar is not None
            charge, target, charge_box, target_box = measure_bar(
                image, found["charging"], bar
            )
        if "reeling" in found:
            bar = self._profile.signals["reeling"].bar
            assert bar is not None
            progress, _, reeling_box, _ = measure_bar(image, found["reeling"], bar)
        return FishingObservation(
            phase,
            reason,
            tuple(signals),
            perfect="perfect" in found,
            bite="bite" in found,
            charge_percent=charge,
            charge_target_percent=target,
            reeling_percent=progress,
            charge_box=native(charge_box),
            target_box=native(target_box),
            reeling_box=native(reeling_box),
        )
