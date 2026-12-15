from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter_ns
from types import TracebackType
from typing import Self, cast

import cv2
import numpy as np
from mss import MSS
from numpy.typing import NDArray

from autofarm.config import Region
from autofarm.models import Observation, RegionObservation


@dataclass(frozen=True, slots=True)
class Frame:
    index: int
    timestamp_ns: int
    image: NDArray[np.uint8]

    def __post_init__(self) -> None:
        if self.index < 0 or self.timestamp_ns < 0:
            raise ValueError("Índice e tempo do quadro devem ser não negativos")
        if (
            self.image.dtype != np.uint8
            or self.image.ndim != 3
            or self.image.shape[2] != 3
            or not self.image.size
        ):
            raise ValueError("Esperado um quadro BGR uint8 não vazio com três canais")
        self.image.setflags(write=False)


class FrameSource(ABC):
    @abstractmethod
    def read(self) -> Frame | None:
        """Obtém um quadro BGR ou None ao esgotar uma fonte finita."""

    @abstractmethod
    def close(self) -> None:
        """Libera os recursos de captura."""

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class VideoFrameSource(FrameSource):
    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(path)
        self._capture = cv2.VideoCapture(str(path))
        self._fps = self._capture.get(cv2.CAP_PROP_FPS)
        if not self._capture.isOpened() or not isfinite(self._fps) or self._fps <= 0:
            self._capture.release()
            raise OSError(f"Não foi possível abrir o vídeo com FPS válido: {path}")
        self._index = 0
        self._ended = False
        self._closed = False

    def read(self) -> Frame | None:
        if self._closed:
            raise RuntimeError("Fonte de vídeo fechada")
        if self._ended:
            return None
        ok, image = self._capture.read()
        if not ok or image is None:
            if self._index == 0:
                raise OSError("O vídeo não forneceu um quadro decodificável")
            # shortcut: read() unifica EOF e falha; trocar backend para distingui-los.
            self._ended = True
            return None
        timestamp_ns = round(self._index * 1_000_000_000 / self._fps)
        frame = Frame(self._index, timestamp_ns, cast(NDArray[np.uint8], image))
        self._index += 1
        return frame

    def close(self) -> None:
        if not self._closed:
            self._capture.release()
            self._closed = True


class ScreenFrameSource(FrameSource):
    def __init__(self, monitor: int) -> None:
        self._capture = MSS()
        try:
            monitors = self._capture.monitors
            if not 1 <= monitor < len(monitors):
                raise ValueError(f"Monitor indisponível: {monitor}")
            self._monitor = monitors[monitor]
        except BaseException:
            self._capture.close()
            raise
        self._index = 0
        self._closed = False

    def read(self) -> Frame:
        if self._closed:
            raise RuntimeError("Fonte de tela fechada")
        screenshot = self._capture.grab(self._monitor)
        timestamp_ns = perf_counter_ns()
        image = cv2.cvtColor(np.asarray(screenshot), cv2.COLOR_BGRA2BGR)
        frame = Frame(self._index, timestamp_ns, cast(NDArray[np.uint8], image))
        self._index += 1
        return frame

    def close(self) -> None:
        if not self._closed:
            self._capture.close()
            self._closed = True


def observe(frame: Frame, regions: tuple[Region, ...]) -> Observation:
    height, width, _ = frame.image.shape
    observations = []
    for region in regions:
        left = min(width - 1, round(region.x * width))
        top = min(height - 1, round(region.y * height))
        right = max(left + 1, round((region.x + region.width) * width))
        bottom = max(top + 1, round((region.y + region.height) * height))
        blue, green, red, _ = cv2.mean(frame.image[top:bottom, left:right])
        observations.append(RegionObservation(region.name, (blue, green, red)))
    return Observation(
        frame.index, frame.timestamp_ns, width, height, tuple(observations)
    )
