import json
import platform
from dataclasses import asdict, dataclass
from statistics import median, quantiles
from time import perf_counter_ns

import cv2
import numpy as np

from autofarm.config import Region
from autofarm.frames import Frame, observe


@dataclass(frozen=True, slots=True)
class Benchmark:
    samples: int
    width: int
    height: int
    region_count: int
    p50_ms: float
    p95_ms: float
    fps: float


def benchmark(samples: int = 300, width: int = 1920, height: int = 1080) -> Benchmark:
    if samples < 2 or min(width, height) < 1:
        raise ValueError("Mínimo de duas amostras e dimensões positivas")
    regions = (
        Region(name="r1", x=0.0, y=0.0, width=0.5, height=0.5),
        Region(name="r2", x=0.5, y=0.0, width=0.5, height=0.5),
        Region(name="r3", x=0.0, y=0.5, width=0.5, height=0.5),
        Region(name="r4", x=0.5, y=0.5, width=0.5, height=0.5),
    )
    rng = np.random.default_rng(0)
    frames = [
        Frame(index, index, rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
        for index in range(8)
    ]
    for frame in frames:
        observe(frame, regions)

    timings = []
    for index in range(samples):
        frame = frames[index % len(frames)]
        started = perf_counter_ns()
        observe(frame, regions)
        timings.append(perf_counter_ns() - started)

    p95 = quantiles(timings, n=100, method="inclusive")[94]
    return Benchmark(
        samples,
        width,
        height,
        len(regions),
        median(timings) / 1e6,
        p95 / 1e6,
        samples * 1e9 / sum(timings),
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "operation": "roi_mean_bgr",
                "python": platform.python_version(),
                "platform": platform.system(),
                "architecture": platform.machine(),
                "opencv": cv2.__version__,
                "numpy": np.__version__,
                **asdict(benchmark()),
            },
            indent=2,
        )
    )
