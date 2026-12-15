from random import Random


class SimulationClock:
    def __init__(self) -> None:
        self._now = 0

    def now_ns(self) -> int:
        return self._now

    def sleep_ns(self, duration_ns: int) -> None:
        self._now += duration_ns


def draw_cast(rng: Random) -> tuple[bool, int]:
    perfect = rng.random() < 0.8
    (interval_seconds,) = rng.choices(range(1, 6), weights=(35, 27, 20, 12, 6))
    return perfect, interval_seconds
