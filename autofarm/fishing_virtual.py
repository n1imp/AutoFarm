import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random, SystemRandom

from autofarm.fishing_simulation_core import SimulationClock as SimulationClock
from autofarm.fishing_simulation_core import draw_cast

NS_PER_MS = 1_000_000
NS_PER_SECOND = 1_000_000_000


class VirtualExecutor:
    def __init__(self) -> None:
        self._pressed_at_ns: int | None = None

    @property
    def pressed(self) -> bool:
        return self._pressed_at_ns is not None

    def press(self, timestamp_ns: int) -> None:
        if self.pressed:
            raise ValueError("press requires an unpressed virtual button")
        self._pressed_at_ns = timestamp_ns

    def release(self, timestamp_ns: int) -> int:
        if self._pressed_at_ns is None or timestamp_ns < self._pressed_at_ns:
            raise ValueError("release requires a preceding virtual press")
        held_ns = timestamp_ns - self._pressed_at_ns
        self.reset()
        return held_ns

    def reset(self) -> None:
        self._pressed_at_ns = None


@dataclass(frozen=True)
class FishingEnvironment:
    escape_attempts: frozenset[int] = frozenset()

    def is_perfect(self, held_ns: int) -> bool:
        return held_ns >= 1_000 * NS_PER_MS

    def caught(self, attempt: int) -> bool:
        return attempt not in self.escape_attempts


@dataclass(frozen=True)
class SimulationSummary:
    seed: int
    target_cycles: int
    attempts: int
    completed: int
    failed: int
    aborted: int
    perfect: int
    non_perfect: int
    consecutive_failures: int
    reason: str
    state: str
    button_pressed: bool
    timestamp_ns: int


class _Cancelled(Exception):
    pass


def run_simulation(
    seed: int,
    cycles: int,
    clock: SimulationClock,
    emit: Callable[[dict[str, object]], None],
    *,
    environment: FishingEnvironment = FishingEnvironment(),
    cancelled: Callable[[], bool] = lambda: False,
    executor: VirtualExecutor | None = None,
    max_consecutive_failures: int = 3,
) -> SimulationSummary:
    if cycles < 1 or max_consecutive_failures < 1:
        raise ValueError("cycles and max_consecutive_failures must be positive")
    executor = executor if executor is not None else VirtualExecutor()
    if executor.pressed:
        raise ValueError("simulation requires an unpressed virtual button")

    rng = Random(seed)
    state = "READY"
    reason = "cycle_limit"
    attempt = completed = failed = aborted = streak = perfect_count = non_perfect = 0
    active = False

    def publish(event: str, **detail: object) -> None:
        emit(
            {
                "event": event,
                "execution_mode": "simulation",
                "seed": seed,
                "attempt": attempt,
                "state": state,
                "timestamp_ns": clock.now_ns(),
                **detail,
            }
        )

    def check_cancelled() -> None:
        if cancelled():
            raise _Cancelled

    def wait(duration_ns: int) -> None:
        check_cancelled()
        clock.sleep_ns(duration_ns)
        check_cancelled()

    def transition(next_state: str) -> None:
        nonlocal state
        check_cancelled()
        state = next_state
        publish("state")

    try:
        while completed < cycles:
            check_cancelled()
            attempt += 1
            active = True
            transition("READY")
            planned_perfect, interval_seconds = draw_cast(rng)
            hold_ms = 1_000 if planned_perfect else 700

            transition("CHARGING")
            check_cancelled()
            executor.press(clock.now_ns())
            publish("input", action="press")
            wait(hold_ms * NS_PER_MS)
            held_ns = executor.release(clock.now_ns())
            publish("input", action="release")
            perfect = environment.is_perfect(held_ns)
            perfect_count += int(perfect)
            non_perfect += int(not perfect)
            transition("CASTING")
            publish(
                "cast",
                perfect=perfect,
                held_ns=held_ns,
                interval_seconds=interval_seconds,
            )

            transition("WAITING")
            wait(150 * NS_PER_MS)
            transition("REELING")
            check_cancelled()
            publish("input", action="reel")
            wait(250 * NS_PER_MS)

            if environment.caught(attempt):
                check_cancelled()
                state = "REWARD"
                completed += 1
                streak = 0
                active = False
                publish("state")
                if completed < cycles:
                    wait(interval_seconds * NS_PER_SECOND)
            else:
                failed += 1
                streak += 1
                active = False
                publish("escape", consecutive_failures=streak)
                if streak >= max_consecutive_failures:
                    reason = "failure_limit"
                    break
    except (_Cancelled, KeyboardInterrupt):
        reason = "cancelled"
        aborted = int(active)
    finally:
        executor.reset()

    summary = SimulationSummary(
        seed,
        cycles,
        attempt,
        completed,
        failed,
        aborted,
        perfect_count,
        non_perfect,
        streak,
        reason,
        state,
        executor.pressed,
        clock.now_ns(),
    )
    emit(
        {
            "event": "summary",
            "execution_mode": "simulation",
            "clock": "virtual",
            **asdict(summary),
        }
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Simulador de pesca integrado com relógio virtual acelerado"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--cycles", type=int, required=True, help="recompensas desejadas"
    )
    parser.add_argument(
        "--telemetry", type=Path, required=True, help="novo arquivo JSONL"
    )
    parser.add_argument(
        "--escape-at",
        type=int,
        action="append",
        default=[],
        metavar="ATTEMPT",
        help="simula fuga na tentativa indicada (repetível, começa em 1)",
    )
    args = parser.parse_args(argv)
    if args.cycles < 1 or any(attempt < 1 for attempt in args.escape_at):
        parser.error("--cycles e --escape-at exigem inteiros positivos")
    seed = args.seed if args.seed is not None else SystemRandom().getrandbits(64)

    try:
        with args.telemetry.open("x", encoding="utf-8", newline="\n") as stream:

            def emit(record: dict[str, object]) -> None:
                line = json.dumps(record, separators=(",", ":"))
                stream.write(line + "\n")
                if record["event"] == "summary":
                    stream.flush()
                    print(line)

            summary = run_simulation(
                seed,
                args.cycles,
                SimulationClock(),
                emit,
                environment=FishingEnvironment(frozenset(args.escape_at)),
            )
    except OSError as exc:
        print(exc, file=sys.stderr)
        return 2

    if summary.reason == "cancelled":
        return 130
    return 0 if summary.reason == "cycle_limit" else 1


if __name__ == "__main__":
    raise SystemExit(main())
