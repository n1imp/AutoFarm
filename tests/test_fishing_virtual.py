import json
from pathlib import Path
from typing import cast as typed_cast

import pytest

from autofarm.fishing_virtual import (
    FishingEnvironment,
    SimulationClock,
    VirtualExecutor,
    main,
    run_simulation,
)

Record = dict[str, object]
HISTORICAL = Path(__file__).with_name("fixtures") / "virtual-draws.jsonl"


def test_release_measures_elapsed_virtual_hold() -> None:
    executor = VirtualExecutor()
    executor.press(90)
    assert executor.release(790_000_090) == 790_000_000
    assert not executor.pressed
    with pytest.raises(ValueError, match="release"):
        executor.release(790_000_090)


@pytest.mark.parametrize(
    ("hold_ns", "perfect"), [(999_999_999, False), (1_000_000_000, True)]
)
def test_environment_classifies_actual_hold(hold_ns: int, perfect: bool) -> None:
    assert FishingEnvironment().is_perfect(hold_ns) is perfect


def test_virtual_timeline_matches_historical_draws_and_applies_charge() -> None:
    records: list[Record] = []
    summary = run_simulation(35, 40, SimulationClock(), records.append)
    historical = [json.loads(line) for line in HISTORICAL.read_text().splitlines()]
    assert len(historical) == 40
    states = [r for r in records if r["event"] == "state"]
    for number, old in enumerate(historical, 1):
        current = [r for r in states if r["attempt"] == number]
        assert [r["state"] for r in current] == [
            "READY",
            "CHARGING",
            "CASTING",
            "WAITING",
            "REELING",
            "REWARD",
        ]
        inputs = [
            r for r in records if r["event"] == "input" and r["attempt"] == number
        ]
        press, release, reel = inputs
        assert [r["action"] for r in inputs] == ["press", "release", "reel"]
        perfect = old["perfect"]
        assert release["timestamp_ns"] == typed_cast(int, press["timestamp_ns"]) + (
            1_000_000_000 if perfect else 700_000_000
        )
        assert reel["timestamp_ns"] == release["timestamp_ns"] + 150_000_000
        cast = next(
            r for r in records if r["event"] == "cast" and r["attempt"] == number
        )
        assert cast["perfect"] is perfect
        assert cast["interval_seconds"] == old["interval_seconds"]
        if number < 40:
            next_press = next(
                r
                for r in records
                if r["event"] == "input"
                and r["attempt"] == number + 1
                and r["action"] == "press"
            )
            assert next_press["timestamp_ns"] == (
                typed_cast(int, current[-1]["timestamp_ns"])
                + old["interval_seconds"] * 1_000_000_000
            )
    assert summary.completed == 40 and summary.failed == 0
    assert 0 < summary.perfect < 40
    assert records[-1]["timestamp_ns"] == states[-1]["timestamp_ns"]
    replay: list[Record] = []
    assert run_simulation(35, 40, SimulationClock(), replay.append) == summary
    assert replay == records
    different: list[Record] = []
    run_simulation(36, 40, SimulationClock(), different.append)
    assert [r["perfect"] for r in different if r["event"] == "cast"] != [
        r["perfect"] for r in records if r["event"] == "cast"
    ]


class InterruptibleClock(SimulationClock):
    def __init__(self, interrupt_at_ns: int) -> None:
        super().__init__()
        self.interrupt_at_ns = interrupt_at_ns

    def sleep_ns(self, duration_ns: int) -> None:
        super().sleep_ns(min(duration_ns, self.interrupt_at_ns - self.now_ns()))


@pytest.mark.parametrize(
    ("interrupt_at_ns", "actions", "phase"),
    [
        (50_000_000, ["press"], "CHARGING"),
        (720_000_000, ["press", "release"], "WAITING"),
        (900_000_000, ["press", "release", "reel"], "REELING"),
    ],
)
def test_cancellation_during_virtual_wait(
    interrupt_at_ns: int, actions: list[str], phase: str
) -> None:
    clock = InterruptibleClock(interrupt_at_ns)
    executor = VirtualExecutor()
    records: list[Record] = []
    summary = run_simulation(
        2,
        5,
        clock,
        records.append,
        cancelled=lambda: clock.now_ns() == interrupt_at_ns,
        executor=executor,
    )
    assert [r["action"] for r in records if r["event"] == "input"] == actions
    assert summary.reason == "cancelled" and summary.aborted == 1
    assert summary.state == phase and summary.completed == 0
    assert not executor.pressed and not summary.button_pressed
    assert records[-1]["timestamp_ns"] == interrupt_at_ns


def test_cancellation_before_start_and_keyboard_interrupt() -> None:
    def interrupt(record: Record) -> None:
        if record.get("action") == "press":
            raise KeyboardInterrupt

    for sink, cancelled, aborted in (
        (interrupt, lambda: False, 1),
        (interrupt, lambda: True, 0),
    ):
        executor = VirtualExecutor()
        result = run_simulation(
            2,
            1,
            SimulationClock(),
            sink,
            cancelled=cancelled,
            executor=executor,
        )
        assert result.reason == "cancelled" and result.aborted == aborted
        assert not executor.pressed


def test_escapes_stop_at_consecutive_limit_with_reward_reset() -> None:
    records: list[Record] = []
    env = FishingEnvironment(escape_attempts=frozenset({1, 2, 4, 5, 6, 7}))
    result = run_simulation(35, 5, SimulationClock(), records.append, environment=env)
    assert (result.reason, result.attempts, result.completed, result.failed) == (
        "failure_limit",
        6,
        1,
        5,
    )
    assert result.consecutive_failures == 3 and not result.button_pressed
    assert [r["attempt"] for r in records if r["event"] == "escape"] == [1, 2, 4, 5, 6]


def test_cli_exports_json_summary_and_jsonl(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "trace.jsonl"
    args = ["--seed", "35", "--cycles", "2", "--telemetry", str(path)]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    trace = path.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in trace.splitlines()]
    assert summary == rows[-1]
    assert summary["completed"] == 2 and summary["clock"] == "virtual"
    assert main(args) == 2
    assert path.read_text(encoding="utf-8") == trace


def test_cli_returns_failure_for_escape_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        "--seed",
        "35",
        "--cycles",
        "5",
        "--telemetry",
        str(tmp_path / "trace.jsonl"),
        "--escape-at",
        "1",
        "--escape-at",
        "2",
        "--escape-at",
        "3",
    ]
    assert main(args) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["reason"] == "failure_limit" and summary["failed"] == 3
