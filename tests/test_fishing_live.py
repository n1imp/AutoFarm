import json
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import pytest

from autofarm.actions import SafetyController
from autofarm.fishing import Image, read_image
from autofarm.fishing_agent import (
    AgentState,
    FishingController,
    FishingSettings,
    WindowGeometry,
)
from autofarm.fishing_agent_cli import SimulationClock
from autofarm.fishing_live import main, run_live
from autofarm.fishing_patterns import (
    AdaptiveFishingPerception,
    PatternProfile,
    ScanMeasurement,
)
from autofarm.frames import Frame, FrameSource
from autofarm.models import FishingObservation, FishingPhase, FishingSignal

ROOT = Path(__file__).resolve().parents[1]
SESSION = ROOT / "evidence/pesca-sessao-01"


def test_context_confirms_reward_against_competing_interface() -> None:
    detector = AdaptiveFishingPerception.load(ROOT / "examples/fishing_patterns.json")
    reward = read_image(ROOT / "references/reward.png")
    frame = Frame(0, 0, reward.copy())
    fast = detector.scan_profiled(frame, detectors=("reward",))
    assert fast.observation.phase is FishingPhase.REWARD
    assert [signal.name for signal in fast.observation.signals] == ["reward"]
    reeling = read_image(ROOT / "references/reeling.png")
    reward[870:1022, 640:1515] = reeling[870:1022, 640:1515]
    result = detector.scan_profiled(
        Frame(1, 1, reward), detectors=("reward",), verify=(FishingPhase.REWARD,)
    )
    assert {signal.name for signal in result.observation.signals} == {
        "charging",
        "perfect",
        "ready",
        "reeling",
        "stop",
        "escape",
        "reward",
    }
    assert result.observation.phase is FishingPhase.UNKNOWN
    assert result.observation.reason == "conflicting_patterns"


def test_manual_session_requires_a_positive_cue_and_times_out() -> None:
    safety = SafetyController()
    clock = SimulationClock()
    geometry = WindowGeometry(
        left=0, top=0, width=64, height=48, frame_width=64, frame_height=48
    )
    settings = FishingSettings(bite_timeout_ms=100, reeling_duration_ms=100)
    agent = FishingController(settings, None, clock, safety, manual=True)
    assert agent.step(geometry).actions == () and agent.cycle == 0
    assert (
        agent.step(geometry, FishingObservation(FishingPhase.IDLE, "ready", ())).actions
        == ()
    )
    cast = FishingObservation(FishingPhase.CASTING, "visual_pattern", (), perfect=True)
    assert agent.step(geometry, cast).reason == "manual_cast_observed"
    assert agent.step(geometry, cast).reason is None and agent.cycle == 1
    observed = agent.step(
        geometry, FishingObservation(FishingPhase.REELING, "visual_pattern", ())
    )
    assert [action.kind for action in observed.actions] == ["left_click"]
    clock.sleep_ns(100_000_000)
    assert agent.step(geometry).reason == "reward_timeout" and agent.completed == 0


def test_manual_reeling_requires_visible_continuity_and_recovers_after_timeout() -> (
    None
):
    clock = SimulationClock()
    geometry = WindowGeometry(
        left=0, top=0, width=64, height=48, frame_width=64, frame_height=48
    )
    settings = FishingSettings(
        bite_timeout_ms=400, reeling_duration_ms=400, reeling_clicks_per_second=10
    )
    agent = FishingController(settings, None, clock, SafetyController(), manual=True)
    reeling = FishingObservation(FishingPhase.REELING, "visual_pattern", ())
    unknown = FishingObservation(FishingPhase.UNKNOWN, "partial_no_pattern", ())
    reward = FishingObservation(FishingPhase.REWARD, "visual_pattern", ())
    ready = FishingObservation(FishingPhase.IDLE, "visual_pattern", ())
    assert [a.kind for a in agent.step(geometry, reeling).actions] == ["left_click"]
    clock.sleep_ns(100_000_000)
    gap = agent.step(geometry, unknown)
    assert gap.state is AgentState.REELING and gap.actions == ()
    clock.sleep_ns(150_000_000)
    resumed = agent.step(geometry, reeling)
    assert resumed.cycle == 1 and [a.kind for a in resumed.actions] == ["left_click"]
    clock.sleep_ns(50_000_000)
    assert agent.step(geometry, reeling).actions == ()
    clock.sleep_ns(100_000_000)
    expired = agent.step(geometry, reeling)
    assert expired.reason == "reward_timeout" and expired.actions == ()
    for stale in (unknown, reeling, reward):
        recovering = agent.step(geometry, stale)
        assert recovering.state is AgentState.RECOVERY and recovering.actions == ()
        assert (recovering.cycle, recovering.completed, recovering.failed) == (1, 0, 1)
    assert agent.step(geometry, ready).state is AgentState.READY
    assert agent.step(geometry, reeling).cycle == 2


def test_manual_return_to_ready_without_reward_counts_as_failure() -> None:
    geometry = WindowGeometry(
        left=0, top=0, width=64, height=48, frame_width=64, frame_height=48
    )
    agent = FishingController(
        FishingSettings(bite_timeout_ms=400),
        None,
        SimulationClock(),
        SafetyController(),
        manual=True,
    )
    agent.step(geometry, FishingObservation(FishingPhase.REELING, "visual_pattern", ()))
    ready = agent.step(
        geometry, FishingObservation(FishingPhase.IDLE, "visual_pattern", ())
    )
    assert ready.reason == "ready_without_reward" and ready.state is AgentState.READY
    assert (ready.cycle, ready.completed, ready.failed) == (1, 0, 1)
    assert ready.actions == () and not ready.active


def test_legacy_profile_still_supports_a_complete_scan() -> None:
    path = ROOT / "examples/fishing_patterns.json"
    data = json.loads(path.read_bytes())
    del data["patterns"]["escape"]
    del data["patterns"]["charging"]
    profile = PatternProfile.model_validate_json(json.dumps(data))
    detector = AdaptiveFishingPerception(profile, path.parent / profile.manifest)
    blank = Frame(0, 0, np.zeros((48, 64, 3), np.uint8))
    complete = detector.scan_profiled(blank, detectors=detector.detectors).observation
    assert complete.phase is FishingPhase.UNKNOWN and complete.reason == "no_pattern"
    assert {signal.name for signal in complete.signals} == {
        "perfect",
        "ready",
        "reeling",
        "stop",
        "reward",
    }
    partial = detector.scan_profiled(blank, detectors=("reward",)).observation
    assert (
        partial.phase is FishingPhase.UNKNOWN and partial.reason == "partial_no_pattern"
    )
    assert [signal.name for signal in partial.signals] == ["reward"]


@pytest.mark.skipif(not SESSION.is_dir(), reason="capturas de campo locais")
def test_live_snapshot_sequence_distinguishes_escape_from_reward(
    tmp_path: Path,
) -> None:
    samples = (
        (41, 0, SESSION / "frame-000041.png"),
        (75, 10_039, SESSION / "frame-000075.png"),
        (98, 15_099, SESSION / "frame-000098.png"),
        (140, 18_852, SESSION / "frame-000140.png"),
        (199, 23_888, SESSION / "frame-000199.png"),
        (240, 27_676, SESSION / "frame-000240.png"),
        (241, 27_926, ROOT / "references/reward.png"),
    )

    # The last image is a controlled positive, normalized to the session geometry.
    class Source(FrameSource):
        def read(self) -> Frame | None:
            if (sample := next(frames, None)) is None:
                return None
            index, timestamp_ms, path = sample
            image = read_image(path)
            if index == 241:
                image = cast(Image, cv2.resize(image, (1920, 1080)))
            return Frame(index, timestamp_ms * 1_000_000, image)

        def close(self) -> None:
            pass

    frames = iter(samples)
    detector = AdaptiveFishingPerception.load(ROOT / "examples/fishing_patterns.json")
    assert (
        run_live(Source(), detector, FishingSettings(bite_timeout_ms=20_000), tmp_path)
        == 0
    )
    rows = [
        json.loads(line)
        for line in (tmp_path / "observations.jsonl").read_text().splitlines()
    ]
    assert rows[1]["coverage"] == "context" and rows[1]["visual_event"] == "IDLE"
    assert rows[1]["detector_status"]["ready"] == "matched"
    assert rows[1]["detector_status"]["perfect"] == "absent"
    assert rows[1]["detector_status"]["reward"] == "not_evaluated"
    assert rows[2]["controller"]["reason"] == "bite_confirmed"
    assert rows[3]["controller"]["reason"] == "minigame_escaped"
    assert (
        rows[3]["visual_event"] == "RECOVERY" and rows[3]["controller"]["actions"] == []
    )
    assert rows[3]["controller"]["completed"] == 0
    assert rows[4]["visual_reason"] == "partial_no_pattern"
    assert rows[4]["controller"]["actions"] == []
    assert rows[5]["controller"]["reason"] == "bite_confirmed"
    assert rows[6]["controller"]["reason"] == "reward_confirmed"
    assert (rows[-1]["controller"]["completed"], rows[-1]["controller"]["failed"]) == (
        1,
        1,
    )


def test_monitor_zero_does_not_create_session(tmp_path: Path) -> None:
    output = tmp_path / "session"
    assert main(["--output", str(output), "--monitor", "0"]) == 1
    assert not output.exists()


def test_unavailable_monitor_does_not_create_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(monitor: int) -> FrameSource:
        raise ValueError(f"Monitor indisponível: {monitor}")

    monkeypatch.setattr("autofarm.fishing_live.ScreenFrameSource", unavailable)
    output = tmp_path / "session"
    assert main(["--output", str(output), "--monitor", "99"]) == 1
    assert not output.exists()


@pytest.mark.parametrize(
    "interrupt, resized", [(False, False), (True, False), (False, True)]
)
def test_live_cli_records_local_evidence_and_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    interrupt: bool,
    resized: bool,
) -> None:
    closed = []

    class Source(FrameSource):
        index = 0

        def __init__(self, monitor: int) -> None:
            assert monitor == 1

        def read(self) -> Frame | None:
            if self.index == 3:
                if interrupt:
                    raise KeyboardInterrupt
                return None
            height = 60 if resized and self.index == 2 else 48
            frame = Frame(
                self.index, self.index * 20_000_000, np.zeros((height, 64, 3), np.uint8)
            )
            self.index += 1
            return frame

        def close(self) -> None:
            closed.append(True)

    inputs = (FishingPhase.IDLE, FishingPhase.REELING, FishingPhase.REWARD)

    def scan(
        _self: AdaptiveFishingPerception, frame: Frame, **_options: object
    ) -> ScanMeasurement:
        phase = inputs[frame.index]
        cue = FishingSignal(
            ("ready", "reeling", "reward")[frame.index], 0.9, 0.8, (1, 1, 20, 10)
        )
        return ScanMeasurement(
            FishingObservation(phase, "visual_pattern", (cue,)), 200, 300
        )

    monkeypatch.setattr("autofarm.fishing_live.ScreenFrameSource", Source)
    monkeypatch.setattr(AdaptiveFishingPerception, "scan_profiled", scan)
    output = tmp_path / "session"
    assert main(["--output", str(output), "--crop", "0", "0", "32", "24"]) == (
        130 if interrupt else 0
    )
    assert closed == [True]
    console = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    journal = [
        json.loads(line)
        for line in (output / "observations.jsonl").read_text().splitlines()
    ]
    assert console == journal and journal[-1]["observed_cycles"] == 1
    assert journal[-1]["reason"] == ("operator" if interrupt else "capture_finished")
    assert journal[-1]["state"] == "PAUSED"
    assert journal[-1]["controller"]["completed"] == (0 if resized else 1)
    if resized:
        assert journal[1]["size"] == journal[2]["size"] == [32, 24]
        assert journal[2]["controller"]["reason"] == "geometry_changed"
        assert journal[-1]["controller"]["aborted"] == 1
    assert journal[1]["controller"]["actions"] == [
        {"kind": "left_click", "point": None}
    ]
    assert journal[1]["active_detectors"] == ["reeling"]
    assert journal[1]["timing_ms"].keys() >= {
        "capture",
        "preprocessing",
        "recognition",
        "decision",
    }
    assert list(output.glob("*.png"))
