import json
from pathlib import Path
from typing import cast

import cv2
import pytest

from autofarm.__main__ import main
from autofarm.actions import SafetyController
from autofarm.config import Config, Scenario
from autofarm.fishing import FishingPerception, Image, ImageFrameSource, read_image
from autofarm.fishing_simulation import make_simulation
from autofarm.frames import Frame
from autofarm.models import FishingPhase
from autofarm.runtime import replay


@pytest.fixture
def simulation(tmp_path: Path) -> Path:
    folder = tmp_path / "sim"
    make_simulation(folder)
    return folder


def test_visual_cycle_updates_world_and_discards_ambiguous_frames(
    simulation: Path,
) -> None:
    paths = sorted(simulation.glob("frame-*.png"))
    detector = FishingPerception.load(simulation / "profile.json")
    with ImageFrameSource(paths) as source:
        observations = []
        world = replay(
            source,
            Config(),
            SafetyController(),
            lambda tick: observations.append(tick.observation.fishing),
            paced=False,
            perceive_fishing=detector.scan,
        )
    assert all(observation is not None for observation in observations)
    fishing = [observation for observation in observations if observation is not None]
    assert [obs.phase for obs in fishing] == [
        FishingPhase.IDLE,
        FishingPhase.CHARGING,
        FishingPhase.CHARGING,
        FishingPhase.CHARGING,
        FishingPhase.CASTING,
        FishingPhase.CASTING,
        FishingPhase.WAITING_FOR_BITE,
        FishingPhase.WAITING_FOR_BITE,
        FishingPhase.PAUSED,
        FishingPhase.REELING,
        FishingPhase.REELING,
        FishingPhase.UNKNOWN,
        FishingPhase.REWARD,
        FishingPhase.UNKNOWN,
        FishingPhase.RECOVERY,
        FishingPhase.IDLE,
        FishingPhase.IDLE,
    ]
    assert [fishing[index].charge_percent for index in (1, 2, 3)] == [0, 35, 100]
    assert fishing[2].charge_target_percent == pytest.approx((62.5, 82.5), abs=0.01)
    assert fishing[3].charge_target_percent is None
    assert fishing[4].perfect and not fishing[5].perfect
    assert not fishing[6].bite and fishing[7].bite
    assert fishing[9].reeling_percent == 65 and fishing[10].reeling_percent is None
    assert fishing[11].reason == "conflicting_cues"
    assert fishing[13].reason == "no_cue"
    assert [idx for idx, obs in enumerate(fishing) if obs.returned_to_idle] == [15]
    assert world.observation is not None and world.observation.fishing == fishing[-1]


def test_replay_is_deterministic_and_diagnoses_video(
    simulation: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = [
        "fishing",
        "--profile",
        str(simulation / "profile.json"),
        "video",
        str(simulation / "fishing.mp4"),
    ]
    overlays = tmp_path / "diagnostics"
    assert main([*args, "--diagnostics", str(overlays), "--benchmark"]) == 0
    first = capsys.readouterr()
    assert main(args) == 0
    second = capsys.readouterr()
    assert first.out == second.out and second.err == ""
    trace = [json.loads(line) for line in first.out.splitlines()]
    assert trace[-1] == {"event": "completed", "reason": None, "frames": 17}
    assert {tick["observation"]["fishing"]["phase"] for tick in trace[:-1]} == {
        phase.value for phase in FishingPhase
    }
    assert all(tick["actions"] == [] for tick in trace[:-1])
    assert trace[2]["observation"]["fishing"]["charge_percent"] == pytest.approx(
        35, abs=2
    )
    assert trace[9]["observation"]["fishing"]["reeling_percent"] == pytest.approx(
        65, abs=2
    )
    assert trace[15]["observation"]["fishing"]["returned_to_idle"]
    report = json.loads(first.err)
    assert report["samples"] == 17 and 0 < report["p50_ms"] <= report["p95_ms"]
    overlay = cv2.imread(str(overlays / "frame-000002.png"))
    assert overlay is not None and overlay.shape == (360, 640, 3)
    assert tuple(overlay[86, 280]) == (80, 255, 100)
    assert len(list(overlays.glob("*.png"))) == 17


def test_recognizes_moved_bar_at_other_resolution(simulation: Path) -> None:
    detector = FishingPerception.load(simulation / "profile.json")
    image = read_image(simulation / "frame-000002.png")
    larger = cast(
        Image, cv2.resize(image, (1280, 720), interpolation=cv2.INTER_NEAREST)
    )
    fishing = detector.scan(Frame(7, 18, larger))
    assert fishing.phase == FishingPhase.CHARGING and fishing.charge_percent == 35
    anchor = next(signal.box for signal in fishing.signals if signal.name == "charging")
    assert anchor == (304, 196, 248, 48)


def test_rejects_degenerate_template_and_invalid_image(
    simulation: Path,
    tmp_path: Path,
) -> None:
    profile_path = simulation / "profile.json"
    profile = json.loads(profile_path.read_bytes())
    profile["signals"]["idle"]["template"] = "frame-000013.png"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="contraste"):
        FishingPerception.load(profile_path)
    invalid = tmp_path / "invalid.png"
    invalid.write_bytes(b"Not an image")
    with ImageFrameSource([invalid]) as source, pytest.raises(OSError):
        source.read()


def test_fishing_rejects_legacy_scenarios_before_reading() -> None:
    safety = SafetyController()
    with ImageFrameSource([Path("missing.png")]) as source:
        with pytest.raises(ValueError, match="observações visuais"):
            replay(
                source,
                Config(),
                safety,
                lambda tick: pytest.fail(str(tick)),
                scenario=Scenario(),
                perceive_fishing=lambda frame: pytest.fail(str(frame.index)),
                paced=False,
            )
    assert safety.reason == "runtime_error"
