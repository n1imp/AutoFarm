import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from autofarm.actions import SafetyController
from autofarm.config import Config, Scenario
from autofarm.frames import (
    Frame,
    FrameSource,
    ScreenFrameSource,
    VideoFrameSource,
    observe,
)
from autofarm.models import ActionIntent, Observation
from autofarm.runtime import TickTelemetry, replay


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    path = tmp_path / "fixture.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 20, (64, 48))
    assert writer.isOpened()
    try:
        for value in (20, 90, 160):
            writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
    finally:
        writer.release()
    return path


def test_video_decodes_real_mp4(clip: Path) -> None:
    with VideoFrameSource(clip) as source:
        for index, value in enumerate((20, 90, 160)):
            frame = source.read()
            assert frame is not None
            assert (frame.index, frame.timestamp_ns) == (index, index * 50_000_000)
            assert frame.image.shape == (48, 64, 3)
            assert frame.image.dtype == np.uint8
            assert not frame.image.flags.writeable
            assert abs(float(frame.image.mean()) - value) < 5
        assert source.read() is None
    with pytest.raises(RuntimeError, match="fechada"):
        source.read()


def test_video_reports_inaccessible_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        VideoFrameSource(tmp_path / "missing.mp4")


def test_frame_source_is_abstract() -> None:
    assert FrameSource.__abstractmethods__ == {"read", "close"}


def test_frame_observations_use_configured_normalized_rois() -> None:
    config = Config.model_validate_json("""{"regions":[
        {"name":"hotbar","x":0.5,"y":0.5,"width":0.5,"height":0.5},
        {"name":"inventory","x":0,"y":0,"width":0.5,"height":0.5}
    ]}""")
    for width, height in ((4, 4), (8, 6)):
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[height // 2 :, width // 2 :] = (15, 30, 90)
        observation = observe(Frame(4, 100, image), config.regions)
        assert (observation.width, observation.height) == (width, height)
        assert [region.name for region in observation.regions] == [
            "hotbar",
            "inventory",
        ]
        assert [region.mean_bgr for region in observation.regions] == [
            (15, 30, 90),
            (0, 0, 0),
        ]


@pytest.mark.desktop
@pytest.mark.skipif(
    os.environ.get("AUTOFARM_TEST_SCREEN") != "1", reason="desktop opt-in"
)
def test_screen_captures_real_desktop() -> None:
    with ScreenFrameSource(1) as source:
        first, second = source.read(), source.read()
        assert first.image.ndim == 3 and first.image.shape[2] == 3
        assert min(first.image.shape) > 0 and first.image.dtype == np.uint8
        assert first.index == 0 and second.index == 1
        assert second.timestamp_ns >= first.timestamp_ns
        assert not first.image.flags.writeable


def test_replay_is_deterministic(clip: Path) -> None:
    scenario = Scenario.model_validate_json("""{"steps":[
        {"frame":0,"intents":[
            {"kind":"attack","target":"dummy","priority":10},
            {"kind":"move","target":"north","priority":5},
            {"kind":"move","target":"east","priority":0}]},
        {"frame":1,"intents":[{"kind":"switch_weapon","target":"slot-2"}]},
        {"frame":2,"stop":true,"intents":[{"kind":"move","target":"south"}]}
    ]}""")
    traces: list[list[tuple[Observation, tuple[ActionIntent, ...]]]] = []
    for _ in range(2):
        safety = SafetyController()
        ticks: list[TickTelemetry] = []
        with VideoFrameSource(clip) as source:
            world = replay(
                source, Config(), safety, ticks.append, scenario=scenario, paced=False
            )
        assert safety.reason == "scenario"
        assert world.active_weapon == "slot-2"
        assert [tick.observation.frame_index for tick in ticks] == [0, 1, 2]
        assert [[action.target for action in tick.actions] for tick in ticks] == [
            ["north", "dummy"],
            ["slot-2"],
            [],
        ]
        for tick in ticks:
            assert tick.fps > 0 and tick.latency_ms >= 0
            assert tick.cpu_percent is None or tick.cpu_percent >= 0
            assert tick.rss_bytes > 0
        traces.append([(tick.observation, tick.actions) for tick in ticks])
    assert traces[0] == traces[1]


def test_cli_emits_jsonl_and_summarizes_stop(
    clip: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from autofarm.__main__ import main

    scenario = tmp_path / "scenario.json"
    scenario.write_text('{"steps":[{"frame":1,"stop":true}]}', encoding="utf-8")
    assert main(["video", str(clip), "--unpaced", "--scenario", str(scenario)]) == 0
    output = capsys.readouterr()
    assert output.err == ""
    first, second, stopped = map(json.loads, output.out.splitlines())
    assert first["event"] == second["event"] == "tick"
    assert second["observation"]["frame_index"] == 1
    assert stopped == {"event": "stopped", "reason": "scenario", "frames": 2}


def test_cli_validates_configuration_before_opening_video(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from autofarm.__main__ import main

    config = tmp_path / "invalid.json"
    config.write_text('{"target_fps":0}', encoding="utf-8")
    assert main(["--config", str(config), "video", str(tmp_path / "missing.mp4")]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert json.loads(output.err)["type"] == "ValidationError"


def test_benchmark_metrics_use_image_processing() -> None:
    from autofarm.benchmark import benchmark

    report = benchmark(samples=5, width=64, height=48)
    assert report.samples == 5 and report.region_count == 4
    assert (report.width, report.height) == (64, 48)
    assert report.p50_ms > 0 and report.p95_ms >= report.p50_ms
    assert report.fps > 0


def test_operator_interrupt_closes_source(
    clip: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from autofarm.__main__ import main

    source = VideoFrameSource(clip)

    def interrupt() -> Frame:
        raise KeyboardInterrupt

    monkeypatch.setattr(source, "read", interrupt)
    monkeypatch.setattr("autofarm.__main__.VideoFrameSource", lambda path: source)
    assert main(["video", str(clip), "--unpaced"]) == 130
    assert json.loads(capsys.readouterr().out) == {
        "event": "stopped",
        "reason": "operator",
    }
    with pytest.raises(RuntimeError, match="fechada"):
        VideoFrameSource.read(source)
