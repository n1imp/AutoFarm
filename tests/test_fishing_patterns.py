import json
from pathlib import Path
from threading import Barrier
from typing import cast

import cv2
import numpy as np
import pytest

from autofarm import fishing_patterns
from autofarm.actions import SafetyController
from autofarm.fishing import Image, read_image
from autofarm.fishing_agent import (
    Calibration,
    FishingController,
    FishingSettings,
    WindowGeometry,
)
from autofarm.fishing_agent_cli import SimulationClock
from autofarm.fishing_live import CONTEXT
from autofarm.fishing_patterns import (
    AdaptiveFishingPerception,
    Features,
    TemplateVariant,
)
from autofarm.frames import Frame
from autofarm.models import FishingObservation, FishingPhase, PixelBox

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "examples/fishing_patterns.json"
REFERENCES = ROOT / "references"
SESSION_R2 = ROOT / "evidence/pesca-fish017-r2-20261213-185554-078"
SESSION_05 = ROOT / "evidence/pesca-sessao-05"
SESSION_019 = ROOT / "evidence/pesca-fish019-20261213-220732-080"


@pytest.fixture(scope="module")
def detector() -> AdaptiveFishingPerception:
    return AdaptiveFishingPerception.load(PROFILE)


def test_context_searches_independent_patterns_concurrently(
    detector: AdaptiveFishingPerception, monkeypatch: pytest.MonkeyPatch
) -> None:
    barrier = Barrier(2, timeout=5)
    original = fishing_patterns.match

    def synchronized_match(
        scene: Features, search: PixelBox, variants: list[TemplateVariant]
    ) -> tuple[float, PixelBox | None]:
        barrier.wait()
        return original(scene, search, variants)

    monkeypatch.setattr(fishing_patterns, "match", synchronized_match)
    frame = Frame(0, 0, read_image(REFERENCES / "reeling.png"))
    observation = detector.scan_profiled(
        frame, detectors=("reeling", "ready")
    ).observation
    assert observation.phase is FishingPhase.REELING
    assert [
        (signal.name, signal.box is not None) for signal in observation.signals
    ] == [
        ("ready", False),
        ("reeling", True),
    ]


@pytest.mark.parametrize(
    ("name", "phase"),
    [
        ("ready", FishingPhase.IDLE),
        ("perfect", FishingPhase.CASTING),
        ("reeling", FishingPhase.REELING),
        ("reward", FishingPhase.REWARD),
    ],
)
def test_owner_reference(
    detector: AdaptiveFishingPerception, name: str, phase: FishingPhase
) -> None:
    image = read_image(REFERENCES / f"{name}.png")
    observation = detector.scan(Frame(0, 0, image))
    assert observation.phase is phase
    assert observation.perfect == (name == "perfect")
    if name == "reeling":
        assert any(
            signal.name == "stop" and signal.box for signal in observation.signals
        )


def test_no_cue_means_unknown(detector: AdaptiveFishingPerception) -> None:
    uniform = np.full((540, 960, 3), 45, dtype=np.uint8)
    assert detector.scan(Frame(0, 0, uniform)).phase is FishingPhase.UNKNOWN


@pytest.mark.parametrize(
    ("folder", "phases"),
    [
        (
            SESSION_R2,
            "CHARGING CHARGING IDLE CASTING UNKNOWN REELING REWARD REWARD "
            "REWARD IDLE CASTING UNKNOWN UNKNOWN REELING REWARD",
        ),
        (
            SESSION_05,
            "IDLE IDLE IDLE UNKNOWN UNKNOWN CASTING REELING REELING "
            "REWARD REWARD UNKNOWN",
        ),
        (
            SESSION_019,
            "UNKNOWN REELING REELING REWARD REWARD UNKNOWN IDLE CHARGING "
            "CASTING UNKNOWN REELING REWARD REWARD UNKNOWN UNKNOWN IDLE "
            "CHARGING CASTING UNKNOWN REELING REWARD",
        ),
    ],
    ids=("fish017-r2", "session-05", "fish019"),
)
def test_passive_capture_classifications(
    detector: AdaptiveFishingPerception, folder: Path, phases: str
) -> None:
    if not folder.is_dir():
        pytest.skip("capturas de campo locais")
    frames = sorted(folder.glob("frame-*.png"))
    actual = {
        path.name: detector.scan(Frame(index, 0, read_image(path))).phase
        for index, path in enumerate(frames)
    }
    expected = dict(zip(actual, phases.split(), strict=True))
    assert actual == expected


@pytest.mark.skipif(not SESSION_019.is_dir(), reason="capturas de campo locais")
def test_fish019_counts_each_reward_once(detector: AdaptiveFishingPerception) -> None:
    clock = SimulationClock()
    session = json.loads((SESSION_019 / "session.json").read_text(encoding="utf-8"))
    settings = FishingSettings.model_validate(session["settings"])
    controller = FishingController(
        settings, None, clock, SafetyController(), manual=True
    )
    geometry = WindowGeometry(
        left=0, top=0, width=1920, height=1080, frame_width=1920, frame_height=1080
    )
    confirmed = []
    journal = (SESSION_019 / "observations.jsonl").read_text(encoding="utf-8")
    for line in journal.splitlines():
        row = json.loads(line)
        if not row.get("snapshot"):
            continue
        timestamp = row["timestamp_ns"]
        clock.sleep_ns(timestamp - clock.now_ns())
        index = row["frame"]
        frame = Frame(index, timestamp, read_image(SESSION_019 / row["snapshot"]))
        detectors, verify = CONTEXT[controller.state]
        observation = detector.scan_profiled(
            frame, detectors=detectors, verify=verify
        ).observation
        tick = controller.step(geometry, observation)
        if tick.reason == "reward_confirmed":
            confirmed.append(index)
        if index in (13, 77, 79):
            assert tick.completed == (1 if index == 13 else 2)
        if index == 129:
            assert controller.step(geometry, observation).completed == tick.completed

    assert confirmed == [12, 76, 129]
    assert (controller.cycle, controller.completed, controller.failed) == (3, 3, 0)
    assert controller.aborted == 0


@pytest.mark.skipif(not SESSION_R2.is_dir(), reason="capturas de campo locais")
@pytest.mark.parametrize(
    "remove_icon", [False, True], ids=("icon-only", "caption-only")
)
def test_reward_requires_both_icon_and_caption(
    detector: AdaptiveFishingPerception, remove_icon: bool
) -> None:
    reward = read_image(SESSION_R2 / "frame-000150.png")
    background = read_image(SESSION_R2 / "frame-000060.png")
    top, bottom = (130, 400) if remove_icon else (400, 475)
    reward[top:bottom, 655:1260] = background[top:bottom, 655:1260]
    assert detector.scan(Frame(0, 0, reward)).phase is FishingPhase.UNKNOWN


@pytest.mark.skipif(not SESSION_R2.is_dir(), reason="capturas de campo locais")
def test_charge_and_persistent_rewards_do_not_start_or_duplicate_cycles(
    detector: AdaptiveFishingPerception,
) -> None:
    window = WindowGeometry(
        left=0, top=0, width=1920, height=1080, frame_width=1920, frame_height=1080
    )
    settings = FishingSettings(bite_timeout_ms=20_000)
    clock = SimulationClock()
    manual = FishingController(settings, None, clock, SafetyController(), manual=True)
    foreground = FishingController(
        settings,
        Calibration(window=window, x=1162, y=449),
        clock,
        SafetyController(),
        require_visual_cues=True,
    )

    def observe(index: int) -> FishingObservation:
        path = SESSION_R2 / f"frame-{index:06}.png"
        return detector.scan(Frame(index, clock.now_ns(), read_image(path)))

    charge = observe(27)
    assert charge.phase is FishingPhase.CHARGING
    for controller in (manual, foreground):
        tick = controller.step(window, charge)
        assert (tick.state, tick.cycle, tick.actions) == ("READY", 0, ())
    manual.step(window, observe(63))
    for index in (77, 78, 80, 80, 150):
        clock.sleep_ns(1_000_000_000)
        reward = observe(index)
        assert reward.phase is FishingPhase.REWARD
        tick = manual.step(window, reward)
        assert (tick.completed, tick.cycle, tick.failed, tick.actions) == (1, 1, 0, ())
    manual.step(window, observe(89))
    assert manual.step(window, observe(128)).cycle == 2
    assert manual.step(window, observe(150)).completed == 2


def test_stop_alone_is_auxiliary(detector: AdaptiveFishingPerception) -> None:
    image = read_image(REFERENCES / "reeling.png")
    clear = read_image(REFERENCES / "ready.png")
    image[865:943, 660:1150] = clear[865:943, 660:1150]
    observation = detector.scan(Frame(0, 0, image))
    assert observation.phase is FishingPhase.UNKNOWN
    assert any(signal.name == "stop" and signal.box for signal in observation.signals)


def test_counter_replacement_and_shift(detector: AdaptiveFishingPerception) -> None:
    image = read_image(REFERENCES / "reeling.png")
    clear = read_image(REFERENCES / "ready.png")
    image[877:940, 1003:1143] = clear[877:940, 1003:1143]
    cv2.putText(image, "(9999)", (1005, 923), 0, 1.45, (255, 255, 255), 3)
    view: Image = np.roll(image, (-65, 105), axis=(0, 1))
    observation = detector.scan(Frame(0, 0, view))
    assert observation.phase is FishingPhase.REELING
    anchor = next(
        signal.box for signal in observation.signals if signal.name == "reeling"
    )
    assert anchor is not None and abs(anchor[0] - (665 + 105)) < 25


def zoom(image: Image, scale: float, dx: int, dy: int) -> Image:
    h, w = image.shape[:2]
    tw, th = round(w * scale), round(h * scale)
    resized = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(image, (60, 85, 105))
    left, top = (w - tw) // 2 + dx, (h - th) // 2 + dy
    x1, y1, x2, y2 = max(0, left), max(0, top), min(w, left + tw), min(h, top + th)
    canvas[y1:y2, x1:x2] = resized[y1 - top : y2 - top, x1 - left : x2 - left]
    return canvas


def synthetic_reward(*, icon: bool, caption: bool) -> Image:
    image = np.full((540, 960, 3), (96, 135, 108), dtype=np.uint8)
    if icon:
        cv2.ellipse(image, (480, 128), (59, 50), -22, 0, 360, (31, 37, 34), -1)
        cv2.ellipse(image, (480, 128), (54, 45), -22, 0, 360, (77, 170, 248), -1)
    if caption:
        cv2.putText(image, "42x Fragmento Solar", (327, 221), 0, 1.02, (17, 18, 22), 9)
        cv2.putText(image, "42x Fragmento Solar", (327, 221), 0, 1.02, (247,) * 3, 3)
    return image


def synthetic_case(name: str) -> tuple[Image, FishingPhase]:
    if name in ("other_reward", "caption_only", "icon_only"):
        phase = FishingPhase.REWARD if name == "other_reward" else FishingPhase.UNKNOWN
        return synthetic_reward(
            icon=name != "caption_only", caption=name != "icon_only"
        ), phase
    if name == "new_background":
        crop = read_image(ROOT / "assets/fishing/reeling.png")
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 1] <= 85) & (hsv[:, :, 2] >= 160)) | (hsv[:, :, 2] <= 88)
        image = np.full((1080, 1920, 3), (53, 126, 174), dtype=np.uint8)
        tile = image[816:877, 735:1072]
        tile[mask] = crop[mask]
        return image, FishingPhase.REELING
    if name == "ambiguous":
        image = read_image(REFERENCES / "reward.png")
        reeling = read_image(REFERENCES / "reeling.png")
        image[870:1022, 640:1515] = reeling[870:1022, 640:1515]
        return image, FishingPhase.UNKNOWN
    source, phase = {
        "small_ready": ("ready", FishingPhase.IDLE),
        "large_reeling": ("reeling", FishingPhase.REELING),
        "low_resolution": ("perfect", FishingPhase.CASTING),
        "dark_perfect": ("perfect", FishingPhase.CASTING),
        "low_contrast": ("reeling", FishingPhase.REELING),
        "small_reward": ("reward", FishingPhase.REWARD),
    }[name]
    view = read_image(REFERENCES / f"{source}.png")
    if name == "small_ready":
        view = zoom(view, 0.80, 155, 55)
    elif name == "large_reeling":
        view = zoom(view, 1.22, -105, -100)
    elif name == "low_resolution":
        view = cast(Image, cv2.resize(view, (640, 360), interpolation=cv2.INTER_AREA))
    elif name == "small_reward":
        view = zoom(view, 0.85, 15, 0)
    else:
        gain, offset = (0.81, -17) if name == "dark_perfect" else (0.56, 60)
        view = np.clip(view.astype(np.float32) * gain + offset, 0, 255).astype(np.uint8)
    return view, phase


@pytest.mark.parametrize(
    "case",
    [
        "small_ready",
        "large_reeling",
        "low_resolution",
        "dark_perfect",
        "low_contrast",
        "small_reward",
        "new_background",
        "other_reward",
        "caption_only",
        "icon_only",
        "ambiguous",
    ],
)
def test_synthetic_variations(detector: AdaptiveFishingPerception, case: str) -> None:
    image, phase = synthetic_case(case)
    observation = detector.scan(Frame(0, 0, image))
    assert observation.phase is phase, observation.signals
    if case == "ambiguous":
        assert observation.reason == "conflicting_patterns"
    if case == "large_reeling":
        assert observation.reason == "reeling_with_stop"
        context = detector.scan_profiled(
            Frame(0, 0, image),
            detectors=("reeling", "stop", "ready", "escape", "reward"),
        ).observation
        assert context.phase is FishingPhase.REELING
        assert context.reason == "reeling_with_stop"
        assert {signal.name for signal in context.signals} == {
            "escape",
            "ready",
            "reeling",
            "reward",
            "stop",
        }


def test_adaptive_controller_replay_context(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from autofarm.fishing_agent import Calibration, WindowGeometry
    from autofarm.fishing_agent_cli import main

    video = tmp_path / "adaptive.mp4"
    calibration = tmp_path / "point.json"
    settings = tmp_path / "settings.json"
    window = WindowGeometry(
        left=0, top=0, width=960, height=540, frame_width=960, frame_height=540
    )
    Calibration(window=window, x=480, y=320).save(calibration)
    settings.write_text('{"cast_hold_ms":100,"bite_timeout_ms":500}', encoding="utf-8")
    images = {path.stem: read_image(path) for path in REFERENCES.glob("*.png")}
    images["ambiguous"], _ = synthetic_case("ambiguous")
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter.fourcc(*"mp4v"), 20, (960, 540)
    )
    assert writer.isOpened()
    try:
        for key in (
            "ambiguous",
            "ready",
            "reward",
            "perfect",
            "perfect",
            "perfect",
            "reeling",
            "reeling",
            "ambiguous",
            "reward",
            "reward",
        ):
            writer.write(
                cv2.resize(images[key], (960, 540), interpolation=cv2.INTER_AREA)
            )
    finally:
        writer.release()
    assert (
        main(
            [
                "replay",
                str(video),
                "--patterns",
                str(PROFILE),
                "--calibration",
                str(calibration),
                "--config",
                str(settings),
                "--window",
                "0",
                "0",
                "960",
                "540",
                "960",
                "540",
            ]
        )
        == 0
    )
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    events = {
        name: [tick["timestamp_ns"] for tick in rows if tick["reason"] == name]
        for name in (
            "cycle_started",
            "cast_released",
            "perfect_confirmed",
            "bite_confirmed",
            "reward_confirmed",
        )
    }
    assert events == {
        "cycle_started": [50_000_000],
        "cast_released": [150_000_000],
        "perfect_confirmed": [200_000_000],
        "bite_confirmed": [300_000_000],
        "reward_confirmed": [450_000_000],
    }
    assert rows[-1]["completed"] == 1 and rows[-1]["execution_mode"] == "simulation"
