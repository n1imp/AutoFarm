import os
from pathlib import Path
from time import perf_counter_ns, sleep

import pytest

from autofarm.actions import SafetyController
from autofarm.fishing_agent import (
    AgentState,
    Calibration,
    FishingIntent,
    FishingSettings,
    WindowGeometry,
)
from autofarm.fishing_bench import ROOT, scene_images
from autofarm.fishing_ipc import SessionScope, controller_process
from autofarm.fishing_patterns import AdaptiveFishingPerception
from autofarm.frames import Frame
from autofarm.models import FishingObservation, FishingPhase

WINDOW = WindowGeometry(
    left=10, top=20, width=320, height=180, frame_width=320, frame_height=180
)
POINT = Calibration(window=WINDOW, x=160, y=90)
READY = FishingObservation(FishingPhase.IDLE, "test", ())


def test_process_returns_actions_and_obeys_the_local_stop() -> None:
    safety = SafetyController()
    with controller_process() as worker:
        assert worker.pid != os.getpid()
        worker.start(FishingSettings(bite_timeout_ms=4000), POINT, safety)
        tick = worker.step(WINDOW, READY)
        assert tick.actions == (
            FishingIntent("position", (170, 110)),
            FishingIntent("left_down"),
        )
        assert worker.state == AgentState.CHARGING
        assert worker.next_due_ns > tick.timestamp_ns
        safety.stop("focus_lost")
        tick = worker.step(WINDOW, READY)
        assert tick.state == AgentState.PAUSED and tick.aborted == 1
        assert tick.actions == (FishingIntent("left_up"),)
        assert not worker.step(WINDOW, READY).actions


def test_scope_records_reported_authorization_without_verifying_session() -> None:
    scope = SessionScope.model_validate_json(
        Path("examples/fishing_session.json").read_bytes()
    )
    assert scope.place_id == 107778070777162
    assert scope.universe_id == 10563114921
    assert scope.experience == "Steal An Egg"
    assert scope.authorization_reported
    assert not scope.authorization_verified and not scope.test_instance_verified
    assert scope.test_instance_id is None


def test_closed_controller_channel_does_not_return_actions() -> None:
    with controller_process() as worker:
        worker.start(FishingSettings(bite_timeout_ms=4000), POINT, SafetyController())
    with pytest.raises(OSError, match="controlador"):
        worker.step(WINDOW, READY)


def test_reference_frames_drive_consecutive_cycles_through_the_pipe() -> None:
    scenes = scene_images()
    detector = AdaptiveFishingPerception.load(ROOT / "examples/fishing_patterns.json")
    geometry = WINDOW.model_copy(update={"frame_width": 960, "frame_height": 540})
    point = Calibration(window=geometry, x=POINT.x, y=POINT.y)
    observations = {
        name: detector.scan(Frame(index, 0, image))
        for index, (name, image) in enumerate(scenes.items())
    }
    with controller_process() as worker:
        worker.start(
            FishingSettings(
                bite_timeout_ms=4000, cast_hold_ms=10, post_reward_delay_ms=0
            ),
            point,
            SafetyController(),
        )
        for completed in range(1, 3):
            if completed > 1:
                assert (
                    worker.step(geometry, observations["ready"]).state
                    == AgentState.COOLDOWN
                )
                assert (
                    worker.step(geometry, observations["ready"]).state
                    == AgentState.READY
                )
            tick = worker.step(geometry, observations["ready"])
            assert tick.state == AgentState.CHARGING
            sleep(max(0, worker.next_due_ns - perf_counter_ns()) / 1_000_000_000)
            assert worker.step(geometry, observations["blank"]).actions == (
                FishingIntent("left_up"),
            )
            assert (
                worker.step(geometry, observations["perfect"]).state
                == AgentState.WAITING_FOR_BITE
            )
            assert (
                worker.step(geometry, observations["reeling"]).reason
                == "bite_confirmed"
            )
            assert (
                worker.step(geometry, observations["reward"]).reason
                == "reward_confirmed"
            )
            assert worker.completed == completed and worker.failed == 0
