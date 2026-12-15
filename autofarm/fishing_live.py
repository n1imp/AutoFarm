import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

from autofarm.actions import SafetyController
from autofarm.fishing import write_png
from autofarm.fishing_agent import (
    NS_PER_MS,
    NS_PER_SECOND,
    AgentState,
    FishingController,
    FishingSettings,
    WindowGeometry,
)
from autofarm.fishing_agent_cli import SimulationClock
from autofarm.fishing_patterns import ALL_DETECTORS, AdaptiveFishingPerception, Detector
from autofarm.frames import Frame, FrameSource, ScreenFrameSource
from autofarm.models import AMBIGUOUS_FISHING_PATTERN, FishingPhase, PixelBox
from autofarm.release_paths import example_default

CONTEXT: dict[AgentState, tuple[tuple[Detector, ...], tuple[FishingPhase, ...]]] = {
    AgentState.READY: (
        ("ready", "charging", "perfect", "reeling", "stop"),
        (FishingPhase.CHARGING, FishingPhase.CASTING, FishingPhase.REELING),
    ),
    AgentState.WAITING_FOR_BITE: (
        ("reeling", "stop", "escape"),
        (FishingPhase.REELING, FishingPhase.RECOVERY),
    ),
    AgentState.REELING: (
        ("reeling", "stop", "ready", "escape", "reward"),
        (FishingPhase.IDLE, FishingPhase.RECOVERY, FishingPhase.REWARD),
    ),
    AgentState.REWARD: (("ready", "reeling", "stop", "reward"), (FishingPhase.IDLE,)),
    AgentState.COOLDOWN: (("ready", "reeling", "stop", "reward"), (FishingPhase.IDLE,)),
    AgentState.RECOVERY: (
        ("ready", "reeling", "stop", "escape", "reward"),
        (FishingPhase.IDLE, FishingPhase.RECOVERY, FishingPhase.REWARD),
    ),
}


def run_live(
    source: FrameSource,
    detector: AdaptiveFishingPerception,
    settings: FishingSettings,
    output: Path,
    *,
    max_frames: int | None = None,
    crop: PixelBox | None = None,
) -> int:
    clock = SimulationClock()
    safety = SafetyController()
    controller = FishingController(settings, None, clock, safety, manual=True)
    last_start = first_timestamp = None
    last_saved = -5 * NS_PER_SECOND
    preceding_visual = None
    reason = "capture_finished"
    frames = 0
    snapshots = 0
    code = 0
    try:
        journal = (output / "observations.jsonl").open("x", encoding="utf-8")
    except BaseException:
        source.close()
        raise
    with journal:

        def publish(record: dict[str, object]) -> None:
            line = json.dumps(record, separators=(",", ":"))
            journal.write(line + "\n")
            journal.flush()
            print(line, flush=True)

        try:
            with source:
                while safety.reason is None and (
                    max_frames is None or frames < max_frames
                ):
                    started = perf_counter_ns()
                    frame = source.read()
                    captured = perf_counter_ns()
                    if frame is None:
                        break
                    frame_height, frame_width = frame.image.shape[:2]
                    height, width = frame_height, frame_width
                    left, top = 0, 0
                    if crop is not None:
                        left, top, w, h = crop
                        if not (
                            0 <= left < left + w <= width
                            and 0 <= top < top + h <= height
                        ):
                            raise ValueError("Recorte fora dos limites do monitor")
                        frame = Frame(
                            frame.index,
                            frame.timestamp_ns,
                            frame.image[top : top + h, left : left + w],
                        )
                        width, height = w, h
                    cropped = perf_counter_ns()
                    first_timestamp = (
                        frame.timestamp_ns
                        if first_timestamp is None
                        else first_timestamp
                    )
                    elapsed = frame.timestamp_ns - first_timestamp
                    clock.sleep_ns(elapsed - clock.now_ns())
                    detectors, verify = CONTEXT.get(
                        controller.state, (ALL_DETECTORS, ())
                    )
                    if frames % 20 == 0:
                        detectors, verify = ALL_DETECTORS, ()
                    scan_started = perf_counter_ns()
                    scan = detector.scan_profiled(
                        frame, detectors=detectors, verify=verify
                    )
                    before_decision = perf_counter_ns()
                    geometry = WindowGeometry(
                        left=left,
                        top=top,
                        width=width,
                        height=height,
                        frame_width=frame_width,
                        frame_height=frame_height,
                    )
                    observation = scan.observation
                    status = controller.step(geometry, observation)
                    finished = perf_counter_ns()
                    frames += 1
                    signals = observation.signals
                    detector_status: dict[str, str] = dict.fromkeys(
                        detector.detectors, "not_evaluated"
                    )
                    detector_status.update(
                        (signal.name, "matched" if signal.box else "absent")
                        for signal in signals
                    )
                    full = len(signals) == len(detector.detectors)
                    ambiguous = observation.reason == AMBIGUOUS_FISHING_PATTERN
                    inconsistency = observation.reason if ambiguous else None
                    if (
                        observation.phase is FishingPhase.REWARD
                        and status.previous_state
                        in (
                            AgentState.READY,
                            AgentState.WAITING_FOR_BITE,
                        )
                    ):
                        inconsistency = "reward_without_observed_reeling"
                    if observation.phase is FishingPhase.REWARD and (
                        status.previous_state is AgentState.RECOVERY
                        or status.reason == "reward_timeout"
                    ):
                        inconsistency = "reward_outside_cycle"
                    if (
                        observation.phase is FishingPhase.IDLE
                        and status.previous_state is AgentState.REELING
                    ):
                        inconsistency = "ready_without_reward"
                    visual = None
                    if (
                        full
                        or ambiguous
                        or observation.phase is not FishingPhase.UNKNOWN
                    ):
                        visual = (observation.phase, observation.reason)
                    snapshot = None
                    if (
                        status.reason
                        or status.previous_state != status.state
                        or (visual is not None and visual != preceding_visual)
                        or elapsed - last_saved >= 5 * NS_PER_SECOND
                    ):
                        snapshot = f"frame-{frame.index:06d}.png"
                        write_png(output / snapshot, frame.image)
                        snapshots += 1
                        last_saved = elapsed
                    if visual is not None:
                        preceding_visual = visual
                    interval = (
                        finished - started
                        if last_start is None
                        else started - last_start
                    )
                    last_start = started
                    publish(
                        {
                            "event": "live_observation",
                            "execution_mode": "simulation",
                            "frame": frame.index,
                            "size": [width, height],
                            "timestamp_ns": elapsed,
                            "state": status.state,
                            "controller": asdict(status),
                            "observed_cycles": status.cycle,
                            "visual_event": observation.phase,
                            "visual_reason": observation.reason,
                            "ambiguous": ambiguous,
                            "inconsistency": inconsistency,
                            "coverage": "full" if full else "context",
                            "active_detectors": [signal.name for signal in signals],
                            "detector_status": detector_status,
                            "signals": [asdict(signal) for signal in signals],
                            "snapshot": snapshot,
                            "fps": NS_PER_SECOND / max(1, interval),
                            "latency_ms": (finished - started) / NS_PER_MS,
                            "timing_ms": {
                                "capture": (captured - started) / NS_PER_MS,
                                "preprocessing": (
                                    cropped - captured + scan.preprocessing_ns
                                )
                                / NS_PER_MS,
                                "recognition": scan.recognition_ns / NS_PER_MS,
                                "decision": (
                                    scan_started - cropped + finished - before_decision
                                )
                                / NS_PER_MS,
                            },
                        }
                    )
            if max_frames is not None and frames == max_frames:
                reason = "frame_limit"
        except KeyboardInterrupt:
            reason, code = "operator", 130
        except Exception:
            reason = "runtime_error"
            raise
        finally:
            end = controller.stop(reason)
            publish(
                {
                    "event": "live_summary",
                    "execution_mode": "simulation",
                    "frames": frames,
                    "snapshots": snapshots,
                    "state": end.state,
                    "reason": end.reason,
                    "observed_cycles": end.cycle,
                    "controller": asdict(end),
                }
            )
    return code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diagnóstico visual de pesca com captura MSS"
    )
    parser.add_argument(
        "--patterns", type=Path, default=example_default("fishing_patterns.json")
    )
    parser.add_argument(
        "--config", type=Path, default=example_default("fishing_agent.json")
    )
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument(
        "--output", type=Path, required=True, help="diretório novo para evidências"
    )
    parser.add_argument("--frames", type=int, help="limite opcional de quadros")
    parser.add_argument(
        "--crop", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT")
    )
    args = parser.parse_args(argv)
    try:
        if args.monitor < 1:
            raise ValueError("O índice do monitor deve ser positivo")
        if args.frames is not None and args.frames < 1:
            raise ValueError("O limite de quadros deve ser positivo")
        crop = None
        if args.crop is not None:
            left, top, width, height = args.crop
            if min(left, top) < 0 or min(width, height) < 1:
                raise ValueError("Recorte inválido")
            crop = left, top, width, height
        detector = AdaptiveFishingPerception.load(args.patterns)
        settings = FishingSettings.model_validate_json(args.config.read_bytes())
        output: Path = args.output
        metadata = {
            "started_utc": datetime.now(UTC).isoformat(),
            "source": "mss",
            "profile": str(args.patterns),
            "profile_sha256": sha256(args.patterns.read_bytes()).hexdigest(),
            "settings": settings.model_dump(),
            "monitor": args.monitor,
            "crop": crop,
            "execution_mode": "simulation",
        }
        source = ScreenFrameSource(args.monitor)
        try:
            output.mkdir(parents=True)
            (output / "session.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
        except BaseException:
            source.close()
            raise
        return run_live(
            source,
            detector,
            settings,
            output,
            max_frames=args.frames,
            crop=crop,
        )
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(json.dumps({"event": "error", "message": str(error)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
