import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path

from autofarm.actions import SafetyController
from autofarm.config import Config
from autofarm.fishing_agent import (
    NS_PER_MS,
    AgentState,
    AgentTick,
    Calibration,
    FishingController,
    FishingSettings,
    StochasticFishingController,
    WindowGeometry,
)
from autofarm.fishing_patterns import load_detector
from autofarm.fishing_simulation_core import SimulationClock as SimulationClock
from autofarm.frames import VideoFrameSource
from autofarm.models import FishingObservation, FishingPhase
from autofarm.runtime import TickTelemetry, replay


def emit_tick(tick: AgentTick, *, event: str = "agent_tick") -> None:
    print(json.dumps({"event": event, "execution_mode": "simulation", **asdict(tick)}))


def simulate(
    agent: FishingController,
    clock: SimulationClock,
    window: WindowGeometry,
    cycles: int,
    emit: Callable[[AgentTick], None],
) -> None:
    quick_click = FishingObservation(FishingPhase.REELING, "simulated_cue", ())
    reward = FishingObservation(FishingPhase.REWARD, "simulated_cue", ())
    reward_at = None
    while agent.completed < cycles:
        observation = None
        if agent.state is AgentState.WAITING_FOR_BITE:
            observation = quick_click
        else:
            clock.sleep_ns(agent.next_due_ns - clock.now_ns())
            if agent.state is AgentState.REELING and clock.now_ns() == reward_at:
                observation = reward
        previous_cycle = agent.cycle
        tick = agent.step(window, observation)
        if tick.cycle != previous_cycle and isinstance(
            agent, StochasticFishingController
        ):
            draw = agent.simulation_draw
            if draw is not None:
                print(json.dumps(draw, separators=(",", ":")))
        if tick.reason == "bite_confirmed":
            reward_at = (
                tick.timestamp_ns + agent.settings.reeling_duration_ms * NS_PER_MS
            )
        emit(tick)
        if tick.state in (
            AgentState.UNCALIBRATED,
            AgentState.PAUSED,
            AgentState.RECOVERY,
        ):
            break


def replay_recording(
    args: argparse.Namespace,
    agent: FishingController,
    clock: SimulationClock,
    window: WindowGeometry,
    safety: SafetyController,
) -> None:
    adaptive = args.patterns is not None
    detector = load_detector(
        args.patterns if adaptive else args.profile, adaptive=adaptive
    )
    confirmed_cycle = 0

    def on_frame(tick: TickTelemetry) -> None:
        nonlocal confirmed_cycle
        frame = tick.observation
        clock.sleep_ns(frame.timestamp_ns - clock.now_ns())
        geometry = window.model_copy(
            update={
                "frame_width": frame.width,
                "frame_height": frame.height,
            }
        )
        status = agent.step(geometry, frame.fishing)
        if (
            adaptive
            and frame.fishing
            and frame.fishing.perfect
            and status.state is AgentState.WAITING_FOR_BITE
            and status.cycle != confirmed_cycle
        ):
            confirmed_cycle = status.cycle
            status = replace(status, reason="perfect_confirmed")
        if status.state is AgentState.UNCALIBRATED:
            safety.stop(status.reason or "calibration_required")
        if (
            status.actions
            or status.reason
            or status.previous_state != status.state
            or status.state is AgentState.UNCALIBRATED
        ):
            emit_tick(status)

    with VideoFrameSource(args.path) as source:
        replay(
            source,
            Config(),
            safety,
            on_frame,
            paced=False,
            perceive_fishing=detector.scan,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Controlador de pesca em simulação local"
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    calibrate = modes.add_parser(
        "calibrate", help="registra um ponto validado manualmente"
    )
    calibrate.add_argument("path", type=Path)
    calibrate.add_argument(
        "--point", type=int, nargs=2, required=True, metavar=("X", "Y")
    )
    virtual = modes.add_parser(
        "simulate", help="simula ciclos com sinais e relógio virtuais"
    )
    virtual.add_argument("--cycles", type=int, required=True)
    virtual.add_argument(
        "--simulation-profile", choices=("original", "stochastic"), default="original"
    )
    virtual.add_argument("--seed", type=int, help="seed do perfil stochastic")
    recording = modes.add_parser("replay", help="usa sinais visuais de um vídeo local")
    recording.add_argument("path", type=Path)
    detector = recording.add_mutually_exclusive_group(required=True)
    detector.add_argument("--profile", type=Path)
    detector.add_argument("--patterns", type=Path)
    for mode in (calibrate, virtual, recording):
        mode.add_argument(
            "--window",
            type=int,
            nargs=6,
            required=True,
            metavar=("LEFT", "TOP", "WIDTH", "HEIGHT", "FRAME_W", "FRAME_H"),
        )
    for mode in (virtual, recording):
        mode.add_argument("--config", type=Path, required=True)
        mode.add_argument("--calibration", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "simulate" and args.seed is not None:
        if args.simulation_profile != "stochastic":
            virtual.error("--seed requer --simulation-profile stochastic")

    try:
        left, top, width, height, frame_width, frame_height = args.window
        window = WindowGeometry(
            left=left,
            top=top,
            width=width,
            height=height,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        if args.mode == "calibrate":
            point = Calibration(window=window, x=args.point[0], y=args.point[1])
            point.save(args.path)
            print(json.dumps({"event": "calibration_saved", "path": str(args.path)}))
            return 0
        if args.mode == "simulate" and args.cycles < 1:
            raise ValueError("O número de ciclos deve ser positivo")
        settings = FishingSettings.model_validate_json(args.config.read_bytes())
        calibration = Calibration.load(args.calibration) if args.calibration else None
        clock = SimulationClock()
        safety = SafetyController()
        agent: FishingController
        if args.mode == "simulate":
            agent = StochasticFishingController(
                settings,
                calibration,
                clock,
                safety,
                stochastic_enabled=args.simulation_profile == "stochastic",
                custom_seed=args.seed,
            )
        else:
            agent = FishingController(settings, calibration, clock, safety)
        reason = "session_completed"
        try:
            if args.mode == "simulate":
                simulate(agent, clock, window, args.cycles, emit_tick)
                if agent.completed != args.cycles:
                    reason = "simulation_incomplete"
                    return 1
            else:
                replay_recording(args, agent, clock, window, safety)
                if safety.reason in ("calibration_required", "geometry_changed"):
                    return 1
        except KeyboardInterrupt:
            reason = "operator"
            return 130
        except Exception:
            reason = "runtime_error"
            raise
        finally:
            emit_tick(agent.stop(reason), event="agent_summary")
    except Exception as error:
        print(json.dumps({"event": "error", "message": str(error)}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
