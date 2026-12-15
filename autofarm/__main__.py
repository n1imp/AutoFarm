import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from functools import partial
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

from pydantic import ValidationError

from autofarm.actions import SafetyController
from autofarm.config import Config, Scenario, load_config
from autofarm.fishing import ImageFrameSource, write_diagnostic
from autofarm.fishing_patterns import load_detector
from autofarm.frames import Frame, FrameSource, ScreenFrameSource, VideoFrameSource
from autofarm.models import FishingObservation, WorldState
from autofarm.runtime import TickTelemetry, replay


def positive_int(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("O limite de quadros deve ser maior que zero")
    return count


def emit_tick(tick: TickTelemetry) -> None:
    observation = asdict(tick.observation)
    record: dict[str, object] = {
        "event": "tick",
        "observation": observation,
        "actions": [intent.model_dump(mode="json") for intent in tick.actions],
    }
    if tick.observation.fishing is None:
        del observation["fishing"]
        record.update(
            fps=tick.fps,
            latency_ms=tick.latency_ms,
            cpu_percent=tick.cpu_percent,
            rss_bytes=tick.rss_bytes,
        )
    print(json.dumps(record), flush=True)


def fishing_session(
    args: argparse.Namespace,
    config: Config,
    safety: SafetyController,
) -> WorldState:
    paths: list[Path] = args.paths
    is_video = args.input == "video"
    if is_video and len(paths) != 1:
        raise ValueError("O replay de vídeo exige exatamente um arquivo")
    adaptive = args.patterns is not None
    detector = load_detector(
        args.patterns if adaptive else args.profile, adaptive=adaptive
    )
    timings: list[int] = []

    def measure(frame: Frame) -> FishingObservation:
        start = perf_counter_ns()
        observation = detector.scan(frame)
        timings.append(max(1, perf_counter_ns() - start))
        return observation

    diagnostics: Path | None = args.diagnostics
    if diagnostics is not None:
        diagnostics.mkdir(parents=True)
    source = VideoFrameSource(paths[0]) if is_video else ImageFrameSource(paths)
    with source:
        world = replay(
            source,
            config,
            safety,
            emit_tick,
            paced=False,
            max_frames=args.frames,
            perceive_fishing=measure if args.benchmark else detector.scan,
            diagnose_fishing=partial(write_diagnostic, diagnostics)
            if diagnostics
            else None,
        )
    if timings:
        p95 = (
            quantiles(timings, n=100, method="inclusive")[94]
            if len(timings) > 1
            else timings[0]
        )
        print(
            json.dumps(
                {
                    "event": "benchmark",
                    "operation": "fishing_perception",
                    "samples": len(timings),
                    "p50_ms": median(timings) / 1e6,
                    "p95_ms": p95 / 1e6,
                    "fps": len(timings) * 1e9 / sum(timings),
                }
            ),
            file=sys.stderr,
        )
    return world


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        from autofarm.gui import main as open_gui

        return open_gui()
    if getattr(sys, "frozen", False):
        from autofarm.release_paths import ReleasePaths

        ReleasePaths.current().prepare_examples()
    if arguments[0] in ("agent", "simulate", "diagnose", "report", "foreground"):
        from autofarm import (
            anticheat_report,
            fishing_agent_cli,
            fishing_foreground,
            fishing_live,
            fishing_virtual,
        )

        commands = {
            "agent": fishing_agent_cli.main,
            "simulate": fishing_virtual.main,
            "diagnose": fishing_live.main,
            "report": anticheat_report.main,
            "foreground": fishing_foreground.main,
        }
        return commands[arguments[0]](arguments[1:]) or 0

    parser = argparse.ArgumentParser(
        description="Captura visual local e simulação de ações"
    )
    parser.add_argument("--config", type=Path, help="arquivo JSON de configuração")
    parser.add_argument("--frames", type=positive_int, help="máximo de quadros")
    modes = parser.add_subparsers(dest="mode", required=True)
    video = modes.add_parser("video", help="decodifica um vídeo local")
    video.add_argument("path", type=Path)
    video.add_argument(
        "--scenario", type=Path, help="arquivo JSON de intenções simuladas"
    )
    video.add_argument(
        "--unpaced", action="store_true", help="executa sem limitar o FPS"
    )
    modes.add_parser("screen", help="captura a tela sem enviar entradas")
    fishing = modes.add_parser(
        "fishing", help="reconhece a pescaria em arquivos locais"
    )
    detector = fishing.add_mutually_exclusive_group(required=True)
    detector.add_argument("--profile", type=Path, help="perfil visual JSON")
    detector.add_argument("--patterns", type=Path, help="perfil adaptativo JSON")
    fishing.add_argument(
        "--diagnostics", type=Path, help="nova pasta para PNGs anotados"
    )
    fishing.add_argument(
        "--benchmark", action="store_true", help="mede a percepção em stderr"
    )
    fishing.add_argument("input", choices=("video", "images"))
    fishing.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args(arguments)

    safety = SafetyController()
    try:
        config = Config() if args.config is None else load_config(args.config)
        if args.mode == "fishing":
            world = fishing_session(args, config, safety)
        else:
            scenario = None
            paced = True
            source: FrameSource
            if args.mode == "video":
                if args.scenario is not None:
                    scenario = Scenario.model_validate_json(args.scenario.read_bytes())
                paced = not args.unpaced
                source = VideoFrameSource(args.path)
            else:
                source = ScreenFrameSource(config.monitor)
            with source:
                world = replay(
                    source,
                    config,
                    safety,
                    emit_tick,
                    scenario=scenario,
                    paced=paced,
                    max_frames=args.frames,
                )
    except KeyboardInterrupt:
        print(
            json.dumps({"event": "stopped", "reason": safety.stop("operator")}),
            flush=True,
        )
        return 130
    except ValidationError as error:
        print(
            json.dumps(
                {
                    "event": "error",
                    "type": type(error).__name__,
                    "validation": error.errors(
                        include_input=False, include_context=False, include_url=False
                    ),
                }
            ),
            file=sys.stderr,
        )
        return 1
    except Exception as error:
        print(
            json.dumps(
                {
                    "event": "error",
                    "type": type(error).__name__,
                    "message": str(error),
                }
            ),
            file=sys.stderr,
        )
        return 1

    reason = safety.reason
    frame_count = 0 if world.observation is None else world.observation.frame_index + 1
    print(
        json.dumps(
            {
                "event": "completed" if reason is None else "stopped",
                "reason": reason,
                "frames": frame_count,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
