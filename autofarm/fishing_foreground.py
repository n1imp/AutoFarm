"""Runtime de pesca em primeiro plano para uma janela externa autorizada."""

import argparse
import json
import signal
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic, perf_counter_ns, sleep
from typing import Literal, cast

import cv2
import numpy as np
from mss import MSS

from autofarm.__main__ import positive_int
from autofarm.actions import SafetyController
from autofarm.fishing import Image
from autofarm.fishing_agent import (
    AgentState,
    AgentTick,
    Calibration,
    FishingController,
    FishingParameters,
    WindowGeometry,
)
from autofarm.fishing_patterns import AdaptiveFishingPerception
from autofarm.foreground import ForegroundExecutor, Point
from autofarm.frames import Frame
from autofarm.models import FishingObservation, FishingPhase
from autofarm.release_paths import example_default
from autofarm.runtime import MonotonicClock
from autofarm.win32_context import desktops
from autofarm.win32_mouse import Win32Mouse

MAX_REELING_FRAME_AGE_NS = 600_000_000
CAPTURE_PAUSE_NS = 15_000_000
CAST_CAPTURE_GUARD_NS = 150_000_000
GUARD_POLL_NS = 5_000_000
DEADLINE_WAKE_MARGIN_NS = 2_000_000


class ForegroundFishingSettings(FishingParameters):
    execution_mode: Literal["foreground"]


@dataclass
class ForegroundProgress:
    size: Point
    controller: FishingController | None = None
    frames: int = 0


def session_counts(
    tick: AgentTick | None, without_reward: int = 0
) -> dict[str, object]:
    completed = tick.completed if tick else 0
    return {
        "attempts": tick.cycle if tick else 0,
        "completed": completed,
        "without_reward": without_reward,
        "rewards": {"Recompensa genérica": completed} if completed else {},
    }


def operator_stop(mouse: Win32Mouse, cancelled: Callable[[], bool]) -> str | None:
    if cancelled():
        return "cancelled"
    if mouse.escape_pressed():
        return "emergency"
    return None


def run_foreground(
    mouse: Win32Mouse,
    capture: MSS,
    detector: AdaptiveFishingPerception,
    settings: ForegroundFishingSettings,
    point: Point,
    publish: Callable[[dict[str, object]], None],
    *,
    cycles: int,
    timeout: float,
    cancelled: Callable[[], bool],
    close_requested: Callable[[], bool] | None = None,
    stochastic_enabled: bool = False,
    custom_seed: int | None = None,
    progress: ForegroundProgress | None = None,
    pause_requested: Callable[[], bool] | None = None,
) -> int:
    if not isinstance(settings, ForegroundFishingSettings):
        raise ValueError("O runtime nativo exige execution_mode='foreground'")
    safety = SafetyController()
    controller = progress.controller if progress is not None else None
    box: tuple[int, int, int, int] | None = None
    screen_point: Point | None = None
    frames = progress.frames if progress is not None else 0
    deadline = monotonic() + timeout
    report_counts = progress is not None or settings.continue_without_reward

    def guard() -> str | None:
        if close_requested is not None and close_requested():
            return "target_close_requested"
        if reason := operator_stop(mouse, cancelled) or mouse.foreground_error():
            return reason
        if box is not None and mouse.client_box() != box:
            return "geometry_changed"
        if monotonic() >= deadline:
            return "timeout"
        if pause_requested is not None and pause_requested():
            return "operator_pause"
        return None

    def anchor() -> Point | None:
        # Uma geometria nova invalida o ponto absoluto antigo.
        if screen_point is not None and mouse.foreground_error() is None:
            try:
                if mouse.client_box() == box:
                    return screen_point
            except OSError:
                pass
        return None

    executor = ForegroundExecutor(
        mouse,
        safety,
        stop_requested=guard,
        anchor=anchor if progress is not None else None,
    )

    def check() -> bool:
        # Uma chamada vazia verifica a guarda e só envia solturas pendentes.
        executor.execute(())
        return safety.reason is None

    def publish_actions() -> None:
        for action in executor.drain_events():
            publish({"event": "execution", **asdict(action)})

    scans = ThreadPoolExecutor(max_workers=1)
    try:
        if check():
            box = mouse.client_box()
            left, top, width, height = box
            geometry = WindowGeometry(
                left=left,
                top=top,
                width=width,
                height=height,
                frame_width=width,
                frame_height=height,
            )
            calibration = (
                Calibration(window=geometry, x=point[0], y=point[1])
                if progress is None or (width, height) == progress.size
                else None
            )
            screen_point = (left + point[0], top + point[1])
            if calibration is None:
                safety.stop("geometry_changed")
            elif mouse.pressed_buttons():
                safety.stop("button_already_pressed")
            elif (rejection := mouse.validate(screen_point)) is not None:
                safety.stop(rejection)
            else:
                clock = MonotonicClock()
                if controller is not None:
                    controller.resume_foreground(calibration, safety)
                elif stochastic_enabled:
                    from autofarm.fishing_agent import StochasticFishingController

                    controller = StochasticFishingController(
                        settings,
                        calibration,
                        clock,
                        safety,
                        require_visual_cues=True,
                        stochastic_enabled=True,
                        custom_seed=custom_seed,
                    )
                else:
                    controller = FishingController(
                        settings,
                        calibration,
                        clock,
                        safety,
                        require_visual_cues=True,
                    )
                publish(
                    {"event": "calibrated", "calibration": calibration.model_dump()}
                )
                if progress is not None:
                    progress.controller = controller
                    publish({"event": "session_state", "state": "running"})
            region = {"left": left, "top": top, "width": width, "height": height}
            pending: Future[FishingObservation] | None = None
            observation: FishingObservation | None = None
            started = captured = observed_at = next_capture = 0

            def can_submit_click() -> bool:
                return perf_counter_ns() - observed_at < MAX_REELING_FRAME_AGE_NS and (
                    pending is None or not pending.done()
                )

            while controller is not None and check():
                frame_ready = pending is not None and pending.done()
                if frame_ready:
                    assert pending is not None
                    observation = pending.result()
                    observed_at = captured
                    pending = None
                    frames += 1

                now = perf_counter_ns()
                reeling = controller.state is AgentState.REELING
                timed = controller.state in (AgentState.CHARGING, AgentState.REELING)
                if frame_ready or (timed and now >= controller.next_due_ns):
                    if not check():
                        break
                    if (
                        reeling
                        and not frame_ready
                        and pending is not None
                        and pending.done()
                    ):
                        continue
                    fresh = (
                        observation
                        if now - observed_at < MAX_REELING_FRAME_AGE_NS
                        else None
                    )
                    # Entre quadros, só REELING pode autorizar um novo clique.
                    if (
                        not frame_ready
                        and fresh is not None
                        and (not reeling or fresh.phase is not FishingPhase.REELING)
                    ):
                        fresh = None
                    previous_counts = (
                        controller.cycle,
                        controller.completed,
                        controller.without_reward,
                    )
                    tick = controller.step(geometry, fresh)
                    for action in tick.actions:
                        if progress is not None and action.kind == "position":
                            # O movimento acompanha o botão na mesma chamada SendInput.
                            continue
                        if not executor.execute(
                            (action,),
                            submission_allowed=(
                                can_submit_click
                                if action.kind == "left_click"
                                else None
                            ),
                        ):
                            break
                        if action.kind == "left_click":
                            controller.note_reeling_click_submission(perf_counter_ns())
                        if action.kind == "left_down":
                            controller.note_cast_press_submission(perf_counter_ns())
                        if action.kind == "position":
                            # SendInput confirma a fila antes de o cursor se mover.
                            move_deadline = monotonic() + 0.25
                            while check() and mouse.cursor_pos() != action.point:
                                if monotonic() >= move_deadline:
                                    safety.stop("position_unconfirmed")
                                    break
                                sleep(0.005)
                    publish_actions()
                    missed = controller.without_reward
                    if report_counts and missed != previous_counts[2]:
                        publish(
                            {
                                "event": "attempt_without_reward",
                                "cycle": tick.cycle,
                                "reason": tick.reason,
                            }
                        )
                    if report_counts and previous_counts != (
                        tick.cycle,
                        tick.completed,
                        missed,
                    ):
                        publish(
                            {
                                "event": "session_progress",
                                **session_counts(tick, missed),
                            }
                        )
                    if frame_ready:
                        assert observation is not None
                        publish(
                            {
                                "event": "tick",
                                "frame": frames - 1,
                                "phase": observation.phase,
                                "perception_reason": observation.reason,
                                "capture_ns": captured - started,
                                "latency_ns": perf_counter_ns() - started,
                                **asdict(tick),
                            }
                        )
                        next_capture = perf_counter_ns() + CAPTURE_PAUSE_NS
                    finished = tick.completed + (
                        missed if settings.continue_without_reward else 0
                    )
                    if finished >= cycles:
                        safety.stop("cycle_limit")
                        break

                now = perf_counter_ns()
                cast_release_near = (
                    controller.state is AgentState.CHARGING
                    and controller.next_due_ns - now <= CAST_CAPTURE_GUARD_NS
                )
                if (
                    pending is None
                    and now >= next_capture
                    and not cast_release_near
                    and check()
                ):
                    started = perf_counter_ns()
                    shot = capture.grab(region)
                    captured = perf_counter_ns()
                    if not check():
                        break
                    pixels = cast(
                        Image, cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
                    )
                    pending = scans.submit(
                        detector.scan, Frame(frames, captured, pixels)
                    )

                if controller.state in (AgentState.CHARGING, AgentState.REELING):
                    due = controller.next_due_ns
                    until_due = due - perf_counter_ns()
                    if 0 < until_due <= GUARD_POLL_NS + DEADLINE_WAKE_MARGIN_NS:
                        if until_due > DEADLINE_WAKE_MARGIN_NS:
                            sleep((until_due - DEADLINE_WAKE_MARGIN_NS) / 1_000_000_000)
                        # Evita o atraso da última espera curta do temporizador.
                        while perf_counter_ns() < due:
                            pass
                        continue
                sleep(GUARD_POLL_NS / 1_000_000_000)
    except Exception:
        safety.stop("runtime_error")
        raise
    finally:
        try:
            reason = safety.stop("runtime_error")
            executor.execute(())
            if executor.deferred_release:
                publish_actions()
                publish(
                    {"event": "release_pending", "buttons": executor.pending_release}
                )
                until = monotonic() + 3
                while executor.deferred_release and monotonic() < until:
                    if mouse.foreground_error() == "identity_changed":
                        break
                    if (
                        mouse.validate(anchor() if progress is not None else None)
                        is None
                    ):
                        executor.execute(())
                        publish_actions()
                    if executor.deferred_release:
                        sleep(0.05)
            publish_actions()
            if (
                executor.pending_release
                and mouse.foreground_error() == "identity_changed"
            ):
                publish(
                    {
                        "event": "release_target_lost",
                        "buttons": executor.pending_release,
                    }
                )
            end = controller.stop(reason) if controller else None
            summary: dict[str, object] = {
                "event": "summary",
                "reason": reason,
                "frames": frames,
                "completed": end.completed if end else 0,
                "failed": end.failed if end else 0,
                "aborted": end.aborted if end else 0,
                "pending_release": executor.pending_release,
                "pressed_buttons": (
                    mouse.pressed_buttons() if mouse.is_foreground() else None
                ),
            }
            if progress is not None:
                progress.frames = frames
            if report_counts:
                summary.update(
                    session_counts(end, controller.without_reward if controller else 0)
                )
            publish(summary)
        finally:
            scans.shutdown(cancel_futures=True)
    if executor.pending_release:
        return 1
    if reason in ("cancelled", "emergency", "target_close_requested"):
        return 130
    return 0 if reason == "cycle_limit" else 1


def positive_hwnd(value: str) -> int:
    hwnd = int(value, 0)
    if hwnd <= 0:
        raise argparse.ArgumentTypeError("O HWND deve ser maior que zero")
    return hwnd


def main(
    argv: Sequence[str] | None = None,
    *,
    cancelled: Callable[[], bool] | None = None,
    publish: Callable[[dict[str, object]], None] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwnd", required=True, type=positive_hwnd)
    parser.add_argument("--pid", required=True, type=positive_int)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--authorized", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--point", required=True, type=int, nargs=2, metavar=("X", "Y"))
    parser.add_argument(
        "--config",
        type=Path,
        default=example_default("fishing_agent.json"),
        help="perfil com execution_mode='foreground' para habilitar entrada nativa",
    )
    parser.add_argument(
        "--patterns", type=Path, default=example_default("fishing_patterns.json")
    )
    parser.add_argument("--cycles", type=positive_int, default=1)
    parser.add_argument(
        "--continue-without-reward",
        action="store_true",
        help="conta tentativas sem recompensa no limite de ciclos e continua a pesca",
    )
    parser.add_argument("--timeout", type=positive_int, default=120)
    parser.add_argument("--focus-wait", type=positive_int, default=10)
    parser.add_argument(
        "--stochastic", action="store_true", help="ativa o perfil estocástico"
    )
    parser.add_argument("--seed", type=int, default=None, help="semente do perfil")
    parser.add_argument(
        "--close-request",
        type=Path,
        help="arquivo de parada criado pelo alvo cooperante",
    )
    args = parser.parse_args(argv)
    if min(args.point) < 0:
        parser.error("--point exige coordenadas não negativas")

    def print_record(record: dict[str, object]) -> None:
        print(json.dumps(record, separators=(",", ":")), flush=True)

    emit = publish if publish is not None else print_record
    interrupted = False

    def stop(_signal: int, _frame: object) -> None:
        nonlocal interrupted
        interrupted = True

    def is_cancelled() -> bool:
        return interrupted if cancelled is None else cancelled()

    try:
        settings = ForegroundFishingSettings.model_validate_json(
            args.config.read_bytes()
        )
        if args.continue_without_reward:
            settings = settings.model_copy(update={"continue_without_reward": True})
        if sys.platform != "win32":
            raise OSError("O runtime em primeiro plano exige Windows")
        detector = AdaptiveFishingPerception.load(args.patterns)
        close_request: Path | None = args.close_request
        desktop = desktops()
        if not desktop["thread_receives_input"]:
            raise OSError("O desktop da sessão não recebe entrada")
        mouse = Win32Mouse(args.hwnd, external=(args.pid, args.exe))
        previous = signal.signal(signal.SIGINT, stop) if cancelled is None else None
        try:
            with MSS() as capture:
                emit(
                    {
                        "event": "session",
                        "execution_mode": settings.execution_mode,
                        "hwnd": mouse.hwnd,
                        "pid": args.pid,
                        "exe": str(args.exe.resolve()),
                        "authorization_reported": args.authorized,
                        "continue_without_reward": settings.continue_without_reward,
                        "cycles": args.cycles,
                    }
                )
                if mouse.foreground_error() == "focus_lost":
                    emit({"event": "awaiting_focus", "seconds": args.focus_wait})
                    deadline = monotonic() + args.focus_wait
                    while (
                        mouse.foreground_error() == "focus_lost"
                        and operator_stop(mouse, is_cancelled) is None
                        and not (close_request and close_request.is_file())
                        and monotonic() < deadline
                    ):
                        sleep(0.025)
                return run_foreground(
                    mouse,
                    capture,
                    detector,
                    settings,
                    tuple(args.point),
                    emit,
                    cycles=args.cycles,
                    timeout=args.timeout,
                    cancelled=is_cancelled,
                    close_requested=close_request.is_file if close_request else None,
                    stochastic_enabled=args.stochastic,
                    custom_seed=args.seed,
                )
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)
    except Exception as exc:
        emit({"event": "error", "message": str(exc)})
        return 1


if __name__ == "__main__":
    sys.exit(main())
