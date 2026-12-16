"""Validação da sessão e adaptação dos parâmetros da interface."""

import argparse
import ctypes as ct
import subprocess
import sys
from collections.abc import Callable, Sequence
from ctypes import wintypes as w
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep

import psutil
from mss import MSS

from autofarm.__main__ import positive_int
from autofarm.fishing_agent import Calibration, WindowGeometry
from autofarm.fishing_foreground import (
    ForegroundFishingSettings,
    ForegroundProgress,
    run_foreground,
    session_counts,
)
from autofarm.fishing_patterns import AdaptiveFishingPerception
from autofarm.frames import VideoFrameSource
from autofarm.win32_context import bind, desktops
from autofarm.win32_mouse import Win32Mouse

LIMIT = "2147483647"
Publish = Callable[[dict[str, object]], None]


@dataclass(frozen=True)
class Target:
    pid: int
    hwnd: int
    exe: Path

    def bind_mouse(self) -> Win32Mouse:
        return Win32Mouse(self.hwnd, external=(self.pid, self.exe))


def unique_target(candidates: Sequence[Target]) -> Target:
    valid = [target for target in candidates if target.hwnd]
    if not valid:
        raise ValueError("Nenhum RobloxPlayerBeta com janela principal visível.")
    if len(valid) > 1:
        pids = ", ".join(str(target.pid) for target in valid)
        raise ValueError(
            f"{len(valid)} processos elegíveis (PID {pids}). Feche os extras."
        )
    return valid[0]


def enable_dpi() -> None:
    if sys.platform != "win32":
        raise OSError("O modo Primeiro Plano exige Windows.")
    user = ct.WinDLL("user32", use_last_error=True)
    set_dpi = bind(user, "SetProcessDpiAwarenessContext", [w.HANDLE], w.BOOL)
    current = bind(user, "GetThreadDpiAwarenessContext", [], w.HANDLE)
    equal = bind(user, "AreDpiAwarenessContextsEqual", [w.HANDLE, w.HANDLE], w.BOOL)
    if not set_dpi(-4) and not equal(current(), -4):
        raise OSError("Não foi possível ativar DPI por monitor (Per Monitor V2).")


def detect_target() -> Target:
    if sys.platform != "win32":
        raise OSError("A detecção do Roblox exige Windows.")
    user = ct.WinDLL("user32", use_last_error=True)
    callback = ct.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
    enumerate_windows = bind(user, "EnumWindows", [callback, w.LPARAM], w.BOOL)
    visible = bind(user, "IsWindowVisible", [w.HWND], w.BOOL)
    owner = bind(user, "GetWindow", [w.HWND, w.UINT], w.HWND)
    process_id = bind(
        user, "GetWindowThreadProcessId", [w.HWND, ct.POINTER(w.DWORD)], w.DWORD
    )
    windows: dict[int, int] = {}

    def visit(hwnd: int, _data: int) -> bool:
        if visible(hwnd) and not owner(hwnd, 4):  # GW_OWNER
            pid = w.DWORD()
            if process_id(hwnd, ct.byref(pid)):
                windows.setdefault(pid.value, hwnd)
        return True

    if not enumerate_windows(callback(visit), 0):
        raise ct.WinError(ct.get_last_error())
    candidates = []
    for pid, hwnd in windows.items():
        try:
            process = psutil.Process(pid)
            if process.name().casefold() != "robloxplayerbeta.exe":
                continue
            try:
                exe = Path(process.exe()).resolve(strict=True)
            except psutil.AccessDenied as error:
                raise OSError(
                    f"Sem acesso ao executável do Roblox (PID {pid})."
                ) from error
            candidates.append(Target(pid, hwnd, exe))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return unique_target(candidates)


def revalidate_target(expected: Target) -> Win32Mouse:
    if detect_target() != expected:
        raise ValueError("PID, HWND ou EXE mudou. Detecte e calibre o alvo novamente.")
    return expected.bind_mouse()


def client_point(
    point: tuple[int, int], rect: tuple[int, int, int, int]
) -> tuple[int, int]:
    x, y = point
    left, top, right, bottom = rect
    if not (left <= x < right and top <= y < bottom):
        raise ValueError("O ponto precisa estar na área cliente da janela.")
    return point


@dataclass(frozen=True)
class ForegroundOptions:
    config: Path
    patterns: Path
    cycles: int
    timeout: int
    focus_wait: int
    stochastic: bool
    seed: int | None
    close_request: Path | None
    continue_without_reward: bool | None = None


def foreground_options(
    *,
    config: Path,
    patterns: Path,
    cycles: str = LIMIT,
    timeout: str = LIMIT,
    focus_wait: str = "30",
    stochastic: bool = False,
    seed: str = "",
    close_request: str = "",
    continue_without_reward: bool | None = None,
) -> ForegroundOptions:
    config, patterns = config.resolve(), patterns.resolve()
    for file_path in (config, patterns):
        if not file_path.is_file():
            raise ValueError(f"Arquivo não encontrado: {file_path}")

    def limit(label: str, value: str) -> int:
        try:
            return positive_int(value)
        except (ValueError, argparse.ArgumentTypeError) as error:
            raise ValueError(f"{label} exige um número inteiro positivo.") from error

    seed_value = None
    if seed.strip():
        if not stochastic:
            raise ValueError("A semente exige o perfil estocástico.")
        try:
            seed_value = int(seed)
        except ValueError as error:
            raise ValueError("Semente exige um número inteiro.") from error
    path = None
    if close_request.strip():
        path = Path(close_request).resolve()
        if path.exists():
            raise ValueError("O arquivo de parada já existe. Escolha um caminho novo.")
    return ForegroundOptions(
        config,
        patterns,
        limit("Limite de ciclos", cycles),
        limit("Tempo limite", timeout),
        limit("Espera pelo foco", focus_wait),
        stochastic,
        seed_value,
        path,
        continue_without_reward,
    )


@dataclass
class SessionSignals:
    stop: Event
    pause: Event = field(default_factory=Event)
    resume: Event = field(default_factory=Event)


class SessionInterrupted(Exception):
    pass


def wait_for_focus(
    mouse: Win32Mouse,
    seconds: float,
    stop_reason: Callable[[], str | None],
    *,
    buttons_up: bool = False,
) -> str | None:
    deadline = monotonic() + seconds
    while True:
        if reason := stop_reason():
            return reason
        if mouse.escape_pressed():
            return "emergency"
        focus = mouse.foreground_error()
        if focus is not None and focus != "focus_lost":
            return focus
        if focus is None and not (
            buttons_up and mouse.pressed_buttons(include_middle=True)
        ):
            return None
        remaining = deadline - monotonic()
        if remaining <= 0:
            return "focus_timeout"
        sleep(min(0.025, remaining))


def calibrate_target(
    focus_wait: int,
    cancelled: Callable[[], bool],
    emit: Publish,
    *,
    close_requested: Callable[[], bool] | None = None,
) -> tuple[Target, Win32Mouse, tuple[int, int], tuple[int, int]]:
    def stop_reason() -> str | None:
        if cancelled():
            return "cancelled"
        if close_requested and close_requested():
            return "target_close_requested"
        return None

    emit({"event": "session_state", "state": "preparing", "seconds": focus_wait})
    if reason := stop_reason():
        raise SessionInterrupted(reason)
    target = detect_target()
    emit(
        {
            "event": "session_target",
            "pid": target.pid,
            "hwnd": target.hwnd,
            "exe": str(target.exe),
        }
    )
    mouse = revalidate_target(target)
    if reason := wait_for_focus(mouse, focus_wait, stop_reason):
        raise SessionInterrupted(reason)
    deadline = monotonic() + 15
    previous = 0
    while (remaining := deadline - monotonic()) > 0:
        if reason := stop_reason() or ("emergency" if mouse.escape_pressed() else None):
            raise SessionInterrupted(reason)
        if reason := mouse.foreground_error():
            raise SessionInterrupted(reason)
        seconds = ceil(remaining)
        if seconds != previous:
            emit({"event": "session_state", "state": "calibrating", "seconds": seconds})
            previous = seconds
        sleep(min(0.1, remaining))
    mouse = revalidate_target(target)
    if reason := stop_reason() or ("emergency" if mouse.escape_pressed() else None):
        raise SessionInterrupted(reason)
    if reason := mouse.foreground_error():
        raise SessionInterrupted(reason)
    point, rect = mouse.cursor_in_client()
    valid = client_point(point, rect)
    if reason := mouse.foreground_error():
        raise SessionInterrupted(reason)
    if mouse.pressed_buttons(include_middle=True):
        raise ValueError("Solte os botões do mouse para calibrar o ponto.")
    left, top, width, height = mouse.client_box()
    if (width, height) != (rect[2] - rect[0], rect[3] - rect[1]):
        raise SessionInterrupted("geometry_changed")
    if reason := mouse.validate((left + valid[0], top + valid[1])):
        raise SessionInterrupted(reason)
    emit({"event": "session_point", "x": valid[0], "y": valid[1]})
    return target, mouse, valid, (width, height)


def run_session(
    options: ForegroundOptions,
    signals: SessionSignals,
    emit: Publish,
) -> int:
    last: dict[str, object] = {
        "frames": 0,
        "failed": 0,
        "aborted": 0,
        "pending_release": (),
        **session_counts(None),
    }
    code = 1
    reason = "runtime_error"

    def publish(record: dict[str, object]) -> None:
        if record.get("event") == "summary":
            last.update(record)
        else:
            emit(record)

    close = options.close_request.is_file if options.close_request is not None else None

    def stop_reason() -> str | None:
        if signals.stop.is_set():
            return "cancelled"
        if close and close():
            return "target_close_requested"
        return None

    try:
        settings = ForegroundFishingSettings.model_validate_json(
            options.config.read_bytes()
        )
        if options.continue_without_reward is not None:
            settings = settings.model_copy(
                update={"continue_without_reward": options.continue_without_reward}
            )
        detector = AdaptiveFishingPerception.load(options.patterns)
        if not desktops()["thread_receives_input"]:
            raise OSError("O desktop da sessão não recebe entrada.")
        target, mouse, point, size = calibrate_target(
            options.focus_wait, signals.stop.is_set, emit, close_requested=close
        )
        progress = ForegroundProgress(size)
        emit(
            {
                "event": "session",
                "execution_mode": settings.execution_mode,
                "hwnd": target.hwnd,
                "pid": target.pid,
                "exe": str(target.exe),
                "continue_without_reward": settings.continue_without_reward,
                "cycles": options.cycles,
            }
        )
        deadline = monotonic() + options.timeout

        def paused_stop() -> str | None:
            return stop_reason() or ("timeout" if monotonic() >= deadline else None)

        with MSS() as capture:
            while True:
                code = run_foreground(
                    mouse,
                    capture,
                    detector,
                    settings,
                    point,
                    publish,
                    cycles=options.cycles,
                    timeout=max(0, deadline - monotonic()),
                    cancelled=signals.stop.is_set,
                    close_requested=close,
                    stochastic_enabled=options.stochastic,
                    custom_seed=options.seed,
                    progress=progress,
                    pause_requested=signals.pause.is_set,
                )
                reason = str(last["reason"])
                if (
                    reason not in ("focus_lost", "operator_pause")
                    or last["pending_release"]
                ):
                    break
                signals.pause.clear()
                signals.resume.clear()
                emit({**last, "event": "segment_summary"})
                emit({"event": "session_state", "state": "paused", "reason": reason})
                while not signals.resume.wait(0.05):
                    if interrupted := paused_stop():
                        raise SessionInterrupted(interrupted)
                    if mouse.escape_pressed():
                        raise SessionInterrupted("emergency")
                    if mouse.foreground_error() == "identity_changed":
                        raise SessionInterrupted("identity_changed")
                emit(
                    {
                        "event": "session_state",
                        "state": "preparing",
                        "seconds": options.focus_wait,
                    }
                )
                mouse = revalidate_target(target)
                focus = wait_for_focus(
                    mouse,
                    min(options.focus_wait, max(0, deadline - monotonic())),
                    paused_stop,
                    buttons_up=True,
                )
                if focus:
                    raise SessionInterrupted(focus)
                mouse = revalidate_target(target)
    except SessionInterrupted as error:
        reason = str(error)
        code = (
            130 if reason in {"cancelled", "emergency", "target_close_requested"} else 1
        )
    except Exception as error:
        code = 1
        reason = "runtime_error"
        emit({"event": "error", "message": str(error)})
    finally:
        emit({**last, "event": "summary", "reason": reason, "exit_code": code})
    return code


def run_other(args: list[str], stop: Event, emit: Callable[[str], None]) -> int:
    if stop.is_set():
        return 130
    prefix = [sys.executable]
    if not getattr(sys, "frozen", False):
        prefix += ["-X", "utf8", "-u", "-m", "autofarm"]
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    with subprocess.Popen(
        [*prefix, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=flags,
    ) as process:
        cancelled = False

        def cancel() -> None:
            nonlocal cancelled
            stop.wait()
            if process.poll() is None:
                cancelled = True
                process.terminate()

        watcher = Thread(target=cancel)
        watcher.start()
        try:
            assert process.stdout is not None
            for line in process.stdout:
                emit(line)
            code = process.wait()
        finally:
            stop.set()
            watcher.join()
        return 130 if cancelled else code


def run_replay(
    video: str,
    config: str,
    patterns: str,
    calibration_path: str,
    stop: Event,
    emit: Callable[[str], None],
) -> int:
    with TemporaryDirectory(prefix="autofarm-replay-") as temporary:
        if calibration_path:
            path = Path(calibration_path)
            calibration = Calibration.load(path)
        else:
            with VideoFrameSource(Path(video)) as source:
                frame = source.read()
                if frame is None:
                    raise ValueError("O vídeo está vazio.")
            height, width = frame.image.shape[:2]
            calibration = Calibration(
                window=WindowGeometry(
                    left=0,
                    top=0,
                    width=width,
                    height=height,
                    frame_width=width,
                    frame_height=height,
                ),
                x=width // 2,
                y=height // 2,
            )
            path = Path(temporary) / "calibration.json"
            calibration.save(path)
        window = calibration.window
        return run_other(
            [
                "agent",
                "replay",
                video,
                "--config",
                config,
                "--patterns",
                patterns,
                "--calibration",
                str(path),
                "--window",
                str(window.left),
                str(window.top),
                str(window.width),
                str(window.height),
                str(window.frame_width),
                str(window.frame_height),
            ],
            stop,
            emit,
        )
