"""Validação da sessão e adaptação dos parâmetros da interface."""

import argparse
import ctypes as ct
import subprocess
import sys
from collections.abc import Callable, Sequence
from ctypes import wintypes as w
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

import psutil

from autofarm.__main__ import positive_int
from autofarm.fishing_agent import Calibration, WindowGeometry
from autofarm.frames import VideoFrameSource
from autofarm.win32_context import bind
from autofarm.win32_mouse import Win32Mouse

LIMIT = "2147483647"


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


def confirmed(checked: bool, text: str) -> bool:
    return checked and text.strip() == "CONFIRMO"


def client_point(
    point: tuple[int, int], rect: tuple[int, int, int, int]
) -> tuple[int, int]:
    x, y = point
    left, top, right, bottom = rect
    if not (left <= x < right and top <= y < bottom):
        raise ValueError("O ponto precisa estar na área cliente da janela.")
    return point


def foreground_args(
    target: Target,
    point: tuple[int, int],
    *,
    config: Path,
    patterns: Path,
    cycles: str = LIMIT,
    timeout: str = LIMIT,
    focus_wait: str = "30",
    stochastic: bool = True,
    seed: str = "",
    close_request: str = "",
) -> list[str]:
    config, patterns = config.resolve(), patterns.resolve()
    for path in (config, patterns):
        if not path.is_file():
            raise ValueError(f"Arquivo não encontrado: {path}")
    args = [
        "--hwnd",
        str(target.hwnd),
        "--pid",
        str(target.pid),
        "--exe",
        str(target.exe),
        "--authorized",
        "--point",
        str(point[0]),
        str(point[1]),
        "--config",
        str(config),
        "--patterns",
        str(patterns),
    ]
    for flag, value in (
        ("--cycles", cycles),
        ("--timeout", timeout),
        ("--focus-wait", focus_wait),
    ):
        try:
            args.extend((flag, str(positive_int(value))))
        except (ValueError, argparse.ArgumentTypeError) as error:
            raise ValueError(f"{flag} exige um número inteiro positivo.") from error
    if stochastic:
        args.append("--stochastic")
    if seed.strip():
        if not stochastic:
            raise ValueError("A semente exige o perfil estocástico.")
        args.extend(("--seed", str(int(seed))))
    if close_request.strip():
        path = Path(close_request).resolve()
        if path.exists():
            raise ValueError("O arquivo de parada já existe. Escolha um caminho novo.")
        args.extend(("--close-request", str(path)))
    return args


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
