"""Desktop Win32 temporário para a bancada de entradas."""

import ctypes
import gc
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from threading import Event
from traceback import clear_frames
from typing import TypeVar
from uuid import uuid4

Result = TypeVar("Result")
DESKTOP_SWITCHDESKTOP = 0x0100
BENCH_ACCESS = DESKTOP_SWITCHDESKTOP | 0x0001 | 0x0002 | 0x0004 | 0x0080


def run_on_test_desktop(run: Callable[[Event], Result]) -> Result:
    user = ctypes.WinDLL("user32", use_last_error=True)
    user.OpenInputDesktop.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    user.OpenInputDesktop.restype = wintypes.HANDLE
    user.CreateDesktopW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
    ]
    user.CreateDesktopW.restype = wintypes.HANDLE
    for api in (user.SetThreadDesktop, user.SwitchDesktop, user.CloseDesktop):
        api.argtypes = [wintypes.HANDLE]
        api.restype = wintypes.BOOL

    original = user.OpenInputDesktop(0, False, DESKTOP_SWITCHDESKTOP)
    if not original:
        raise ctypes.WinError(ctypes.get_last_error())
    desktop: int | None = None
    switched = False
    interrupt = Event()

    def run_window() -> Result:
        nonlocal desktop, switched
        desktop = user.CreateDesktopW(
            f"AutoFarm-FISH006-{uuid4().hex}", None, None, 0, BENCH_ACCESS, None
        )
        if not desktop or not user.SetThreadDesktop(desktop):
            raise ctypes.WinError(ctypes.get_last_error())
        if not user.SwitchDesktop(desktop):
            raise ctypes.WinError(ctypes.get_last_error())
        switched = True
        try:
            return run(interrupt)
        except BaseException as exc:
            # Evita carregar os objetos Tk do callback no traceback do chamador.
            if exc.__traceback__ is not None:
                clear_frames(exc.__traceback__)
            raise
        finally:
            gc.collect()

    try:
        # A thread do chamador conserva seu desktop mesmo se a GUI mantiver janelas.
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(run_window)
            try:
                return task.result()
            except KeyboardInterrupt:
                interrupt.set()
                raise
    finally:
        try:
            if switched and not user.SwitchDesktop(original):
                code = ctypes.get_last_error()
                raise OSError(f"Falha ao restaurar o desktop: {code}")
        finally:
            if desktop:
                user.CloseDesktop(desktop)
            user.CloseDesktop(original)
