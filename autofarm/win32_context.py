"""Diagn?stico de desktop e token usado pelas bancadas Windows."""

import ctypes as ct
from ctypes import wintypes as w
from typing import Any

DESKTOP_READOBJECTS = 0x0001
UOI_NAME = 2
UOI_IO = 6
TOKEN_QUERY = 0x0008
TOKEN_ELEVATION = 20
TOKEN_INTEGRITY_LEVEL = 25
TOKEN_UI_ACCESS = 26
TOKEN_IS_APP_CONTAINER = 29


def bind(dll: Any, name: str, args: list[Any], result: Any) -> Any:
    fn = getattr(dll, name)
    fn.argtypes = args
    fn.restype = result
    return fn


def desktops() -> dict[str, Any]:
    user = ct.WinDLL("user32", use_last_error=True)
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    get_thread = bind(kernel, "GetCurrentThreadId", [], w.DWORD)
    get_desktop = bind(user, "GetThreadDesktop", [w.DWORD], w.HANDLE)
    get_station = bind(user, "GetProcessWindowStation", [], w.HANDLE)
    open_input = bind(user, "OpenInputDesktop", [w.DWORD, w.BOOL, w.DWORD], w.HANDLE)
    close_desktop = bind(user, "CloseDesktop", [w.HANDLE], w.BOOL)
    get_info = bind(
        user,
        "GetUserObjectInformationW",
        [w.HANDLE, ct.c_int, w.LPVOID, w.DWORD, ct.POINTER(w.DWORD)],
        w.BOOL,
    )

    def name(handle: int) -> str:
        out = ct.create_unicode_buffer(256)
        if not get_info(handle, UOI_NAME, out, ct.sizeof(out), None):
            raise ct.WinError(ct.get_last_error())
        return out.value

    thread = get_desktop(get_thread())
    input_desktop = open_input(0, False, DESKTOP_READOBJECTS)
    if not input_desktop:
        raise ct.WinError(ct.get_last_error())
    try:
        active = w.BOOL()
        if not get_info(thread, UOI_IO, ct.byref(active), ct.sizeof(active), None):
            raise ct.WinError(ct.get_last_error())
        return {
            "station": name(get_station()),
            "thread": name(thread),
            "input": name(input_desktop),
            "thread_receives_input": bool(active.value),
        }
    finally:
        close_desktop(input_desktop)


def token() -> dict[str, Any]:
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    advapi = ct.WinDLL("advapi32", use_last_error=True)
    process = bind(kernel, "GetCurrentProcess", [], w.HANDLE)
    close = bind(kernel, "CloseHandle", [w.HANDLE], w.BOOL)
    open_token = bind(
        advapi, "OpenProcessToken", [w.HANDLE, w.DWORD, ct.POINTER(w.HANDLE)], w.BOOL
    )
    info = bind(
        advapi,
        "GetTokenInformation",
        [w.HANDLE, ct.c_int, w.LPVOID, w.DWORD, ct.POINTER(w.DWORD)],
        w.BOOL,
    )
    count = bind(advapi, "GetSidSubAuthorityCount", [w.LPVOID], ct.POINTER(w.BYTE))
    sub = bind(advapi, "GetSidSubAuthority", [w.LPVOID, w.DWORD], ct.POINTER(w.DWORD))
    restricted = bind(advapi, "IsTokenRestricted", [w.HANDLE], w.BOOL)
    handle = w.HANDLE()
    if not open_token(process(), TOKEN_QUERY, ct.byref(handle)):
        raise ct.WinError(ct.get_last_error())
    try:

        def flag(kind: int) -> bool:
            value, size = w.DWORD(), w.DWORD()
            if not info(
                handle, kind, ct.byref(value), ct.sizeof(value), ct.byref(size)
            ):
                raise ct.WinError(ct.get_last_error())
            return bool(value.value)

        size = w.DWORD()
        info(handle, TOKEN_INTEGRITY_LEVEL, None, 0, ct.byref(size))
        label = ct.create_string_buffer(size.value)
        if not info(handle, TOKEN_INTEGRITY_LEVEL, label, size.value, ct.byref(size)):
            raise ct.WinError(ct.get_last_error())
        # TOKEN_MANDATORY_LABEL starts with SID_AND_ATTRIBUTES.Sid, a pointer.
        sid = ct.cast(label, ct.POINTER(ct.c_void_p))[0]
        rid = int(sub(sid, count(sid)[0] - 1)[0])
        return {
            "integrity_rid": rid,
            "elevated": flag(TOKEN_ELEVATION),
            "ui_access": flag(TOKEN_UI_ACCESS),
            "app_container": flag(TOKEN_IS_APP_CONTAINER),
            "restricted": bool(restricted(handle)),
        }
    finally:
        close(handle)
