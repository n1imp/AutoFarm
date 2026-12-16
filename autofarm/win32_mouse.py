"""SendInput com vinculação explícita à janela em primeiro plano."""

import ctypes
import sys
from collections.abc import Callable
from ctypes import wintypes
from os import getpid
from pathlib import Path
from secrets import randbits

import psutil

from autofarm.foreground import Delivery, MousePacket, Point
from autofarm.win32_context import bind

GA_ROOT = 2
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
INPUT_MOUSE = 0
MOUSE_FLAGS: dict[MousePacket, int] = {
    # MOVE | MOVE_NOCOALESCE | VIRTUALDESK | ABSOLUTE
    "move": 0x0001 | 0x2000 | 0x4000 | 0x8000,
    "left_down": 0x0002,
    "left_up": 0x0004,
    "right_down": 0x0008,
    "right_up": 0x0010,
}
MOUSE_MESSAGES = {
    0x0200: "move",
    0x0201: "left_down",
    0x0202: "left_up",
    0x0203: "left_down",
    0x0204: "right_down",
    0x0205: "right_up",
    0x0206: "right_down",
}


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class Input(ctypes.Structure):
    # MOUSEINPUT é o maior membro da união INPUT em Win32 e Win64.
    _fields_ = [("type", wintypes.DWORD), ("mi", MouseInput)]


class GUIThreadInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hwndActive", wintypes.HWND),
        ("hwndFocus", wintypes.HWND),
        ("hwndCapture", wintypes.HWND),
        ("hwndMenuOwner", wintypes.HWND),
        ("hwndMoveSize", wintypes.HWND),
        ("hwndCaret", wintypes.HWND),
        ("rcCaret", wintypes.RECT),
    ]


class Win32Mouse:
    def __init__(
        self,
        hwnd: int,
        *,
        external: tuple[int, Path] | None = None,
        tag_packets: bool = False,
    ) -> None:
        if sys.platform != "win32":
            raise OSError("SendInput exige Windows")
        user = self._user = ctypes.WinDLL("user32", use_last_error=True)
        user.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user.GetAncestor.restype = wintypes.HWND
        user.GetForegroundWindow.argtypes = []
        user.GetForegroundWindow.restype = wintypes.HWND
        user.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        ]
        user.GetWindowThreadProcessId.restype = wintypes.DWORD
        user.WindowFromPoint.argtypes = [wintypes.POINT]
        user.WindowFromPoint.restype = wintypes.HWND
        user.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user.GetCursorPos.restype = wintypes.BOOL
        user.ScreenToClient.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        user.ScreenToClient.restype = wintypes.BOOL
        user.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user.GetClientRect.restype = wintypes.BOOL
        self._to_screen = bind(
            user, "ClientToScreen", user.ScreenToClient.argtypes, wintypes.BOOL
        )
        user.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(GUIThreadInfo)]
        user.GetGUIThreadInfo.restype = wintypes.BOOL
        user.GetSystemMetrics.argtypes = [ctypes.c_int]
        user.GetSystemMetrics.restype = ctypes.c_int
        user.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user.GetAsyncKeyState.restype = wintypes.SHORT
        user.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int]
        user.SendInput.restype = wintypes.UINT

        if not (root := self._root(hwnd)) or (external is not None and hwnd != root):
            raise ValueError("HWND inválido para o alvo selecionado")
        self.hwnd = root
        self._thread, self._pid = self._identity()
        expected_pid = getpid() if external is None else external[0]
        if not self._thread or self._pid != expected_pid:
            raise ValueError("PID da janela difere do alvo selecionado")
        self._process = None
        if external is not None:
            process = psutil.Process(expected_pid)
            if Path(process.exe()).resolve(strict=True) != external[1].resolve(
                strict=True
            ):
                raise ValueError("Executável da janela difere do alvo selecionado")
            self._process = process
            if not self._identity_matches():
                raise ValueError("Identidade da janela mudou durante a vinculação")
        self.first_packet_tag = (1 << 30) | randbits(29) if tag_packets else 0
        self.last_packet_tag = self.first_packet_tag

    def observe(
        self, hwnd: int, receive: Callable[[str, Point, int], None]
    ) -> Callable[[], None]:
        if self._pid != getpid() or self._root(hwnd) != self.hwnd:
            raise ValueError("Receptor fora da janela de teste")
        callbacks = ctypes.WinDLL("comctl32", use_last_error=True)
        message_args = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        callback_type = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t, *message_args, ctypes.c_size_t, ctypes.c_size_t
        )
        subclass_args = [wintypes.HWND, callback_type, ctypes.c_size_t]
        add = bind(
            callbacks,
            "SetWindowSubclass",
            [*subclass_args, ctypes.c_size_t],
            wintypes.BOOL,
        )
        remove = bind(callbacks, "RemoveWindowSubclass", subclass_args, wintypes.BOOL)
        forward = bind(callbacks, "DefSubclassProc", message_args, ctypes.c_ssize_t)
        extra = bind(self._user, "GetMessageExtraInfo", [], wintypes.LPARAM)
        to_screen = bind(
            self._user,
            "ClientToScreen",
            [wintypes.HWND, ctypes.POINTER(wintypes.POINT)],
            wintypes.BOOL,
        )

        def on_message(
            window: int, message: int, wp: int, lp: int, _id: int, _data: int
        ) -> int:
            if (kind := MOUSE_MESSAGES.get(message)) is not None:
                tag = int(extra())
                point = wintypes.POINT(
                    ctypes.c_short(lp & 0xFFFF).value,
                    ctypes.c_short((lp >> 16) & 0xFFFF).value,
                )
                if to_screen(window, ctypes.byref(point)):
                    receive(kind, (point.x, point.y), tag)
            return int(forward(window, message, wp, lp))

        subclass = callback_type(on_message)
        if not add(hwnd, subclass, 1, 0):
            raise OSError("Não foi possível observar a janela receptora")

        def close() -> None:
            if not remove(hwnd, subclass, 1):
                raise OSError("Não foi possível liberar o observador da bancada")

        return close

    def _root(self, hwnd: int) -> int:
        return int(self._user.GetAncestor(hwnd, GA_ROOT) or 0)

    def _identity(self) -> tuple[int, int]:
        pid = wintypes.DWORD()
        thread = self._user.GetWindowThreadProcessId(self.hwnd, ctypes.byref(pid))
        return int(thread), int(pid.value)

    def _identity_matches(self) -> bool:
        try:
            return self._identity() == (self._thread, self._pid) and (
                self._process is None or self._process.is_running()
            )
        except psutil.Error:
            return False

    def foreground_error(self) -> str | None:
        if not self._identity_matches():
            return "identity_changed"
        if self._user.GetForegroundWindow() != self.hwnd:
            return "focus_lost"
        return None

    def is_foreground(self) -> bool:
        return self.foreground_error() is None

    def client_box(self) -> tuple[int, int, int, int]:
        origin = wintypes.POINT()
        rect = wintypes.RECT()
        if not (
            self._user.GetClientRect(self.hwnd, ctypes.byref(rect))
            and self._to_screen(self.hwnd, ctypes.byref(origin))
        ):
            raise OSError("Área cliente do alvo indisponível")
        return origin.x, origin.y, rect.right, rect.bottom

    def escape_pressed(self) -> bool:
        return bool(self._user.GetAsyncKeyState(0x1B) & 0x8000)

    def pressed_buttons(self, *, include_middle: bool = False) -> tuple[str, ...]:
        buttons: tuple[tuple[str, int], ...] = (("left", 1), ("right", 2))
        if include_middle:
            buttons += (("middle", 4),)
        return tuple(
            button
            for button, key in buttons
            if self._user.GetAsyncKeyState(key) & 0x8000
        )

    def cursor_pos(self) -> Point:
        cursor = wintypes.POINT()
        if not self._user.GetCursorPos(ctypes.byref(cursor)):
            raise ctypes.WinError(ctypes.get_last_error())
        return cursor.x, cursor.y

    def cursor_in_client(self) -> tuple[Point, tuple[int, int, int, int]]:
        cursor = wintypes.POINT(*self.cursor_pos())
        rect = wintypes.RECT()
        if not (
            self._user.ScreenToClient(self.hwnd, ctypes.byref(cursor))
            and self._user.GetClientRect(self.hwnd, ctypes.byref(rect))
        ):
            raise OSError("Área cliente do alvo indisponível")
        return (cursor.x, cursor.y), (rect.left, rect.top, rect.right, rect.bottom)

    def validate(self, point: Point | None) -> str | None:
        if (reason := self.foreground_error()) is not None:
            return reason
        info = GUIThreadInfo(cbSize=ctypes.sizeof(GUIThreadInfo))
        if not self._user.GetGUIThreadInfo(self._thread, ctypes.byref(info)):
            return "gui_state_unavailable"
        if info.hwndMenuOwner or info.hwndMoveSize:
            return "target_busy"
        if info.hwndCapture and self._root(info.hwndCapture) != self.hwnd:
            return "foreign_mouse_capture"
        cursor = wintypes.POINT(*(point or (0, 0)))
        if point is None and not self._user.GetCursorPos(ctypes.byref(cursor)):
            return "cursor_unavailable"
        if self._root(self._user.WindowFromPoint(cursor) or 0) != self.hwnd:
            return "point_outside_target"
        rect = wintypes.RECT()
        if not self._user.GetClientRect(self.hwnd, ctypes.byref(rect)) or not (
            self._user.ScreenToClient(self.hwnd, ctypes.byref(cursor))
        ):
            return "client_area_unavailable"
        if not (
            rect.left <= cursor.x < rect.right and rect.top <= cursor.y < rect.bottom
        ):
            return "point_outside_client"
        return None

    def send(self, packets: tuple[MousePacket, ...], point: Point | None) -> Delivery:
        if ("move" in packets or point is not None) and (
            point is None
            or packets
            not in (
                ("move",),
                ("move", "left_down"),
                ("move", "left_up"),
                ("move", "left_down", "left_up"),
            )
        ):
            return Delivery(0, "invalid_move_packet")
        if any(
            packet in packets and self._user.GetAsyncKeyState(key) & 0x8000
            for packet, key in (("left_down", 1), ("right_down", 2))
        ):
            return Delivery(0, "button_already_pressed")
        x = y = 0
        if point is not None:
            metric = self._user.GetSystemMetrics
            origin_x, origin_y = metric(SM_XVIRTUALSCREEN), metric(SM_YVIRTUALSCREEN)
            width, height = metric(SM_CXVIRTUALSCREEN), metric(SM_CYVIRTUALSCREEN)
            if not (
                0 <= point[0] - origin_x < width and 0 <= point[1] - origin_y < height
            ):
                return Delivery(0, "point_outside_desktop")
            x = ((point[0] - origin_x) * 65536 + 32768) // width
            y = ((point[1] - origin_y) * 65536 + 32768) // height
        previous_tag = self.last_packet_tag
        events = (Input * len(packets))(
            *(
                Input(
                    INPUT_MOUSE,
                    MouseInput(
                        x if packet == "move" else 0,
                        y if packet == "move" else 0,
                        0,
                        MOUSE_FLAGS[packet],
                        0,
                        previous_tag + offset if previous_tag else 0,
                    ),
                )
                for offset, packet in enumerate(packets, 1)
            )
        )
        # SendInput usa a fila global. A validação final não é atômica com o envio.
        if (reason := self.validate(point)) is not None:
            return Delivery(0, reason)
        if previous_tag:
            self.last_packet_tag += len(events)
        ctypes.set_last_error(0)
        sent = int(self._user.SendInput(len(events), events, ctypes.sizeof(Input)))
        if sent != len(events):
            return Delivery(
                sent, f"SendInput:{sent}/{len(events)}:error={ctypes.get_last_error()}"
            )
        return Delivery(sent)
