"""Compara botão direito físico e SendInput em uma janela própria no Windows."""

import argparse
import ctypes as ct
import json
import sys
import tkinter as tk
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from ctypes import wintypes as w
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event
from time import perf_counter_ns
from typing import Any

from autofarm.fishing_agent import FishingIntent
from autofarm.foreground_bench import Bench, BenchError, Received, prepare_tcl, require
from autofarm.win32_context import bind, desktops, token

RIGHT_PAIR = ("right_down", "right_up")
HOLD_MS = 200


class RawDevice(ct.Structure):
    _fields_ = [
        ("page", w.USHORT),
        ("usage", w.USHORT),
        ("flags", w.DWORD),
        ("window", w.HWND),
    ]


class RawHeader(ct.Structure):
    _fields_ = [
        ("kind", w.DWORD),
        ("size", w.DWORD),
        ("device", w.HANDLE),
        ("param", w.WPARAM),
    ]


class RawMouse(ct.Structure):
    _fields_ = [
        ("flags", w.USHORT),
        ("buttons", w.ULONG),
        ("raw_buttons", w.ULONG),
        ("x", w.LONG),
        ("y", w.LONG),
        ("extra", w.ULONG),
    ]


class RawMouseInput(ct.Structure):
    _fields_ = [("header", RawHeader), ("mouse", RawMouse)]


@dataclass(frozen=True)
class RawButton:
    kind: str
    time_ns: int
    device: int | None
    extra_information: int


def raw_right_events(packet: RawMouseInput, timestamp: int) -> list[RawButton]:
    return [
        RawButton(kind, timestamp, packet.header.device, packet.mouse.extra)
        for flag, kind in zip((0x0004, 0x0008), RIGHT_PAIR, strict=True)
        if packet.mouse.buttons & flag
    ]


def hold_ms(events: Sequence[Received | RawButton]) -> float | None:
    if tuple(event.kind for event in events) == RIGHT_PAIR:
        return (events[1].time_ns - events[0].time_ns) / 1_000_000
    return None


@contextmanager
def observe_raw_mouse(
    hwnd: int, events: list[RawButton], errors: list[int]
) -> Iterator[None]:
    user = ct.WinDLL("user32", use_last_error=True)
    common = ct.WinDLL("comctl32", use_last_error=True)
    message_args = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
    callback_type = ct.WINFUNCTYPE(
        ct.c_ssize_t, *message_args, ct.c_size_t, ct.c_size_t
    )
    subclass_args = [w.HWND, callback_type, ct.c_size_t]
    add = bind(common, "SetWindowSubclass", [*subclass_args, ct.c_size_t], w.BOOL)
    remove = bind(common, "RemoveWindowSubclass", subclass_args, w.BOOL)
    forward = bind(common, "DefSubclassProc", message_args, ct.c_ssize_t)
    register = bind(
        user, "RegisterRawInputDevices", [ct.POINTER(RawDevice), w.UINT, w.UINT], w.BOOL
    )
    read = bind(
        user,
        "GetRawInputData",
        [w.HANDLE, w.UINT, w.LPVOID, ct.POINTER(w.UINT), w.UINT],
        w.UINT,
    )

    def on_message(
        window: int, msg: int, wp: int, lp: int, _id: int, _data: int
    ) -> int:
        if msg == 0x00FF:  # WM_INPUT
            timestamp = perf_counter_ns()
            packet = RawMouseInput()
            size = w.UINT(ct.sizeof(packet))
            copied = read(
                lp, 0x10000003, ct.byref(packet), ct.byref(size), ct.sizeof(RawHeader)
            )  # RID_INPUT
            if copied != ct.sizeof(packet) or packet.header.kind != 0:
                errors.append(int(copied))
            else:
                events.extend(raw_right_events(packet, timestamp))
        # DefWindowProc, alcançado pela cadeia, libera WM_INPUT em primeiro plano.
        return int(forward(window, msg, wp, lp))

    subclass = callback_type(on_message)
    require(bool(add(hwnd, subclass, 2, 0)), "Falha ao instalar observador Raw Input")
    try:
        device = RawDevice(1, 2, 0, hwnd)
        if not register(ct.byref(device), 1, ct.sizeof(device)):
            raise ct.WinError(ct.get_last_error())
        try:
            yield
        finally:
            device = RawDevice(1, 2, 1, None)  # RIDEV_REMOVE
            if not register(ct.byref(device), 1, ct.sizeof(device)):
                raise ct.WinError(ct.get_last_error())
    finally:
        require(
            bool(remove(hwnd, subclass, 2)), "Falha ao remover observador Raw Input"
        )


def compare(
    bench: Bench,
    show: Callable[[str], None],
    report: dict[str, Any],
    raw: list[RawButton],
) -> None:
    def wait(ready: Callable[[], bool], timeout: float, error: str) -> None:
        def check() -> bool:
            require(bench.mouse.is_foreground(), "Janela de teste perdeu o foco")
            return ready()

        require(bench.wait(check, timeout), error)

    def wait_until(deadline: int, error: str) -> None:
        wait(lambda: perf_counter_ns() >= deadline, 1, error)

    assert bench.native_events is not None
    native = bench.native_events
    bench.await_target(25)
    require(not bench.mouse.pressed_buttons(), "Solte os botões antes do ensaio")
    for case in ("physical", "sendinput", "cancel"):
        start, raw_start = len(native), len(raw)
        sample: dict[str, Any] = {}
        report["samples"][case] = sample

        def conventional(offset: int = start) -> list[tuple[int, Received]]:
            return [
                (tag, event)
                for tag, event in native[offset:]
                if event.kind in RIGHT_PAIR
            ]

        executor = bench.begin()
        bench.target.bind("<Escape>", lambda _event: bench.interrupt.set())
        expected_tags = None
        try:
            if case == "physical":
                show(
                    "Com o ponteiro nesta área, pressione e solte o botão direito "
                    "uma vez.\n"
                    "Depois mantenha o mouse parado. Esc interrompe."
                )
            else:
                show("Aguarde a coleta automática com o mouse parado. Esc interrompe.")
                require(
                    not bench.mouse.pressed_buttons(),
                    "Botão pressionado antes do envio",
                )
                down_tag = bench.mouse.last_packet_tag + 1
                bench.submit(executor, FishingIntent("right_down"))
                wait(
                    lambda: bool(conventional()),
                    1,
                    "Pressionamento ausente no receptor",
                )
                observed = conventional()
                require(
                    len(observed) == 1
                    and observed[0][0] == down_tag
                    and observed[0][1].kind == "right_down",
                    "Pressionamento divergente",
                )
                require(
                    "right" in bench.mouse.pressed_buttons(),
                    "Botão direito não está ativo",
                )
                if case == "cancel":
                    require(executor.cancel() == "cancelled", "Cancelamento divergente")
                    require(
                        not executor.execute((FishingIntent("right_down"),)),
                        "Novo pressionamento aceito após cancelamento",
                    )
                else:
                    deadline = observed[0][1].time_ns + HOLD_MS * 1_000_000
                    wait_until(deadline, "Duração não atingida")
                    bench.submit(executor, FishingIntent("right_up"))
                expected_tags = [down_tag, down_tag + 1]
            wait(
                lambda: len(conventional()) >= 2,
                45 if case == "physical" else 1,
                "Par pressionamento e soltura ausente",
            )
            deadline = perf_counter_ns() + 150_000_000
            wait_until(deadline, "Coleta interrompida")
            observed = conventional()
            elapsed = hold_ms([event for _, event in observed])
            require(elapsed is not None, "Sequência convencional divergente")
            if expected_tags is not None:
                require(
                    [tag for tag, _ in observed] == expected_tags,
                    "Marcadores divergentes",
                )
            if case == "sendinput":
                require(
                    elapsed is not None and elapsed >= HOLD_MS, "Duração abaixo do alvo"
                )
            bench.verify_released(case, executor)
            sample["completed"] = True
        finally:
            observed = conventional()
            raw_sample = raw[raw_start:]
            sample.update(
                conventional=[
                    {**asdict(event), "packet_tag": tag} for tag, event in observed
                ],
                raw_input=[asdict(event) for event in raw_sample],
                conventional_hold_ms=hold_ms([event for _, event in observed]),
                raw_hold_ms=hold_ms(raw_sample),
                expected_tags=expected_tags,
                executor=[asdict(event) for event in executor.events],
                pressed_buttons=(
                    bench.mouse.pressed_buttons()
                    if bench.mouse.is_foreground()
                    else None
                ),
                pending_release=executor.pending_release,
            )


def run_window(report: dict[str, Any]) -> None:
    prepare_tcl()
    root = tk.Tk()
    bench = None
    raw: list[RawButton] = []
    errors: list[int] = []
    try:
        root.title("AutoFarm FISH-025 — bancada de entradas")
        root.geometry("540x220+80+120")
        root.resizable(False, False)
        panel = tk.Canvas(root, highlightthickness=0, background="white")
        text = panel.create_text(270, 105, text="Selecione a barra de título. Aguarde.")
        panel.pack(fill="both", expand=True)
        sentinel = tk.Toplevel(root)
        sentinel.withdraw()
        bench = Bench(root, sentinel, Event(), receiver=panel, correlate_native=True)

        def show(message: str) -> None:
            panel.itemconfigure(text, text=message)

        with observe_raw_mouse(panel.winfo_id(), raw, errors):
            report["raw_input_registered"] = True
            compare(bench, show, report, raw)
        physical = report["samples"]["physical"]["raw_input"]
        physical_reference = (
            tuple(event["kind"] for event in physical) == RIGHT_PAIR
            and physical[0]["device"] is not None
            and physical[0]["device"] == physical[1]["device"]
        )
        report["raw_physical_reference"] = physical_reference
        report["status"] = (
            "PASS_CONTROLLED" if physical_reference and not errors else "PARTIAL"
        )
    finally:
        try:
            if bench is not None:
                try:
                    bench.close()
                finally:
                    report["final_pressed_buttons"] = (
                        bench.mouse.pressed_buttons()
                        if bench.mouse.is_foreground()
                        else None
                    )
                    report["final_pending_release"] = (
                        bench.executor.pending_release
                        if bench.executor is not None
                        else ()
                    )
        finally:
            report["raw_read_errors"] = errors
            root.destroy()


def run_diagnostics() -> dict[str, Any]:
    report: dict[str, Any] = {
        "mission": "FISH-025",
        "status": "PRECONDITION_BLOCKED",
        "samples": {},
    }
    if sys.platform != "win32":
        return report | {"error": "requires_windows"}
    try:
        report["desktop"] = desktops()
        if report["desktop"] != {
            "station": "WinSta0",
            "thread": "Default",
            "input": "Default",
            "thread_receives_input": True,
        }:
            return report | {"error": "desktop_mismatch"}
        if token()["elevated"]:
            return report | {"error": "elevated"}
        run_window(report)
        if report["final_pressed_buttons"] != () or report["final_pending_release"]:
            report.update(status="BLOCKED", error="final_button_state_unconfirmed")
    except (BenchError, OSError, tk.TclError) as exc:
        report.update(status="BLOCKED", error=str(exc))
    except KeyboardInterrupt:
        report.update(status="CANCELLED", error="operator_stop")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as output:
        report = run_diagnostics()
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(f"{report['status']} — {args.output}")
    return {"PASS_CONTROLLED": 0, "CANCELLED": 130}.get(report["status"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
