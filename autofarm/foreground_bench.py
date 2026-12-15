"""Homologação de entradas na bancada FISH-006 do desktop convencional."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tkinter as tk
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from math import ceil
from pathlib import Path
from threading import Event
from time import perf_counter_ns, sleep
from typing import Any

import psutil

from autofarm.actions import SafetyController
from autofarm.fishing_agent import FishingIntent
from autofarm.foreground import ForegroundExecutor, Point
from autofarm.win32_context import desktops, token
from autofarm.win32_mouse import Win32Mouse

TITLE = "AutoFarm FISH-006 - bancada controlada"
BINDINGS = {
    "<Motion>": "move",
    "<ButtonPress-3>": "right_down",
    "<ButtonRelease-3>": "right_up",
    "<ButtonPress-1>": "left_down",
    "<ButtonRelease-1>": "left_up",
}
MS = 1_000_000


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


class BenchError(RuntimeError):
    pass


@dataclass(frozen=True)
class Received:
    kind: str
    time_ns: int
    point: Point


def quantiles(values: list[int]) -> dict[str, float | int]:
    ordered = sorted(values)
    result: dict[str, float | int] = {"samples": len(ordered)}
    for percent in (50, 95, 99):
        rank = ceil(len(ordered) * percent / 100)
        result[f"p{percent}_ms"] = round(ordered[rank - 1] / MS, 4)
    return result


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BenchError(message)


class Bench:
    def __init__(
        self,
        target: tk.Tk,
        sentinel: tk.Toplevel,
        interrupt: Event,
        *,
        receiver: tk.Misc | None = None,
        correlate_native: bool = False,
    ) -> None:
        self.target = target
        self.sentinel = sentinel
        self.interrupt = interrupt
        self.received: list[Received] = []
        self.outside: list[Received] = []
        self.execution: list[dict[str, Any]] = []
        self.confirmed: list[dict[str, Any]] = []
        self.native_events: list[tuple[int, Received]] | None = (
            [] if correlate_native else None
        )
        self.confirmed_packet_tags: list[int] = []
        self.release_checks: dict[str, tuple[str, ...]] = {}
        self.executor: ForegroundExecutor | None = None
        receiver = receiver or target
        for binding, kind in BINDINGS.items():
            sentinel.bind(binding, self.callback(self.outside, kind))
            if not correlate_native:
                receiver.bind(binding, self.callback(self.received, kind))
        self.target.update()
        self.mouse = Win32Mouse(target.winfo_id(), tag_packets=correlate_native)
        left, top = target.winfo_rootx(), target.winfo_rooty()
        self.points = ((left + 75, top + 100), (left + 195, top + 100))
        target.protocol("WM_DELETE_WINDOW", interrupt.set)
        self.close_receiver = (
            self.mouse.observe(receiver.winfo_id(), self.receive_native)
            if correlate_native
            else None
        )

    def receive_native(self, kind: str, point: Point, tag: int) -> None:
        assert self.native_events is not None
        event = Received(kind, perf_counter_ns(), point)
        self.native_events.append((tag, event))
        self.received.append(event)

    def native_trace(self) -> list[dict[str, Any]]:
        return [
            {**asdict(event), "packet_tag": tag}
            for tag, event in self.native_events or ()
        ]

    def native_action_tags(self, offset: int = 0) -> list[int]:
        return [
            tag
            for tag, event in (self.native_events or ())[offset:]
            if event.kind != "move"
            or self.mouse.first_packet_tag < tag <= self.mouse.last_packet_tag
        ]

    def verify_native_events(self) -> None:
        self.target.update()
        require(
            self.native_action_tags() == self.confirmed_packet_tags,
            "Eventos nativos sem confirmação",
        )

    def verify_focus_loss(
        self, offset: int, outside_offset: int, last_tag: int
    ) -> None:
        outside = self.outside[outside_offset:]
        require(
            self.mouse.last_packet_tag == last_tag
            and not self.native_action_tags(offset)
            and not outside,
            "Evento durante perda de foco: "
            f"pacotes={last_tag}->{self.mouse.last_packet_tag}, "
            f"alvo={self.native_trace()[offset:]}, sentinela={outside}",
        )

    @staticmethod
    def callback(log: list[Received], kind: str) -> Callable[[tk.Event[tk.Misc]], None]:
        def receive(event: tk.Event[tk.Misc]) -> None:
            log.append(Received(kind, perf_counter_ns(), (event.x_root, event.y_root)))

        return receive

    def wait(self, ready: Callable[[], bool], timeout: float) -> bool:
        deadline = perf_counter_ns() + int(timeout * 1_000_000_000)
        while True:
            self.target.update()
            if self.interrupt.is_set():
                raise KeyboardInterrupt
            if ready():
                return True
            if perf_counter_ns() >= deadline:
                return False
            sleep(0.001)

    def focus(self, window: tk.Misc) -> None:
        if isinstance(window, (tk.Tk, tk.Toplevel)):
            window.lift()
        window.focus_force()
        self.target.update()

    def await_target(self, seconds: float) -> None:
        self.focus(self.target)
        if not self.mouse.is_foreground():
            print(
                f"Aguardando foco: {self.target.title()}", file=sys.stderr, flush=True
            )
        require(
            self.wait(lambda: self.mouse.validate(self.points[0]) is None, seconds),
            f"Janela autorizada indisponível: {self.mouse.validate(self.points[0])}",
        )

    def begin(self) -> ForegroundExecutor:
        executor = self.executor = ForegroundExecutor(self.mouse, SafetyController())
        self.target.bind("<Escape>", lambda _event: executor.emergency_stop())
        return executor

    def finish(self, case: str, executor: ForegroundExecutor) -> None:
        self.execution.extend(
            {"case": case, **asdict(event)} for event in executor.events
        )

    def expect(
        self,
        case: str,
        executor: ForegroundExecutor,
        request: Callable[[], object],
        expected: tuple[str, ...],
        *,
        scheduled_ns: int | None = None,
        point: Point | None = None,
    ) -> tuple[int, int, int]:
        # Processa eventos anteriores antes de correlacionar o próximo lote.
        self.target.update()
        if self.interrupt.is_set():
            raise KeyboardInterrupt
        offset = len(self.received)
        native = self.native_events
        first_tag = self.mouse.last_packet_tag
        events: list[Received] = []
        received_tags: list[int] = []

        def received_expected_count() -> bool:
            if native is None:
                events[:] = [
                    event
                    for event in self.received[offset:]
                    if event.kind != "move" or expected == ("move",)
                ]
            else:
                last_tag = self.mouse.last_packet_tag
                matching = [
                    (tag, event)
                    for tag, event in native[offset:]
                    if first_tag < tag <= last_tag
                ]
                received_tags[:] = [tag for tag, _ in matching]
                events[:] = [event for _, event in matching]
            return len(events) >= len(expected)

        started = perf_counter_ns()
        request()
        if not self.wait(received_expected_count, 1.0):
            raise BenchError(
                f"{case}: faltou {expected}, registros={executor.events[-4:]}"
            )
        require(
            tuple(event.kind for event in events) == expected,
            f"{case}: sequência {events}",
        )
        if native is not None:
            require(
                self.mouse.last_packet_tag == first_tag + len(expected)
                and received_tags
                == list(range(first_tag + 1, first_tag + len(expected) + 1)),
                f"{case}: sequência de marcadores {received_tags}",
            )
        error_px = 0
        if point is not None:
            actual = events[0].point
            error_px = max(abs(actual[0] - point[0]), abs(actual[1] - point[1]))
            require(
                error_px <= 1, f"{case}: posição solicitada {point}, observada {actual}"
            )
        self.confirmed_packet_tags.extend(received_tags)
        self.confirmed.append(
            {
                "case": case,
                "action_id": executor.events[-1].action_id,
                "status": "confirmed",
                "request_ns": started,
                "scheduled_ns": scheduled_ns,
                "requested_point": point,
                "received": [asdict(event) for event in events],
                **({"packet_tags": received_tags} if native is not None else {}),
            }
        )
        return (
            events[-1].time_ns - started,
            abs(started - (scheduled_ns or started)),
            error_px,
        )

    def submit(self, executor: ForegroundExecutor, action: FishingIntent) -> None:
        require(
            executor.execute((action,)) == (action,),
            f"Ação rejeitada: {executor.events[-2:]}",
        )

    def verify_released(self, case: str, executor: ForegroundExecutor) -> None:
        require(self.mouse.is_foreground(), f"{case}: foco perdido ao checar botões")
        pressed = self.mouse.pressed_buttons()
        self.release_checks[case] = pressed
        require(
            not pressed and not executor.pending_release,
            f"{case}: Win32={pressed}, soltura pendente={executor.pending_release}",
        )

    def position_status(self, point: Point) -> tuple[Point, str]:
        before = self.mouse.cursor_pos()
        return before, "already_satisfied" if before == point else "move_required"

    def close(self) -> None:
        try:
            if self.executor is not None and self.executor.pending_release:
                self.focus(self.target)
                self.executor.emergency_stop()
                self.target.update()
                require(
                    not self.executor.pending_release,
                    "Soltura pendente na janela da bancada",
                )
        finally:
            if self.close_receiver is not None:
                self.close_receiver()
                self.close_receiver = None


def run_benchmark(
    samples: int = 120,
    interval_ms: int = 15,
    focus_wait: float = 5,
    *,
    guards_only: bool = False,
) -> dict[str, Any]:
    require(sys.platform == "win32", "A bancada exige Windows")
    require(
        samples >= 2 and interval_ms >= 5, "Use pelo menos 2 ciclos e intervalo de 5 ms"
    )
    desktop = desktops()
    process_token = token()
    context = {
        "desktop_mode": "conventional",
        "desktop": desktop,
        "token": process_token,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cycles_requested": samples,
        "interval_ms": interval_ms,
        "focus_wait_s": focus_wait,
    }
    if process_token["elevated"]:
        return {**context, "status": "PRECONDITION_BLOCKED", "error": "elevated"}
    if desktop != {
        "station": "WinSta0",
        "thread": "Default",
        "input": "Default",
        "thread_receives_input": True,
    }:
        return {
            **context,
            "status": "PRECONDITION_BLOCKED",
            "error": "desktop_mismatch",
        }
    return context | _run_window(samples, interval_ms, focus_wait, guards_only, Event())


def prepare_tcl() -> None:
    # A distribuição portátil do Python pode exigir o caminho Tcl ao usar -m.
    tcl_root = Path(sys.base_prefix) / "tcl" / f"tcl{tk.TclVersion}"
    if (tcl_root / "init.tcl").is_file():
        os.environ.setdefault("TCL_LIBRARY", str(tcl_root))


def _run_window(
    samples: int,
    interval_ms: int,
    focus_wait: float,
    guards_only: bool,
    interrupt: Event,
) -> dict[str, Any]:
    prepare_tcl()
    target = tk.Tk()
    bench: Bench | None = None
    try:
        target.title(TITLE)
        target.geometry("320x190+80+120")
        target.resizable(False, False)
        target.attributes("-topmost", True)
        receiver = tk.Canvas(target, highlightthickness=0, borderwidth=0)
        receiver.create_text(160, 30, text="Clique na barra de título. Esc interrompe.")
        receiver.pack(fill="both", expand=True)
        sentinel = tk.Toplevel(target)
        sentinel.title("AutoFarm FISH-006 - sentinela")
        sentinel.geometry("240x170+445+120")
        sentinel.withdraw()
        bench = Bench(
            target, sentinel, interrupt, receiver=receiver, correlate_native=True
        )
        try:
            bench.await_target(focus_wait)
            checks = _check_guards(bench)
        except BenchError as exc:
            return {
                "status": "PRECONDITION_BLOCKED",
                "error": str(exc),
                "target_foreground": bench.mouse.is_foreground(),
                "receiver_confirmations": 0,
                "submitted": 0,
            }
        report: dict[str, Any] = {"guards": checks, "target_foreground": True}
        if guards_only:
            return {**report, "status": "PASS_GUARDS"}
        try:
            return {**report, **_measure(bench, samples, interval_ms)}
        except BenchError as exc:
            if bench.executor is not None:
                bench.finish("interrupted", bench.executor)
            outcome = Counter(event["status"] for event in bench.execution)
            return {
                **report,
                "status": "PARTIAL" if bench.confirmed else "BLOCKED",
                "error": str(exc),
                "receiver_confirmations": len(bench.confirmed),
                "outside_target_events": len(bench.outside),
                "button_states_after_release": bench.release_checks,
                "requested": outcome["requested"],
                "submitted": outcome["submitted"],
                "rejected": outcome["rejected"],
                "cancelled": outcome["cancelled"],
                "trace": {
                    "executor": bench.execution,
                    "receiver": bench.confirmed,
                    "native_receiver": bench.native_trace(),
                },
            }
    finally:
        try:
            if bench is not None:
                bench.close()
        finally:
            target.destroy()


def _check_guards(bench: Bench) -> dict[str, str]:
    target = bench.mouse
    require(target.is_foreground(), "Identidade ou foco do alvo indisponível")
    point_error = target.validate((-100_000, -100_000))
    require(point_error == "point_outside_target", f"Ponto externo: {point_error}")
    try:
        Win32Mouse(0)
    except ValueError:
        pass
    else:
        raise BenchError("O backend aceitou uma janela inválida")
    bench.sentinel.deiconify()
    bench.focus(bench.sentinel)
    sentinel_mouse = Win32Mouse(bench.sentinel.winfo_id())
    require(bench.wait(sentinel_mouse.is_foreground, 1.5), "Sentinela sem foco")
    before = len(bench.outside)
    probe = ForegroundExecutor(target, SafetyController())
    require(not probe.execute((FishingIntent("left_click"),)), "Alvo fora de foco")
    rejected = probe.events[-1]
    require(
        rejected.status == "rejected" and rejected.reason == "focus_lost",
        f"Rejeição de foco inesperada: {rejected}",
    )
    require(len(bench.outside) == before, "A sentinela recebeu evento no teste de foco")
    bench.sentinel.withdraw()
    bench.await_target(2)
    bench.finish("probe", probe)
    return {
        "target_identity": "PASS",
        "invalid_handle": "REJECTED",
        "outside_point": "REJECTED",
        "focus_loss": "REJECTED",
        "focus_recovered": "PASS",
    }


def _measure(bench: Bench, samples: int, interval_ms: int) -> dict[str, Any]:
    executor = bench.begin()
    require(
        bench.wait(lambda: not bench.mouse.pressed_buttons(), 1.0),
        "Solte os botões do mouse antes da medição",
    )
    latencies: list[int] = []
    timing_errors: list[int] = []
    position_errors: list[int] = []
    cancellation: list[int] = []
    process = psutil.Process()
    cpu_before = process.cpu_times()
    rss_start = rss_peak = process.memory_info().rss
    start_ns = perf_counter_ns()
    scheduled = start_ns + interval_ms * MS
    cursor_x, _ = bench.target.winfo_pointerxy()
    # Começa pelo ponto mais distante mesmo com arredondamento de um pixel.
    initial = int(
        abs(cursor_x - bench.points[0][0]) < abs(cursor_x - bench.points[1][0])
    )
    for index in range(samples):
        point = bench.points[(index + initial) % len(bench.points)]
        for action, expected in (
            (FishingIntent("position", point), ("move",)),
            (FishingIntent("right_down"), ("right_down",)),
            (FishingIntent("right_up"), ("right_up",)),
            (FishingIntent("left_click"), ("left_down", "left_up")),
        ):
            delay = scheduled - perf_counter_ns()
            if delay > 0:
                sleep(delay / (1000 * MS))
            latency, timing, error = bench.expect(
                "normal",
                executor,
                partial(bench.submit, executor, action),
                expected,
                scheduled_ns=scheduled,
                point=action.point,
            )
            latencies.append(latency)
            timing_errors.append(timing)
            if action.point is not None:
                position_errors.append(error)
            scheduled = max(scheduled, perf_counter_ns()) + interval_ms * MS
        rss_peak = max(rss_peak, process.memory_info().rss)
    bench.verify_released("normal", executor)
    bench.finish("normal", executor)

    action = FishingIntent("right_down")
    click = FishingIntent("left_click")
    for index in range(min(samples, 30)):
        executor = bench.begin()
        case = f"cancel_{index + 1}"
        bench.expect(
            case, executor, partial(bench.submit, executor, action), ("right_down",)
        )
        latency, _, _ = bench.expect(case, executor, executor.cancel, ("right_up",))
        require(executor.execute((click,)) == (), "O cancelamento aceitou ação antiga")
        bench.verify_released(case, executor)
        cancellation.append(latency)
        bench.finish(case, executor)

    executor = bench.begin()
    bench.expect(
        "emergency", executor, lambda: bench.submit(executor, action), ("right_down",)
    )
    emergency_ns, _, _ = bench.expect(
        "emergency",
        executor,
        lambda: bench.target.event_generate("<Escape>", when="tail"),
        ("right_up",),
    )
    require(
        executor.execute((click,)) == (), "A parada de emergência aceitou ação antiga"
    )
    bench.verify_released("emergency", executor)
    bench.finish("emergency", executor)

    executor = bench.begin()
    bench.expect(
        "focus_loss", executor, lambda: bench.submit(executor, action), ("right_down",)
    )
    bench.sentinel.deiconify()
    bench.focus(bench.sentinel)
    sentinel_mouse = Win32Mouse(bench.sentinel.winfo_id())
    require(
        bench.wait(sentinel_mouse.is_foreground, 1.5),
        "A janela sentinela não assumiu o primeiro plano",
    )
    counts = (len(bench.received), len(bench.outside))
    last_tag = bench.mouse.last_packet_tag
    require(executor.execute((click,)) == (), "Entrada aceita sem foco autorizado")
    require(
        executor.pending_release == ("right_up",),
        "Soltura não foi adiada na perda de foco",
    )
    bench.wait(lambda: False, 0.05)
    bench.verify_focus_loss(*counts, last_tag)
    bench.await_target(2)
    bench.expect("focus_loss", executor, executor.emergency_stop, ("right_up",))
    require(executor.execute((click,)) == (), "A sessão voltou a aceitar ações")
    bench.verify_released("focus_loss", executor)
    bench.finish("focus_loss", executor)

    cpu_after = process.cpu_times()
    wall_ns = perf_counter_ns() - start_ns
    cpu_s = (cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system)
    outcome = Counter(event["status"] for event in bench.execution)
    bench.verify_native_events()
    require(not bench.outside, "A janela sentinela recebeu eventos")
    return {
        "status": "PASS_CONTROLLED",
        "cycles": samples,
        "interval_ms": interval_ms,
        "latency": quantiles(latencies),
        "dispatch_timing_absolute_error": quantiles(timing_errors),
        "position_max_error_px": max(position_errors),
        "cancellation_latency": quantiles(cancellation),
        "emergency_latency_ms": round(emergency_ns / MS, 4),
        "elapsed_s": round(wall_ns / (1000 * MS), 4),
        "process_cpu_s": round(cpu_s, 4),
        "process_cpu_percent_one_core": round(cpu_s * 100 * (1000 * MS) / wall_ns, 2),
        "rss_start_bytes": rss_start,
        "rss_peak_sampled_bytes": max(rss_peak, process.memory_info().rss),
        "receiver_events": len(
            [event for item in bench.confirmed for event in item["received"]]
        ),
        "receiver_confirmations": len(bench.confirmed),
        "outside_target_events": len(bench.outside),
        "button_sequence_intact": True,
        "button_states_after_release": bench.release_checks,
        "focus_loss_deferred_release": True,
        "emergency_confirmed": True,
        "requested": outcome["requested"],
        "submitted": outcome["submitted"],
        "rejected": outcome["rejected"],
        "cancelled": outcome["cancelled"],
        "trace": {
            "executor": bench.execution,
            "receiver": bench.confirmed,
            "native_receiver": bench.native_trace(),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=120, help="ciclos da bancada")
    parser.add_argument("--interval-ms", type=int, default=15)
    parser.add_argument("--focus-wait", type=float, default=5)
    parser.add_argument("--guards-only", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(f"O relatório já existe: {args.output}")
        result = run_benchmark(
            args.samples,
            args.interval_ms,
            args.focus_wait,
            guards_only=args.guards_only,
        )
        write_report(args.output, result)
    except (BenchError, OSError, tk.TclError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print(json.dumps({key: value for key, value in result.items() if key != "trace"}))
    return 0 if result["status"] in ("PASS_CONTROLLED", "PASS_GUARDS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
