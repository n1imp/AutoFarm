"""Integração nativa opt-in em uma janela de teste com captura real."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
from threading import Event
from time import perf_counter_ns, sleep
from typing import Any, cast

import cv2
import numpy as np
import psutil
from mss import MSS

from autofarm.actions import SafetyController
from autofarm.fishing import Image, read_image
from autofarm.fishing_agent import (
    AgentState,
    AgentTick,
    Calibration,
    FishingController,
    FishingIntent,
    FishingSettings,
    WindowGeometry,
)
from autofarm.fishing_ipc import ProcessController, SessionScope, controller_process
from autofarm.fishing_patterns import AdaptiveFishingPerception, ReferenceManifest
from autofarm.foreground import (
    PACKETS,
    Delivery,
    ForegroundExecutor,
    MouseBackend,
    MousePacket,
    Point,
)
from autofarm.foreground_bench import (
    MS,
    Bench,
    BenchError,
    prepare_tcl,
    quantiles,
    require,
    write_report,
)
from autofarm.frames import Frame
from autofarm.models import FishingPhase
from autofarm.runtime import MonotonicClock
from autofarm.win32_context import desktops, token

TITLE = "AutoFarm FISH-007 - bancada de pesca"
ROOT = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT = 960, 540
SCENES = {
    "ready": FishingPhase.IDLE,
    "blank": FishingPhase.UNKNOWN,
    "perfect": FishingPhase.CASTING,
    "reeling": FishingPhase.REELING,
    "reward": FishingPhase.REWARD,
    "escape": FishingPhase.RECOVERY,
}


def scene_images() -> dict[str, Image]:
    frames = {
        name: read_image(ROOT / "references" / f"{name}.png")
        for name in ("ready", "perfect", "reeling", "reward")
    }
    manifest = ReferenceManifest.model_validate_json(
        (ROOT / "manifest.json").read_bytes()
    )
    escape = next(
        entry for entry in manifest.templates if entry.file.endswith("/escape.png")
    )
    width, height = escape.source_size
    blank = np.full((height, width, 3), 25, dtype=np.uint8)
    frames["blank"] = blank
    frames["escape"] = blank.copy()
    x1, y1, x2, y2 = escape.crop_xyxy
    frames["escape"][y1:y2, x1:x2] = read_image(ROOT / escape.file)
    return {
        name: cast(
            Image, cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        )
        for name, image in frames.items()
    }


class CancelOnPress:
    """Mantém a chamada ativa após inserir a pressão real, para reproduzir a corrida."""

    def __init__(self, mouse: MouseBackend, safety: SafetyController) -> None:
        self.mouse = mouse
        self.safety = safety
        self.in_flight = Event()
        self.stop_seen = False

    def validate(self, point: Point | None) -> str | None:
        return self.mouse.validate(point)

    def send(self, packets: tuple[MousePacket, ...], point: Point | None) -> Delivery:
        delivery = self.mouse.send(packets, point)
        if packets == ("left_down",) and delivery.packets == 1:
            self.in_flight.set()
            deadline = perf_counter_ns() + 2000 * MS
            while self.safety.reason is None and perf_counter_ns() < deadline:
                sleep(0.001)
            self.stop_seen = self.safety.reason == "cancelled"
        return delivery


class Lab:
    def __init__(
        self,
        bench: Bench,
        panel: tk.Canvas,
        capture: MSS,
        controller: ProcessController | None = None,
    ) -> None:
        self.bench, self.panel, self.capture = bench, panel, capture
        self.controller = controller
        self.images = {}
        for name, image in scene_images().items():
            ok, png = cv2.imencode(".png", image)
            require(ok, f"Cena indisponível: {name}")
            self.images[name] = tk.PhotoImage(
                master=panel, format="png", data=png.tobytes()
            )
        self.detector = AdaptiveFishingPerception.load(
            ROOT / "examples/fishing_patterns.json"
        )
        self.trace: list[dict[str, Any]] = []
        self.latencies: list[int] = []
        self.position_trace: list[dict[str, Any]] = []
        self.cycles: list[int] = []
        self.scenarios: dict[str, Any] = {}
        self.agent: FishingController | ProcessController
        self.executor: ForegroundExecutor
        self.case: str | None = None
        self.scene = "blank"
        self.picture = panel.create_image(0, 0, anchor="nw", image=self.images["blank"])
        self.geometry = self.window()
        self.process = psutil.Process()
        self.rss_peak = self.process.memory_info().rss
        self.started_ns = 0

    def window(self) -> WindowGeometry:
        return WindowGeometry(
            left=self.panel.winfo_rootx(),
            top=self.panel.winfo_rooty(),
            width=self.panel.winfo_width(),
            height=self.panel.winfo_height(),
            frame_width=WIDTH,
            frame_height=HEIGHT,
        )

    def show(self, name: str) -> None:
        self.scene = name
        self.panel.itemconfigure(self.picture, image=self.images[name])
        self.bench.target.update()

    def start(self, case: str) -> SafetyController:
        self.finish()
        safety = SafetyController()
        backend: MouseBackend = self.bench.mouse
        if case == "cancel_in_flight":
            backend = CancelOnPress(backend, safety)
        self.executor = self.bench.executor = ForegroundExecutor(backend, safety)
        self.case = case
        cursor_x, _ = self.bench.target.winfo_pointerxy()
        x = max(
            (200, 700),
            key=lambda candidate: abs(self.geometry.left + candidate - cursor_x),
        )
        self.calibration = Calibration(window=self.geometry, x=x, y=300)
        settings = FishingSettings(
            bite_timeout_ms=6000,
            cast_hold_ms=160,
            reeling_clicks_per_second=8,
            reeling_duration_ms=6000,
            post_reward_delay_ms=0,
        )
        if self.controller is None:
            self.agent = FishingController(
                settings,
                self.calibration,
                MonotonicClock(),
                safety,
                require_visual_cues=True,
            )
        else:
            self.controller.start(settings, self.calibration, safety)
            self.agent = self.controller
        self.bench.target.bind(
            "<Escape>", lambda _event: self.executor.emergency_stop()
        )
        self.cancel_backend = backend if isinstance(backend, CancelOnPress) else None
        return safety

    def finish(self) -> None:
        if self.case is not None:
            self.bench.finish(self.case, self.executor)
            self.case = None

    def tick(self, name: str, *, dispatch: bool = True) -> AgentTick:
        require(self.scene == name, f"Cena esperada: {name}")
        require(self.bench.mouse.is_foreground(), "Foco perdido antes da captura")
        require(self.window() == self.geometry, "Geometria da bancada mudou")
        self.started_ns = perf_counter_ns()
        box = {
            key: getattr(self.geometry, key)
            for key in ("left", "top", "width", "height")
        }
        shot = self.capture.grab(box)
        captured = perf_counter_ns()
        pixels = cast(Image, cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR))
        frame = Frame(len(self.trace), captured, pixels)
        observation = self.detector.scan(frame)
        detected = perf_counter_ns()
        require(
            observation.phase is SCENES[name], f"{name}: percepção {observation.phase}"
        )
        tick = self.agent.step(self.geometry, observation)
        self.trace.append(
            {
                "case": self.case,
                "frame": frame.index,
                "scene": name,
                "phase": observation.phase,
                "perception_reason": observation.reason,
                "capture_ns": captured - self.started_ns,
                "perception_ns": detected - captured,
                "decision_ns": perf_counter_ns() - detected,
                "tick": asdict(tick),
            }
        )
        if dispatch:
            for action in tick.actions:
                self.dispatch(action)
        self.rss_peak = max(self.rss_peak, self.process.memory_info().rss)
        return tick

    def dispatch(self, action: FishingIntent) -> None:
        case = self.case or ""
        request = partial(self.bench.submit, self.executor, action)
        point = (
            self.geometry.left + self.calibration.x,
            self.geometry.top + self.calibration.y,
        )
        if action.kind == "position":
            require(action.point == point, "Posição diferente da calibração")
            before, status = self.bench.position_status(point)
            if status == "already_satisfied":
                reason = self.bench.mouse.validate(None)
                require(reason is None, f"Posição rejeitada: {reason}")
                after = self.bench.mouse.cursor_pos()
                require(after == point, "Ponteiro mudou durante a verificação")
                self.position_trace.append(
                    {
                        "requested": point,
                        "before": before,
                        "after": after,
                        "status": status,
                        "packet_tags": [],
                    }
                )
                return
        events = PACKETS[action.kind]
        try:
            self.bench.expect(case, self.executor, request, events, point=point)
        except BenchError as exc:
            actual = self.bench.target.winfo_pointerxy()
            raise BenchError(f"{exc}. Ponteiro {actual}, esperado {point}") from exc
        last = self.bench.confirmed[-1]["received"][-1]
        if action.kind == "position":
            self.position_trace.append(
                {
                    "requested": point,
                    "before": before,
                    "after": self.bench.mouse.cursor_pos(),
                    "status": "move_confirmed",
                    "packet_tags": self.bench.confirmed[-1]["packet_tags"],
                }
            )
        self.latencies.append(int(last["time_ns"]) - self.started_ns)

    def due(self) -> None:
        require(
            self.bench.wait(lambda: perf_counter_ns() >= self.agent.next_due_ns, 4),
            "Prazo do controlador não atingido",
        )

    def cast_and_reel(self) -> int:
        self.show("ready")
        if self.agent.state is AgentState.REWARD:
            require(self.tick("ready").state is AgentState.COOLDOWN, "Cooldown ausente")
            require(self.tick("ready").state is AgentState.READY, "Sessão não rearmou")
        started = perf_counter_ns()
        require(self.tick("ready").state is AgentState.CHARGING, "Pressão ausente")
        self.show("blank")
        self.due()
        require(self.tick("blank").state is AgentState.CASTING, "Soltura ausente")
        self.show("perfect")
        require(
            self.tick("perfect").state is AgentState.WAITING_FOR_BITE, "Espera ausente"
        )
        self.show("reeling")
        require(self.tick("reeling").reason == "bite_confirmed", "Fisgada ausente")
        return started

    def reward(self) -> None:
        self.show("reward")
        require(self.tick("reward").reason == "reward_confirmed", "Recompensa ausente")
        self.bench.verify_released(
            f"{self.case}_reward_{self.agent.completed}", self.executor
        )

    def benchmark(self, cycles: int) -> None:
        self.start("cycles")
        for count in range(1, cycles + 1):
            started = self.cast_and_reel()
            self.reward()
            require(
                self.agent.completed == count and self.agent.failed == 0,
                "Ciclo perdido",
            )
            self.cycles.append(perf_counter_ns() - started)
        self.start("escape")
        self.cast_and_reel()
        self.show("escape")
        escaped = self.tick("escape")
        require(
            escaped.reason == "minigame_escaped" and escaped.failed == 1, "Fuga ausente"
        )
        require(
            escaped.completed == 0 and not escaped.actions, "Fuga emitiu ação indevida"
        )
        self.bench.verify_released("escape", self.executor)
        self.scenarios["escape"] = "PASS"

        self.start("missing_pattern")
        self.show("blank")
        require(not self.tick("blank").actions, "Lançamento sem disponibilidade")
        self.cast_and_reel()
        self.due()
        self.show("blank")
        require(not self.tick("blank").actions, "Clique sem padrão de recolhimento")
        self.show("reeling")
        resumed = self.tick("reeling")
        require(
            resumed.actions == (FishingIntent("left_click"),),
            "Recolhimento não retomado",
        )
        self.reward()
        self.scenarios["missing_pattern"] = "PASS"
        self.cancel_in_flight()

    def stopped(self, case: str) -> None:
        expected_count = len(
            [event for event in self.bench.received if event.kind != "move"]
        )
        self.show("ready")
        paused = self.tick("ready", dispatch=False)
        require(
            paused.state is AgentState.PAUSED and paused.aborted == 1,
            "Ciclo não abortado",
        )
        require(
            paused.actions == (FishingIntent("left_up"),), "Limpeza virtual ausente"
        )
        self.show("reeling")
        require(not self.tick("reeling").actions, "Controlador emitiu ação após parada")
        require(
            not self.executor.execute((FishingIntent("left_click"),)),
            "Ação tardia aceita",
        )
        self.bench.wait(lambda: False, 0.08)
        actual_count = len(
            [event for event in self.bench.received if event.kind != "move"]
        )
        require(expected_count == actual_count, "Receptor recebeu ação após parada")
        self.bench.verify_released(case, self.executor)

    def cancel_in_flight(self) -> None:
        self.start("cancel_in_flight")
        self.show("ready")
        first = self.tick("ready", dispatch=False)
        require(
            tuple(action.kind for action in first.actions)
            == ("position", "left_down"),
            "Lançamento ausente",
        )
        position, down = first.actions
        self.dispatch(position)
        backend = self.cancel_backend
        assert backend is not None

        def cancel() -> str:
            require(backend.in_flight.wait(2), "Pressão nativa não entrou no backend")
            return self.executor.cancel()

        click = FishingIntent("left_click")

        def request() -> None:
            require(
                self.executor.execute((down, click)) == (down,), "Fila não cancelada"
            )

        with ThreadPoolExecutor(max_workers=1) as worker:
            stop = worker.submit(cancel)
            self.bench.expect(
                "cancel_in_flight", self.executor, request, ("left_down", "left_up")
            )
            require(
                stop.result(timeout=3) == "cancelled" and backend.stop_seen,
                "Corrida ausente",
            )
        self.stopped("cancel_in_flight")
        self.scenarios["cancel_in_flight"] = "PASS"

    def physical_esc(self, seconds: float) -> None:
        self.start("physical_esc")
        self.show("ready")
        key_ns: int | None = None
        keycode: int | None = None

        def escape(event: tk.Event[tk.Misc]) -> None:
            nonlocal key_ns, keycode
            if key_ns is None:
                key_ns = perf_counter_ns()
                keycode = event.keycode
                self.executor.emergency_stop()

        self.bench.target.bind("<KeyPress-Escape>", escape)
        require(self.tick("ready").state is AgentState.CHARGING, "Pressão ausente")
        require(
            self.executor.pending_release == ("left_up",), "Pressão não confirmada"
        )

        def stopped_or_blurred() -> bool:
            return key_ns is not None or not self.bench.mouse.is_foreground()

        def wait_for_esc() -> None:
            armed_after_ns = perf_counter_ns()
            self.bench.target.title("AutoFarm FISH-007 - pressione Esc agora")
            print(
                "FISH-007: pressione a tecla física Esc na bancada agora.",
                file=sys.stderr,
                flush=True,
            )
            self.bench.wait(stopped_or_blurred, seconds)
            if key_ns is None or key_ns < armed_after_ns:
                raise BenchError("Esc físico não observado")

        self.bench.expect("physical_esc", self.executor, wait_for_esc, ("left_up",))
        pressed_ns = key_ns
        assert pressed_ns is not None
        release = self.bench.confirmed[-1]["received"][0]
        self.stopped("physical_esc")
        self.scenarios["physical_esc"] = {
            "status": "PASS_OPERATOR_EVENT",
            "key": "Escape",
            "keycode": keycode,
            "key_ns": pressed_ns,
            "release": release,
            "release_latency_ms": (int(release["time_ns"]) - pressed_ns) / MS,
        }


def run(
    cycles: int,
    focus_wait: float,
    esc_wait: float | None,
    *,
    controller: ProcessController | None = None,
) -> dict[str, Any]:
    require(sys.platform == "win32", "A bancada exige Windows")
    process_token = token()
    desktop = desktops()
    require(not process_token["elevated"], "Execute sem elevação")
    require(
        desktop
        == {
            "station": "WinSta0",
            "thread": "Default",
            "input": "Default",
            "thread_receives_input": True,
        },
        "A bancada exige WinSta0/Default ativo",
    )
    proc = psutil.Process()
    start = perf_counter_ns()
    cpu_before = proc.cpu_times()
    rss_start = proc.memory_info().rss
    prepare_tcl()
    window = tk.Tk()
    lab: Lab | None = None
    bench: Bench | None = None
    error = None
    try:
        window.title(TITLE)
        window.geometry(f"{WIDTH}x{HEIGHT}+30+30")
        window.resizable(False, False)
        window.attributes("-topmost", True)
        panel = tk.Canvas(
            window, borderwidth=0, highlightthickness=0, background="#191919"
        )
        panel.place(x=0, y=0, width=WIDTH, height=HEIGHT)
        sentinel = tk.Toplevel(window)
        sentinel.withdraw()
        bench = Bench(window, sentinel, Event(), receiver=panel, correlate_native=True)
        bench.await_target(focus_wait)
        require(
            bench.wait(lambda: not bench.mouse.pressed_buttons(), 2), "Solte o mouse"
        )
        with MSS() as capture:
            lab = Lab(bench, panel, capture, controller)
            if esc_wait is None:
                lab.benchmark(cycles)
            else:
                lab.physical_esc(esc_wait)
            bench.verify_native_events()
            require(not bench.outside, "A janela sentinela recebeu eventos")
    except (BenchError, OSError, tk.TclError, KeyboardInterrupt) as exc:
        error = str(exc) or type(exc).__name__
    finally:
        try:
            if bench is not None:
                bench.close()
        except (BenchError, OSError, tk.TclError) as exc:
            error = f"{error or 'Encerramento'}: {exc}"
        finally:
            if lab is not None:
                lab.finish()
            window.destroy()
    elapsed = (perf_counter_ns() - start) / (1000 * MS)
    cpu_after = proc.cpu_times()
    cpu = (cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system)
    return {
        "status": "PARTIAL" if error else "PASS_CONTROLLED",
        "error": error,
        "desktop": desktop,
        "token": process_token,
        "mode": "benchmark" if esc_wait is None else "physical_esc",
        **(
            {"controller_pid": controller.pid, "receiver_pid": os.getpid()}
            if controller is not None
            else {}
        ),
        "cycles_requested": cycles if esc_wait is None else 0,
        "cycles_completed": len(lab.cycles) if lab else 0,
        "frame_to_receiver": quantiles(lab.latencies)
        if lab and lab.latencies
        else None,
        "cycle_duration": quantiles(lab.cycles) if lab and lab.cycles else None,
        "elapsed_s": round(elapsed, 4),
        "cpu_s": round(cpu, 4),
        "cpu_percent_one_core": round(100 * cpu / elapsed, 2),
        "rss_start_bytes": rss_start,
        "rss_peak_sampled_bytes": max(
            rss_start, lab.rss_peak if lab else 0, proc.memory_info().rss
        ),
        "scenarios": lab.scenarios if lab else {},
        "release_checks": bench.release_checks if bench else {},
        "receiver_confirmations": len(bench.confirmed) if bench else 0,
        "receiver_events": sum(len(row["received"]) for row in bench.confirmed)
        if bench
        else 0,
        "trace": {
            "ticks": lab.trace if lab else [],
            "positions": lab.position_trace if lab else [],
            "executor": bench.execution if bench else [],
            "receiver": bench.confirmed if bench else [],
            "native_receiver": bench.native_trace() if bench else [],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", required=True)
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--focus-wait", type=float, default=30)
    parser.add_argument("--physical-esc", type=float, metavar="SEGUNDOS")
    parser.add_argument(
        "--controller-process",
        action="store_true",
        help="executa o controlador por pipe privado",
    )
    parser.add_argument(
        "--scope", type=Path, help="registra os dados declarados da sessão"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cycles < 1 or not 0 < args.focus_wait <= 120:
        parser.error(
            "Informe ao menos um ciclo e espera de foco entre 0 e 120 segundos"
        )
    if args.physical_esc is not None and not 0 < args.physical_esc <= 60:
        parser.error("A espera por Esc deve ser maior que zero e de até 60 segundos")
    if args.output.exists():
        print(f"O relatório já existe: {args.output}", file=sys.stderr)
        return 1
    scope = None
    try:
        if args.scope:
            scope = SessionScope.model_validate_json(args.scope.read_bytes())
        if args.controller_process:
            with controller_process() as controller:
                report = run(
                    args.cycles,
                    args.focus_wait,
                    args.physical_esc,
                    controller=controller,
                )
        else:
            report = run(args.cycles, args.focus_wait, args.physical_esc)
    except (BenchError, OSError, ValueError, tk.TclError) as exc:
        report = {"status": "PRECONDITION_BLOCKED", "error": str(exc)}
    if scope is not None:
        report["reported_scope"] = scope.model_dump()
    try:
        write_report(args.output, report)
    except OSError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps({key: value for key, value in report.items() if key != "trace"}))
    return 0 if report["status"] in ("PASS_CONTROLLED", "PASS_OPERATOR_EVENT") else 2


if __name__ == "__main__":
    raise SystemExit(main())
