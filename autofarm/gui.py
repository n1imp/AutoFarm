"""Interface portátil para as sessões do AutoFarm."""

import json
import os
import tkinter as tk
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from math import ceil
from pathlib import Path
from threading import Event
from time import monotonic
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from typing import Literal
from uuid import uuid4

from autofarm import fishing_foreground
from autofarm.foreground_bench import prepare_tcl
from autofarm.gui_controller import (
    LIMIT,
    Target,
    client_point,
    confirmed,
    detect_target,
    enable_dpi,
    foreground_args,
    revalidate_target,
    run_other,
    run_replay,
)
from autofarm.release_paths import ReleasePaths

Browse = Literal["file", "save", "folder"]


class App:
    def __init__(self, root: tk.Tk, paths: ReleasePaths, dpi_error: str) -> None:
        self.root = root
        self.paths = paths
        self.evidence = paths.app / "evidence"
        self.dpi_error = dpi_error
        self.target: Target | None = None
        self.point: tuple[int, int] | None = None
        self.size: tuple[int, int] | None = None
        self.deadline: float | None = None
        self.job: Future[int] | None = None
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.stop = Event()
        self.closing = False
        self.lines: deque[str] = deque(maxlen=2000)
        self.other_buttons: list[ttk.Button] = []
        self.target_text = tk.StringVar(
            value=dpi_error or "Detecte uma janela para começar."
        )
        self.point_text = tk.StringVar(value="Ponto pendente.")
        self.status = tk.StringVar(value="Pronto")
        self.log_path = tk.StringVar()
        self.authorized = tk.BooleanVar()
        self.stochastic = tk.BooleanVar()

        root.title("AutoFarm")
        root.geometry("920x730")
        root.minsize(740, 660)
        body = ttk.Frame(root, padding=14)
        body.pack(fill="both", expand=True)
        tabs = ttk.Notebook(body)
        tabs.pack(fill="x")
        foreground = self.tab(tabs, "Primeiro Plano")
        self.build_foreground(foreground)
        other = ttk.Notebook(self.tab(tabs, "Outros Modos"))
        other.pack(fill="x")
        self.build_other(other)

        bar = ttk.Frame(body, padding=(0, 10))
        bar.pack(fill="x")
        ttk.Label(bar, textvariable=self.status).pack(side="left")
        ttk.Button(bar, text="Abrir pasta evidence", command=self.open_evidence).pack(
            side="right", padx=4
        )
        self.stop_button = ttk.Button(
            bar, text="Parar / Encerrar", command=self.request_stop
        )
        self.stop_button.pack(side="right")
        log = ttk.Entry(body, textvariable=self.log_path, state="readonly")
        log.pack(fill="x", pady=(0, 5))
        self.output = ScrolledText(body, height=9, wrap="word", state="disabled")
        self.output.pack(fill="both", expand=True)
        self.confirmation.trace_add("write", lambda *_: self.refresh_buttons())
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _: self.request_stop())
        self.refresh_buttons()
        root.after(80, self.poll)

    @staticmethod
    def tab(tabs: ttk.Notebook, title: str) -> ttk.Frame:
        page = ttk.Frame(tabs, padding=10)
        page.columnconfigure(1, weight=1)
        tabs.add(page, text=title)
        return page

    def field(
        self,
        page: ttk.Frame,
        row: int,
        label: str,
        value: str = "",
        browse: Browse | None = None,
    ) -> tk.StringVar:
        variable = tk.StringVar(value=value)
        ttk.Label(page, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10))
        ttk.Entry(page, textvariable=variable).grid(
            row=row, column=1, sticky="ew", pady=2
        )
        if browse:
            ttk.Button(
                page, text="Selecionar…", command=lambda: self.browse(variable, browse)
            ).grid(row=row, column=2, padx=(6, 0))
        return variable

    def browse(self, variable: tk.StringVar, kind: Browse) -> None:
        if kind == "file":
            selected = filedialog.askopenfilename(parent=self.root)
        elif kind == "save":
            selected = filedialog.asksaveasfilename(parent=self.root)
        else:
            selected = filedialog.askdirectory(parent=self.root)
        if selected:
            variable.set(selected)

    def example(self, name: str) -> str:
        return str(self.paths.resource(f"examples/{name}"))

    def build_foreground(self, page: ttk.Frame) -> None:
        self.detect_button = ttk.Button(
            page, text="Detectar Roblox", command=self.detect
        )
        self.detect_button.grid(row=0, column=0, sticky="w", pady=(0, 4))
        ttk.Label(page, textvariable=self.target_text, wraplength=600).grid(
            row=0, column=1, columnspan=2, sticky="w"
        )
        ttk.Checkbutton(
            page,
            text="Sessão autorizada e operador presente",
            variable=self.authorized,
            command=self.refresh_buttons,
        ).grid(row=1, columnspan=3, sticky="w")
        self.confirmation = self.field(page, 2, "Digite CONFIRMO")
        self.calibrate_button = ttk.Button(
            page, text="Calibrar ponto (15s)", command=self.calibrate
        )
        self.calibrate_button.grid(row=3, column=0, sticky="w", pady=4)
        ttk.Label(page, textvariable=self.point_text, wraplength=600).grid(
            row=3, column=1, columnspan=2, sticky="w"
        )
        self.config = self.field(
            page, 4, "Configuração", self.example("fishing_foreground.json"), "file"
        )
        self.patterns = self.field(
            page, 5, "Padrões visuais", self.example("fishing_patterns.json"), "file"
        )
        self.cycles = self.field(page, 6, "Limite de ciclos", LIMIT)
        self.timeout = self.field(page, 7, "Tempo limite (s)", LIMIT)
        self.focus_wait = self.field(page, 8, "Espera pelo foco (s)", "30")
        ttk.Checkbutton(
            page, text="Perfil estocástico (experimental)", variable=self.stochastic
        ).grid(row=9, columnspan=3, sticky="w")
        self.seed = self.field(page, 10, "Semente (opcional)")
        self.close_request = self.field(
            page, 11, "Arquivo de parada (opcional)", "", "save"
        )
        self.start_button = ttk.Button(
            page, text="Iniciar", command=self.start_foreground
        )
        self.start_button.grid(row=12, column=0, sticky="w", pady=(8, 0))
        ttk.Label(
            page, text="Depois de iniciar, volte ao Roblox. Use Esc para parar."
        ).grid(row=12, column=1, columnspan=2, sticky="w", pady=(8, 0))

    def build_other(self, tabs: ttk.Notebook) -> None:
        simulation = self.tab(tabs, "Simulação")
        cycles = self.field(simulation, 0, "Ciclos", "3")
        seed = self.field(simulation, 1, "Semente (opcional)")
        telemetry = self.field(simulation, 2, "JSONL (padrão em evidence)", "", "save")

        def simulate() -> None:
            output = telemetry.get().strip() or str(
                self.new_path("simulacao", ".jsonl")
            )
            args = ["simulate", "--cycles", cycles.get(), "--telemetry", output]
            if seed.get().strip():
                args += ["--seed", seed.get()]
            self.start_other(args, output)

        self.other_button(simulation, 3, "Simular", simulate)

        replay = self.tab(tabs, "Replay")
        video = self.field(replay, 0, "Vídeo local", browse="file")
        config = self.field(
            replay, 1, "Configuração", self.example("fishing_agent.json"), "file"
        )
        patterns = self.field(
            replay, 2, "Padrões visuais", self.example("fishing_patterns.json"), "file"
        )
        calibration = self.field(
            replay, 3, "Calibração (padrão no centro do vídeo)", "", "file"
        )

        def replay_video() -> None:
            if not video.get().strip():
                self.alert("Selecione um vídeo para o replay.")
                return
            values = (video.get(), config.get(), patterns.get(), calibration.get())
            self.start_job(lambda: run_replay(*values, self.stop, self.lines.append))

        self.other_button(replay, 4, "Rodar replay", replay_video)

        live = self.tab(tabs, "Diagnóstico Visual")
        monitor = self.field(live, 0, "Monitor", "1")
        frames = self.field(live, 1, "Máximo de quadros", "8")
        crop = self.field(live, 2, "Recorte (X Y Largura Altura)", "0 0 640 360")
        folder = self.field(live, 3, "Pasta de destino", str(self.evidence), "folder")
        live_config = self.field(
            live, 4, "Configuração", self.example("fishing_agent.json"), "file"
        )
        live_patterns = self.field(
            live, 5, "Padrões visuais", self.example("fishing_patterns.json"), "file"
        )

        def diagnose() -> None:
            output = Path(folder.get()) / self.new_path("diagnostico").name
            args = [
                "diagnose",
                "--monitor",
                monitor.get(),
                "--frames",
                frames.get(),
                "--output",
                str(output),
                "--config",
                live_config.get(),
                "--patterns",
                live_patterns.get(),
            ]
            if crop.get().strip():
                args += ["--crop", *crop.get().split()]
            self.start_other(args, str(output))

        self.other_button(live, 6, "Capturar diagnóstico", diagnose)

        report = self.tab(tabs, "Relatório JSONL")
        log = self.field(report, 0, "Arquivo JSONL", browse="file")

        def summarize() -> None:
            if not log.get().strip():
                self.alert("Selecione um arquivo JSONL para o relatório.")
                return
            self.start_other(["report", log.get()])

        self.other_button(report, 1, "Gerar resumo", summarize)

    def other_button(
        self,
        page: ttk.Frame,
        row: int,
        label: str,
        command: Callable[[], None],
    ) -> None:
        button = ttk.Button(page, text=label, command=command)
        button.grid(row=row, column=0, sticky="w", pady=(8, 0))
        self.other_buttons.append(button)

    def alert(self, reason: str) -> None:
        messagebox.showerror("AutoFarm", reason, parent=self.root)

    def detect(self) -> None:
        self.target = self.point = self.size = None
        self.point_text.set("Ponto pendente.")
        try:
            self.target = target = detect_target()
            self.target_text.set(
                f"PID {target.pid}  ·  HWND {target.hwnd:#x}\nEXE {target.exe}"
            )
        except (OSError, ValueError) as error:
            self.target_text.set(str(error))
        self.refresh_buttons()

    def calibrate(self) -> None:
        self.point = self.size = None
        self.deadline = monotonic() + 15
        self.refresh_buttons()
        self.countdown()

    def countdown(self) -> None:
        if self.deadline is None:
            return
        remaining = self.deadline - monotonic()
        if remaining > 0:
            self.point_text.set(
                f"{ceil(remaining)} s · Dê foco ao Roblox e posicione o cursor."
            )
            self.root.after(100, self.countdown)
            return
        self.deadline = None
        try:
            assert self.target is not None
            mouse = revalidate_target(self.target)
            if not mouse.is_foreground():
                raise ValueError("A janela do Roblox precisa estar em foco.")
            point, rect = mouse.cursor_in_client()
            valid = client_point(point, rect)
            if not mouse.is_foreground() or mouse.pressed_buttons(include_middle=True):
                raise ValueError(
                    "Mantenha o foco no Roblox e solte os botões do mouse."
                )
            self.size = (rect[2] - rect[0], rect[3] - rect[1])
            self.point = valid
            self.point_text.set(f"X = {valid[0]}   Y = {valid[1]}")
        except (OSError, ValueError) as error:
            self.point_text.set(str(error))
        self.refresh_buttons()

    def refresh_buttons(self) -> None:
        idle = self.job is None and self.deadline is None and not self.closing
        eligible = idle and not self.dpi_error
        self.detect_button.configure(state="normal" if eligible else "disabled")
        calibrate = eligible and self.target is not None
        self.calibrate_button.configure(state="normal" if calibrate else "disabled")
        start = (
            calibrate
            and self.point is not None
            and confirmed(self.authorized.get(), self.confirmation.get())
        )
        self.start_button.configure(state="normal" if start else "disabled")
        self.stop_button.configure(state="disabled" if idle else "normal")
        for button in self.other_buttons:
            button.configure(state="normal" if idle else "disabled")

    def open_evidence(self) -> None:
        try:
            self.evidence.mkdir(parents=True, exist_ok=True)
            os.startfile(self.evidence)
        except (AttributeError, OSError) as error:
            self.alert(str(error))

    def new_path(self, prefix: str, suffix: str = "") -> Path:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return self.evidence / f"{prefix}-{timestamp}-{uuid4().hex[:8]}{suffix}"

    def start_foreground(self) -> None:
        target, point, size = self.target, self.point, self.size
        if (
            target is None
            or point is None
            or not confirmed(self.authorized.get(), self.confirmation.get())
        ):
            return
        try:
            args = foreground_args(
                target,
                point,
                config=Path(self.config.get()),
                patterns=Path(self.patterns.get()),
                cycles=self.cycles.get(),
                timeout=self.timeout.get(),
                focus_wait=self.focus_wait.get(),
                stochastic=self.stochastic.get(),
                seed=self.seed.get(),
                close_request=self.close_request.get(),
            )
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            path = self.evidence / f"autofarm-continuous-{timestamp}.jsonl"
            self.evidence.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as error:
            self.alert(str(error))
            return
        self.confirmation.set("")
        self.point = self.size = None
        self.point_text.set(
            f"X = {point[0]}   Y = {point[1]} · Recalibre para a próxima sessão."
        )

        def run() -> int:
            with path.open("x", encoding="utf-8", buffering=1) as log:
                log_error = False

                def publish(record: dict[str, object]) -> None:
                    nonlocal log_error
                    line = (
                        json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
                    self.lines.append(line)
                    if not log_error:
                        try:
                            log.write(line)
                        except OSError as error:
                            log_error = True
                            self.stop.set()
                            self.lines.append(
                                f"Falha ao gravar o log. Encerrando. {error}\n"
                            )

                try:
                    mouse = revalidate_target(target)
                    if mouse.client_box()[2:] != size:
                        raise ValueError(
                            "A área cliente mudou. Calibre o ponto novamente."
                        )
                except (OSError, ValueError) as error:
                    publish({"event": "error", "message": str(error)})
                    return 1
                code = fishing_foreground.main(
                    args, cancelled=self.stop.is_set, publish=publish
                )
                return 1 if log_error else code

        self.start_job(run, str(path), "Sessão ativa. Mantenha o foco no Roblox.")

    def start_other(self, args: list[str], output: str = "") -> None:
        def run() -> int:
            if args[0] == "simulate" and output:
                Path(output).parent.mkdir(parents=True, exist_ok=True)
            return run_other(args, self.stop, self.lines.append)

        self.start_job(run, output)

    def start_job(
        self,
        run: Callable[[], int],
        output: str = "",
        status: str = "Executando…",
    ) -> None:
        self.stop.clear()
        self.log_path.set(output)
        self.status.set(status)
        self.job = self.worker.submit(run)
        self.refresh_buttons()

    def request_stop(self) -> None:
        if self.deadline is not None:
            self.deadline = None
            self.point_text.set("Calibração cancelada.")
            self.refresh_buttons()
        if self.job is not None:
            self.stop.set()
            self.status.set("Encerrando. Aguarde o resultado.")

    def close(self) -> None:
        self.closing = True
        self.request_stop()

    def poll(self) -> None:
        lines = []
        for _ in range(250):
            try:
                lines.append(self.lines.popleft())
            except IndexError:
                break
        if self.job is not None and self.job.done() and not self.lines:
            try:
                code = self.job.result()
            except Exception as error:
                lines.append(f"Erro: {error}\n")
                code = 1
            self.job = None
            self.status.set(f"EXIT={code}")
            lines.append(f"EXIT={code}\n")
            self.refresh_buttons()
        if lines:
            self.output.configure(state="normal")
            self.output.insert("end", "".join(lines))
            if int(self.output.index("end-1c").split(".")[0]) > 1500:
                self.output.delete("1.0", "501.0")
            self.output.configure(state="disabled")
            self.output.see("end")
        if self.closing and self.job is None:
            self.worker.shutdown(wait=False)
            self.root.destroy()
        else:
            self.root.after(80, self.poll)


def main() -> int:
    dpi_error = ""
    try:
        enable_dpi()
    except (AttributeError, OSError) as error:
        dpi_error = str(error)
    prepare_tcl()
    root = tk.Tk()
    paths = ReleasePaths.current()
    try:
        paths.prepare_examples()
    except OSError as error:
        root.withdraw()
        messagebox.showerror(
            "AutoFarm",
            f"Extraia o pacote para uma pasta gravável.\n{error}",
            parent=root,
        )
        root.destroy()
        return 1
    App(root, paths, dpi_error)
    root.mainloop()
    return 0
