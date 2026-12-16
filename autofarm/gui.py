"""Interface portátil para as sessões do AutoFarm."""

import json
import os
import tkinter as tk
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from queue import SimpleQueue
from threading import Event
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from typing import Literal, cast
from uuid import uuid4

from autofarm.foreground_bench import prepare_tcl
from autofarm.gui_controller import (
    LIMIT,
    SessionSignals,
    enable_dpi,
    foreground_options,
    run_other,
    run_replay,
    run_session,
)
from autofarm.release_paths import ReleasePaths

Browse = Literal["file", "save", "folder"]
SESSION_STATES = {
    "preparing": "Preparando",
    "calibrating": "Calibrando",
    "running": "Rodando",
    "paused": "Pausado",
    "stopped": "Parado",
}
SESSION_REASONS = {
    "button_already_pressed": "Solte os botões do mouse antes de iniciar.",
    "emergency": "Esc pressionado.",
    "focus_lost": "O Roblox perdeu o foco.",
    "focus_timeout": "O Roblox não recebeu foco dentro do prazo.",
    "geometry_changed": "A área cliente mudou. Prepare a sessão para recalibrar.",
    "identity_changed": "O alvo mudou. Prepare a sessão para detectá-lo novamente.",
    "operator_pause": "Pausa solicitada.",
    "point_outside_target": "Posicione o cursor em uma área livre do Roblox.",
    "timeout": "O tempo limite da sessão terminou.",
}


class App:
    def __init__(self, root: tk.Tk, paths: ReleasePaths, dpi_error: str) -> None:
        self.root = root
        self.paths = paths
        self.evidence = paths.app / "evidence"
        self.dpi_error = dpi_error
        self.session: SessionSignals | None = None
        self.session_state = "stopped"
        self.updates: SimpleQueue[dict[str, object]] = SimpleQueue()
        self.job: Future[int] | None = None
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.stop = Event()
        self.closing = False
        self.lines: deque[str] = deque(maxlen=2000)
        self.other_buttons: list[ttk.Button] = []
        self.target_text = tk.StringVar(
            value=dpi_error or "O alvo é detectado a cada início."
        )
        self.point_text = tk.StringVar(value="Ponto pendente.")
        self.status = tk.StringVar(value="Pronto")
        self.session_status = tk.StringVar(value="Parado")
        self.counts = tk.StringVar(
            value="Tentativas 0   ·   Com recompensa 0   ·   Sem recompensa 0"
        )
        self.rewards = tk.StringVar(value="Ganhos 0")
        self.log_path = tk.StringVar()
        self.continue_without_reward = tk.BooleanVar()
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
        self.stop_button = ttk.Button(bar, text="Parar", command=self.request_stop)
        self.stop_button.pack(side="right")
        log = ttk.Entry(body, textvariable=self.log_path, state="readonly")
        log.pack(fill="x", pady=(0, 5))
        self.output = ScrolledText(body, height=9, wrap="word", state="disabled")
        self.output.pack(fill="both", expand=True)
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
        ttk.Label(page, textvariable=self.session_status).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(page, textvariable=self.target_text, wraplength=600).grid(
            row=0, column=1, columnspan=2, sticky="w"
        )
        ttk.Checkbutton(
            page,
            text="Continuar pescando mesmo sem receber recompensa",
            variable=self.continue_without_reward,
        ).grid(row=1, columnspan=3, sticky="w")
        ttk.Label(page, text="Ponto na janela").grid(
            row=2, column=0, sticky="w", pady=4
        )
        ttk.Label(page, textvariable=self.point_text, wraplength=600).grid(
            row=2, column=1, columnspan=2, sticky="w"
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
            page, text="Preparar e iniciar", command=self.start_foreground
        )
        self.start_button.grid(row=12, column=0, sticky="w", pady=(8, 0))
        self.pause_button = ttk.Button(page, text="Pausar", command=self.request_pause)
        self.pause_button.grid(row=12, column=1, sticky="w", pady=(8, 0))
        self.resume_button = ttk.Button(
            page, text="Retomar", command=self.request_resume
        )
        self.resume_button.grid(row=12, column=2, sticky="w", pady=(8, 0))
        ttk.Label(
            page, text="Para atualizar o alvo ou recalibrar, pare e prepare novamente."
        ).grid(row=13, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(page, textvariable=self.counts).grid(row=14, columnspan=3, sticky="w")
        ttk.Label(page, textvariable=self.rewards).grid(
            row=15, columnspan=3, sticky="w"
        )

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

    def refresh_buttons(self) -> None:
        idle = self.job is None and not self.closing
        start = idle and not self.dpi_error
        self.start_button.configure(state="normal" if start else "disabled")
        active = self.session is not None and not self.stop.is_set()
        self.pause_button.configure(
            state="normal"
            if active and self.session_state == "running"
            else "disabled",
        )
        self.resume_button.configure(
            state="normal" if active and self.session_state == "paused" else "disabled",
        )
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
        if self.job is not None or self.dpi_error:
            return
        try:
            options = foreground_options(
                config=Path(self.config.get()),
                patterns=Path(self.patterns.get()),
                cycles=self.cycles.get(),
                timeout=self.timeout.get(),
                focus_wait=self.focus_wait.get(),
                stochastic=self.stochastic.get(),
                continue_without_reward=self.continue_without_reward.get(),
                seed=self.seed.get(),
                close_request=self.close_request.get(),
            )
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            path = self.evidence / f"autofarm-continuous-{timestamp}.jsonl"
            self.evidence.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as error:
            self.alert(str(error))
            return
        signals = self.session = SessionSignals(self.stop)
        self.target_text.set("Procurando o Roblox…")
        self.point_text.set("Ponto pendente.")
        self.show_counts({})
        self.session_state = "preparing"
        self.session_status.set(SESSION_STATES[self.session_state])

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
                    if record.get("event") in {
                        "session_state",
                        "session_target",
                        "session_point",
                        "session_progress",
                        "summary",
                        "release_pending",
                        "error",
                    }:
                        self.updates.put(record)
                    if not log_error:
                        try:
                            log.write(line)
                        except OSError as error:
                            log_error = True
                            self.stop.set()
                            self.lines.append(
                                f"Falha ao gravar o log. Encerrando. {error}\n"
                            )

                code = run_session(options, signals, publish)
                return 1 if log_error else code

        self.start_job(run, str(path), "Preparando a sessão…")

    def request_resume(self) -> None:
        if (
            self.session is not None
            and not self.stop.is_set()
            and self.session_state == "paused"
        ):
            self.session.resume.set()
            self.session_state = "preparing"
            self.session_status.set(SESSION_STATES[self.session_state])
            self.refresh_buttons()

    def request_pause(self) -> None:
        if (
            self.session is not None
            and not self.stop.is_set()
            and self.session_state == "running"
        ):
            self.session.pause.set()
            self.status.set("Pausa solicitada. Aguarde a soltura do mouse.")
            self.pause_button.configure(state="disabled")

    def show_counts(self, record: dict[str, object]) -> None:
        self.counts.set(
            f"Tentativas {record.get('attempts', 0)}   ·   "
            f"Com recompensa {record.get('completed', 0)}   ·   "
            f"Sem recompensa {record.get('without_reward', 0)}"
        )
        gains = cast(dict[str, int], record.get("rewards", {}))
        self.rewards.set(
            "Ganhos   ·   "
            + "  ·  ".join(f"{name} {count}" for name, count in gains.items())
            if gains
            else "Ganhos 0"
        )

    def show_session_update(self, record: dict[str, object]) -> None:
        match record["event"]:
            case "session_state":
                self.session_state = str(record["state"])
                self.session_status.set(SESSION_STATES[self.session_state])
                if not self.stop.is_set():
                    if self.session_state == "calibrating":
                        self.point_text.set(
                            f"{record['seconds']} s · Posicione o cursor no Roblox."
                        )
                    elif self.session_state == "preparing":
                        self.status.set(
                            f"Dê foco ao Roblox em até {record['seconds']} s."
                        )
                    elif self.session_state == "paused":
                        reason = SESSION_REASONS.get(
                            str(record["reason"]), "Sessão pausada."
                        )
                        self.status.set(f"{reason} Clique em Retomar para continuar.")
                    elif self.session_state == "running":
                        self.status.set("Rodando · Esc para parar.")
                self.refresh_buttons()
            case "session_target":
                handle = cast(int, record["hwnd"])
                self.target_text.set(
                    f"PID {record['pid']}  ·  HWND {handle:#x}\nEXE {record['exe']}"
                )
            case "session_point":
                self.point_text.set(f"X = {record['x']}   Y = {record['y']}")
            case "session_progress":
                self.show_counts(record)
            case "summary":
                self.show_counts(record)
                terminal_reason = SESSION_REASONS.get(str(record["reason"]))
                if terminal_reason:
                    self.point_text.set(terminal_reason)
                if record["pending_release"]:
                    self.point_text.set("Soltura pendente. Confira os botões físicos.")
            case "release_pending":
                self.status.set("Volte ao Roblox para permitir a soltura do mouse.")
            case "error":
                self.point_text.set(str(record["message"]))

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
        if self.job is not None:
            self.stop.set()
            self.status.set("Encerrando. Aguarde o resultado.")
            self.refresh_buttons()

    def close(self) -> None:
        self.closing = True
        self.request_stop()

    def poll(self) -> None:
        while not self.updates.empty():
            self.show_session_update(self.updates.get_nowait())
        lines = []
        for _ in range(250):
            try:
                lines.append(self.lines.popleft())
            except IndexError:
                break
        if (
            self.job is not None
            and self.job.done()
            and not self.lines
            and self.updates.empty()
        ):
            try:
                code = self.job.result()
            except Exception as error:
                lines.append(f"Erro: {error}\n")
                code = 1
            self.job = None
            if self.session is not None:
                self.session = None
                self.session_state = "stopped"
                self.session_status.set(SESSION_STATES[self.session_state])
                self.status.set(f"Parado · EXIT={code}")
            else:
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
