"""Controlador de pesca em um processo filho da bancada controlada."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing import get_context
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING, Literal, cast

from pydantic import PositiveInt

from autofarm.actions import SafetyController
from autofarm.fishing_agent import (
    AgentState,
    AgentTick,
    Calibration,
    FishingController,
    FishingSettings,
    WindowGeometry,
)
from autofarm.models import FishingObservation, StrictModel
from autofarm.runtime import MonotonicClock

if TYPE_CHECKING:
    from multiprocessing.connection import PipeConnection


class SessionScope(StrictModel):
    place_id: PositiveInt
    universe_id: PositiveInt
    experience: str
    execution_mode: Literal["FOREGROUND"]
    platform: Literal["WINDOWS"]
    authorization_reported: bool
    authorization_verified: bool = False
    test_instance_verified: bool = False
    test_instance_id: str | None = None


def serve_controller(connection: Connection | PipeConnection) -> None:
    agent: FishingController | None = None
    safety = SafetyController()
    with connection:
        try:
            while True:
                match connection.recv():
                    case ("start", settings, calibration):
                        safety = SafetyController()
                        agent = FishingController(
                            settings,
                            calibration,
                            MonotonicClock(),
                            safety,
                            require_visual_cues=True,
                        )
                        connection.send((agent.state, agent.next_due_ns))
                    case ("step", window, observation, reason) if agent is not None:
                        if reason is not None:
                            safety.stop(reason)
                        tick = agent.step(window, observation)
                        connection.send((tick, agent.next_due_ns))
                    case _:
                        raise ValueError("Comando do controlador inválido")
        except (EOFError, BrokenPipeError):
            return


class ProcessController:
    def __init__(self, connection: Connection | PipeConnection, pid: int) -> None:
        self.connection = connection
        self.pid = pid
        self.state = AgentState.UNCALIBRATED
        self.completed = self.failed = self.next_due_ns = 0
        self.safety = SafetyController()

    def _request(self, *request: object) -> object:
        try:
            self.connection.send(request)
            if not self.connection.poll(5):
                raise TimeoutError("Tempo de resposta excedido")
            return self.connection.recv()
        except (EOFError, OSError) as error:
            self.connection.close()
            self.safety.stop("controller_unavailable")
            raise OSError("Canal do controlador indisponível") from error

    def start(
        self,
        settings: FishingSettings,
        calibration: Calibration,
        safety: SafetyController,
    ) -> None:
        self.safety = safety
        self.state, self.next_due_ns = cast(
            tuple[AgentState, int], self._request("start", settings, calibration)
        )
        self.completed = self.failed = 0

    def step(
        self, window: WindowGeometry, observation: FishingObservation
    ) -> AgentTick:
        tick, self.next_due_ns = cast(
            tuple[AgentTick, int],
            self._request("step", window, observation, self.safety.reason),
        )
        self.state = tick.state
        self.completed, self.failed = tick.completed, tick.failed
        return tick


@contextmanager
def controller_process() -> Iterator[ProcessController]:
    context = get_context("spawn")
    parent, child = context.Pipe()
    with parent, child:
        worker = context.Process(target=serve_controller, args=(child,))
        worker.start()
        try:
            child.close()
            assert worker.pid is not None
            yield ProcessController(parent, worker.pid)
        finally:
            parent.close()
            worker.join(5)
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
            worker.close()
