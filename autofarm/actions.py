from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from threading import Lock
from typing import TypeVar

from autofarm.models import ActionIntent, ActionKind

Receipt = TypeVar("Receipt")


class ActionScheduler:
    def resolve(self, intents: Iterable[ActionIntent]) -> tuple[ActionIntent, ...]:
        movement: ActionIntent | None = None
        weapon: ActionIntent | None = None
        for intent in sorted(
            intents, key=lambda item: (-item.priority, item.kind.value, item.target)
        ):
            if intent.kind is ActionKind.MOVE:
                if movement is None:
                    movement = intent
            elif weapon is None:
                weapon = intent
        return tuple(intent for intent in (movement, weapon) if intent is not None)


class SafetyController:
    def __init__(self) -> None:
        self._lock = Lock()
        self._reason: str | None = None

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def stop(self, reason: str) -> str:
        with self._lock:
            if self._reason is None:
                self._reason = reason
            return self._reason

    @contextmanager
    def _execution_gate(self) -> Iterator[bool]:
        with self._lock:
            yield self._reason is None


class SimulatedActionExecutor:
    def __init__(self, safety: SafetyController) -> None:
        self._safety = safety

    def execute(self, scheduled: tuple[Receipt, ...]) -> tuple[Receipt, ...]:
        """Emite apenas recibos simulados, observáveis pelo chamador."""
        with self._safety._execution_gate() as enabled:
            return scheduled if enabled else ()
