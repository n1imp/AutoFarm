"""Execução opt-in das intenções de pesca em uma bancada em primeiro plano."""

from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns
from typing import Literal, Protocol

from autofarm.actions import SafetyController
from autofarm.fishing_agent import FishingIntent

Point = tuple[int, int]
MousePacket = Literal["move", "right_down", "right_up", "left_down", "left_up"]
Release = Literal["right_up", "left_up"]
PACKETS: dict[str, tuple[MousePacket, ...]] = {
    "position": ("move",),
    "right_down": ("right_down",),
    "right_up": ("right_up",),
    "left_down": ("left_down",),
    "left_up": ("left_up",),
    "left_click": ("left_down", "left_up"),
}
RELEASE_FOR_PRESS: dict[MousePacket, Release] = {
    "left_down": "left_up",
    "right_down": "right_up",
}


@dataclass(frozen=True, slots=True)
class Delivery:
    packets: int
    error: str | None = None


class MouseBackend(Protocol):
    def validate(self, point: Point | None) -> str | None: ...

    def send(
        self, packets: tuple[MousePacket, ...], point: Point | None
    ) -> Delivery: ...


@dataclass(frozen=True, slots=True)
class ExecutionEvent:
    action_id: int
    action: str
    status: str
    time_ns: int
    packets: int = 0
    reason: str | None = None


class ForegroundExecutor:
    def __init__(
        self,
        mouse: MouseBackend,
        safety: SafetyController,
        *,
        stop_requested: Callable[[], str | None] | None = None,
    ) -> None:
        self._mouse = mouse
        self._safety = safety
        self._stop_requested = stop_requested
        self._lock = Lock()
        self._held: set[Release] = set()
        self._release_attempted: set[Release] = set()
        self._events: list[ExecutionEvent] = []
        self._action_id = 0

    @property
    def events(self) -> tuple[ExecutionEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def drain_events(self) -> tuple[ExecutionEvent, ...]:
        with self._lock:
            events = tuple(self._events)
            self._events.clear()
            return events

    @property
    def pending_release(self) -> tuple[Release, ...]:
        with self._lock:
            return tuple(sorted(self._held))

    @property
    def deferred_release(self) -> tuple[Release, ...]:
        with self._lock:
            return tuple(sorted(self._held - self._release_attempted))

    def execute(
        self,
        scheduled: tuple[FishingIntent, ...],
        *,
        submission_allowed: Callable[[], bool] | None = None,
    ) -> tuple[FishingIntent, ...]:
        """Retorna as intenções submetidas. O receptor confirma os eventos."""
        submitted: list[FishingIntent] = []
        with self._lock:
            for action in scheduled:
                self._request(action.kind)
                if self._execute_one(action, submission_allowed):
                    submitted.append(action)
            if self._stop_reason() is not None:
                self._cleanup()
        return tuple(submitted)

    def cancel(self) -> str:
        return self._stop("cancelled")

    def emergency_stop(self) -> str:
        return self._stop("emergency")

    def _stop(self, reason: str) -> str:
        requested_ns = perf_counter_ns()
        reason = self._safety.stop(reason)
        # Publica o cancelamento antes de esperar uma chamada de entrada em curso.
        with self._lock:
            self._events.append(
                ExecutionEvent(0, "stop", "stop_requested", requested_ns, reason=reason)
            )
            self._cleanup()
        return reason

    def _request(self, action: str) -> None:
        self._action_id += 1
        self._record(action, "requested")

    def _record(
        self, action: str, status: str, *, packets: int = 0, reason: str | None = None
    ) -> None:
        self._events.append(
            ExecutionEvent(
                self._action_id, action, status, perf_counter_ns(), packets, reason
            )
        )

    def _stop_reason(self) -> str | None:
        reason = self._safety.reason
        if reason is None and self._stop_requested is not None:
            if (reason := self._stop_requested()) is not None:
                reason = self._safety.stop(reason)
                self._events.append(
                    ExecutionEvent(
                        0, "stop", "stop_requested", perf_counter_ns(), reason=reason
                    )
                )
        return reason

    def _execute_one(
        self, action: FishingIntent, submission_allowed: Callable[[], bool] | None
    ) -> bool:
        if (reason := self._stop_reason()) is not None:
            self._record(action.kind, "cancelled", reason=reason)
            return False

        packets = PACKETS[action.kind]
        if (action.kind == "position") != (action.point is not None):
            reason = "invalid_point"
        elif action.kind in ("left_up", "right_up") and action.kind not in self._held:
            reason = "unpaired_release"
        elif RELEASE_FOR_PRESS.get(packets[0]) in self._held:
            reason = "already_held"
        else:
            reason = self._mouse.validate(action.point)
        if (stopped := self._stop_reason()) is not None:
            self._record(action.kind, "cancelled", reason=stopped)
            return False
        if reason is not None:
            self._record(action.kind, "rejected", reason=reason)
            self._safety.stop(reason)
            return False

        if submission_allowed is not None and not submission_allowed():
            self._record(action.kind, "skipped", reason="observation_changed")
            return False

        delivery = self._send(packets, action.point)
        if delivery.packets == len(packets) and delivery.error is None:
            self._record(action.kind, "submitted", packets=delivery.packets)
            return True
        self._record(
            action.kind, "rejected", packets=delivery.packets, reason=delivery.error
        )
        self._safety.stop("delivery_error")
        return False

    def _send(self, packets: tuple[MousePacket, ...], point: Point | None) -> Delivery:
        try:
            delivery = self._mouse.send(packets, point)
        except OSError as exc:
            return Delivery(0, str(exc))
        for packet in packets[: delivery.packets]:
            if (release := RELEASE_FOR_PRESS.get(packet)) is not None:
                self._held.add(release)
            elif packet in ("left_up", "right_up"):
                self._held.discard(packet)
        return delivery

    def _cleanup(self) -> None:
        for release in sorted(self._held - self._release_attempted):
            self._request(release)
            if (reason := self._mouse.validate(None)) is not None:
                self._record(release, "cleanup_deferred", reason=reason)
                continue
            self._release_attempted.add(release)
            delivery = self._send((release,), None)
            if delivery.packets == 1 and delivery.error is None:
                self._record(release, "submitted", packets=1, reason="cleanup")
            else:
                self._record(release, "cleanup_rejected", reason=delivery.error)
