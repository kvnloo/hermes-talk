"""Experimental delegation routing seam (opt-in, off by default).

``delegate_task`` hands a task to a background run. This module is the one
place between the model's call and that run where something else may look at
the task first. It is a hook and a no-op default, nothing more: it chooses no
model, calls no provider, and starts nothing itself.

A router is a function ``router(Delegation) -> Route`` set with
:func:`set_router`. It sees the validated request (task, admission
declaration, the call and its blackboard epoch) and may:

- ``Route.proceed()``: let the task go to the run path unchanged;
- ``Route.answer(text, source=...)``: answer directly. Nothing is started, and
  the spoken reply says so, so the voice never claims background work that
  does not exist;
- ``Route.refuse(reason)``: decline. Nothing is started and the reason is spoken.

Failure is closed: a router that raises, or returns anything else, starts no
run, and the spoken sentence names only the exception type, never its message
(which could carry anything). An answer that comes back after the operator
interrupted (the call's blackboard epoch moved while the router worked) is
dropped, the same rule the blackboard applies to late run results.

Nothing here runs unless ``TALK_LANES_ROUTING`` (or the *Experimental · Lanes
routing* plugin setting) is on. With it off, or on with no router set, a
delegated task reaches ``run_agent`` exactly as before.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass

try:
    from . import talk_blackboard, talk_config, talk_runs
except ImportError:  # pragma: no cover - flat-module fallback (Hermes file-path load)
    import talk_blackboard
    import talk_config
    import talk_runs

_log = logging.getLogger(__name__)

ACTION_PROCEED = "proceed"
ACTION_ANSWER = "answer"
ACTION_REFUSE = "refuse"

#: Bounds on router-supplied text. An answer is read aloud; a source label and
#: a refusal reason are spliced into a sentence, so they are short and plain.
MAX_ANSWER_CHARS = 1_500
MAX_SOURCE_CHARS = 40
MAX_REASON_CHARS = 200
DEFAULT_SOURCE = "A helper lane"

_SOURCE_UNSAFE = re.compile(r"[^A-Za-z0-9 ._:-]")


@dataclass(frozen=True)
class Delegation:
    """What a router is told about one ``delegate_task`` call, after validation."""

    task: str
    background: bool
    execution_mode: str | None
    resource_keys: tuple[str, ...]
    #: The Talk call this task belongs to, when one is bound.
    call_id: str | None
    #: The call's blackboard epoch now, or None while the blackboard is off.
    epoch: int | None


@dataclass(frozen=True)
class Route:
    """A router's decision. Build it with :meth:`proceed`, :meth:`answer`, :meth:`refuse`."""

    action: str
    text: str = ""
    source: str = ""

    @classmethod
    def proceed(cls) -> Route:
        return cls(ACTION_PROCEED)

    @classmethod
    def answer(cls, text: str, source: str = "") -> Route:
        return cls(ACTION_ANSWER, text, source)

    @classmethod
    def refuse(cls, reason: str) -> Route:
        return cls(ACTION_REFUSE, reason)


Router = Callable[[Delegation], Route]

_LOCK = threading.Lock()
_ROUTER: Router | None = None


def enabled() -> bool:
    """The Experimental toggle, resolved now. Unreadable or junk means off here."""

    try:
        return talk_config.lanes_routing()
    except talk_config.TalkConfigError as exc:
        _log.debug("lanes routing off: %s", exc)
        return False


def set_router(router: Router) -> None:
    """Install the router. One at a time: a second call replaces the first."""

    global _ROUTER
    with _LOCK:
        _ROUTER = router


def clear_router() -> None:
    global _ROUTER
    with _LOCK:
        _ROUTER = None


def reset_for_tests() -> None:
    clear_router()


def _plain(text: object, limit: int) -> str:
    """One bounded line: whitespace collapsed, so text cannot add paragraphs."""

    return " ".join(str(text or "").split())[:limit].strip()


def route_delegation(
    task: str,
    *,
    background: bool | None,
    execution_mode: str | None,
    resource_keys: tuple[str, ...],
) -> str | None:
    """Consult the router. ``None`` means "carry on to the run path unchanged".

    Anything else is the finished spoken reply and nothing was handed to a run.
    """

    if not enabled():
        return None
    with _LOCK:
        router = _ROUTER
    if router is None:
        return None
    owner = talk_runs.current_owner()
    call_id = owner.get("talkSessionId") if owner else None
    epoch = talk_blackboard.BOARD.epoch(call_id) if call_id and talk_blackboard.enabled() else None
    delegation = Delegation(
        task=task,
        background=background is not False,
        execution_mode=execution_mode,
        resource_keys=tuple(resource_keys),
        call_id=call_id,
        epoch=epoch,
    )
    try:
        decision = router(delegation)
        if not isinstance(decision, Route) or decision.action not in {
            ACTION_PROCEED, ACTION_ANSWER, ACTION_REFUSE,
        }:
            raise TypeError("a router must return a Route")
        spoken = _speak(decision)
    except Exception as exc:  # noqa: BLE001 - a bad router must close the door, not open it
        _log.warning("lanes router failed: %s: %s", type(exc).__name__, exc)
        return (
            f"I couldn't route that work ({type(exc).__name__}), "
            "so I didn't start a background run."
        )
    if spoken is None:
        return None
    interrupted = (
        epoch is not None and call_id is not None and talk_blackboard.BOARD.epoch(call_id) != epoch
    )
    if decision.action == ACTION_ANSWER and interrupted:
        return "That helper's answer arrived after you interrupted, so I dropped it."
    return spoken


def _speak(decision: Route) -> str | None:
    if decision.action == ACTION_PROCEED:
        return None
    if decision.action == ACTION_REFUSE:
        reason = _plain(decision.text, MAX_REASON_CHARS).rstrip(".")
        return f"I didn't start that work: {reason or 'it was declined'}."
    answer = _plain(decision.text, MAX_ANSWER_CHARS)
    if not answer:
        raise ValueError("an answer needs text")
    source = _plain(_SOURCE_UNSAFE.sub("", decision.source), MAX_SOURCE_CHARS)
    return (
        f"{source or DEFAULT_SOURCE} answered directly and no background work was started: "
        f"{answer}"
    )


__all__ = [
    "ACTION_ANSWER",
    "ACTION_PROCEED",
    "ACTION_REFUSE",
    "DEFAULT_SOURCE",
    "MAX_ANSWER_CHARS",
    "MAX_REASON_CHARS",
    "MAX_SOURCE_CHARS",
    "Delegation",
    "Route",
    "clear_router",
    "enabled",
    "reset_for_tests",
    "route_delegation",
    "set_router",
]
