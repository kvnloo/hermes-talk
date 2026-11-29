"""Experimental lanes status: a read-only view of the context board for UIs.

``GET /blackboard?call=`` is built only from what the board and the run
registry already recorded. Reading it must never change what the voice hears.
"""

from __future__ import annotations

import json
import threading
import time

import pytest
from test_dashboard_api import FakeRequest, api, call

import talk_blackboard
import talk_runs

CALL = "ts-status"


class QueryRequest(FakeRequest):
    """The dashboard's FakeRequest plus the query string a GET route reads."""

    def __init__(self, query=None, **kwargs):
        super().__init__(**kwargs)
        self.query_params = dict(query or {})


@pytest.fixture(autouse=True)
def bound_call(monkeypatch):
    monkeypatch.delenv("TALK_LANES_BLACKBOARD", raising=False)
    talk_runs.reset_for_tests()
    talk_blackboard.reset_for_tests()
    talk_runs.attach_owner(
        talk_session_id=CALL,
        generation_id="gen-status",
        hermes_session_id=None,
        operator="test",
        profile=None,
    )
    yield
    talk_runs.reset_for_tests()
    talk_blackboard.reset_for_tests()


@pytest.fixture
def board_on(monkeypatch):
    monkeypatch.setenv("TALK_LANES_BLACKBOARD", "1")


def _wait_terminal(run_id: int, timeout: float = 3.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = talk_runs.get_run(run_id)
        if run and run["status"] in talk_runs.TERMINAL_STATUSES:
            return run
        time.sleep(0.01)
    raise AssertionError(f"run {run_id} never finished")


def _run(label: str, output: str = "the build is green", *, fail: bool = False):
    """A delegated run held open until the test releases it."""

    gate = threading.Event()

    def worker(_run_id: int) -> str:
        assert gate.wait(3.0)
        if fail:
            raise RuntimeError(output)
        return output

    return talk_runs.start_run("agent", label, worker), gate


def _finish(run_id: int, gate: threading.Event) -> None:
    gate.set()
    _wait_terminal(run_id)


def _status(query=None, **kwargs) -> dict:
    return call(api.lanes_blackboard, QueryRequest(query or {"call": CALL}, **kwargs))


# -- the board's read-only view ---------------------------------------------------


def test_peek_does_not_mark_cards_heard(board_on):
    board = talk_blackboard.BOARD
    board.attach(CALL, label="did it pass", author="run 1", text="yes", epoch=0, verified=True)

    first = board.peek(CALL)
    again = board.peek(CALL)
    read = board.read(CALL)

    assert first["cards"][0]["heard"] is False
    assert again["cards"] == first["cards"]
    # The voice still has not heard it: peeking was not hearing.
    assert read["new_since_last_read"] == [read["cards"][0]["id"]]
    assert board.peek(CALL)["cards"][0]["heard"] is True


def test_peek_of_an_unknown_call_is_an_empty_board():
    view = talk_blackboard.BOARD.peek("nobody")

    assert view == {
        "epoch": 0, "topic": "", "cards": [], "open": "", "shelf": [], "lanes": [],
    }


def test_peek_reports_the_epoch_and_shelved_cards(board_on):
    board = talk_blackboard.BOARD
    board.user_turn(CALL, "did the nightly build pass")
    board.attach(CALL, label="nightly build", author="run 1", text="green", epoch=0,
                 verified=True)
    board.user_turn(CALL, "what is the weather tomorrow morning")
    board.bump(CALL, "barge-in")

    view = board.peek(CALL)

    assert view["epoch"] == 1
    assert view["cards"] == []
    assert [card["claim"] for card in view["shelf"]] == ["green"]


def test_lane_states_come_from_what_the_board_recorded(board_on):
    board = talk_blackboard.BOARD
    board.dispatch(CALL, 1, "still going")
    board.dispatch(CALL, 2, "drafted")
    board.attach(CALL, label="drafted", author="run 2", text="maybe", epoch=0, run_id=2)
    board.dispatch(CALL, 3, "checked")
    board.attach(CALL, label="checked", author="run 3", text="yes", epoch=0, verified=True,
                 run_id=3)
    board.dispatch(CALL, 4, "broke")
    board.attach(CALL, label="broke", author="run 4", text="boom", epoch=0, failed=True,
                 run_id=4)

    states = {lane["run"]: lane["state"] for lane in board.peek(CALL)["lanes"]}

    assert states == {1: "thinking", 2: "answered", 3: "verified", 4: "failed"}


def test_a_run_cancelled_by_a_barge_in_is_dropped_not_thinking(board_on):
    board = talk_blackboard.BOARD
    board.dispatch(CALL, 1, "slow lookup")
    board.bump(CALL, "barge-in")
    board.dispatch(CALL, 2, "fresh lookup")

    lanes = {lane["run"]: lane for lane in board.peek(CALL)["lanes"]}

    assert lanes[1]["state"] == "dropped" and lanes[1]["epoch"] == 0
    assert lanes[2]["state"] == "thinking" and lanes[2]["epoch"] == 1


def test_a_corrected_runs_lane_is_superseded(board_on):
    board = talk_blackboard.BOARD
    board.dispatch(CALL, 1, "the answer")
    board.attach(CALL, label="the answer", author="run 1", text="41", epoch=0, run_id=1)
    board.dispatch(CALL, 2, "the answer")
    board.attach(CALL, label="the answer", author="run 2", text="42", epoch=0, run_id=2)
    board.correct(CALL, "the answer", author="run 2", text="42")

    lanes = {lane["run"]: lane["state"] for lane in board.peek(CALL)["lanes"]}

    assert lanes == {1: "superseded", 2: "verified"}


def test_lanes_are_bounded():
    board = talk_blackboard.Blackboard()
    for run_id in range(talk_blackboard.MAX_SLOTS_PER_CALL * 3):
        board.dispatch(CALL, run_id, f"job {run_id}")

    lanes = board.peek(CALL)["lanes"]

    assert len(lanes) <= talk_blackboard.MAX_LANES
    assert lanes[-1]["run"] == talk_blackboard.MAX_SLOTS_PER_CALL * 3 - 1


# -- the route ----------------------------------------------------------------------


def test_route_while_off_says_so_and_reads_nothing(monkeypatch):
    monkeypatch.setattr(talk_blackboard.BOARD, "peek", lambda *_a: pytest.fail("peeked while off"))

    body = _status()

    assert body == {
        "ok": True, "enabled": False, "call": CALL, "epoch": 0, "topic": "", "cards": [],
        "open": "", "shelf": [], "lanes": [],
    }


def test_route_reports_cards_and_lanes_for_a_delegated_run(board_on):
    run_id, gate = _run("is the build green")
    thinking = _status()["lanes"]
    _finish(run_id, gate)
    talk_blackboard.BOARD.verify(CALL, "is the build green", author=f"run {run_id}")

    body = _status()

    assert thinking == [{
        "run": run_id, "id": f"run {run_id}", "label": "is the build green", "kind": "agent",
        "state": "thinking", "epoch": 0, "slot": "is the build green",
    }]
    assert body["enabled"] is True and body["call"] == CALL and body["epoch"] == 0
    assert [lane["state"] for lane in body["lanes"]] == ["verified"]
    assert body["cards"][0]["claim"] == "the build is green"
    assert body["cards"][0]["support"] == [f"run {run_id}"]
    assert body["cards"][0]["heard"] is False


def test_reading_the_route_never_changes_what_the_voice_hears(board_on):
    run_id, gate = _run("is the build green")
    _finish(run_id, gate)
    talk_blackboard.BOARD.verify(CALL, "is the build green", author=f"run {run_id}")

    for _ in range(3):
        _status()
    read = talk_blackboard.BOARD.read(CALL)

    assert len(read["new_since_last_read"]) == 1 and read["interrupt"] is False
    assert _status()["cards"][0]["heard"] is True


def test_a_failed_runs_output_is_not_exposed_through_lanes(board_on):
    run_id, gate = _run("flaky job", "secret-token-123 stack trace", fail=True)
    _finish(run_id, gate)

    body = _status()

    assert [lane["state"] for lane in body["lanes"]] == ["failed"]
    assert "secret-token-123" not in json.dumps(body)


def test_route_defaults_to_the_bound_call(board_on):
    run_id, gate = _run("is the build green")
    _finish(run_id, gate)

    body = call(api.lanes_blackboard, QueryRequest({}))

    assert body["call"] == CALL and len(body["lanes"]) == 1


def test_route_for_another_call_sees_only_that_calls_board(board_on):
    run_id, gate = _run("is the build green")
    _finish(run_id, gate)

    body = _status({"call": "ts-someone-else"})

    assert body["call"] == "ts-someone-else" and body["lanes"] == [] and body["cards"] == []


@pytest.mark.parametrize("bad", ["x" * 129, "has space", "../etc", "a\nb"])
def test_route_refuses_a_malformed_call_id(board_on, bad):
    with pytest.raises(api.HTTPException) as excinfo:
        _status({"call": bad})

    assert excinfo.value.status_code == 400


def test_route_without_any_call_is_a_client_error(board_on):
    talk_runs.detach_owner()

    with pytest.raises(api.HTTPException) as excinfo:
        call(api.lanes_blackboard, QueryRequest({}))

    assert excinfo.value.status_code == 400


def test_route_is_gated_like_every_other_route():
    with pytest.raises(api.HTTPException) as excinfo:
        _status(host="203.0.113.9")

    assert excinfo.value.status_code == 403
    assert api.lanes_blackboard in api.ROUTE_HANDLERS
