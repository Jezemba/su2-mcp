"""B389: the server keeps answering while an SU2 call works; SU2 work runs one call at a time with a bounded wait.

No SU2 binaries: slow fake tools stand in for a solve. The real server's tool listing must not change at all (the
listing is part of what the agents are shown).
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from mcp.server.fastmcp import FastMCP

from su2_mcp import call_gate, tools
from su2_mcp.fastmcp_server import build_server

RAN: list[str] = []


def slow_solve(seconds: float, label: str = "") -> dict[str, object]:
    """A stand-in for an SU2 working call."""
    RAN.append(label)
    time.sleep(seconds)
    return {"success": True, "label": label}


def get_session_info(session_id: str) -> dict[str, object]:
    """A stand-in for a light read (same name as the real ungated tool)."""
    return {"session_id": session_id}


@pytest.fixture(autouse=True)
def _fresh_gate(monkeypatch):
    monkeypatch.setattr(call_gate, "_lock", None)
    call_gate._holder.clear()
    RAN.clear()


def _server() -> FastMCP:
    s = FastMCP("t")
    s.add_tool(call_gate.gated(slow_solve))
    s.add_tool(call_gate.gated(get_session_info))
    return s


def _payload(result) -> dict:
    blocks = result[0] if isinstance(result, tuple) else result
    return json.loads(blocks[0].text)


def test_the_tool_listing_is_unchanged():
    plain = FastMCP("su2-mcp")
    for name in [t.name for t in asyncio.run(build_server().list_tools())]:
        plain.add_tool(getattr(tools, name))
    gated = asyncio.run(build_server().list_tools())
    ungated = asyncio.run(plain.list_tools())
    assert [t.model_dump() for t in gated] == [t.model_dump() for t in ungated]
    assert len(gated) == 19


def test_a_light_call_answers_while_a_solve_works():
    s = _server()

    async def run():
        solve = asyncio.create_task(s.call_tool("slow_solve", {"seconds": 2.0, "label": "A"}))
        await asyncio.sleep(0.3)
        t = time.monotonic()
        info = _payload(await s.call_tool("get_session_info", {"session_id": "x"}))
        light = time.monotonic() - t
        await solve
        return info, light

    info, light = asyncio.run(run())
    assert info == {"session_id": "x"}
    assert light < 0.5, light          # before B389 it waited for the whole solve


def test_su2_work_runs_one_call_at_a_time(monkeypatch):
    spans = {}
    original = slow_solve

    def timed(seconds: float, label: str = "") -> dict[str, object]:
        spans[label] = [time.monotonic(), None]
        out = original(seconds, label)
        spans[label][1] = time.monotonic()
        return out

    monkeypatch.setattr(call_gate, "_lock", None)
    s = FastMCP("t")
    timed.__name__ = "slow_solve"
    s.add_tool(call_gate.gated(timed))

    async def run():
        await asyncio.gather(s.call_tool("slow_solve", {"seconds": 0.5, "label": "A"}),
                             s.call_tool("slow_solve", {"seconds": 0.5, "label": "B"}))

    asyncio.run(run())
    (a0, a1), (b0, b1) = sorted(spans.values())
    assert b0 >= a1                    # never two SU2 calls at once


def test_a_call_that_cannot_start_gets_a_clear_busy_error(monkeypatch):
    monkeypatch.setenv("SU2_MCP_BUSY_WAIT_S", "0.5")
    s = _server()

    async def run():
        first = asyncio.create_task(s.call_tool("slow_solve", {"seconds": 2.0, "label": "A"}))
        await asyncio.sleep(0.2)
        t = time.monotonic()
        second = _payload(await s.call_tool("slow_solve", {"seconds": 0.1, "label": "B"}))
        took = time.monotonic() - t
        await first
        return second, took

    second, took = asyncio.run(run())
    assert second["error_code"] == "SU2_SERVER_BUSY" and second["success"] is False
    assert second["error"]["details"]["held_by"] == "slow_solve"
    assert "Nothing was run" in second["error"]["message"]
    assert 0.4 < took < 1.5, took
    assert RAN == ["A"]                # B never ran


def test_a_waiting_call_whose_request_is_cancelled_never_runs():
    s = _server()

    async def run():
        first = asyncio.create_task(s.call_tool("slow_solve", {"seconds": 1.0, "label": "A"}))
        await asyncio.sleep(0.2)
        waiting = asyncio.create_task(s.call_tool("slow_solve", {"seconds": 0.1, "label": "B"}))
        await asyncio.sleep(0.2)
        waiting.cancel()               # the client went away while B waited
        await first
        await asyncio.sleep(0.5)

    asyncio.run(run())
    assert RAN == ["A"]


def test_every_call_is_logged(tmp_path, monkeypatch, capsys):
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("SU2_MCP_CALL_LOG", str(log))
    asyncio.run(_server().call_tool("slow_solve", {"seconds": 0.05, "label": "A"}))
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["event"] for e in events] == ["start", "end"]
    assert events[1]["tool"] == "slow_solve" and events[1]["outcome"] == "ok" and "utc" in events[1]
    assert "[su2-mcp call]" in capsys.readouterr().err


def test_ungated_names_are_real_tools():
    names = {t.name for t in asyncio.run(build_server().list_tools())}
    assert call_gate.UNGATED <= names
    assert {"create_su2_session", "set_mesh", "run_su2_solver", "generate_deformed_mesh"} <= names - call_gate.UNGATED
