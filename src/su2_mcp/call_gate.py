"""B389: keep the server answering while SU2 works, one SU2 working call at a time, and log every call.

Avion repeats audit 2026-12-13: in 6 networked graph-routed iterations (r1 8, 13, 14, 16, 18; r3 2) calls to this server
stopped answering -- create_su2_session for more than 900 s, run_su2_solver for more than 3,600 s, and even
get_session_info / analyze_mesh -- until the 720-min limit. Cause: every tool is a plain function, and FastMCP (mcp 1.26,
func_metadata.call_fn_with_arg_validation) calls a plain function ON the event loop. While one peer's solve ran, the
server read no other request; the other peer's calls queued behind it, its client gave up ([B85] watchdog) and retried,
and the abandoned calls still ran later, each holding the server again.

Here every tool runs in a worker thread, so the event loop keeps serving. The SU2 working tools (GATED) still run one at
a time per server -- exactly the order the event loop used to impose, so a single caller sees no change -- but a caller
waits at most SU2_MCP_BUSY_WAIT_S seconds (default 600, below the client's 900 s limit) and then gets a clear
SU2_SERVER_BUSY error naming the call that holds the server. A waiting call whose request is cancelled never runs.

Every call is logged to stderr (the server log) with UTC time, tool, session, wait, duration and outcome; set
SU2_MCP_CALL_LOG to a file path to also get one JSON line per event.
"""

from __future__ import annotations

import functools
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import anyio
from anyio import to_thread

# Tools that do no SU2 work and only read small state: they run at once, even while a gated call works.
UNGATED = frozenset({"ping", "get_session_info", "get_su2_status", "list_result_files", "get_config_text",
                     "parse_config", "get_valid_config_options", "read_history_csv"})

_lock: anyio.Lock | None = None
_holder: dict[str, Any] = {}
_log_lock = threading.Lock()
_seq = 0


def busy_wait_seconds() -> float:
    try:
        return float(os.environ.get("SU2_MCP_BUSY_WAIT_S", "600"))
    except ValueError:
        return 600.0


def _gate() -> anyio.Lock:
    global _lock
    if _lock is None:
        _lock = anyio.Lock()
    return _lock


def _outcome(result: object) -> str:
    if isinstance(result, dict):
        if result.get("error_code"):
            return str(result["error_code"])
        err = result.get("error")
        if isinstance(err, dict):
            return f"error:{err.get('type')}"
        if err:
            return "error"
        if result.get("success") is False:
            return "success=false"
    return "ok"


def log_event(event: str, **fields: Any) -> None:
    rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event, **fields}
    line = "[su2-mcp call] " + " ".join(f"{k}={v}" for k, v in rec.items())
    with _log_lock:
        print(line, file=sys.stderr, flush=True)
        path = os.environ.get("SU2_MCP_CALL_LOG")
        if path:
            try:
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")
            except OSError:
                pass


def _busy_reply(tool: str, waited: float) -> dict[str, object]:
    holder = dict(_holder)
    running = (f"{holder.get('tool')} (session {holder.get('session_id')}, running for "
               f"{time.time() - holder['since']:.0f} s)") if holder.get("since") else "another SU2 call"
    message = (f"The SU2 server is busy: {running} holds it, and {tool} waited {waited:.0f} s without starting. "
               f"Nothing was run. The SU2 server runs one SU2 call at a time; call {tool} again later.")
    return {"success": False, "error_code": "SU2_SERVER_BUSY",
            "error": {"type": "server_busy", "message": message,
                      "details": {"held_by": holder.get("tool"), "held_session": holder.get("session_id"),
                                  "waited_s": round(waited, 1)}}}


def gated(fn: Callable[..., Any]) -> Callable[..., Any]:
    """The tool as an async function with fn's own signature (FastMCP reads it through functools.wraps)."""
    name = fn.__name__
    gate_it = name not in UNGATED

    @functools.wraps(fn)
    async def tool(**kwargs: Any) -> Any:
        global _seq
        with _log_lock:
            _seq += 1
            call_id = _seq
        sid = kwargs.get("session_id")
        t0 = time.monotonic()
        log_event("start", call=call_id, tool=name, session=sid, gated=gate_it)
        waited = 0.0
        lock = _gate() if gate_it else None
        if lock is not None:
            try:
                with anyio.fail_after(busy_wait_seconds()):
                    await lock.acquire()
            except TimeoutError:
                waited = time.monotonic() - t0
                log_event("busy", call=call_id, tool=name, session=sid, waited_s=round(waited, 1),
                          held_by=_holder.get("tool"), held_session=_holder.get("session_id"))
                return _busy_reply(name, waited)
            except BaseException:
                log_event("cancelled_waiting", call=call_id, tool=name, session=sid,
                          waited_s=round(time.monotonic() - t0, 1))
                raise
            waited = time.monotonic() - t0
            _holder.update(tool=name, session_id=sid, since=time.time(), call=call_id)
        try:
            result = await to_thread.run_sync(functools.partial(fn, **kwargs))
        except BaseException as exc:
            log_event("end", call=call_id, tool=name, session=sid, waited_s=round(waited, 1),
                      secs=round(time.monotonic() - t0 - waited, 1), outcome=f"raised:{type(exc).__name__}")
            raise
        finally:
            if lock is not None:
                _holder.clear()
                lock.release()
        log_event("end", call=call_id, tool=name, session=sid, waited_s=round(waited, 1),
                  secs=round(time.monotonic() - t0 - waited, 1), outcome=_outcome(result))
        return result

    return tool


__all__ = ["UNGATED", "busy_wait_seconds", "gated", "log_event"]
