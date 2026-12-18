"""0.10.0 security refresh: regressions for the adversarial review of the agent surface.

F1 Clayton sampler at tiny theta; F2 replay allocating what a crafted ndarray tag asks for;
F3/F4 ledger and trace paths that are FIFOs or devices; F5 riskpy-mcp not answering a request
holding a huge integer; F6 scenario_table replies thousands of times the request's size;
F7 unbounded concurrent MCP tool calls; F8 riskpy_audit re-reading the whole ledger on every
call; F9 a relative sensitivity bump that overflows.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import pytest

from riskpy import audit, mcp_server, tools

POSIX = os.name != "nt"


# F1 ----------------------------------------------------------------------------------------


def test_clayton_tiny_theta_is_nearly_independent():
    np = pytest.importorskip("numpy")
    from riskpy import capital

    u = capital.ClaytonCopula(1e-20).sample(20_000, seed=3)
    assert 0.48 < float(np.mean(u)) < 0.52 and float(np.max(u)) < 1.0
    out = tools.call("capital_allocation", {"means": [1.0, 2.0], "sds": [0.5, 0.5], "copula": "clayton",
                                            "copula_theta": 1e-20, "trials": 20_000, "seed": 5})
    assert out["total_mean"] == pytest.approx(3.0, rel=0.02)


# F2 ----------------------------------------------------------------------------------------


def test_replay_refuses_a_huge_ndarray_dtype():
    pytest.importorskip("numpy")
    for tag in ({"$riskpy": "ndarray", "dtype": "S400000000", "shape": [1], "data": ["a"]},
                {"$riskpy": "ndarray", "dtype": "f8", "shape": [10**9], "data": [1.0]},
                {"$riskpy": "ndarray", "dtype": "f8", "shape": [2], "data": [1.0]}):
        with pytest.raises(audit._CannotRebuild):
            audit._decode(tag)
    good = audit._decode({"$riskpy": "ndarray", "dtype": "<f8", "shape": [2], "data": [1.0, 2.0]})
    assert good.tolist() == [1.0, 2.0]


# F3 / F4 -----------------------------------------------------------------------------------


@pytest.mark.skipif(not POSIX or not hasattr(os, "mkfifo"), reason="FIFOs are POSIX")
def test_fifo_ledger_and_trace_do_not_hang(tmp_path):
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    call = 'from riskpy import tools; print(tools.call("expected_loss", {"pd": 0.01, "lgd": 0.4, "ead": 100}))'
    for env in ({"RISKPY_AUDIT_FILE": str(fifo)}, {"RISKPY_TRACE_FILE": str(fifo)}):
        done = subprocess.run([sys.executable, "-c", call], env={**os.environ, **env}, capture_output=True, text=True,
                              encoding="utf-8", timeout=60, cwd=tmp_path)
        assert done.returncode == 0 and done.stdout.strip() == "0.4", done.stderr
    with pytest.raises(Exception) as exc:
        audit.verify_chain(str(fifo))
    assert getattr(exc.value, "code", None) == "RP505"
    assert tools._read_trace_file(str(fifo), 10) == []


@pytest.mark.skipif(not os.path.exists("/dev/zero"), reason="needs /dev/zero")
def test_device_ledger_and_trace_are_refused(tmp_path):
    with pytest.raises(Exception) as exc:
        audit.verify_chain("/dev/zero")
    assert getattr(exc.value, "code", None) == "RP505"
    assert tools._read_trace_file("/dev/zero", 10) == []
    with audit.record("/dev/zero") as ledger:
        tools.call("expected_loss", {"pd": 0.01, "lgd": 0.4, "ead": 100})
    assert ledger.failures == 1 and not ledger.entries
    os.environ["RISKPY_AUDIT_FILE"] = "/dev/zero"
    try:
        st = tools.call("riskpy_audit", {})
    finally:
        del os.environ["RISKPY_AUDIT_FILE"]
        audit._env_ledgers.pop("/dev/zero", None)
    assert st["chain_ok"] is False and "RP505" in st["how"]


def test_trace_file_keeps_only_the_last_entries(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text("".join(json.dumps({"seq": k}) + "\n" for k in range(1000)), encoding="utf-8")
    assert [e["seq"] for e in tools._read_trace_file(str(path), 3)] == [997, 998, 999]
    assert len(tools._read_trace_file(str(path), 0)) == 1000


# F5 ----------------------------------------------------------------------------------------


def test_mcp_answers_a_request_holding_a_huge_integer():
    class Fake(Exception):
        def __init__(self, first):
            self.first = first

        def errors(self):
            return [self.first]

    pytest.importorskip("mcp")
    line = ('{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"black_scholes","arguments":{"S":1'
            + "0" * 4400 + '}}}')
    reply = mcp_server._unparsable_reply(Fake({"input": line, "msg": "number out of range"}))
    assert reply is not None and reply.id == 5 and reply.error.code == -32700
    assert "thousands of digits" in reply.error.message


# F6 ----------------------------------------------------------------------------------------


def test_scenario_table_reply_is_bounded():
    at = [0.001 * (k + 1) for k in range(1000)]
    args = {"tool": "bootstrap_yield_curve",
            "arguments": {"par_rates": [0.03], "maturities": [1.0], "frequency": 1, "at": at},
            "scenarios": {f"s{k}": {} for k in range(100)}}
    started = time.perf_counter()
    out = tools.call("scenario_table", args, errors="return")
    assert out["error"]["code"] == "RP405" and out["error"]["param"] == "scenarios"
    assert time.perf_counter() - started < 10
    assert len(json.dumps(out)) < 5_000
    small = tools.call("scenario_table", {**args, "scenarios": {"a": {}, "b": {}}})
    assert set(small["scenarios"]) == {"a", "b"}
    assert tools.LIMITS["result_numbers"] == 250_000


# F7 ----------------------------------------------------------------------------------------


def test_mcp_tool_calls_are_bounded_process_wide(monkeypatch):
    assert isinstance(mcp_server._CALL_SLOTS, type(threading.BoundedSemaphore(1)))
    monkeypatch.setenv("RISKPY_MCP_CONCURRENCY", "5")
    assert mcp_server._concurrency() == 5
    for raw, expected in (("0", 1), ("999", 16), ("x", 2)):
        monkeypatch.setenv("RISKPY_MCP_CONCURRENCY", raw)
        assert mcp_server._concurrency() == expected
    monkeypatch.delenv("RISKPY_MCP_CONCURRENCY")
    assert mcp_server._concurrency() == 2


def test_mcp_concurrent_calls_queue(tmp_path):
    pytest.importorskip("mcp")
    env = {**os.environ, "RISKPY_MCP_CONCURRENCY": "1"}
    proc = subprocess.Popen([sys.executable, "-m", "riskpy.mcp_server"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1,
                            cwd=str(tmp_path), env=env)
    replies: dict = {}
    reader = threading.Thread(target=lambda: [replies.setdefault(m.get("id"), m)
                                              for m in map(json.loads, proc.stdout)], daemon=True)
    reader.start()

    def send(obj):
        proc.stdin.write(json.dumps(obj) + "\n")
        proc.stdin.flush()

    def wait(rid, seconds=60.0):
        end = time.time() + seconds
        while rid not in replies and time.time() < end:
            time.sleep(0.02)
        return replies.get(rid)

    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}})
        assert wait(1) is not None
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        for rid in range(2, 6):
            send({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {
                "name": "expected_loss", "arguments": {"pd": 0.01, "lgd": 0.4, "ead": 100}}})
        for rid in range(2, 6):
            reply = wait(rid)
            assert reply is not None and not reply["result"].get("isError"), reply
    finally:
        proc.kill()
        proc.wait(timeout=10)


# F8 ----------------------------------------------------------------------------------------


def test_audit_status_verifies_incrementally(tmp_path):
    path = str(tmp_path / "run.jsonl")
    ledger = audit.start(path)
    try:
        for k in range(5):
            tools.call("expected_loss", {"pd": 0.01, "lgd": 0.4, "ead": 100 + k})
        first = audit.status()
        assert first["chain_ok"] and first["entries"] == 5
        assert ledger._verified[2] == 5
        tools.call("expected_loss", {"pd": 0.01, "lgd": 0.4, "ead": 1})
        calls = []
        real = audit._parse_line
        audit._parse_line = lambda raw: (calls.append(raw), real(raw))[1]
        try:
            second = audit.status()
        finally:
            audit._parse_line = real
        assert second["entries"] == 6 and second["head"] == ledger.head and second["chain_ok"]
        assert len(calls) == 2          # the remembered tail line, and the one new line
        checked = audit.status(check=True, replay_last=2)
        assert checked["replay"]["matched"] == 2 and checked["replay"]["entries"] == 6
    finally:
        audit.stop()


def test_audit_status_notices_a_rewritten_tail(tmp_path):
    path = tmp_path / "run.jsonl"
    ledger = audit.start(str(path))
    try:
        for k in range(3):
            tools.call("expected_loss", {"pd": 0.01, "lgd": 0.4, "ead": 100 + k})
        assert audit.status()["chain_ok"]
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        tampered = json.loads(lines[-1])
        tampered["result"] = 0.0
        path.write_text("".join(lines[:-1]) + json.dumps(tampered) + "\n", encoding="utf-8")
        st = audit.status()
        assert st["chain_ok"] is False and st["broken_at"] == 3
        path.write_text("".join(lines[:1]), encoding="utf-8")          # truncated: re-verified from the start
        ledger._tail_cache = None
        st = audit.status()
        assert st["chain_ok"] and st["entries"] == 1
    finally:
        audit.stop()


# F9 ----------------------------------------------------------------------------------------


def test_sensitivity_relative_bump_overflow_names_bump():
    out = tools.call("sensitivity", {"tool": "annuity_certain", "arguments": {"i": 0.05, "n": 10}, "parameter": "n",
                                     "bump": 1e308, "relative": True}, errors="return")
    assert out["error"]["code"] == "RP405" and out["error"]["param"] == "bump"
