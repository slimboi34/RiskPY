"""RiskPY's verified calculators, as tools for an AI agent.

An agent that can call functions needs three things from a library: a list of what it may
call, a schema for each call, and results it can pass on as data. This module provides all
three, generated from the calculators' own signatures and docstrings — plus errors it can
act on and a way to see what has been happening:

    from riskpy import tools
    tools.manifest()      # [{name, description, input_schema, requires, available}, ...]
    tools.call("black_scholes", {"S": 100, "K": 100, "T": 1, "r": 0.05, "sigma": 0.2})   # 10.4506
    tools.call("black_scholes", {..., "sigma": -0.2}, errors="return")
        # {"error": {"code": "RP105", "message": "sigma must be >= 0, got -0.2", "param": "sigma", "hint": ...}}
    tools.trace()         # the recent calls: tool, arguments, duration, ok or error code
    tools.call("sensitivity", {"tool": "black_scholes", "arguments": {...}, "parameter": "S"})   # bump and revalue

    riskpy-tools                                   # the list, on the command line
    riskpy-tools call black_scholes '{"S": 100, "K": 100, "T": 1, "r": 0.05, "sigma": 0.2}'
    riskpy-tools trace                             # recent calls (set RISKPY_TRACE_FILE to keep them)
    riskpy-mcp                                     # the same tools over MCP (pip install "open-riskpy[mcp]")

Every calculator is a thin wrapper over a public function that the verification suite
checks (``riskpy-verify``). Tools take plain numbers, strings and lists, return JSON-able
values, and hide the conventions that bite (an aggregate-loss tool takes a severity mean and
standard deviation on the money scale, never a lognormal ``mu``). Tools that need NumPy say
so in ``requires`` and are reported as *unavailable*, not missing, on a lean install.

Every refusal carries a stable code from :mod:`riskpy.errors` (``riskpy-explain CODE``), the
parameter at fault and a hint. Three introspection tools — ``riskpy_status``,
``riskpy_doctor`` and ``riskpy_explain`` — let an agent look at the installation, the recent
calls and the meaning of an error without leaving the tool interface.
"""
from __future__ import annotations

import argparse
import collections
import collections.abc
import contextlib
import dataclasses
import datetime
import difflib
import functools
import inspect
import json
import math
import numbers
import os
import platform
import re
import sys
import threading
import time
import types
import typing
from typing import Any, Callable, Dict, List, Optional

from . import errors as _errors
from .errors import ArgumentTypeError, InputError, RiskPyError, UnknownNameError

__all__ = ["Tool", "TOOLS", "ToolUnavailable", "tool", "schema", "manifest", "call", "trace", "status", "main",
           "LIMITS", "PLAUSIBLE"]

_EXTRA_MODULE = {"sim": "numpy", "viz": "matplotlib"}
_EXTRA_NAME = {"sim": "NumPy", "viz": "Matplotlib"}
_EXTRA_CODE = {"sim": "RP201", "viz": "RP202"}


class ToolUnavailable(RiskPyError, RuntimeError):
    """The tool exists, but the optional dependency it needs is not installed (RP201 / RP202)."""

    default_code = "RP201"


def _extra_installed(extra: str) -> bool:
    try:
        __import__(_EXTRA_MODULE.get(extra, extra))
        return True
    except ImportError:
        return False


@dataclasses.dataclass(frozen=True)
class Tool:
    """One callable an agent may use: the function, what it does, and what it needs."""

    name: str
    fn: Callable[..., Any]
    description: str
    requires: str = ""          # "" for the dependency-free core, "sim" for NumPy
    kind: str = "calculator"    # "calculator", or "introspection" for riskpy_status / _doctor / _explain

    @property
    def available(self) -> bool:
        return not self.requires or _extra_installed(self.requires)

    @property
    def install(self) -> Optional[str]:
        return f'pip install "open-riskpy[{self.requires}]"' if self.requires else None

    def schema(self) -> dict:
        return schema(self.fn)


TOOLS: Dict[str, Tool] = {}

# How much work one tool call may ask for. The arguments come from an agent, which may be
# wrong or may be relaying someone else's input, so every size that drives a loop or an
# allocation is bounded: a call either answers in seconds or says which limit it hit (RP405).
# These bound the *tools* only; the library functions underneath take whatever you give them.
LIMITS: Dict[str, int] = {
    "trials": 1_000_000,              # aggregate_loss: simulated years
    "simulated_claims": 100_000_000,  # aggregate_loss: trials × expected_frequency (a few seconds)
    "periods": 100_000,               # bond_analytics, cds_par_spread: maturity × frequency
    "triangle": 300,                  # chain_ladder, mack_chain_ladder: origin and development periods
    "list": 1_000,                    # any other list argument
    "matrix": 100,                    # capital_aggregate, capital_allocation, nearest_correlation: risks
    "capital_cells": 5_000_000,       # capital_allocation: trials × lines (about 2 s and 250 MB at the limit)
    "scenarios": 100,                 # scenario_table: scenarios in one call
    "string": 200,                    # any string argument, tool name, argument name or scenario label, in characters
    "integer": 2**31 - 1,             # any integer argument, in absolute value
    "depth": 32,                      # an object argument (arguments, scenarios): levels of nesting
    "meta_seconds": 20,               # scenario_table: seconds after which the remaining scenarios are not run
    "result_numbers": 250_000,        # scenario_table: numbers in the reply (results, changes, relative changes)
}
# sensitivity and scenario_table run another calculator several times. All those runs together may
# ask for no more work than one call of that calculator at its own limit (RP405), estimated before
# anything runs from the same sizes (_WORK below); "meta_seconds" is the backstop for anything the
# estimate misses.

# The commonest agent mistake is a percentage where a decimal belongs: r=5 for 5%, sigma=20
# for 20%. Both are legal inputs to the library (a 500% rate is just a number), so the
# library computes an answer — a wrong one. The tools refuse values no real market quotes:
# a rate, yield, coupon, dividend yield or spread above 100% in absolute value (RP104), a
# volatility above 500% (RP105), an LGD outside [0, 1] (RP103), an expected loss ratio
# above 500% (RP104: a loss ratio of 1.4 is a bad year, 70 is 70% typed as a percentage).
# The library functions underneath are unchanged.
PLAUSIBLE: Dict[str, float] = {
    "rate": 1.0,          # |r|, |i|, |ytm|, |coupon|, |q|, |spread|, |theta|: at most 1 (100%)
    "volatility": 5.0,    # sigma: at most 5 (500% a year)
    "loss_ratio": 5.0,    # expected_loss_ratio: at most 5 (500%)
}

_RATE_PARAMS = {"r", "i", "ytm", "coupon", "q", "rate", "spread", "theta", "par_rates"}
_VOL_PARAMS = {"sigma"}
_UNIT_PARAMS = {"lgd"}
_RATIO_PARAMS = {"expected_loss_ratio"}


def _show(value: Any) -> str:
    """A repr short enough to put in an error message, whatever the agent sent."""
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _clip(text: str, limit: int = 80) -> str:
    """At most ``limit`` characters of a name the agent chose (an error's param, a trace entry)."""
    return text if len(text) <= limit else text[:limit - 3] + "..."


_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _printable(value: Any) -> str:
    """Text safe to print on a terminal: control characters (and so ANSI and OSC escape
    sequences) shown as \\xNN instead of being sent raw."""
    return _CONTROL.sub(lambda m: f"\\x{ord(m.group()):02x}", str(value))


def _nested_deeper_than(value: Any, limit: int) -> bool:
    """True if lists and objects nest more than ``limit`` levels deep. Iterative, so a value
    nested thousands of levels deep (which json.loads accepts) cannot hit the recursion limit."""
    if not isinstance(value, (dict, list, tuple)):
        return False
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        children = item.values() if isinstance(item, dict) else item
        if depth > limit:
            return True
        stack.extend((child, depth + 1) for child in children if isinstance(child, (dict, list, tuple)))
    return False


def _json_name(value: Any) -> str:
    """The JSON type an agent sent, for "expected a number, got a string" messages."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, numbers.Real):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _check_arg(name: str, hint: Any, value: Any) -> None:
    """Refuse a value that does not fit the parameter's type hint, before any arithmetic runs.

    JSON from an agent can carry ``NaN``/``Infinity`` (Python's parser accepts them), booleans
    where numbers belong, and lists of any length; none of those should reach the calculators.
    """
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return
        members = [a for a in args if a is not type(None)]
        if len(members) == 1:
            _check_arg(name, members[0], value)
        return
    if hint is bool:
        if not isinstance(value, bool):
            raise ArgumentTypeError(f"{name} must be true or false, got {_show(value)}", code="RP404", param=name,
                                    hint=f"Send {name} as a JSON boolean (true or false), not a {_json_name(value)}.")
    elif hint in (float, int):
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ArgumentTypeError(f"{name} must be a number, got {_show(value)}", code="RP404", param=name,
                                    hint=f"Send {name} as a JSON number (100, not \"100\"); got a {_json_name(value)}.")
        try:
            as_float = float(value)
        except OverflowError:
            raise InputError(f"{name} is too large to be a floating-point number", code="RP405", param=name) from None
        if not math.isfinite(as_float):
            raise InputError(f"{name} must be finite, got {value!r}", code="RP101", param=name)
        if hint is int:
            if not as_float.is_integer():
                raise InputError(f"{name} must be a whole number, got {value!r}", code="RP107", param=name)
            if abs(as_float) > LIMITS["integer"]:
                raise InputError(f"{name} is too large: |{name}| must be at most {LIMITS['integer']}", code="RP405",
                                 param=name)
    elif hint is str:
        if not isinstance(value, str):
            raise ArgumentTypeError(f"{name} must be a string, got {_show(value)}", code="RP404", param=name,
                                    hint=f"Send {name} as a JSON string; got a {_json_name(value)}.")
        if len(value) > LIMITS["string"]:
            raise InputError(f"{name} is longer than {LIMITS['string']} characters", code="RP405", param=name)
    elif hint is dict or origin in (dict, collections.abc.Mapping):
        if not isinstance(value, dict):
            raise ArgumentTypeError(f"{name} must be an object, got {_show(value)}", code="RP404", param=name,
                                    hint=f"Send {name} as a JSON object ({{\"key\": value}}); got a {_json_name(value)}.")
        if len(value) > LIMITS["list"]:
            raise InputError(f"{name} has {len(value)} keys; at most {LIMITS['list']} are accepted", code="RP405",
                             param=name)
        if _nested_deeper_than(value, LIMITS["depth"]):
            raise InputError(f"{name} is nested more than {LIMITS['depth']} levels deep", code="RP405", param=name,
                             hint="Send plain arguments: numbers, strings, lists of numbers and at most a matrix.")
    elif origin in (list, tuple, collections.abc.Sequence):
        if not isinstance(value, (list, tuple)):
            raise ArgumentTypeError(f"{name} must be a list, got {_show(value)}", code="RP404", param=name,
                                    hint=f"Send {name} as a JSON array; got a {_json_name(value)}.")
        if len(value) > LIMITS["list"]:
            raise InputError(f"{name} has {len(value)} items; at most {LIMITS['list']} are accepted", code="RP405",
                             param=name)
        for k, item in enumerate(value):
            _check_arg(f"{name}[{k}]", args[0] if args else Any, item)


def _check_plausible(name: str, value: Any) -> None:
    """Refuse a percentage where a decimal belongs (see :data:`PLAUSIBLE`)."""
    if name in _RATE_PARAMS:
        values = value if isinstance(value, (list, tuple)) else [value]
        for k, v in enumerate(values):
            label = f"{name}[{k}]" if isinstance(value, (list, tuple)) else name
            if isinstance(v, numbers.Real) and abs(v) > PLAUSIBLE["rate"]:
                example = "150bp is 0.015" if name == "spread" else f"{v:g}% is {v / 100:g}"
                raise InputError(f"{label} = {v!r} looks like a percentage: rates are decimals, so |{label}| must be "
                                 f"at most {PLAUSIBLE['rate']:g}", code="RP104", param=label,
                                 hint=f"Divide by 100 — {example}.", value=v)
    elif name in _VOL_PARAMS and isinstance(value, numbers.Real):
        if value < 0:
            raise InputError(f"{name} must be >= 0, got {value!r}", code="RP105", param=name,
                             hint=f"{name} is an annual volatility as a decimal (0.2 means 20%) and cannot be negative.")
        if value > PLAUSIBLE["volatility"]:
            raise InputError(f"{name} = {value!r} looks like a percentage: volatility is a decimal, so {name} must "
                             f"be at most {PLAUSIBLE['volatility']:g} (500%)", code="RP105", param=name,
                             hint=f"Divide by 100 — {value:g}% is {value / 100:g}.", value=value)
    elif name in _UNIT_PARAMS and isinstance(value, numbers.Real) and not 0.0 <= value <= 1.0:
        raise InputError(f"{name} must be in [0, 1], got {value!r}", code="RP103", param=name,
                         hint=f"{name} is a decimal fraction of the exposure: 45% is 0.45.", value=value)
    elif name in _RATIO_PARAMS and isinstance(value, numbers.Real) and value > PLAUSIBLE["loss_ratio"]:
        raise InputError(f"{name} = {value!r} looks like a percentage: a loss ratio is a decimal, so {name} must be "
                         f"at most {PLAUSIBLE['loss_ratio']:g} (500%)", code="RP104", param=name,
                         hint=f"Divide by 100 — {value:g}% is {value / 100:g}.", value=value)


# A library function names its own parameters in its errors (a triangle is ``data`` inside
# riskpy.reserving); the agent only knows the tool's. Where the two differ, the tool's name wins.
_PARAM_RENAMES: Dict[str, Dict[str, str]] = {
    "chain_ladder": {"data": "triangle"},
    "mack_chain_ladder": {"data": "triangle"},
    "bornhuetter_ferguson": {"data": "triangle"},
    "bootstrap_yield_curve": {"maturity": "maturities", "times": "maturities", "t": "at"},
    "riskpy_explain": {"code": "topic"},
    "hazard_from_spread": {"t": "horizon"},
    "copula_dependence": {"correlation": "rho", "theta": "copula_theta", "copula": "family", "tau": "copula_theta"},
    "capital_allocation": {"theta": "copula_theta", "losses": "means", "tau": "copula_theta"},
}


def _rename_param(tool_name: str, accepted: "collections.abc.Collection[str]", exc: RiskPyError) -> None:
    if not exc.param:
        return
    base, sep, rest = exc.param.partition("[")
    if base in accepted:
        return
    renamed = _PARAM_RENAMES.get(tool_name, {}).get(base)
    if renamed:
        exc.param = renamed + sep + rest


def _checked(fn: Callable) -> Callable:
    """Wrap a tool so every argument it is given is checked against its type hint first."""
    hints = typing.get_type_hints(fn)
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError as exc:
            raise ArgumentTypeError(f"{fn.__name__}: {exc}", code="RP403" if "missing" in str(exc) else "RP402",
                                    hint=f"`riskpy-tools schema {fn.__name__}` lists the arguments.") from None
        for name, value in bound.arguments.items():
            if name in hints:
                _check_arg(name, hints[name], value)
                # A whole-number float passed for an int (JSON has one number type) is
                # handed on as an int: the compiled core's int arguments refuse 1000.0.
                if isinstance(value, float) and hints[name] in (int, Optional[int]):
                    bound.arguments[name] = int(value)
            _check_plausible(name, value)
        try:
            return fn(*bound.args, **bound.kwargs)
        except RiskPyError as exc:
            _rename_param(fn.__name__, signature.parameters, exc)
            raise

    return run


def tool(name: Optional[str] = None, *, requires: str = "", kind: str = "calculator"):
    """Register a function as a tool. The first docstring paragraph is its description.

    The registered (and returned) function checks its arguments against its type hints
    before running, so the tool behaves the same whether it is reached through
    :func:`call`, the CLI, the MCP server or a direct Python call.
    """

    def register(fn):
        doc = inspect.getdoc(fn) or ""
        description = " ".join(doc.split("\n\n")[0].split())
        checked = _checked(fn)
        t = Tool(name or fn.__name__, checked, description, requires, kind)
        TOOLS[t.name] = t
        return checked

    return register


# ---------------------------------------------------------------------------
# JSON Schema from a signature


_PARAM_DOC = re.compile(r"^\s*([A-Za-z_]\w*):\s+(.+?)\s*$")


def _param_docs(fn: Callable) -> Dict[str, str]:
    """``name: text`` lines in the docstring become parameter descriptions."""
    return {m.group(1): m.group(2) for m in map(_PARAM_DOC.match, (inspect.getdoc(fn) or "").splitlines()) if m}


def _json_type(hint: Any) -> dict:
    if hint is float:
        return {"type": "number"}
    if hint is int:
        return {"type": "integer"}
    if hint is bool:
        return {"type": "boolean"}
    if hint is str:
        return {"type": "string"}
    if hint is type(None):
        return {"type": "null"}
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        members = [_json_type(a) for a in args]
        if all(set(m) == {"type"} and isinstance(m["type"], str) for m in members):
            names = [m["type"] for m in members]
            return {"type": names if len(names) > 1 else names[0]}
        return {"anyOf": members}
    if origin in (list, tuple, collections.abc.Sequence):
        return {"type": "array", "items": _json_type(args[0]) if args else {}}
    if hint is dict or origin in (dict, collections.abc.Mapping):
        return {"type": "object"}
    return {}


def schema(fn: Callable) -> dict:
    """A JSON Schema for the function's keyword arguments, from its type hints."""
    hints = typing.get_type_hints(fn)
    docs = _param_docs(fn)
    properties: Dict[str, dict] = {}
    required: List[str] = []
    for name, p in inspect.signature(fn).parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        prop = dict(_json_type(hints.get(name, Any)))
        if name in docs:
            prop["description"] = docs[name]
        if p.default is p.empty:
            required.append(name)
        else:
            prop["default"] = p.default
        properties[name] = prop
    out: dict = {"type": "object", "properties": properties, "additionalProperties": False}
    if required:
        out["required"] = required
    return out


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        # JSON has no NaN or Infinity; json.dumps would emit tokens strict parsers reject.
        return value if math.isfinite(value) else None
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        # One spelling for both: the audit ledger stores a bytearray as bytes, so an echo of the
        # value (a refused scenario's overrides) must not depend on which of the two it was.
        return str(bytes(value))
    tolist = getattr(value, "tolist", None)       # NumPy arrays and scalars
    if callable(tolist):
        return _jsonable(tolist())
    item = getattr(value, "item", None)
    if callable(item):
        return _jsonable(item())
    return str(value)


# ---------------------------------------------------------------------------
# The trace: what the tool layer has been asked to do, in this process


_TRACE_SIZE = 200
_trace: "collections.deque[dict]" = collections.deque(maxlen=_TRACE_SIZE)
_counts: Dict[str, Any] = {"calls": 0, "errors": 0, "by_code": collections.Counter(), "by_tool": collections.Counter()}
_trace_lock = threading.Lock()
_started = time.time()
_seq = 0


def _summarise(value: Any, depth: int = 0) -> Any:
    """Arguments as they go into the trace: scalars as given, lists and long strings abbreviated."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, str):
        return value if len(value) <= 40 else value[:37] + "..."
    if isinstance(value, (list, tuple)):
        if depth == 0 and len(value) <= 6 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            return [_summarise(v, 1) for v in value]
        return f"<array of {len(value)}>"
    if isinstance(value, dict):
        return {str(k)[:40]: _summarise(v, depth + 1) for k, v in list(value.items())[:20]} if depth == 0 else "<object>"
    return f"<{type(value).__name__}>"


def _record(name: Any, arguments: Any, started: float, error: Optional[dict], via: str) -> None:
    global _seq
    entry = {
        "at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds"),
        "tool": str(name)[:80],
        "args": _summarise(arguments) if isinstance(arguments, dict) else _summarise(arguments, 1),
        "ms": round((time.perf_counter() - started) * 1000.0, 3),
        "ok": error is None,
        "code": None if error is None else error["code"],
        "param": None if error is None or error.get("param") is None else _clip(str(error["param"])),
        "message": None if error is None else error["message"][:200],
        "via": via,
    }
    with _trace_lock:
        _seq += 1
        entry = {"seq": _seq, **entry}
        _trace.append(entry)
        _counts["calls"] += 1
        _counts["by_tool"][entry["tool"]] += 1
        if error is not None:
            _counts["errors"] += 1
            _counts["by_code"][error["code"]] += 1
    path = os.environ.get("RISKPY_TRACE_FILE")
    if path:
        try:
            # A regular file only: a FIFO would block every call, a device would swallow the trace.
            fd = _errors._open_fd_regular(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0))
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                # ASCII escapes, so a lone surrogate in an argument cannot fail the encode.
                fh.write(json.dumps(entry) + "\n")
        except (OSError, ValueError):
            pass                      # tracing must never break a call


def trace(limit: Optional[int] = 50, clear: bool = False) -> List[dict]:
    """The most recent tool calls in this process, oldest first.

    Each entry: ``{seq, at, tool, args, ms, ok, code, param, message, via}`` — ``code`` is
    the error code when the call failed, ``via`` is "python", "cli", "mcp" or "replay" (a call
    recomputed by :func:`riskpy.audit.replay`). The buffer
    keeps the last 200 calls; ``clear=True`` empties it after reading. Calls made directly
    in Python (``tools.black_scholes(...)``) bypass :func:`call` and are not traced; set
    ``RISKPY_TRACE_FILE`` to also append every entry to a JSON-lines file, which is how
    ``riskpy-tools trace`` sees calls made by earlier processes.
    """
    if limit is not None and limit < 0:
        raise InputError(f"limit must be >= 0 (0 or None for all), got {limit!r}", code="RP102", param="limit")
    with _trace_lock:
        entries = list(_trace)
        if clear:
            _trace.clear()
            _counts.update({"calls": 0, "errors": 0, "by_code": collections.Counter(),
                            "by_tool": collections.Counter()})
    return entries[-limit:] if limit else entries


def status(recent: int = 10) -> dict:
    """What an agent needs to orient itself: versions, tools, limits, and what has happened so far."""
    from . import __version__

    with _trace_lock:
        counts = {"calls": _counts["calls"], "errors": _counts["errors"], "by_code": dict(_counts["by_code"]),
                  "by_tool": dict(_counts["by_tool"])}
    unavailable = [{"name": t.name, "install": t.install} for t in TOOLS.values() if not t.available]
    calculators = [t for t in TOOLS.values() if t.kind == "calculator"]
    return {
        "version": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "uptime_seconds": round(time.time() - _started, 1),
        "tools": {"calculators": len(calculators), "available": sum(t.available for t in calculators),
                  "unavailable": unavailable,
                  "introspection": [t.name for t in TOOLS.values() if t.kind == "introspection"]},
        "limits": dict(LIMITS),
        "plausible": dict(PLAUSIBLE),
        "trace": {**counts, "recent": trace(recent) if recent else []},
        "trace_file": os.environ.get("RISKPY_TRACE_FILE"),
        "audit_file": os.environ.get("RISKPY_AUDIT_FILE"),
        "next_steps": "riskpy_doctor checks the installation; riskpy_explain takes an error code (RP105) or a tool "
                      "name (black_scholes) and says what it means or which formula and conventions it uses.",
    }


# ---------------------------------------------------------------------------
# The public surface


def manifest() -> List[dict]:
    """Every tool as data: name, description, input schema, what it needs, whether it can run."""
    return [
        {"name": t.name, "description": t.description, "input_schema": t.schema(), "requires": t.requires,
         "available": t.available, "install": t.install, "kind": t.kind}
        for t in TOOLS.values()
    ]


def _lookup(name: Any) -> Tool:
    if isinstance(name, str) and name in TOOLS:
        return TOOLS[name]
    if isinstance(name, str) and len(name) > LIMITS["string"]:
        # Refused before difflib (whose cost grows with the length) and never echoed in full.
        raise InputError(f"the tool name is {len(name)} characters long; no tool name is longer than "
                         f"{LIMITS['string']}", code="RP405", param="name",
                         hint="`riskpy-tools` (or tools.manifest()) lists every tool.")
    close = difflib.get_close_matches(name, list(TOOLS), n=3, cutoff=0.5) if isinstance(name, str) else []
    hint = (f"Did you mean {' or '.join(repr(c) for c in close)}? " if close else "") + \
        "`riskpy-tools` (or tools.manifest()) lists every tool."
    raise UnknownNameError(f"unknown tool {_show(name)}; `riskpy-tools` lists them", code="RP401", param="name",
                           hint=hint)


# Names other libraries (and agents) use for RiskPY's parameters.
_SYNONYMS: Dict[str, tuple] = {
    "vol": ("sigma",), "volatility": ("sigma",), "sd": ("sigma", "severity_sd"), "spot": ("S",), "s": ("S",),
    "underlying": ("S",), "strike": ("K",), "k": ("K",), "expiry": ("T",), "t": ("T", "t"), "tenor": ("T", "maturity"),
    "time": ("T", "t"), "years": ("T", "maturity", "n"), "rate": ("r", "i", "rate"), "risk_free": ("r",),
    "risk_free_rate": ("r",), "interest_rate": ("i", "r"), "interest": ("i", "r"), "dividend": ("q",),
    "dividend_yield": ("q",), "type": ("kind", "model"), "option_type": ("kind",), "call_put": ("kind",),
    "age": ("x",), "term": ("n",), "yield": ("ytm",), "par": ("face",), "notional": ("face", "ead"),
    "exposure": ("ead",), "probability_of_default": ("pd",), "default_probability": ("pd",),
    "loss_given_default": ("lgd",), "correlation": ("rho",), "confidence": ("level",), "alpha": ("level",),
    "lambda": ("expected_frequency", "hazard"), "frequency_mean": ("expected_frequency",), "n_trials": ("trials",),
    "simulations": ("trials",), "n_sims": ("trials",), "data": ("triangle", "returns"), "elr": ("expected_loss_ratio",),
    "loss_ratio": ("expected_loss_ratio",), "premium": ("premiums",), "compounding": ("from_compounding",),
}

# Wrong names that are a wrong *idea*, not a misspelling: the right parameter means something
# else, so a bare "did you mean" would mislead. The note says what to send instead.
_ARGUMENT_NOTES: Dict[str, Dict[str, str]] = {
    "aggregate_loss": dict.fromkeys(
        ("mu", "sigma", "severity_mu", "severity_sigma", "severity_mean_log", "severity_sd_log"),
        "aggregate_loss takes the claim size's mean and standard deviation on the money scale (severity_mean, "
        "severity_sd), not the lognormal's mu and sigma. From a LogNormal(mu, sigma): severity_mean = "
        "exp(mu + sigma²/2), severity_sd = severity_mean·sqrt(exp(sigma²) − 1).",
    ),
}


def _suggest(name: str, accepted: "set[str]") -> Optional[str]:
    for candidate in _SYNONYMS.get(str(name).lower(), ()):
        if candidate in accepted:
            return candidate
    close = difflib.get_close_matches(str(name), sorted(accepted), n=1, cutoff=0.6)
    return close[0] if close else None


def _check_names(tool_name: str, arguments: dict, param: Optional[str] = None) -> None:
    """Refuse an argument name longer than any string argument may be (RP405), before it reaches
    difflib or an error message: names are as much the agent's input as values are."""
    for key in arguments:
        if isinstance(key, str) and len(key) > LIMITS["string"]:
            raise InputError(f"{tool_name}: an argument name is {len(key)} characters long; names are at most "
                             f"{LIMITS['string']}", code="RP405", param=param or _clip(key),
                             hint=f"`riskpy-tools schema {tool_name}` lists the argument names.")


def _list_names(names: List[Any], most: int = 5) -> str:
    """Up to ``most`` names, each abbreviated: an error message never echoes a whole payload."""
    shown = ", ".join(_show(n) for n in names[:most])
    return f"[{shown}" + (f", and {len(names) - most} more]" if len(names) > most else "]")


def _arguments(t: Tool, arguments: Any) -> dict:
    if arguments is None:
        return {}
    if not isinstance(arguments, dict):
        raise ArgumentTypeError(f"{t.name}: the arguments must be a JSON object, got {_json_name(arguments)}",
                                code="RP406", param=None)
    params = inspect.signature(t.fn).parameters
    accepted = set(params)
    _check_names(t.name, arguments)
    unknown = sorted((k for k in arguments if k not in accepted), key=str)
    if unknown:
        notes = _ARGUMENT_NOTES.get(t.name, {})
        note = next((notes[str(u)] for u in unknown if str(u) in notes), None)
        guesses = {u: _suggest(u, accepted) for u in unknown[:5] if str(u) not in notes}
        suggestion = "; ".join(f"{_show(u)} → {g!r}?" for u, g in guesses.items() if g)
        raise ArgumentTypeError(
            f"{t.name}: unexpected argument(s) {_list_names(unknown)}; accepted: {sorted(accepted)}", code="RP402",
            param=_clip(str(unknown[0])),
            hint=(f"{note} " if note else "") + (f"Did you mean {suggestion} " if suggestion else "")
            + f"`riskpy-tools schema {t.name}` lists them.")
    missing = [p for p, spec in params.items() if spec.default is spec.empty and p not in arguments]
    if missing:
        docs = _param_docs(t.fn)
        what = f" ({docs[missing[0]]})" if missing[0] in docs else ""
        raise ArgumentTypeError(f"{t.name}: missing required argument(s) {missing}", code="RP403", param=missing[0],
                                hint=f"Pass {missing[0]}{what}. Required: {schema(t.fn).get('required', [])}.")
    return dict(arguments)


def _check_result_finite(value: Any, path: str = "result") -> None:
    """Refuse a calculator result holding an overflowed number.

    ``_jsonable`` turns inf and NaN into null, which an agent reads as a successful answer
    with a missing field; a duration that overflowed is an error, so say so. Dataclasses and
    NumPy arrays and scalars are looked inside, as ``_jsonable`` would convert them.
    """
    if isinstance(value, (bool, int, str)) or value is None:
        return
    if isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral):
        if not math.isfinite(value):
            raise InputError(f"{path} is {float(value)!r}: an intermediate value overflowed double precision",
                             code="RP304", param=None,
                             hint="Use inputs of a realistic size (amounts in thousands or millions, times in years).")
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            _check_result_finite(getattr(value, f.name), f"{path}.{f.name}")
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_result_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_result_finite(item, f"{path}[{index}]")
    elif callable(getattr(value, "tolist", None)) and not isinstance(value, (bytes, bytearray)):
        _check_result_finite(value.tolist(), path)


def _numbers(value: Any, path: str = "result") -> Any:
    """``value`` as JSON, refused with RP304 if any number in it overflowed.

    A calculator that builds its JSON itself (to add a field, or convert a dataclass) must
    still be refused for an overflowed number, as :func:`call` refuses one in a raw result:
    ``_jsonable`` alone would turn the inf or NaN into null."""
    _check_result_finite(value, path)
    return _jsonable(value)


def call(name: str, arguments: Optional[dict] = None, *, errors: str = "raise", via: str = "python") -> Any:
    """Run a tool by name with keyword arguments; the result is JSON-able.

    ``errors="raise"`` (the default) raises the error — a :class:`riskpy.errors.RiskPyError`
    subclass that is also the ``ValueError`` / ``TypeError`` / ``KeyError`` earlier versions
    raised. ``errors="return"`` never raises for a failed call: it returns
    ``{"error": {"code", "message", "param", "hint", "docs"}}`` instead, which is what the CLI
    and the MCP server send to an agent. Every call is recorded in :func:`trace`.
    """
    if errors not in ("raise", "return"):
        raise InputError(f"errors must be 'raise' or 'return', got {errors!r}", code="RP108", param="errors")
    started = time.perf_counter()
    t: Optional[Tool] = None
    try:
        t = _lookup(name)
        args = _arguments(t, arguments)
        if not t.available:
            module = _EXTRA_MODULE.get(t.requires, t.requires)
            raise ToolUnavailable(f"{name} needs {_EXTRA_NAME.get(t.requires, t.requires)} (the {module} package), "
                                  f"which is not installed: {t.install}",
                                  code=_EXTRA_CODE.get(t.requires, "RP201"), param=None, hint=t.install)
        raw = t.fn(**args)
        if t.kind == "calculator":
            _check_result_finite(raw)
        result = _jsonable(raw)
    except Exception as exc:  # noqa: BLE001 - every failure becomes a structured error
        detail = _errors.from_exception(exc)
        if t is None or t.kind == "calculator":
            _record(name, arguments, started, detail, via)
            _audit(name, arguments, None, detail, started, via)
        if errors == "return":
            return {"error": detail}
        raise
    if t.kind == "calculator":
        _record(name, arguments, started, None, via)
        _audit(name, arguments, result, None, started, via)
    return result


def _audit(name: Any, arguments: Any, result: Any, error: Optional[dict], started: float, via: str) -> None:
    """Hand the call to the audit ledger, when one is active (see :mod:`riskpy.audit`)."""
    if not (os.environ.get("RISKPY_AUDIT_FILE") or "riskpy.audit" in sys.modules):
        return
    from . import audit

    audit._record(name, arguments, result, error, (time.perf_counter() - started) * 1000.0, via)


# ---------------------------------------------------------------------------
# The calculators. Plain numbers in, JSON out, verified functions underneath.


def _bs_explain(S: float, K: float, T: float, r: float, sigma: float, q: float, kind: str) -> dict:
    from . import quant

    out: Dict[str, Any] = {
        "formula": ("call = S·e^(−qT)·N(d1) − K·e^(−rT)·N(d2); put = K·e^(−rT)·N(−d2) − S·e^(−qT)·N(−d1); "
                    "d1 = [ln(S/K) + (r − q + σ²/2)·T] / (σ·√T), d2 = d1 − σ·√T"),
        "conventions": ["r and q are continuously compounded annual rates as decimals (convert an effective or "
                        "semi-annual rate with convert_rate first)",
                        "sigma is the annual volatility of log returns, as a decimal",
                        "T is in years; European exercise only"],
    }
    vol_t = sigma * math.sqrt(T)
    if T == 0 or sigma == 0 or vol_t == 0.0:
        out["degenerate"] = ("T = 0 or sigma = 0 (or sigma·√T too small for double precision): the price is the "
                             "discounted intrinsic value max(±(S·e^(−qT) − K·e^(−rT)), 0); d1 and d2 are undefined")
        return out
    # ln S − ln K, not ln(S/K): the ratio underflows to 0 for S = 1e-200, K = 1e200 (as in quant._d1_d2).
    d1 = (math.log(S) - math.log(K) + (r - q + 0.5 * sigma * sigma) * T) / vol_t
    d2 = d1 - vol_t
    values = {"d1": d1, "d2": d2, "N(d1)": quant.norm_cdf(d1), "N(d2)": quant.norm_cdf(d2)}
    with contextlib.suppress(OverflowError):
        values["discounted_spot"] = S * math.exp(-q * T)
    with contextlib.suppress(OverflowError):
        values["discounted_strike"] = K * math.exp(-r * T)
    # explain only adds diagnostics: a price black_scholes gives is never refused because a
    # diagnostic is infinite. A tiny sigma·√T makes d1 and d2 legitimately ±inf (N(d1), N(d2) are
    # then exactly 0 or 1); those are reported as null and named.
    undefined = [k for k in ("d1", "d2", "N(d1)", "N(d2)", "discounted_spot", "discounted_strike")
                 if not math.isfinite(values.get(k, math.inf))]
    for key in undefined:
        values[key] = None
    out.update(values)
    if undefined:
        out["degenerate"] = (f"{', '.join(undefined)} not finite in double precision (sigma·√T = {vol_t:.3g}): "
                             "reported as null; N(d1) and N(d2) are their limits 0 or 1")
    return out


@tool()
def black_scholes(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, kind: str = "call",
                  explain: bool = False) -> Any:
    """Black–Scholes–Merton price of a European option.

    S: spot price of the underlying
    K: strike price
    T: time to expiry, in years
    r: continuously compounded risk-free rate as a decimal (0.05 means 5%)
    sigma: annual volatility as a decimal (0.2 means 20%)
    q: continuous dividend yield as a decimal
    kind: "call" or "put"
    explain: true to return {price, explain} with d1, d2, N(d1), N(d2), the formula and the rate convention
    """
    from . import quant

    price = float(quant.black_scholes(S, K, T, r, sigma, q=q, kind=kind))
    if explain:
        return {"price": price, "explain": _bs_explain(S, K, T, r, sigma, q, kind.lower())}
    return price


@tool()
def option_greeks(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, kind: str = "call") -> dict:
    """Price and the five first-order Greeks of a European option, in trader units: delta per unit of S, gamma per unit of S squared, vega and rho per 1 percentage point (raw derivative / 100), theta per calendar day (raw derivative / 365).

    S: spot price of the underlying
    K: strike price
    T: time to expiry, in years
    r: continuously compounded risk-free rate as a decimal
    sigma: annual volatility as a decimal
    q: continuous dividend yield as a decimal
    kind: "call" or "put"
    """
    from . import quant

    return _numbers(quant.greeks(S, K, T, r, sigma, q=q, kind=kind))


@tool()
def implied_vol(price: float, S: float, K: float, T: float, r: float, q: float = 0.0, kind: str = "call") -> float:
    """The volatility that reproduces an observed European option price.

    price: the observed option price
    S: spot price of the underlying
    K: strike price
    T: time to expiry, in years
    r: continuously compounded risk-free rate as a decimal
    q: continuous dividend yield as a decimal
    kind: "call" or "put"
    """
    from . import quant

    return float(quant.implied_vol(price, S, K, T, r, q=q, kind=kind))


def _check_periods(maturity: float, frequency: int) -> None:
    if maturity > 0 and frequency > 0 and maturity * frequency > LIMITS["periods"]:
        raise InputError(f"maturity × frequency = {maturity * frequency:g} payment periods; "
                         f"the tool accepts at most {LIMITS['periods']}", code="RP405", param="maturity")


@tool()
def bond_analytics(face: float, coupon: float, maturity: float, ytm: float, frequency: int = 2,
                   explain: bool = False) -> dict:
    """Price, durations, convexity and DV01 of a fixed-coupon bond at a given yield.

    face: face (par) value
    coupon: annual coupon rate as a decimal (0.05 means 5%)
    maturity: years to maturity
    ytm: yield to maturity as a decimal, compounded `frequency` times a year
    frequency: coupons per year
    explain: true to add an "explain" entry with the formulas and conventions used
    """
    from . import rates

    _check_periods(maturity, frequency)
    bond = rates.Bond(face=face, coupon=coupon, maturity=maturity, frequency=frequency)
    out: Dict[str, Any] = {
        "price": bond.price(ytm), "macaulay_duration": bond.macaulay_duration(ytm),
        "modified_duration": bond.modified_duration(ytm), "convexity": bond.convexity(ytm), "dv01": bond.dv01(ytm),
    }
    if explain:
        out["explain"] = {
            "formula": "price = Σ CF_t·(1 + y/m)^(−m·t); modified = Macaulay / (1 + y/m); "
                       "convexity = Σ t(t + 1/m)·PV_t / (P·(1 + y/m)²); DV01 = modified · price · 0.0001",
            "conventions": [f"ytm is compounded {frequency} times a year (the coupon frequency)",
                            "price is the dirty price, in the units of face",
                            "durations are in years; DV01 is the price change for a 1bp yield move, positive"],
        }
    return out


@tool()
def basel_irb_capital(pd: float, lgd: float, ead: float, maturity: float = 2.5, asset_class: str = "corporate") -> dict:
    """Basel II/III internal-ratings-based capital for one exposure: risk weight, RWA, capital.

    pd: one-year probability of default as a decimal (0.01 means 1%)
    lgd: loss given default as a decimal
    ead: exposure at default, in money
    maturity: effective maturity in years (1 to 5 for corporate, sovereign and bank)
    asset_class: "corporate", "sovereign", "bank", "retail_mortgage", "retail_revolving" or "retail_other"
    """
    from . import credit

    result = credit.basel_irb_capital(pd=pd, lgd=lgd, ead=ead, maturity=maturity, asset_class=asset_class)
    out = {f.name: getattr(result, f.name) for f in dataclasses.fields(result)}
    out["risk_weight"] = result.risk_weight
    return _numbers(out)


@tool()
def expected_loss(pd: float, lgd: float, ead: float) -> float:
    """Expected loss on a single exposure: PD × LGD × EAD.

    pd: one-year probability of default as a decimal
    lgd: loss given default as a decimal
    ead: exposure at default, in money
    """
    from . import credit

    return float(credit.expected_loss(pd, lgd, ead))


@tool()
def merton(assets: float, debt: float, T: float, r: float, sigma: float) -> dict:
    """Merton's structural credit model: distance to default, default probability, equity and debt values, spread.

    assets: market value of the firm's assets
    debt: face value of the zero-coupon debt due at T
    T: years to the debt's maturity
    r: continuously compounded risk-free rate as a decimal
    sigma: annual volatility of the assets as a decimal
    """
    from . import credit

    result = credit.merton(assets=assets, debt=debt, T=T, r=r, sigma=sigma)
    if not math.isfinite(result.leverage):
        # 0.8.0 answered leverage: null here; an overflowed number is an error, and this one has a culprit.
        log_ratio = math.log(debt) - math.log(assets) - r * T
        raise InputError(f"the quasi-debt ratio debt·e^(−rT) / assets = e^{log_ratio:.4g} is beyond double "
                         "precision", code="RP304", param="assets",
                         hint="assets and debt are amounts in the same money units; a firm whose debt is "
                              "astronomically larger than its assets has pd 1 and needs no model.")
    out: Dict[str, Any] = {f.name: getattr(result, f.name) for f in dataclasses.fields(result)}
    if math.isinf(result.distance_to_default):
        # sigma·√T is zero or so small that d2 overflows: the assets at T are certain, default is
        # certain or impossible (pd 1 or 0), and the distance is ±infinite by construction.
        out["distance_to_default"] = None
        out["deterministic"] = True
        out["note"] = ("sigma·√T is zero or too small for double precision, so the asset value at T is certain: "
                       "distance_to_default is " + ("+" if result.distance_to_default > 0 else "−")
                       + "infinite (reported as null) and pd is exactly " + f"{result.pd:g}")
    return _numbers(out)


@tool()
def cds_par_spread(hazard: float, recovery: float, r: float, maturity: float, frequency: int = 4) -> float:
    """The CDS spread (as a decimal) that makes the contract worth zero at inception.

    hazard: constant hazard rate (default intensity) per year, as a decimal
    recovery: recovery rate as a decimal (0.4 means 40%)
    r: continuously compounded risk-free rate as a decimal
    maturity: years to maturity
    frequency: premium payments per year
    """
    from . import credit

    _check_periods(maturity, frequency)
    return float(credit.cds_par_spread(hazard, recovery, r, maturity, frequency=frequency))


@tool()
def annuity_certain(i: float, n: int, due: bool = False) -> float:
    """Present value of 1 a year for n years at effective annual rate i.

    i: effective annual interest rate as a decimal (0.05 means 5%)
    n: number of payments
    due: true for payments at the start of each year, false for the end
    """
    from . import life

    return float(life.annuity_certain(i, n, due=due))


def _table(name: str):
    from . import life

    if name.strip().lower() != "sult":
        raise InputError(f'table must be "sult" (the AMLCR Standard Ultimate Life Table), got {name!r}', code="RP108",
                         param="table", hint='The tools carry one table: "sult". For your own, use riskpy.life.LifeTable.')
    return life.LifeTable.sult()


@tool()
def life_annuity_due(x: int, i: float, table: str = "sult") -> float:
    """ä_x: present value of 1 a year, paid in advance, while a life aged x survives.

    x: the life's current age
    i: effective annual interest rate as a decimal
    table: the life table; "sult" is the AMLCR Standard Ultimate Life Table
    """
    from . import life

    return float(life.whole_life_annuity_due(_table(table), x, i))


@tool()
def life_insurance(x: int, i: float, table: str = "sult") -> float:
    """A_x: present value of 1 paid at the end of the year of death of a life aged x.

    x: the life's current age
    i: effective annual interest rate as a decimal
    table: the life table; "sult" is the AMLCR Standard Ultimate Life Table
    """
    from . import life

    return float(life.whole_life_insurance(_table(table), x, i))


@tool()
def net_premium_reserve(x: int, t: int, i: float, kind: str = "whole_life", n: Optional[int] = None,
                        table: str = "sult") -> float:
    """tV: the prospective net premium reserve at duration t, per unit sum assured.

    x: age at issue
    t: policy duration in years at which to value the reserve
    i: effective annual interest rate as a decimal
    kind: "whole_life", "term" or "endowment"
    n: the term in years, for "term" and "endowment"
    table: the life table; "sult" is the AMLCR Standard Ultimate Life Table
    """
    from . import life

    return float(life.net_premium_reserve(_table(table), x, t=t, i=i, kind=kind, n=n))


@tool()
def aggregate_loss(expected_frequency: float, severity_mean: float, severity_sd: float, trials: int = 100_000,
                   seed: int = 0) -> dict:
    """Simulate a year of claims with the compiled core: Poisson frequency, lognormal severity; VaR and TVaR out.

    expected_frequency: mean number of claims in a year
    severity_mean: mean claim size on the money scale
    severity_sd: standard deviation of claim size on the money scale
    trials: simulated years; each draws a claim count and sums that many severities
    seed: random seed; the same non-zero seed gives the same answer, 0 draws a fresh seed each call
    """
    from . import MonteCarloSimulator

    for name, value in (("severity_mean", severity_mean), ("severity_sd", severity_sd)):
        if value <= 0:
            raise InputError(f"severity_mean and severity_sd must be positive ({name} = {value!r})", code="RP102",
                             param=name, hint="Give the claim-size mean and standard deviation in money, both > 0; "
                                              "the tool converts them to the lognormal's mu and sigma itself.")
    if expected_frequency < 0:
        raise InputError(f"expected_frequency must be >= 0, got {expected_frequency!r}", code="RP102",
                         param="expected_frequency")
    if not 1 <= trials <= LIMITS["trials"]:
        raise InputError(f"trials must be between 1 and {LIMITS['trials']}, got {trials!r}",
                         code="RP405" if trials > 1 else "RP107", param="trials")
    if seed < 0:
        raise InputError(f"seed must be >= 0, got {seed!r}", code="RP102", param="seed",
                         hint="Use a positive seed for a reproducible run, or 0 for a fresh one.")
    if expected_frequency * trials > LIMITS["simulated_claims"]:
        raise InputError(f"expected_frequency × trials = {expected_frequency * trials:g} simulated claims; the tool "
                         f"accepts at most {LIMITS['simulated_claims']:g} — lower trials", code="RP405", param="trials")
    try:
        sigma_sq = math.log(1.0 + (severity_sd / severity_mean) ** 2)     # the same conversion as LogNormal.from_moments
        mu, sigma = math.log(severity_mean) - 0.5 * sigma_sq, math.sqrt(sigma_sq)
        if sigma == 0.0:
            # (sd/mean)² underflows: the core needs a lognormal sigma > 0 and would say so without a parameter.
            raise InputError(f"severity_sd / severity_mean = {severity_sd / severity_mean:.3g} is too small to simulate: "
                             "the claim sizes would all equal severity_mean", code="RP102", param="severity_sd",
                             hint="Give severity_sd on the same money scale as severity_mean (a coefficient of "
                                  "variation severity_sd / severity_mean of at least about 1e-8), or price a fixed "
                                  "claim size directly.")
        simulator = MonteCarloSimulator(trials=trials, seed=seed)
        try:
            draws = simulator.simulate_aggregate_loss(expected_frequency, mu, sigma)
        except RiskPyError:
            raise
        except ValueError as exc:
            # Anything else the core refuses, named by the argument the agent sent.
            text = str(exc)
            param = ("severity_sd" if "sigma" in text else "severity_mean" if "mu" in text
                     else "expected_frequency" if "requency" in text else "trials")
            raise InputError(f"the simulation core refused the arguments: {text}", code="RP102", param=param) from None
        losses = sorted(draws)
        n = len(losses)
        mean = sum(losses) / n
        std = math.sqrt(sum((x - mean) ** 2 for x in losses) / (n - 1)) if n > 1 else 0.0
        if not (math.isfinite(mean) and math.isfinite(std)):
            raise OverflowError
    except OverflowError:
        # Without this the agent got OverflowError's "(34, 'Result too large')" and no parameter.
        raise InputError(f"the simulated losses overflow double precision (severity_mean = {severity_mean:g}, "
                         f"severity_sd = {severity_sd:g})", code="RP304", param="severity_sd",
                         hint="Express the amounts in larger units (thousands or millions) and check that "
                              "severity_sd / severity_mean is a realistic coefficient of variation.") from None
    levels = (0.5, 0.75, 0.9, 0.95, 0.99, 0.995)
    var = {str(level): losses[min(n - 1, int(level * n))] for level in levels}
    # Expected shortfall (Acerbi–Tasche): VaR + E[(X − VaR)⁺]/(1 − level). The plain mean of the
    # values at or above VaR overstates it when VaR sits on a run of tied values.
    var_995 = var["0.995"]
    tvar = var_995 + sum(x - var_995 for x in losses if x > var_995) / (n * (1.0 - 0.995))
    return {
        "trials": n, "mean": mean, "std": std, "min": losses[0], "max": losses[-1], "var": var,
        "tvar_0.995": tvar, "severity_mu": mu, "severity_sigma": sigma,
    }


@tool()
def layer_loss(expected_frequency: float, severity_mean: float, severity_sd: float, attachment: float,
               limit: float) -> dict:
    """Expected annual loss to a per-claim excess-of-loss layer (limit xs attachment): Poisson claims, lognormal sizes.

    expected_frequency: mean number of ground-up claims in a year
    severity_mean: mean claim size on the money scale
    severity_sd: standard deviation of claim size on the money scale
    attachment: the layer's retention per claim (0 for a first-loss layer)
    limit: the layer's width per claim, in money (a 5m xs 5m layer has limit 5e6, attachment 5e6)
    """
    from ._special import norm_cdf

    for name, value in (("severity_mean", severity_mean), ("severity_sd", severity_sd), ("limit", limit)):
        if value <= 0:
            raise InputError(f"{name} must be > 0, got {value!r}", code="RP102", param=name)
    if attachment < 0:
        raise InputError(f"attachment must be >= 0, got {attachment!r}", code="RP102", param="attachment")
    if expected_frequency < 0:
        raise InputError(f"expected_frequency must be >= 0, got {expected_frequency!r}", code="RP102",
                         param="expected_frequency")
    sigma_sq = math.log1p((severity_sd / severity_mean) ** 2)
    if sigma_sq == 0.0:
        raise InputError("severity_sd / severity_mean is too small: the claim sizes would all equal severity_mean",
                         code="RP102", param="severity_sd")
    s = math.sqrt(sigma_sq)
    mu = math.log(severity_mean) - 0.5 * sigma_sq
    top = attachment + limit

    def tail(d: float) -> "tuple[float, float]":
        """(P(X > d), E[X; X > d] / mean) from the survival side, so high layers keep their digits."""
        if d <= 0.0:
            return 1.0, 1.0
        z = (math.log(d) - mu) / s
        return norm_cdf(-z), norm_cdf(s - z)

    sa, ma = tail(attachment)
    su, mu_ = tail(top)
    # E[min(max(X − a, 0), l)] = ∫_a^{a+l} P(X > x) dx = mean·(Q(z_a − s) − Q(z_u − s)) − a·S(a) + u·S(u)
    per_claim = severity_mean * (ma - mu_) - attachment * sa + top * su
    per_claim = min(max(per_claim, 0.0), limit * sa)
    expected = expected_frequency * per_claim
    return _numbers({
        "expected_layer_loss": expected,
        "rate_on_line": expected / limit,
        "claims_into_layer": expected_frequency * sa,
        "claims_exhausting_layer": expected_frequency * su,
        "mean_loss_per_claim_into_layer": per_claim / sa if sa > 0 else 0.0,
        "share_of_ground_up_loss": per_claim / severity_mean,
        "severity_mu": mu,
        "severity_sigma": s,
    })


def _triangle(data: List[List[Optional[float]]]):
    from . import reserving

    if len(data) > LIMITS["triangle"] or any(len(row) > LIMITS["triangle"] for row in data):
        raise InputError(f"the triangle may have at most {LIMITS['triangle']} origin and {LIMITS['triangle']} "
                         "development periods", code="RP405", param="triangle")
    # A run-off triangle is oldest origin first: each origin has been developing at least as long
    # as the ones after it. A newer row with more observed periods than an older one means the rows
    # are upside down or one is truncated — the library would still compute, and the answer would
    # be wrong, so the tool refuses.
    observed = [sum(v is not None for v in row) for row in data]
    for k in range(1, len(observed)):
        if observed[k] > observed[k - 1]:
            raise InputError(f"triangle row {k} has {observed[k]} observed development periods but row {k - 1} has "
                             f"{observed[k - 1]}; rows are origin periods, oldest first, so they cannot get longer "
                             "going down", code="RP502", param="triangle",
                             hint="Order the rows oldest origin first; pad the not-yet-observed cells of each row "
                                  "with null, e.g. [[100, 150, 160], [110, 170, null], [120, null, null]].")
    return reserving.Triangle(data)


def _reserve_dict(res) -> dict:
    return {
        "method": res.method, "total_latest": res.total_latest, "total_ultimate": res.total_ultimate,
        "total_reserve": res.total_reserve, "factors": _numbers(res.factors, "result.factors"),
        "origin": _jsonable(res.origin), "latest": _numbers(res.latest, "result.latest"),
        "ultimate": _numbers(res.ultimate, "result.ultimate"), "reserve": _numbers(res.reserve, "result.reserve"),
    }


@tool(requires="sim")
def chain_ladder(triangle: List[List[Optional[float]]], tail: float = 1.0) -> dict:
    """Chain-ladder reserves from a cumulative claims triangle: development factors, ultimates and reserves by origin.

    triangle: rows are origin periods, columns are development periods, cumulative amounts; null where not yet observed
    tail: tail factor applied after the last development period (1.0 for none)
    """
    from . import reserving

    return _reserve_dict(reserving.chain_ladder(_triangle(triangle), tail=tail))


@tool(requires="sim")
def mack_chain_ladder(triangle: List[List[Optional[float]]], tail: float = 1.0) -> dict:
    """Chain ladder with Mack's distribution-free standard errors of the reserves.

    triangle: rows are origin periods, columns are development periods, cumulative amounts; null where not yet observed
    tail: tail factor applied after the last development period (1.0 for none)
    """
    from . import reserving

    res = reserving.mack_chain_ladder(_triangle(triangle), tail=tail)
    out = _reserve_dict(res)
    out.update({"se": _numbers(res.se, "result.se"), "total_se": res.total_se, "total_cv": res.total_cv})
    if res.total_reserve == 0.0:
        # total_cv = total_se / total_reserve is undefined (NaN by design) for a fully developed
        # triangle; that is not an overflow, so it is reported as null with the reason.
        out["total_cv"] = None
        out["note"] = ("total_cv is null: the total reserve is 0 (every origin is fully developed), so the "
                       "coefficient of variation total_se / total_reserve is undefined")
    return out


@tool()
def verify(modules: Optional[List[str]] = None, oracle: bool = False) -> dict:
    """Run RiskPY's verification suite: every identity the library claims, checked against sources it had no hand in.

    modules: restrict the run to these modules (core, special, mc, quant, life, reserving, rates, credit, capital, viz)
    oracle: also cross-check the special functions against SciPy when it is installed (slower)
    """
    from . import verify as _verify

    unknown = sorted(set(modules or []) - set(_verify.MODULES))
    if unknown:
        raise InputError(f"modules: unknown module(s) {unknown}; choose from {list(_verify.MODULES)}", code="RP108",
                         param="modules")
    if modules is not None:
        if not modules:
            raise InputError("modules is empty; omit it to run every module", code="RP111", param="modules")
        modules = list(dict.fromkeys(modules))     # ["mc"] * 1000 is one run, not a thousand
    report = _verify.run(modules, oracle=oracle)
    return {
        "ok": report.ok, "version": report.version, "checks": len(report.checks), "passed": len(report.passed),
        "failed": len(report.failed), "seconds": round(report.seconds, 3),
        "skipped": [{"module": m, "reason": r.strip().splitlines()[0]} for m, r in report.skipped],
        "failures": [{"module": c.module, "name": c.name, "value": c.value, "reference": c.reference,
                      "tolerance": c.tolerance} for c in report.failed],
    }


# -- added in 0.5.0: more verified functions, same conventions ----------------------------


_LIFE_KINDS = ("whole_life", "term", "endowment")


@tool()
def life_premium(x: int, i: float, kind: str = "whole_life", n: Optional[int] = None, table: str = "sult") -> dict:
    """Annual net premium by the equivalence principle (P = A / ä), with the two values it is the ratio of.

    x: age at issue
    i: effective annual interest rate as a decimal
    kind: "whole_life" (premiums for life), "term" or "endowment" (premiums for n years)
    n: the term in years, for "term" and "endowment"
    table: the life table; "sult" is the AMLCR Standard Ultimate Life Table
    """
    from . import life

    tbl = _table(table)
    key = kind.strip().lower()
    if key not in _LIFE_KINDS:
        raise InputError(f"kind must be one of {list(_LIFE_KINDS)}, got {kind!r}", code="RP108", param="kind")
    if key == "whole_life":
        if n is not None:
            raise InputError("whole_life has no term — leave n as null (use kind='term' or 'endowment' for an "
                             "n-year contract)", code="RP113", param="n")
        benefit, annuity = life.whole_life_insurance(tbl, x, i), life.whole_life_annuity_due(tbl, x, i)
        premium = life.whole_life_premium(tbl, x, i)
    else:
        if n is None:
            raise InputError(f"kind={key!r} needs a term: pass n (the number of years)", code="RP113", param="n")
        insurance = life.term_insurance if key == "term" else life.endowment_insurance
        benefit, annuity = insurance(tbl, x, n, i), life.temporary_annuity_due(tbl, x, n, i)
        premium = (life.term_premium if key == "term" else life.endowment_premium)(tbl, x, n, i)
    return {"premium": float(premium), "benefit_apv": float(benefit), "annuity_apv": float(annuity), "kind": key}


@tool()
def term_insurance(x: int, n: int, i: float, table: str = "sult") -> float:
    """A¹_{x:n}: present value of 1 paid at the end of the year of death, if death is within n years.

    x: the life's current age
    n: the term in years
    i: effective annual interest rate as a decimal
    table: the life table; "sult" is the AMLCR Standard Ultimate Life Table
    """
    from . import life

    return float(life.term_insurance(_table(table), x, n, i))


@tool()
def endowment_insurance(x: int, n: int, i: float, table: str = "sult") -> float:
    """A_{x:n}: present value of 1 paid on death within n years, or at time n on survival.

    x: the life's current age
    n: the term in years
    i: effective annual interest rate as a decimal
    table: the life table; "sult" is the AMLCR Standard Ultimate Life Table
    """
    from . import life

    return float(life.endowment_insurance(_table(table), x, n, i))


@tool()
def temporary_annuity_due(x: int, n: int, i: float, table: str = "sult") -> float:
    """ä_{x:n}: present value of 1 a year in advance for at most n years while a life aged x survives.

    x: the life's current age
    n: the maximum number of payments
    i: effective annual interest rate as a decimal
    table: the life table; "sult" is the AMLCR Standard Ultimate Life Table
    """
    from . import life

    return float(life.temporary_annuity_due(_table(table), x, n, i))


def _compounding(value: str, name: str) -> Any:
    """The compounding convention as rates takes it, checked here so an error names the right argument."""
    from . import rates

    text = value.strip().lower()
    # isascii: "²".isdigit() is True and int("²") then fails with a bare ValueError.
    parsed: Any = int(text) if text.isascii() and text.isdigit() else text
    if isinstance(parsed, int) and parsed > LIMITS["integer"]:
        raise InputError(f"{name}: {parsed} periods per year is more than the tool accepts "
                         f"({LIMITS['integer']}); use \"continuous\" for the limit", code="RP405", param=name)
    try:
        rates._periods_per_year(parsed)
    except RiskPyError as exc:
        exc.param = name
        exc.message = exc.message.replace("compounding must", f"{name} must", 1)
        exc.args = (exc.message,)
        raise
    return parsed


@tool()
def convert_rate(rate: float, from_compounding: str, to_compounding: str) -> float:
    """Re-express an annual interest rate in another compounding convention (same value of money over a year).

    rate: the rate as a decimal (0.05 means 5%)
    from_compounding: the rate's convention: "continuous", "annual", "semiannual", "quarterly", "monthly", or periods per year such as "12"
    to_compounding: the convention wanted, in the same form
    """
    from . import rates

    return float(rates.convert_rate(rate, _compounding(from_compounding, "from_compounding"),
                                    _compounding(to_compounding, "to_compounding")))


@tool()
def bootstrap_yield_curve(par_rates: List[float], maturities: List[float], frequency: int = 1,
                          at: Optional[List[float]] = None) -> dict:
    """Bootstrap a zero curve from par yields: continuously compounded zero rates and discount factors.

    par_rates: par coupon rates as decimals, one per maturity
    maturities: maturities in years, strictly increasing, each a whole number of coupon periods
    frequency: coupons per year of the par instruments
    at: extra times in years at which to report the zero rate and discount factor (linear in zero rates between knots)
    """
    from . import rates

    if len(par_rates) != len(maturities):
        raise InputError(f"par_rates and maturities must have the same length, got {len(par_rates)} and "
                         f"{len(maturities)}", code="RP109", param="maturities")
    if maturities:
        # Each knot is solved by bisection over its coupon dates, so the work is about
        # knots × periods: bound it like bond_analytics bounds maturity × frequency.
        _check_periods(len(maturities) * max(maturities), frequency)
    curve = rates.YieldCurve.bootstrap(par_rates, maturities, frequency=frequency)
    times = list(curve.times)
    out = {"times": times, "zero_rates": list(curve.zero_rates), "discount_factors": [curve.df(t) for t in times],
           "compounding": "continuous"}
    if at:
        out["at"] = [{"t": t, "zero_rate": curve.zero(t) if t > 0 else None, "discount_factor": curve.df(t)}
                     for t in at]
    return out


@tool()
def short_rate_zero_bond(model: str, r: float, T: float, kappa: float, theta: float, sigma: float,
                         t: float = 0.0) -> dict:
    """Zero-coupon bond price under the Vasicek or Cox–Ingersoll–Ross short-rate model (closed form), and its yield.

    model: "vasicek" or "cir"
    r: the short rate now, as a decimal
    T: the bond's maturity in years
    kappa: speed of mean reversion per year (> 0)
    theta: long-run mean of the short rate, as a decimal
    sigma: volatility of the short rate (absolute for Vasicek, scaled by √r for CIR)
    t: the valuation time in years (0 for today)
    """
    from . import rates

    key = model.strip().lower()
    if key not in ("vasicek", "cir"):
        raise InputError(f"model must be 'vasicek' or 'cir', got {model!r}", code="RP108", param="model")
    price = (rates.vasicek_zero_bond if key == "vasicek" else rates.cir_zero_bond)(r, t, T, kappa, theta, sigma)
    tau = T - t
    if tau > 0 and not price > 0.0:
        # -log(0.0) was a bare "math domain error" with no parameter to fix.
        raise InputError(f"the bond price underflows to 0 in double precision at T - t = {tau:g} years, so it "
                         "has no yield to report", code="RP304", param="T",
                         hint="Use a realistic maturity: the discount factor this far out is smaller than the "
                              "smallest representable number.")
    return {"price": float(price), "yield": (-math.log(price) / tau) if tau > 0 else None, "model": key,
            "compounding": "continuous"}


@tool()
def hazard_from_spread(spread: float, recovery: float, horizon: float = 1.0) -> dict:
    """Credit triangle: the hazard rate implied by a credit spread, h = s / (1 − R), and the default probability over a horizon.

    spread: the credit spread as a decimal (0.015 means 150bp)
    recovery: recovery rate as a decimal (0.4 means 40%)
    horizon: years over which to report survival and default probability under the flat hazard
    """
    from . import credit

    h = credit.hazard_from_spread(spread, recovery)
    survival = credit.survival_probability(h, horizon)
    return {"hazard": float(h), "survival_probability": float(survival), "default_probability": 1.0 - float(survival),
            "horizon": horizon}


@tool()
def vasicek_loss_quantile(level: float, pd: float, rho: float) -> float:
    """Loss fraction of a large homogeneous portfolio at a confidence level, Vasicek/ASRF (the Basel IRB engine).

    level: confidence level as a decimal (0.999 means the 99.9th percentile)
    pd: probability of default of each obligor, as a decimal
    rho: asset correlation, as a decimal
    """
    from . import credit

    return float(credit.vasicek_loss_quantile(level, pd, rho))


@tool(requires="sim")
def value_at_risk(returns: List[float], level: float = 0.99, method: str = "historical") -> dict:
    """Value at risk and expected shortfall of a return series, as positive losses.

    returns: periodic returns as decimals (-0.02 means a 2% loss); at least two
    level: confidence level as a decimal (0.99 means 99%)
    method: "historical" (empirical quantile and tail mean) or "parametric" (normal, from the sample mean and standard deviation; both VaR and expected shortfall)
    """
    from . import quant

    key = method.strip().lower()
    if key not in ("historical", "parametric"):
        raise InputError(f"method must be 'historical' or 'parametric', got {method!r}", code="RP108", param="method")
    if len(returns) < 2:
        raise InputError(f"returns needs at least two observations, got {len(returns)}", code="RP111", param="returns")
    if key == "historical":
        var = quant.historical_var(returns, level)
        shortfall = quant.expected_shortfall(returns, level)
    else:
        # The normal model throughout: VaR = −(μ + zσ), ES = −μ + σ·φ(z)/(1 − level), z = Φ⁻¹(1 − level).
        from . import _special

        var = quant.parametric_var(returns, level)
        mean = sum(returns) / len(returns)
        sd = math.sqrt(sum((r - mean) ** 2 for r in returns) / (len(returns) - 1))
        shortfall = -mean + sd * _special.norm_pdf(_special.norm_ppf(1.0 - level)) / (1.0 - level)
    return {"var": float(var), "expected_shortfall": float(shortfall),
            "level": level, "method": key, "observations": len(returns)}


@tool(requires="sim")
def bornhuetter_ferguson(triangle: List[List[Optional[float]]], premiums: List[float],
                         expected_loss_ratio: float, tail: float = 1.0) -> dict:
    """Bornhuetter–Ferguson reserves: premium × expected loss ratio × (1 − 1/CDF), CDFs from the chain ladder.

    triangle: rows are origin periods, columns are development periods, cumulative amounts; null where not yet observed
    premiums: earned premium for each origin period, in money
    expected_loss_ratio: the a-priori loss ratio as a decimal (0.65 means 65%)
    tail: tail factor applied after the last development period (1.0 for none)
    """
    from . import reserving

    tri = _triangle(triangle)
    if len(premiums) != tri.n_origin:
        raise InputError(f"premiums has {len(premiums)} entries for {tri.n_origin} origin periods — one per row",
                         code="RP109", param="premiums")
    res = reserving.bornhuetter_ferguson(tri, premiums, expected_loss_ratio, tail=tail)
    return {
        "method": res.method, "total_latest": res.total_latest, "total_ultimate": res.total_ultimate,
        "total_reserve": res.total_reserve, "origin": _jsonable(res.origin),
        "latest": _numbers(res.latest, "result.latest"), "ultimate": _numbers(res.ultimate, "result.ultimate"),
        "reserve": _numbers(res.reserve, "result.reserve"),
    }


# ---------------------------------------------------------------------------
# Added in 0.7.0: economic capital (riskpy.capital) and bump-and-revalue over any calculator


def _risk_names(names: Optional[List[str]], count: int, prefix: str) -> List[str]:
    if names is None:
        return [f"{prefix}_{i + 1}" for i in range(count)]
    if len(names) != count:
        raise InputError(f"names has {len(names)} entries but there are {count} {prefix}s", code="RP109",
                         param="names")
    if len(set(names)) != len(names):
        raise InputError("names must be distinct", code="RP113", param="names")
    return list(names)


def _check_matrix_size(count: int, param: str) -> None:
    if count > LIMITS["matrix"]:
        raise InputError(f"{param} has {count} risks; at most {LIMITS['matrix']} are accepted", code="RP405",
                         param=param)


@tool()
def capital_aggregate(standalone: List[float], correlation: List[List[float]],
                      names: Optional[List[str]] = None) -> dict:
    """Aggregate standalone capital figures with a correlation matrix (the variance–covariance formula): diversified total, diversification benefit, and each risk's Euler contribution.

    standalone: the capital of each risk on its own, all >= 0, same confidence level and currency
    correlation: the correlation matrix in the same order, as rows; ones on the diagonal, entries decimals in [-1, 1]
    names: labels for the risks (default risk_1, risk_2, ...)
    """
    from . import capital

    _check_matrix_size(len(standalone), "standalone")
    labels = _risk_names(names, len(standalone), "risk")
    return capital.aggregate_capital(standalone, correlation, labels).to_dict()


_COPULA_FAMILIES = ("gaussian", "t", "clayton", "survival_clayton", "gumbel", "survival_gumbel", "frank")


def _copula(family: str, dim: int, correlation: Any, df: Optional[float], copula_theta: Optional[float]):
    """Build a riskpy.capital copula from tool arguments, refusing parameters the family does not take."""
    from . import capital

    key = family.strip().lower().replace("-", "_").replace(" ", "_")
    key = {"student_t": "t", "student": "t", "normal": "gaussian", "gauss": "gaussian"}.get(key, key)
    if key not in _COPULA_FAMILIES:
        close = difflib.get_close_matches(key, _COPULA_FAMILIES, n=1, cutoff=0.5)
        raise InputError(f"unknown copula {family!r}; choose from {list(_COPULA_FAMILIES)}", code="RP108",
                         param="copula", hint=(f"Did you mean {close[0]!r}? " if close else "")
                         + "gaussian and t take a correlation; clayton, gumbel and frank take copula_theta.")
    if key in ("gaussian", "t"):
        if correlation is None:
            raise InputError(f"a {key} copula needs a correlation", code="RP113", param="correlation",
                             hint="Pass the correlation of the latent variables (a decimal in [-1, 1], or a matrix).")
        if copula_theta is not None:
            raise InputError(f"copula_theta is for clayton, gumbel and frank copulas, not {key}", code="RP113",
                             param="copula_theta")
        if key == "gaussian":
            if df is not None:
                raise InputError("df is for the t copula; a gaussian copula has none", code="RP113", param="df")
            return capital.GaussianCopula(correlation)
        if df is None:
            raise InputError("a t copula needs df (degrees of freedom, e.g. 4)", code="RP113", param="df")
        return capital.StudentTCopula(correlation, df)
    if copula_theta is None:
        raise InputError(f"a {key} copula needs copula_theta", code="RP113", param="copula_theta",
                         hint="clayton: theta = 2·tau/(1 − tau) > 0; gumbel: theta = 1/(1 − tau) >= 1; frank: any "
                              "non-zero theta. tau is Kendall's rank correlation.")
    if correlation is not None or df is not None:
        which = "correlation" if correlation is not None else "df"
        raise InputError(f"{which} is for gaussian and t copulas; {key} takes copula_theta only", code="RP113",
                         param=which)
    if key == "frank":
        return capital.FrankCopula(copula_theta, dim)
    cls = capital.ClaytonCopula if key.endswith("clayton") else capital.GumbelCopula
    return cls(copula_theta, dim, survival=key.startswith("survival_"))


@tool()
def copula_dependence(family: str, rho: Optional[float] = None, copula_theta: Optional[float] = None,
                      df: Optional[float] = None, level: float = 0.995) -> dict:
    """What a two-risk copula implies, in closed form: Kendall's tau, lower and upper tail dependence, and the probability that both risks exceed the same quantile at once.

    family: "gaussian", "t", "clayton", "survival_clayton", "gumbel", "survival_gumbel" or "frank"
    rho: correlation of the latent variables, a decimal in [-1, 1] (gaussian and t only)
    copula_theta: the dependence parameter of a clayton (> 0), gumbel (>= 1) or frank (non-zero) copula
    df: degrees of freedom (t only)
    level: the quantile for the joint exceedance, as a decimal (0.995 is the 1-in-200)
    """
    from . import capital

    cop = _copula(family, 2, rho, df, copula_theta)
    if not 0.0 < level < 1.0:
        raise InputError(f"level must be strictly between 0 and 1, got {level!r}", code="RP110", param="level",
                         hint="A confidence level is a decimal: 99.5% is 0.995.")
    tails = cop.tail_dependence()
    joint = cop.joint_exceedance(level)
    independent = (1.0 - level) ** 2
    out = {
        "family": family.strip().lower(), "kendall_tau": cop.kendall_tau(),
        "tail_dependence": {"lower": tails.lower, "upper": tails.upper},
        "level": level, "joint_exceedance": joint, "independent_joint_exceedance": independent,
        "multiple_of_independent": joint / independent,
        "conditional_exceedance": joint / (1.0 - level),
    }
    if isinstance(cop, capital.GaussianCopula):
        out["spearman_rho"] = cop.spearman_rho()
    return out


@tool(requires="sim")
def nearest_correlation(matrix: List[List[float]]) -> dict:
    """Repair a correlation matrix that is not positive semi-definite: the nearest valid correlation matrix (Higham 2002).

    matrix: the intended correlations as rows; symmetric, entries decimals in [-1, 1]
    """
    from . import capital
    from .mc import _numpy

    _check_matrix_size(len(matrix), "matrix")
    np = _numpy()
    fixed = capital.nearest_correlation(matrix)
    given = np.array(matrix, dtype=float)
    target = 0.5 * (given + given.T)
    np.fill_diagonal(target, 1.0)
    distance = float(np.linalg.norm(fixed - target, "fro"))
    return {
        "matrix": fixed.tolist(), "changed": bool(distance > 1e-12), "frobenius_distance": distance,
        "min_eigenvalue_before": float(np.linalg.eigvalsh(target).min()),
        "min_eigenvalue_after": float(np.linalg.eigvalsh(fixed).min()),
    }


@tool(requires="sim")
def capital_allocation(means: List[float], sds: List[float], correlation: Optional[List[List[float]]] = None,
                       level: float = 0.99, measure: str = "tvar", method: str = "euler",
                       marginal: str = "lognormal", copula: str = "gaussian", df: Optional[float] = None,
                       copula_theta: Optional[float] = None, names: Optional[List[str]] = None,
                       trials: int = 200_000, seed: int = 0) -> dict:
    """Simulate a portfolio of loss lines joined by a copula, then measure its capital (TVaR or VaR) and allocate it to the lines: total, standalone, contributions that add up, diversification benefit.

    means: expected loss of each line, on the money scale
    sds: standard deviation of each line's loss, on the money scale, all > 0
    correlation: correlation matrix of the copula's latent variables, as rows (gaussian and t copulas)
    level: confidence level as a decimal (0.99 means 99%)
    measure: "tvar" (expected shortfall) or "var"
    method: "euler" (marginal contributions; co-TVaR for tvar), "covariance" or "standalone" (pro rata)
    marginal: each line's distribution: "lognormal" (means must be > 0) or "normal"
    copula: "gaussian", "t", "clayton", "survival_clayton", "gumbel", "survival_gumbel" or "frank"
    df: degrees of freedom (t copula only)
    copula_theta: dependence parameter of a clayton, gumbel or frank copula (the same for every pair of lines)
    names: labels for the lines (default line_1, line_2, ...)
    trials: simulated years
    seed: random seed; the same non-zero seed gives the same answer, 0 draws a fresh seed each call
    """
    from . import capital, mc

    np = mc._numpy()
    k = len(means)
    if k < 2:
        raise InputError(f"at least two lines are needed to allocate between, got {k}", code="RP111", param="means")
    _check_matrix_size(k, "means")
    if len(sds) != k:
        raise InputError(f"means has {k} entries but sds has {len(sds)}", code="RP109", param="sds")
    labels = _risk_names(names, k, "line")
    if marginal not in ("lognormal", "normal"):
        raise InputError(f"marginal must be 'lognormal' or 'normal', got {marginal!r}", code="RP108",
                         param="marginal")
    for i, sd in enumerate(sds):
        if sd <= 0:
            raise InputError(f"sds[{i}] must be > 0, got {sd!r}", code="RP102", param=f"sds[{i}]")
        if marginal == "lognormal" and means[i] <= 0:
            raise InputError(f"means[{i}] must be > 0 for a lognormal line, got {means[i]!r}", code="RP102",
                             param=f"means[{i}]", hint='Use marginal="normal" for a line whose mean is not positive.')
    if not 2 <= trials <= LIMITS["trials"]:
        raise InputError(f"trials must be between 2 and {LIMITS['trials']}, got {trials!r}",
                         code="RP405" if trials > 2 else "RP107", param="trials")
    if trials * k > LIMITS["capital_cells"]:
        raise InputError(f"trials × lines = {trials * k:g}; the tool accepts at most {LIMITS['capital_cells']:g} "
                         "— lower trials", code="RP405", param="trials")
    if seed < 0:
        raise InputError(f"seed must be >= 0, got {seed!r}", code="RP102", param="seed",
                         hint="Use a positive seed for a reproducible run, or 0 for a fresh one.")
    if correlation is not None:
        shape_hint = "One row and one column per line, in the order of means."
        if len(correlation) != k:
            raise InputError(f"correlation must be a {k}x{k} matrix in the order of the lines, got "
                             f"{len(correlation)} rows", code="RP109", param="correlation", hint=shape_hint)
        for i, row in enumerate(correlation):
            if len(row) != k:
                raise InputError(f"correlation must be a {k}x{k} matrix in the order of the lines, but row {i} has "
                                 f"{len(row)} entries", code="RP109", param=f"correlation[{i}]", hint=shape_hint)
    cop = _copula(copula, k, correlation, df, copula_theta)
    u = cop.sample(trials, seed=seed or None)
    losses = {}
    for j, label in enumerate(labels):
        try:
            dist = (mc.LogNormal.from_moments(means[j], sds[j]) if marginal == "lognormal"
                    else mc.Normal(means[j], sds[j]))
            losses[label] = np.asarray(dist.ppf(u[:, j]), dtype=float)
            if not np.all(np.isfinite(losses[label])):
                raise OverflowError
        except (RiskPyError, OverflowError):
            raise InputError(f"line {j} (mean {means[j]:g}, sd {sds[j]:g}) cannot be simulated in double precision",
                             code="RP304", param=f"sds[{j}]",
                             hint="Express the amounts in larger units (thousands or millions) and check that "
                                  "sd / mean is a realistic coefficient of variation.") from None
    out = capital.allocate(losses, level=level, measure=measure, method=method).to_dict()
    out.update({"names": labels, "copula": copula.strip().lower(), "marginal": marginal, "seed": seed})
    return out


_META_TOOLS = ("sensitivity", "scenario_table")
# What the meta-tools will not drive: themselves, and verify, which prices nothing and alone runs
# for a second or more (a scenario table of it was a hundred runs of the whole suite).
_NOT_DRIVABLE = _META_TOOLS + ("verify",)


class _Cancelled(RiskPyError, RuntimeError):
    """The client cancelled the call (RP408). Raised between the runs a meta-tool drives."""

    default_code = "RP408"


_cancel = threading.local()


@contextlib.contextmanager
def _cancellable(event: threading.Event):
    """Run tool calls in this thread so that setting ``event`` stops a meta-tool at the next gap
    between the calculator runs it drives. riskpy-mcp sets it when the client cancels a request:
    a thread cannot be interrupted, but it can stop before starting the next run."""
    previous = getattr(_cancel, "event", None)
    _cancel.event = event
    try:
        yield
    finally:
        _cancel.event = previous


def _checkpoint() -> None:
    event = getattr(_cancel, "event", None)
    if event is not None and event.is_set():
        raise _Cancelled("the call was cancelled by the client before it finished", code="RP408", param=None)


def _inner_tool(tool_name: str, arguments: dict) -> "tuple[Tool, dict]":
    """The calculator a meta-tool is asked to drive, with its base arguments checked."""
    try:
        t = _lookup(tool_name)
    except UnknownNameError as exc:
        exc.param = "tool"
        raise
    if t.kind != "calculator" or t.name in _NOT_DRIVABLE:
        why = ("verify runs the verification suite and prices nothing" if t.name == "verify"
               else f"{t.name} drives other calculators itself" if t.name in _META_TOOLS
               else f"{t.name} is an introspection tool")
        raise InputError(f"{tool_name!r} is not a calculator this tool can drive: {why}", code="RP108", param="tool",
                         hint="Name one of the calculators `riskpy-tools` lists, e.g. black_scholes or bond_analytics.")
    if not t.available:
        raise ToolUnavailable(f"{t.name} needs {_EXTRA_NAME.get(t.requires, t.requires)}, which is not installed: "
                              f"{t.install}", code=_EXTRA_CODE.get(t.requires, "RP201"), param="tool", hint=t.install)
    return t, _arguments(t, arguments)


def _run_inner(t: Tool, arguments: dict) -> Any:
    raw = t.fn(**arguments)
    _check_result_finite(raw)
    return _jsonable(raw)


# -- how much work a run asks for, so a meta-tool call can be refused before it starts


def _size(args: dict, key: str) -> float:
    """A numeric argument as a positive float for the work estimate; 0 for anything the calculator
    will refuse anyway (a string, NaN, a negative number), which it does at once."""
    value = args.get(key)
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return 0.0
    try:
        value = float(value)
    except OverflowError:          # 10**400: refused by the calculator's integer limit
        return 0.0
    return value if math.isfinite(value) and value > 0.0 else 0.0


def _count(args: dict, key: str) -> int:
    value = args.get(key)
    return len(value) if isinstance(value, (list, tuple)) else 0


def _work_aggregate_loss(a: dict) -> "tuple[float, str]":
    trials, frequency = _size(a, "trials"), _size(a, "expected_frequency")
    claims = trials * frequency
    by_claims = claims / LIMITS["simulated_claims"]
    # A trial with almost no claims still costs something: a million of them take about a
    # twentieth of the time a call at the simulated-claims limit does.
    by_trials = trials / LIMITS["trials"] / 20.0
    if by_claims >= by_trials:
        return by_claims, (f"trials × expected_frequency = {claims:g} simulated claims; one call may simulate "
                           f"{LIMITS['simulated_claims']:g}")
    return by_trials, f"{trials:g} trials"


def _work_capital_allocation(a: dict) -> "tuple[float, str]":
    cells = _size(a, "trials") * _count(a, "means")
    return cells / LIMITS["capital_cells"], (f"trials × lines = {cells:g} simulated cells; one call may simulate "
                                             f"{LIMITS['capital_cells']:g}")


def _work_periods(a: dict) -> "tuple[float, str]":
    periods = _size(a, "maturity") * _size(a, "frequency")
    return periods / LIMITS["periods"], (f"maturity × frequency = {periods:g} payment periods; one call may have "
                                         f"{LIMITS['periods']}")


def _work_bootstrap(a: dict) -> "tuple[float, str]":
    maturities = a.get("maturities") if isinstance(a.get("maturities"), (list, tuple)) else []
    longest = max((_size({"m": m}, "m") for m in maturities), default=0.0)
    periods = len(maturities) * longest * _size(a, "frequency")
    return periods / LIMITS["periods"], (f"knots × longest maturity × frequency = {periods:g} coupon periods; one "
                                         f"call may have {LIMITS['periods']}")


def _work_triangle(a: dict) -> "tuple[float, str]":
    rows = a.get("triangle") if isinstance(a.get("triangle"), (list, tuple)) else []
    width = max((len(r) for r in rows if isinstance(r, (list, tuple))), default=0)
    side = LIMITS["triangle"]
    return len(rows) * width / side ** 2, f"a {len(rows)} × {width} triangle; one call may take {side} × {side}"


def _work_matrix(key: str) -> Callable[[dict], "tuple[float, str]"]:
    def work(a: dict) -> "tuple[float, str]":
        n = _count(a, key)
        return (n / LIMITS["matrix"]) ** 2, f"{n} risks; one call may take {LIMITS['matrix']}"
    return work


def _work_returns(a: dict) -> "tuple[float, str]":
    n = _count(a, "returns")
    return n / LIMITS["list"], f"{n} returns; one call may take {LIMITS['list']}"


# The calculators whose cost grows with their input, keyed by tool name. A calculator not listed
# is a closed form that answers in microseconds to milliseconds.
_WORK: Dict[str, Callable[[dict], "tuple[float, str]"]] = {
    "aggregate_loss": _work_aggregate_loss,
    "capital_allocation": _work_capital_allocation,
    "bond_analytics": _work_periods,
    "cds_par_spread": _work_periods,
    "bootstrap_yield_curve": _work_bootstrap,
    "chain_ladder": _work_triangle,
    "mack_chain_ladder": _work_triangle,
    "bornhuetter_ferguson": _work_triangle,
    "capital_aggregate": _work_matrix("standalone"),
    "nearest_correlation": _work_matrix("matrix"),
    "value_at_risk": _work_returns,
}


def _work(t: Tool, arguments: dict) -> "tuple[float, str]":
    """How much of one call's allowance a run of ``t`` uses (1.0 is a call at its limit) and what
    drives it, estimated from the sizes the calculator's own limits bound."""
    estimate = _WORK.get(t.name)
    if estimate is None:
        return 0.0, ""
    full = {p: spec.default for p, spec in inspect.signature(t.fn).parameters.items() if spec.default is not spec.empty}
    full.update(arguments)
    try:
        cost, what = estimate(full)
    except Exception:  # noqa: BLE001 - malformed input is the calculator's to refuse, with its own code
        return 0.0, ""
    return (cost if math.isfinite(cost) and cost > 0.0 else 0.0), what


def _check_budget(meta: str, t: Tool, runs: List[dict], param: str, hint: str) -> None:
    """Refuse (RP405), before anything runs, a meta-tool call whose runs together would ask for
    more work than one call of the calculator may: each run within LIMITS is not enough when a
    hundred of them come in one call."""
    costs = [_work(t, args) for args in runs]
    total = sum(cost for cost, _ in costs)
    if total > 1.0:
        largest = max(costs, key=lambda c: c[0])[1]
        raise InputError(f"{meta} would run {t.name} {len(runs)} times, {total:.3g}× the work one tool call may "
                         f"ask for (the largest run: {largest}); all the runs together must fit within one call's "
                         "limits", code="RP405", param=param, hint=hint)


def _numeric_leaves(value: Any, path: str = "") -> Dict[str, float]:
    """Every number in a JSON result, keyed by its dotted path ("result" for a bare number)."""
    if isinstance(value, bool) or value is None:
        return {}
    if isinstance(value, (int, float)):
        return {path or "result": float(value)}
    if isinstance(value, dict):
        out: Dict[str, float] = {}
        for key, item in value.items():
            out.update(_numeric_leaves(item, f"{path}.{key}" if path else str(key)))
        return out
    if isinstance(value, list):
        out = {}
        for index, item in enumerate(value):
            out.update(_numeric_leaves(item, f"{path}[{index}]"))
        return out
    return {}


def _fresh_seed(value: Any) -> bool:
    """True for a seed that draws a fresh random stream on every run: 0 (or 0.0, False) and None."""
    if value is None:
        return True
    try:
        return bool(value == 0)
    except Exception:  # noqa: BLE001 - an array or an object whose == is not a truth value
        return False


def _needs_seed(t: Tool, arguments: dict, param: str) -> None:
    spec = inspect.signature(t.fn).parameters.get("seed")
    if spec is not None and _fresh_seed(arguments.get("seed", spec.default)):
        raise InputError(f"{t.name} is a simulation: pass a non-zero seed in arguments so every revaluation uses "
                         "the same random draws", code="RP113", param=param,
                         hint='Add "seed": 1 (any positive whole number) to arguments; with seed 0 each run draws '
                              "fresh numbers and the differences would be sampling noise.")


def _default_bump(parameter: str, x: float, simulation: bool) -> float:
    """The bump sensitivity uses when none is given, for a parameter that is not a whole number.

    A closed form is smooth, so a tiny bump measures its derivative to many digits. A simulated
    output moves in steps even with the seed fixed (a claim count that changes shifts every draw
    after it), so a tiny bump differences sampling noise: 1e-4 of a frequency gave -12,566 for a
    derivative of 1,000. One per cent clears most of that noise; a confidence level is bumped by
    one per cent of its distance to 0 or 1, so 0.99 is not pushed into the extreme tail.
    """
    if not simulation:
        return 1e-4 * max(1.0, abs(x))
    if parameter == "level" and 0.0 < x < 1.0:
        return 0.01 * min(x, 1.0 - x)
    return 0.01 * abs(x) if x != 0.0 else 0.01


@tool()
def sensitivity(tool: str, arguments: dict, parameter: str, bump: Optional[float] = None,
                relative: bool = False) -> dict:
    """Bump-and-revalue any calculator: the first and second derivative and the elasticity of every numeric output with respect to one input, by central differences.

    tool: the calculator to differentiate, e.g. "black_scholes" or "bond_analytics"
    arguments: the base-case arguments for that calculator, as an object
    parameter: the numeric argument to bump, e.g. "S" or "ytm"
    bump: size of the bump in the parameter's own units; default 0.0001 × max(1, |value|) for a closed form, 1% of |value| for a simulation (a calculator with a seed; 1% of the distance to 0 or 1 for a confidence level) so the difference is not sampling noise, and 1 for a whole-number parameter. The result's "bump" is the one used
    relative: true to read bump as a fraction of the parameter's value (0.01 means a 1% bump)
    """
    t, base_args = _inner_tool(tool, arguments)
    _needs_seed(t, base_args, "arguments")
    params = inspect.signature(t.fn).parameters
    if parameter not in params:
        guess = _suggest(parameter, set(params))
        raise InputError(f"{t.name} has no argument {parameter!r}; it takes {sorted(params)}", code="RP108",
                         param="parameter", hint=(f"Did you mean {guess!r}? " if guess else "")
                         + f"`riskpy-tools schema {t.name}` lists them.")
    if parameter == "seed":
        # A seed names a random stream; it is not a quantity. seed ± 1 draws unrelated numbers (and
        # seed 0 a fresh, unrepeatable set), so a "derivative" with respect to it is sampling noise.
        raise InputError(f"seed cannot be bumped: it names {t.name}'s random stream, it is not a quantity, so a "
                         "derivative with respect to it is sampling noise", code="RP108", param="parameter",
                         hint="Bump a model input instead; to see how much the answer moves from one seed to "
                              "another, use scenario_table with a few non-zero seeds.")
    hint = typing.get_type_hints(t.fn).get(parameter)
    members = [a for a in typing.get_args(hint) if a is not type(None)] or [hint]
    if members[0] not in (float, int):
        raise InputError(f"{parameter!r} is not a numeric argument of {t.name}, so it cannot be bumped", code="RP108",
                         param="parameter", hint="Use scenario_table to compare discrete choices such as kind or table.")
    whole = members[0] is int
    x = base_args.get(parameter, params[parameter].default)
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        raise InputError(f"{parameter!r} has no numeric value to bump: give it in arguments", code="RP403",
                         param="arguments")
    _check_arg(parameter, members[0], x)      # NaN, ±inf, 10**400: refused by name, as the calculator would
    x = int(x) if whole else float(x)
    if bump is None:
        if relative:
            raise InputError("relative=true needs a bump (0.01 for a 1% bump)", code="RP113", param="bump")
        h = 1 if whole else _default_bump(parameter, x, "seed" in params)
    else:
        h = bump * abs(x) if relative else bump
        if not h > 0.0:
            raise InputError("the bump must be positive" + (" (a relative bump of a zero value is zero)"
                                                              if relative else f", got {bump!r}"),
                             code="RP102", param="bump")
        if not math.isfinite(h):
            raise InputError(f"a relative bump of {bump!r} times {parameter} = {x!r} overflows double precision",
                             code="RP405", param="bump", hint="Use a relative bump such as 0.01 (1%).")
        if whole:
            if float(h) != round(h):
                raise InputError(f"{parameter!r} is a whole number, so the bump must be one too (got {h!r})",
                                 code="RP107", param="bump")
            h = int(round(h))
    if x + h == x or x - h == x or (not whole and float(h) * float(h) == 0.0):
        raise InputError(f"a bump of {h!r} is too small to change {parameter} = {x!r} in double precision",
                         code="RP102", param="bump",
                         hint="Leave bump out for the default (see riskpy_explain sensitivity), or pass a larger one.")
    # base, up, down, and the second point a one-sided difference needs if up or down is refused
    far = max((x + 2 * h, x - 2 * h), key=lambda v: _work(t, {**base_args, parameter: v})[0])
    _check_budget("sensitivity", t, [base_args] + [{**base_args, parameter: v} for v in (x + h, x - h, far)],
                  "arguments", hint="sensitivity runs the calculator up to four times: lower the size in arguments "
                                    "(trials, for a simulation) so that the four runs together fit.")

    def value_at(shift: Any) -> Dict[str, float]:
        _checkpoint()
        return _numeric_leaves(_run_inner(t, {**base_args, parameter: x + shift}))

    _checkpoint()
    base = _numeric_leaves(_run_inner(t, base_args))
    if not base:
        raise InputError(f"{t.name} returned no numbers to differentiate", code="RP113", param="tool")
    up = down = None
    failure: Optional[RiskPyError] = None
    try:
        up = value_at(h)
    except _Cancelled:
        raise
    except RiskPyError as exc:
        failure = exc
    try:
        down = value_at(-h)
    except _Cancelled:
        raise
    except RiskPyError as exc:
        failure = failure or exc
    if up is not None and down is not None:
        scheme, far_values = "central", None
    elif up is not None:
        scheme, far_values = "forward", value_at(2 * h)
    elif down is not None:
        scheme, far_values = "backward", value_at(-2 * h)
    else:
        assert failure is not None
        raise InputError(f"{t.name} refuses {parameter} = {x + h!r} and {x - h!r}, so nothing can be differenced: "
                         f"{failure}", code="RP113", param="bump", hint="Use a smaller bump.")
    outputs: Dict[str, dict] = {}
    for path, f0 in base.items():
        if scheme == "central":
            if path not in up or path not in down:
                continue
            first = (up[path] - down[path]) / (2.0 * h)
            second = (up[path] - 2.0 * f0 + down[path]) / (h * h)
        else:
            near = up if scheme == "forward" else down
            if path not in near or path not in far_values:
                continue
            sign = 1.0 if scheme == "forward" else -1.0
            first = sign * (-3.0 * f0 + 4.0 * near[path] - far_values[path]) / (2.0 * h)
            second = (f0 - 2.0 * near[path] + far_values[path]) / (h * h)
        outputs[path] = {
            "base": f0, "down": None if down is None else down.get(path), "up": None if up is None else up.get(path),
            "derivative": first, "second_derivative": second,
            "elasticity": first * x / f0 if f0 != 0.0 else None,
        }
    return {"tool": t.name, "parameter": parameter, "value": x, "bump": h, "scheme": scheme, "outputs": outputs}


@tool()
def scenario_table(tool: str, arguments: dict, scenarios: dict) -> dict:
    """Run any calculator under a set of named what-if scenarios and tabulate each result against the base case: the change and the relative change of every numeric output.

    tool: the calculator to run, e.g. "black_scholes" or "basel_irb_capital"
    arguments: the base-case arguments for that calculator, as an object
    scenarios: an object mapping each scenario's label to the arguments it overrides, e.g. {"rates +100bp": {"r": 0.06}, "vol 30%": {"sigma": 0.3}}
    """
    t, base_args = _inner_tool(tool, arguments)
    if not scenarios:
        raise InputError("scenarios is empty: give at least one {label: {argument: value}}", code="RP111",
                         param="scenarios")
    if len(scenarios) > LIMITS["scenarios"]:
        raise InputError(f"scenarios has {len(scenarios)} entries; at most {LIMITS['scenarios']} are accepted",
                         code="RP405", param="scenarios")
    accepted = set(inspect.signature(t.fn).parameters)
    for label, overrides in scenarios.items():
        if len(str(label)) > LIMITS["string"]:
            raise InputError(f"a scenario label is {len(str(label))} characters long; labels are at most "
                             f"{LIMITS['string']}", code="RP405", param="scenarios",
                             hint='Give each scenario a short label a reader would understand, e.g. "rates +100bp".')
        if not isinstance(overrides, dict):
            raise ArgumentTypeError(f"scenario {_show(label)} must be an object of argument overrides, got "
                                    f"{_json_name(overrides)}", code="RP404", param="scenarios",
                                    hint='Each scenario is {"argument": new value}, e.g. {"r": 0.06}.')
        _check_names(t.name, overrides, "scenarios")
        unknown = sorted((k for k in overrides if k not in accepted), key=str)
        if unknown:
            guess = _suggest(unknown[0], accepted)
            raise ArgumentTypeError(f"scenario {_show(label)} overrides {_list_names(unknown)}, which {t.name} does "
                                    f"not take; accepted: {sorted(accepted)}", code="RP402", param="scenarios",
                                    hint=(f"Did you mean {guess!r}? " if guess else "")
                                    + f"`riskpy-tools schema {t.name}` lists them.")
    _needs_seed(t, base_args, "arguments")
    if "seed" in accepted:
        for label, overrides in scenarios.items():
            if "seed" in overrides and _fresh_seed(overrides["seed"]):
                # A scenario that reseeds with 0 would draw fresh, unrepeatable numbers: its "change" would be
                # sampling noise and the call could not be replayed from the audit ledger.
                raise InputError(f"scenario {_show(label)} sets seed to {_show(overrides['seed'])}, which draws a fresh "
                                 f"seed on every run: {t.name} is a simulation, so every scenario must use a non-zero "
                                 "seed", code="RP113", param="scenarios",
                                 hint="Leave seed out of the scenario to share the base case's draws (the usual "
                                      "choice: the change is then the scenario's effect alone), or give it another "
                                      "positive seed.")
    _check_budget("scenario_table", t, [base_args] + [{**base_args, **o} for o in scenarios.values()], "scenarios",
                  hint="scenario_table runs the calculator once for the base and once per scenario: lower the size "
                       "(trials, for a simulation) in arguments or in the scenarios, or split the scenarios over "
                       "several calls.")
    started = time.perf_counter()
    _checkpoint()
    base_result = _run_inner(t, base_args)
    base = _numeric_leaves(base_result)
    # Each scenario echoes its result plus a change and a relative change per number: a result of
    # n numbers costs about 3n per scenario. Refused before the scenarios run, so a small request
    # cannot ask for a reply (and a ledger entry) thousands of times its own size.
    projected = (len(base) + 1) * (1 + 3 * len(scenarios))
    if projected > LIMITS["result_numbers"]:
        raise InputError(f"{t.name} returns {len(base)} numbers, so {len(scenarios)} scenarios would return about "
                         f"{projected:,}; one call may return at most {LIMITS['result_numbers']:,}", code="RP405",
                         param="scenarios", hint="Use fewer scenarios, or ask the calculator for fewer outputs (a "
                                                 "shorter list of points), and split the rest over several calls.")
    table: Dict[str, dict] = {}
    failed = 0
    labels = list(scenarios)
    not_run: List[Any] = []
    for index, label in enumerate(labels):
        _checkpoint()
        if time.perf_counter() - started > LIMITS["meta_seconds"]:
            not_run = labels[index:]
            break
        overrides = scenarios[label]
        try:
            result = _run_inner(t, {**base_args, **overrides})
        except RiskPyError as exc:
            _rename_param(t.name, accepted, exc)
            table[str(label)] = {"overrides": _jsonable(overrides), "error": exc.to_dict()}
            failed += 1
            continue
        leaves = _numeric_leaves(result)
        shared = [path for path in base if path in leaves]
        table[str(label)] = {
            "overrides": _jsonable(overrides), "result": result,
            "change": {path: leaves[path] - base[path] for path in shared},
            "relative_change": {path: ((leaves[path] - base[path]) / abs(base[path]) if base[path] != 0.0 else None)
                                for path in shared},
        }
    out = {"tool": t.name, "base": {"arguments": base_args, "result": base_result}, "scenarios": table,
           "failed": failed}
    if not_run:
        # The backstop for work the estimate missed: what ran is returned, and the rest is named.
        stop = InputError(f"not run: the call had taken {time.perf_counter() - started:.1f} s, past its "
                          f"{LIMITS['meta_seconds']} s allowance, after {len(labels) - len(not_run)} of {len(labels)} "
                          "scenarios", code="RP405", param="scenarios",
                          hint="Run the scenarios that were not run in another call, or lower the size of each run.")
        for label in not_run:
            table[str(label)] = {"overrides": _jsonable(scenarios[label]), "error": stop.to_dict()}
        out["failed"] = failed + len(not_run)
        out["not_run"] = [str(label) for label in not_run]
    return out


# ---------------------------------------------------------------------------
# Introspection: what an agent calls when something goes wrong


# The formula and conventions behind the tools an agent is likeliest to misuse. Everything
# here restates what the wrapped function does; riskpy_explain returns it with the schema.
_EXPLAIN: Dict[str, Dict[str, Any]] = {
    "black_scholes": {
        "formula": "call = S·e^(−qT)·N(d1) − K·e^(−rT)·N(d2); d1 = [ln(S/K) + (r − q + σ²/2)T]/(σ√T), d2 = d1 − σ√T",
        "conventions": ["r and q continuously compounded, decimals", "sigma annual, decimal", "T in years",
                        "T = 0 or sigma = 0 gives the discounted intrinsic value", "pass explain=true for d1 and d2"],
    },
    "option_greeks": {
        "formula": "delta = e^(−qT)N(d1) (call); gamma = e^(−qT)φ(d1)/(Sσ√T); vega = S·e^(−qT)φ(d1)√T",
        "conventions": ["vega and rho are per 1 percentage point (raw derivative / 100)",
                        "theta is per calendar day (raw derivative / 365)", "delta and gamma per unit of S"],
    },
    "implied_vol": {
        "formula": "solve black_scholes(sigma) = price by bisection on a bracket that starts at [1e-9, 5] and widens",
        "conventions": ["needs T > 0", "a price below the discounted intrinsic value is RP301, above the "
                        "no-arbitrage ceiling RP302: the quote is wrong, not the solver"],
    },
    "bond_analytics": {
        "formula": "price = Σ CF_t(1 + y/m)^(−mt); modified = Macaulay/(1 + y/m); DV01 = modified·price·1e-4",
        "conventions": ["ytm compounded `frequency` times a year", "dirty price in the units of face"],
    },
    "basel_irb_capital": {
        "formula": "K = LGD·[N((N⁻¹(PD) + √R·N⁻¹(0.999))/√(1−R)) − PD]·MA; RWA = 12.5·K·EAD",
        "conventions": ["R from basel_correlation(PD, asset_class)", "maturity adjustment only for corporate, "
                        "sovereign and bank; maturity in [1, 5]", "pd must be > 0 (floor 0.0003)"],
    },
    "aggregate_loss": {
        "formula": "S = Σ_{k=1..N} X_k, N ~ Poisson(λ), X ~ LogNormal(μ, σ) with σ² = ln(1 + sd²/mean²), "
                   "μ = ln(mean) − σ²/2",
        "conventions": ["severity mean and sd on the money scale (the tool converts)", "seed 0 is a fresh seed",
                        "var keys are levels; tvar_0.995 is the expected shortfall at 99.5% (VaR + mean excess over VaR / 0.005)"],
    },
    "layer_loss": {
        "formula": "E[layer] = λ·∫_a^{a+l} P(X > x) dx = λ·[mean·(Q(z_a − σ) − Q(z_u − σ)) − a·S(a) + u·S(u)], "
                   "z_d = (ln d − μ)/σ, u = a + l, X ~ LogNormal(μ, σ) from the severity mean and sd",
        "conventions": ["per-claim (per-risk) layer, not aggregate: each claim pays min(max(X − a, 0), l)",
                        "severity mean and sd on the money scale (the tool converts)", "closed form, no simulation; "
                        "rate_on_line = expected_layer_loss / limit (a pure premium, no loadings)"],
    },
    "life_annuity_due": {
        "formula": "ä_x = Σ_k v^k · kp_x, v = 1/(1 + i)",
        "conventions": ["i is an effective annual rate (not continuous)", "AMLCR SULT, ages 20–130"],
    },
    "cds_par_spread": {
        "formula": "spread = protection leg / risky annuity, flat hazard, premium accrued on default",
        "conventions": ["r continuous; the credit triangle h(1 − R) is the continuous-premium limit"],
    },
    "convert_rate": {
        "formula": "through the one-year discount factor: (1 + r/m)^(−m) = e^(−r_c)",
        "conventions": ["'annual' = effective annual = 1 period a year", "'continuous' is what black_scholes, "
                        "merton and cds_par_spread take"],
    },
    "capital_aggregate": {
        "formula": "total = √(c′·R·c); contribution_i = c_i·(R·c)_i / total (Euler: the contributions add up to total)",
        "conventions": ["standalone figures are positive amounts at one confidence level", "correlations are "
                        "decimals; the matrix must be positive semi-definite (nearest_correlation repairs one)",
                        "exact for jointly elliptical risks; an approximation for skewed or tail-dependent ones — "
                        "use capital_allocation for those"],
    },
    "capital_allocation": {
        "formula": "simulate lines X_i = F_i⁻¹(U_i) with (U_1..U_n) from the copula; S = ΣX_i; TVaR = expected "
                   "shortfall of S (Acerbi–Tasche); Euler contribution_i = E[X_i | S in the worst (1 − level)]",
        "conventions": ["means and sds are on the money scale; losses are positive (bigger is worse)",
                        "correlation is the copula's latent correlation, not a rank correlation",
                        "pass a non-zero seed for a reproducible answer", "contributions add up to total; "
                        "diversification_benefit = Σ standalone − total"],
    },
    "copula_dependence": {
        "formula": "tau: gaussian/t 2/π·asin(ρ), clayton θ/(θ+2), gumbel 1 − 1/θ, frank 1 − 4/θ·(1 − D₁(θ)); upper "
                   "tail dependence: t 2·t_{ν+1}(−√((ν+1)(1−ρ)/(1+ρ))), gumbel 2 − 2^(1/θ), clayton lower 2^(−1/θ); "
                   "joint_exceedance = P(U > q, V > q) = 1 − 2q + C(q, q), computed without that subtraction: "
                   "C(1 − q, 1 − q) for gaussian, t, frank and the survival families, a sum of non-negative terms "
                   "for clayton and gumbel, so a small joint probability keeps its relative precision",
        "conventions": ["rho for gaussian and t, copula_theta for clayton, gumbel and frank",
                        "a gaussian copula has zero tail dependence at any correlation below 1",
                        "survival_clayton / survival_gumbel swap the tails"],
    },
    "nearest_correlation": {
        "formula": "Higham (2002): alternating projections onto the positive semi-definite matrices and the "
                   "unit-diagonal matrices, with Dykstra's correction; nearest in the Frobenius norm",
        "conventions": ["a matrix that is already valid is returned unchanged (changed = false)"],
    },
    "sensitivity": {
        "formula": "derivative = [f(x + h) − f(x − h)] / 2h; second_derivative = [f(x + h) − 2f(x) + f(x − h)] / h²; "
                   "elasticity = derivative·x / f(x)",
        "conventions": ["derivatives are per one unit of the parameter: per 1.00 of a rate (multiply by 0.0001 "
                        "for one basis point), per 1.00 of volatility", "falls back to a three-point one-sided "
                        "difference (scheme forward/backward) when one bumped value is refused",
                        "a simulation needs a non-zero seed so both bumps share the same draws",
                        "the default bump is 0.0001 × max(1, |value|) for a closed form and 1% of the value for a "
                        "simulation (1% of the distance to 0 or 1 for a confidence level): a smaller one would "
                        "difference sampling noise. A simulated derivative still carries some noise; repeat with "
                        "another bump (or more trials) before relying on it",
                        "the base run and the bumped runs together may ask for no more work than one call of the "
                        "calculator at its limit (RP405); verify cannot be driven",
                        "outputs are keyed by dotted path (\"price\", \"var.0.995\", \"result\" for a bare number)"],
    },
    "scenario_table": {
        "formula": "result_k = tool(arguments with scenario k's overrides); change = result_k − base; "
                   "relative_change = change / |base|",
        "conventions": ["a scenario the calculator refuses is reported under its label with the error, and the "
                        "rest still run", "overrides replace arguments; they are not added to them",
                        "the base and all the scenarios together may ask for no more work than one call of the "
                        "calculator at its limit (RP405, before anything runs); verify cannot be driven",
                        "past LIMITS['meta_seconds'] the scenarios not yet run are reported with RP405 and listed "
                        "under not_run, and what did run is returned"],
    },
}


@tool(kind="introspection")
def riskpy_status(recent: int = 10) -> dict:
    """RiskPY's state for an agent: version, which tools can run, the limits, and the recent tool calls with any error codes.

    recent: how many of the most recent calls to include (0 for none)
    """
    return status(max(0, min(int(recent), _TRACE_SIZE)))


@tool(kind="introspection")
def riskpy_doctor() -> dict:
    """Check this RiskPY installation: Python, the compiled core, optional extras, a numerical self-check, the MCP server."""
    from . import diagnostics

    return diagnostics.doctor()


@tool(kind="introspection")
def riskpy_explain(topic: str) -> dict:
    """Explain an error code (RP105) or a tool (black_scholes): what it means, the formula and conventions, how to fix the call.

    topic: an error code such as "RP105", or a tool name such as "black_scholes"
    """
    key = topic.strip()
    if re.fullmatch(r"(?i)RP\d{3}", key):
        return _errors.explain(key)
    if key in TOOLS:
        t = TOOLS[key]
        return {"tool": t.name, "description": t.description, "input_schema": t.schema(), "requires": t.requires,
                "available": t.available, **_EXPLAIN.get(key, {})}
    close = difflib.get_close_matches(key, list(TOOLS), n=3, cutoff=0.5)
    raise UnknownNameError(f"{topic!r} is neither an error code (RPnnn) nor a tool name", code="RP401", param="topic",
                           hint=(f"Did you mean {' or '.join(map(repr, close))}? " if close else "")
                           + "riskpy-explain --list shows the codes; riskpy-tools lists the tools.")


@tool(kind="introspection")
def riskpy_audit(check: bool = False) -> dict:
    """The audit ledger: whether calls are being recorded in full, the file, how many entries, and the SHA-256 head digest to quote with your numbers; optionally replay them.

    check: true to recompute every recorded call and report any result that no longer matches
    """
    from . import audit

    return audit.status(check=check)


# ---------------------------------------------------------------------------
# CLI


def _read_trace_file(path: str, limit: Optional[int]) -> List[dict]:
    """The entries in a JSON-lines trace file, skipping anything that is not one (never raises).

    The file is whatever RISKPY_TRACE_FILE points at: it may hold a torn or foreign line, bytes
    that are not UTF-8, or be a directory; none of that may turn ``riskpy-tools trace`` into a
    traceback.
    """
    entries: "collections.deque[dict]" = collections.deque(maxlen=limit or None)
    try:
        fd = _errors._open_fd_regular(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        with os.fdopen(fd, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    entry = json.loads(line)
                except (ValueError, RecursionError):      # torn, foreign, or nested ~100,000 deep
                    continue
                if isinstance(entry, dict):
                    entries.append(entry)
    except OSError:
        return []
    return list(entries)


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0 (0 for all), got {value}")
    return value


def _print_error(detail: dict, as_json: bool = True) -> None:
    if as_json:
        print(json.dumps({"error": detail}, indent=2, ensure_ascii=False))
    where = f" ({_printable(detail['param'])})" if detail.get("param") else ""
    print(f"riskpy-tools: {_printable(detail['code'])}{where} {_printable(detail['message'])}\n"
          f"  hint: {_printable(detail['hint'])}", file=sys.stderr)


def _warn_unrecorded() -> None:
    """Say so on stderr when the audit ledger could not record this process's calls.

    The ledger never breaks a calculation (an unwritable file is counted, not raised), but the
    count lives in the process: after `riskpy-tools call` exits nobody else can read it.
    """
    if "riskpy.audit" not in sys.modules:
        return
    from . import audit

    ledger = audit.active()
    if ledger is not None and ledger.failures:
        print(f"riskpy-tools: warning: RP505 the call was not recorded to the audit ledger {_errors._quote_path(ledger.path)} "
              f"(RISKPY_AUDIT_FILE): check that its folder exists and is writable", file=sys.stderr)


def main(argv: Optional[List[str]] = None) -> int:
    _errors._safe_streams()
    parser = argparse.ArgumentParser(prog="riskpy-tools",
                                     description="RiskPY's verified calculators as tools for an AI agent.")
    parser.add_argument("--json", action="store_true", help="print the manifest as JSON")
    sub = parser.add_subparsers(dest="command")
    p_call = sub.add_parser("call", help="run a tool: riskpy-tools call NAME '{\"arg\": value}'")
    p_call.add_argument("name")
    p_call.add_argument("arguments", nargs="?", default="{}", help="the arguments as a JSON object")
    p_schema = sub.add_parser("schema", help="print one tool's input schema")
    p_schema.add_argument("name")
    p_trace = sub.add_parser("trace", help="recent tool calls: this process, plus RISKPY_TRACE_FILE if set")
    p_trace.add_argument("--json", action="store_true", dest="trace_json", help="print JSON")
    p_trace.add_argument("--limit", type=_non_negative_int, default=50, help="how many entries (default 50; 0 for all)")
    p_trace.add_argument("--file", help="read this JSON-lines trace file (default: $RISKPY_TRACE_FILE)")
    args = parser.parse_args(argv)

    if args.command == "call":
        try:
            arguments = json.loads(args.arguments)
        except (ValueError, RecursionError) as exc:      # JSONDecodeError, 4300-digit ints, deep nesting
            _print_error({"code": "RP406", "message": f"the arguments are not valid JSON: {exc}", "param": None,
                          "hint": _errors.CATALOGUE["RP406"]["hint"], "docs": f"{_errors.DOCS}#rp406"})
            return 1
        out = call(args.name, arguments, errors="return", via="cli")
        _warn_unrecorded()
        if isinstance(out, dict) and set(out) == {"error"}:
            _print_error(out["error"])
            return 1
        print(json.dumps(out, indent=2, allow_nan=False))
        return 0
    if args.command == "schema":
        try:
            print(json.dumps(_lookup(args.name).schema(), indent=2))
        except UnknownNameError as exc:
            _print_error(exc.to_dict())
            return 1
        return 0
    if args.command == "trace":
        path = args.file or os.environ.get("RISKPY_TRACE_FILE")
        entries = trace(None)
        if path and os.path.exists(path):
            entries = _read_trace_file(path, None) + entries
        entries = entries[-args.limit:] if args.limit else entries
        if args.trace_json:
            text = json.dumps(_jsonable(entries), indent=2, ensure_ascii=False, allow_nan=False)
            # json.dumps escapes C0 controls; DEL and the C1 controls (U+0080–U+009F) pass through raw.
            print(re.sub(r"[\x7f-\x9f]", lambda m: f"\\u{ord(m.group()):04x}", text))
            return 0
        if not entries:
            print("No tool calls traced. The trace lives in the process that made the calls (riskpy_status over "
                  "MCP shows the server's); set RISKPY_TRACE_FILE=/path/trace.jsonl to keep calls across processes.")
            return 0
        for e in entries:
            # Every field may hold what an agent sent (a tool name, an argument name) or whatever the
            # trace file holds: control characters are escaped, never sent to the terminal raw.
            at, via, name = (str(e.get(k) or "")[:n] for k, n in (("at", 23), ("via", 12), ("tool", 80)))
            code, param, message = (str(e.get(k) or "")[:n] for k, n in (("code", 12), ("param", 80), ("message", 200)))
            outcome = "ok" if e.get("ok") else f"{code} {param} {message}".strip()
            ms = e.get("ms")
            ms_text = f"{ms:>9.1f}" if isinstance(ms, (int, float)) and not isinstance(ms, bool) else f"{'?':>9}"
            print(f"{_printable(at)}  {_printable(via):<6} {_printable(name):<24} {ms_text} ms  {_printable(outcome)}")
        return 0
    if args.json:
        print(json.dumps(manifest(), indent=2))
        return 0
    width = max(len(t.name) for t in TOOLS.values())
    for t in TOOLS.values():
        flag = "" if t.available else f"   (needs {t.install})"
        print(f"{t.name:<{width}}  {t.description}{flag}")
    calculators = sum(t.kind == "calculator" for t in TOOLS.values())
    print(f"\n{calculators} calculators and {len(TOOLS) - calculators} introspection tools. riskpy-tools --json for the "
          "schemas; riskpy-tools call NAME '{...}' to run one; riskpy-explain CODE for an error code.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
