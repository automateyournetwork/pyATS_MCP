#!/usr/bin/env python3
"""
pyats_mcp_server.py
===================
MCP server that exposes Cisco pyATS / Genie functionality as structured tools
for use by AI agents (Claude, LangGraph, etc.) over Streamable HTTP JSON-RPC 2.0
transport, in either stateful or stateless mode (see PYATS_MCP_TRANSPORT_MODE).

Design principles
-----------------
- All blocking I/O (device connections, CLI execution) runs in a thread-pool
  executor so the asyncio event loop is never blocked.
- Every tool returns a JSON string so the calling agent always gets a
  predictable, parseable response — never a raw exception traceback.
- Every error response includes "tool", "device", "command", and a
  "suggestion" field to help an agent self-recover without human guidance.
- An in-memory operation log (_OP_LOG) lets an agent review what has already
  been tried before deciding its next step.
- Config changes are guarded by guardrails (dangerous-command detection) and
  optionally saved as rollback snapshots before being applied.
"""

from __future__ import annotations

import asyncio
import base64
import difflib
import hashlib
import inspect
import ipaddress
import json
import logging
import os
import re
import secrets
import shutil
import string
import struct
import subprocess
import sys
import textwrap
import threading
import time
import typing
import zipfile
from difflib import SequenceMatcher
from functools import partial, wraps
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import requests
import yaml
from dotenv import load_dotenv
from genie.libs.parser.utils import get_parser
from genie.utils.diff import Diff
from lxml import etree
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pyats.async_ import pcall
from pyats.topology import loader
from pydantic.json_schema import SkipJsonSchema
from unicon.eal.dialogs import Dialog

import pyats_testbed_builder as tbb
from pyats_tasks import Collection, CollectionRefused, PyatsTasks, active_read

# ---------------------------------------------------------------------------
# Logging — written to stderr so STDIO transport is not polluted
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("PyatsMCPServer")

# ---------------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------------
load_dotenv()

_HTTP_HOST = os.getenv("PYATS_MCP_HTTP_HOST", "127.0.0.1")
if _HTTP_HOST.lower() == "localhost":
    # Bind the literal loopback address even if local name resolution is misconfigured.
    _HTTP_HOST = "127.0.0.1"
_HTTP_TOKEN = os.getenv("PYATS_MCP_HTTP_TOKEN", "")
# These are the loopback binds covered by the SDK's automatic Host/Origin checks.
if not _HTTP_TOKEN and _HTTP_HOST not in ("127.0.0.1", "::1"):
    raise SystemExit(
        "Set PYATS_MCP_HTTP_TOKEN before binding to this host, or set "
        "PYATS_MCP_HTTP_HOST to 127.0.0.1 or ::1 for local access."
    )
if _HTTP_TOKEN and not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", _HTTP_TOKEN):
    raise SystemExit("PYATS_MCP_HTTP_TOKEN must be a valid bearer token without whitespace.")

TESTBED_PATH: str = os.getenv("PYATS_TESTBED_PATH", "")
# A static testbed file is the default; PYATS_MCP_DYNAMIC_ONLY=1 lets the
# server start with none and require pyats_testbed_build + pyats_testbed_activate.
_DYNAMIC_ONLY: bool = os.getenv("PYATS_MCP_DYNAMIC_ONLY", "0") == "1"
if not TESTBED_PATH or not os.path.exists(TESTBED_PATH):
    if _DYNAMIC_ONLY:
        TESTBED_PATH = ""
        logger.warning(
            "PYATS_MCP_DYNAMIC_ONLY=1 and no static testbed; build one with pyats_testbed_build"
        )
    else:
        logger.critical("PYATS_TESTBED_PATH not set or file not found: %s", TESTBED_PATH)
        sys.exit(1)

logger.info("Using testbed: %s", TESTBED_PATH or "<dynamic only>")

# Artifact storage for dynamic test runs
ARTIFACTS_DIR: Path = Path(
    os.getenv("PYATS_MCP_ARTIFACTS_DIR", str(Path.home() / ".pyats-mcp" / "artifacts"))
).resolve()
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

KEEP_ARTIFACTS: bool = os.getenv("PYATS_MCP_KEEP_ARTIFACTS", "1") == "1"

# XPresso REST API — optional; pyats_xpresso_request errors clearly if unset.
XPRESSO_URL: str = os.getenv("XPRESSO_URL", "").rstrip("/")
XPRESSO_API_TOKEN: str = os.getenv("XPRESSO_API_TOKEN", "")
XPRESSO_GROUP: str = os.getenv("XPRESSO_GROUP", "")


# Testbed re-load interval (seconds); avoids hammering disk on every call
def _parse_int_env(var: str, default: int) -> int:
    raw = os.getenv(var, str(default))
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid value for %s=%r; using default %d", var, raw, default)
        return default


_TESTBED_CACHE_TTL: int = _parse_int_env("PYATS_MCP_TESTBED_CACHE_TTL", 30)
_testbed_cache: Dict[str, Any] = {"loaded_at": 0.0, "tb": None}

# Connection caching — keep connections alive between calls (0 = disabled)
_CONN_CACHE_TTL: int = _parse_int_env("PYATS_MCP_CONN_CACHE_TTL", 0)
_conn_cache: Dict[str, Dict[str, Any]] = {}

# Connection defaults — these are used only when the testbed does NOT define a value
# Set to empty string to disable the MCP default and use only testbed-defined values
_DEFAULT_CONNECTION_TIMEOUT: Optional[int] = (
    None
    if os.getenv("PYATS_MCP_CONNECTION_TIMEOUT", "") == ""
    else _parse_int_env("PYATS_MCP_CONNECTION_TIMEOUT", 120)
)
_DEFAULT_LEARN_HOSTNAME: bool = os.getenv("PYATS_MCP_LEARN_HOSTNAME", "1") == "1"
_DEFAULT_LOG_STDOUT: bool = os.getenv("PYATS_MCP_LOG_STDOUT", "0") == "1"
_DEFAULT_MIT: Optional[bool] = (
    None if os.getenv("PYATS_MCP_MIT", "") == "" else os.getenv("PYATS_MCP_MIT", "1") == "1"
)

# In-memory operation log — survives for the lifetime of the server process
_OP_LOG: List[Dict[str, Any]] = []
_OP_LOG_MAX: int = _parse_int_env("PYATS_MCP_OP_LOG_MAX", 500)

# Pre-configure snapshots for rollback  { device_name -> running-config string }
_config_snapshots: Dict[str, str] = {}
# Devices whose snapshot is also saved on the device, for 'configure replace'.
_rollback_files: Dict[str, str] = {}

# Genie "learn" snapshots for diffing  { "device:feature:label" -> learned dict }
_learn_snapshots: Dict[str, Dict[str, Any]] = {}

# ---------------------------------------------------------------------------
# Concurrency
#
# Under the STDIO transport, tool calls from one client were the only source
# of concurrency (multi-device fan-out via asyncio.gather). Under Streamable
# HTTP — stateful or stateless — multiple clients can hit this process at
# once, so every mutation of the process-global caches above (_testbed_cache,
# _conn_cache, _config_snapshots, _learn_snapshots, _OP_LOG) must be
# serialized. Blocking device I/O (connect/disconnect/execute) must NEVER
# happen while holding this lock — only the dict reads/writes around it —
# otherwise concurrent device fan-out would be serialized server-wide,
# defeating the point of the thread pool.
# ---------------------------------------------------------------------------
collection = Collection(os.environ)
if collection.ttl and not _HTTP_TOKEN:
    raise ValueError("connection reuse requires an isolated authenticated server")
_STATE_LOCK = threading.Lock()
_INVENTORY_LOCK = threading.RLock()
_SELECTIVE = os.getenv("PYATS_MCP_TESTBED_LAZY", "0") == "1"
_CHANGE_RELOAD = os.getenv("PYATS_MCP_TESTBED_RELOAD", "ttl") == "change"

# ---------------------------------------------------------------------------
# ANSI / non-printable stripping
# ---------------------------------------------------------------------------
_ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def clean_output(text: str) -> str:
    """Strip ANSI escape codes and non-printable characters from CLI output."""
    text = _ANSI_RE.sub("", text)
    return "".join(ch for ch in text if ch in string.printable)


# ---------------------------------------------------------------------------
# Operation log
# ---------------------------------------------------------------------------


def _log_op(
    tool: str,
    device: Optional[str],
    detail: str,
    status: str,
    error: Optional[str] = None,
) -> None:
    """Append one entry to the in-memory operation log, evicting oldest if full."""
    entry: Dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tool": tool,
        "device": device,
        "detail": detail,
        "status": status,
    }
    if error:
        entry["error"] = error
    with _STATE_LOCK:
        _OP_LOG.append(entry)
        if len(_OP_LOG) > _OP_LOG_MAX:
            _OP_LOG.pop(0)


def _err(
    tool: str,
    device: Optional[str],
    command: Optional[str],
    message: str,
    suggestion: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build a rich error payload and log the failure.

    Every error includes the originating tool, device, and command so the
    calling agent has enough context to decide what to do next.
    """
    payload: Dict[str, Any] = {
        "status": "error",
        "tool": tool,
        "device": device,
        "command": command,
        "error": message,
    }
    if suggestion:
        payload["suggestion"] = suggestion
    _log_op(tool, device, command or "", "error", message)
    return payload


# ---------------------------------------------------------------------------
# Testbed helpers
# ---------------------------------------------------------------------------


# Dynamic (in-memory) testbeds built by pyats_testbed_build. When one is
# activated every tool below transparently operates on it instead of the
# static PYATS_TESTBED_PATH file.
_dynamic_testbeds = tbb.TestbedRegistry(ARTIFACTS_DIR / "dynamic_testbeds")


def _active_testbed_path() -> str:
    """Path of the active testbed for subprocess tools (materialized on demand)."""
    entry = _dynamic_testbeds.active_entry()
    if entry is not None:
        return _dynamic_testbeds.materialize(entry)
    if not TESTBED_PATH:
        raise RuntimeError("No active testbed. Build one with pyats_testbed_build and activate it.")
    return TESTBED_PATH


def _load_testbed():
    """Return the active testbed: a dynamic one if activated, else the cached static file."""
    # Inventory I/O never holds the shared log/cache mutex. Activation uses
    # the same lock, so a slow static load cannot publish over an active build.
    with _INVENTORY_LOCK:
        entry = _dynamic_testbeds.active_entry()
        if entry is not None:
            if entry.loaded is None:
                entry.loaded = loader.load(json.loads(json.dumps(entry.raw)))
            return entry.loaded
        if not TESTBED_PATH:
            raise RuntimeError("No active testbed. Build and activate an inventory first.")
        now = time.monotonic()
        if _SELECTIVE or _CHANGE_RELOAD or collection.ttl:
            try:
                candidate, identity = tbb.static_candidate(
                    Path(TESTBED_PATH), loader.load, selective=_SELECTIVE, previous=_testbed_cache
                )
            except Exception:
                raise ValueError("Invalid or changed static inventory") from None
            if candidate is not _testbed_cache["tb"]:
                _testbed_cache.update(tb=candidate, identity=identity, loaded_at=now)
        elif _testbed_cache["tb"] is None or now - _testbed_cache["loaded_at"] > _TESTBED_CACHE_TTL:
            _testbed_cache.update(tb=loader.load(TESTBED_PATH), loaded_at=now)
        return _testbed_cache["tb"]


def _descriptions(tb):
    return tb.descriptions if isinstance(tb, tbb.StaticView) else tb.devices


def _get_testbed_connection_args(device) -> Dict[str, Any]:
    """
    Extract connection arguments from the testbed device definition.

    Checks both the default connection's 'arguments' block and the device-level
    'custom.connection_args' for any user-defined connection settings such as:
      - connection_timeout
      - init_exec_commands
      - init_config_commands
      - mit
      - etc.

    These testbed-defined values take precedence over MCP defaults.
    """
    args: Dict[str, Any] = {}

    # Check device-level custom.connection_args (less common but supported)
    if hasattr(device, "custom") and isinstance(device.custom, dict):
        custom_args = device.custom.get("connection_args", {})
        if isinstance(custom_args, dict):
            args.update(custom_args)

    # Check the default connection's arguments block (most common location)
    connections = getattr(device, "connections", {})
    if connections:
        # Try to find the default connection or first available
        default_conn = connections.get("defaults", {})
        if default_conn and hasattr(default_conn, "get"):
            conn_args = default_conn.get("arguments", {})
            if isinstance(conn_args, dict):
                args.update(conn_args)

        # Also check the primary connection (cli, ssh, etc.)
        for conn_name in ("cli", "ssh", "telnet", "netconf", "rest", "a", "default"):
            conn = connections.get(conn_name)
            if conn and hasattr(conn, "__dict__"):
                conn_dict = getattr(conn, "__dict__", {})
                conn_args = conn_dict.get("arguments", {})
                if isinstance(conn_args, dict):
                    args.update(conn_args)
                break

    return args


def _get_device(device_name: str, *, testbed=None, connection_args=None):
    """
    Return a connected pyATS device object for *device_name*.

    Raises ValueError if the device is not present in the testbed.
    Respects the connection cache when PYATS_MCP_CONN_CACHE_TTL > 0.

    Connection arguments are merged in this priority order (highest wins):
      1. Testbed-defined arguments (device's connection 'arguments' block)
      2. MCP environment variable overrides (PYATS_MCP_CONNECTION_TIMEOUT, etc.)
      3. MCP built-in defaults (learn_hostname=True, log_stdout=False)

    To fully respect testbed settings, set PYATS_MCP_CONNECTION_TIMEOUT=""
    and PYATS_MCP_MIT="" in your environment to disable MCP defaults for
    those parameters.
    """
    tb = _load_testbed() if testbed is None else testbed
    device = tb.devices.get(device_name)
    if not device:
        raise ValueError(
            f"Device '{device_name}' not found in testbed. "
            "Use pyats_list_devices or pyats_search_devices to find valid names."
        )

    lease = active_read.get()
    if lease is not None:
        if lease.name != device_name or device.name != device_name:
            raise CollectionRefused("canonical_device_required")
        if lease.checkout(tb, device):
            return device
    elif collection.enabled:
        raise CollectionRefused("bounded_collection_required")

    if not device.is_connected():
        logger.info("Connecting to %s …", device_name)

        # Start with MCP defaults (only for values that are set)
        connect_args: Dict[str, Any] = {
            "learn_hostname": _DEFAULT_LEARN_HOSTNAME,
            "log_stdout": _DEFAULT_LOG_STDOUT,
        }

        # Add optional MCP defaults only if they are configured
        if _DEFAULT_CONNECTION_TIMEOUT is not None:
            connect_args["connection_timeout"] = _DEFAULT_CONNECTION_TIMEOUT
        if _DEFAULT_MIT is not None:
            connect_args["mit"] = _DEFAULT_MIT

        # Merge in testbed-defined arguments (these take precedence)
        testbed_args = (
            _get_testbed_connection_args(device) if connection_args is None else connection_args
        )
        if testbed_args:
            connect_args.update(testbed_args)
        if lease:
            # Connection setup must not inject additional CLI. Do not retry or
            # discover extra state during a scoped read.
            lease.check()
            connect_args.update(
                init_exec_commands=[],
                init_config_commands=[],
                reconnect=False,
                learn_hostname=False,
                log_stdout=False,
            )
        device.connect(**connect_args)
        logger.info("Connected to %s", device_name)

    return device


def _disconnect_device(device, force: bool = False) -> None:
    """Leased devices are finalized by the worker, even after a caller timeout."""
    if not device:
        return
    lease = active_read.get()
    if lease and lease.device is device:
        lease.failed |= force
        return
    if getattr(device, "is_connected", lambda: False)():
        try:
            logger.info("Disconnecting from %s", device.name)
            device.disconnect()
        except Exception as exc:
            logger.warning("Error disconnecting from %s: %s", device.name, exc)


# ---------------------------------------------------------------------------
# Show-command validation
# ---------------------------------------------------------------------------
_SHOW_BLOCK_CHARS: List[str] = ["|", ">", "<"]
_SHOW_BLOCK_WORDS: frozenset = frozenset(
    {"copy", "delete", "erase", "reload", "write", "configure", "conf"}
)


def validate_show_command(command: str) -> Optional[str]:
    """
    Return an error string if *command* is not a safe show command, else None.

    Blocks:
    - Commands that do not start with 'show'
    - Pipes and redirects (|, >, <)
    - Dangerous keywords (reload, erase, write, …)
    """
    cmd = (command or "").strip()
    if not re.match(r"^show(?:\s|$)", cmd, re.IGNORECASE) or re.search(
        r"[\r\n;\x00]", command or ""
    ):
        return f"'{command}' is not a show command."
    if any(ch in cmd for ch in _SHOW_BLOCK_CHARS):
        return f"'{command}' contains a disallowed pipe or redirect character."
    for token in re.findall(r"[a-zA-Z0-9_-]+", cmd.lower()):
        if token in _SHOW_BLOCK_WORDS:
            return f"'{command}' contains disallowed term '{token}'."
    return None


# ---------------------------------------------------------------------------
# Config normalization + guardrails
# ---------------------------------------------------------------------------
_WRAPPER_LINES: frozenset = frozenset(
    {"configure terminal", "conf t", "config t", "configure t", "end"}
)


def _normalize_config_lines(config_commands: Union[str, List[Any], None]) -> List[str]:
    """
    Normalise a config payload into a clean list of CLI lines.

    Accepts a list of strings or a multiline string.  Strips wrapper commands
    (``configure terminal``, ``end``) that device.configure() adds itself, and
    splits semicolon-joined commands.  Indentation is preserved for submode
    commands.  ``exit`` is kept intentionally — it is needed to leave interface
    context blocks.
    """
    if config_commands is None:
        return []

    if isinstance(config_commands, list):
        raw_lines: List[str] = [str(x) for x in config_commands]
    else:
        raw_lines = textwrap.dedent(str(config_commands)).strip("\n").splitlines()

    out: List[str] = []
    for line in raw_lines:
        stripped = line.rstrip("\r\n")
        if not stripped.strip():
            continue
        # Expand semicolon-separated commands onto separate lines
        if ";" in stripped:
            for part in (p.strip() for p in stripped.split(";") if p.strip()):
                if part.lower() not in _WRAPPER_LINES:
                    out.append(part)
        elif stripped.strip().lower() not in _WRAPPER_LINES:
            out.append(stripped)

    return out


def _config_guardrails(config_lines: List[str]) -> Optional[str]:
    """
    Return an error string if any line contains a known-dangerous command.

    Catches: write erase, erase, reload, delete, format.
    """
    joined = "\n".join(config_lines).lower()
    dangerous = [
        (r"\bwrite\s+erase\b", "write erase"),
        (r"^\s*erase\b", "erase"),
        (r"\breload\b", "reload"),
        (r"\bdelete\b", "delete"),
        (r"\bformat\b", "format"),
    ]
    for pattern, label in dangerous:
        if re.search(pattern, joined, flags=re.MULTILINE):
            return f"Dangerous command detected: '{label}'. Operation aborted."
    return None


# ---------------------------------------------------------------------------
# Core blocking executors  (run in thread-pool via run_in_executor)
# ---------------------------------------------------------------------------


def _read_cli(device, command, **kwargs):
    lease = active_read.get()
    if lease:
        lease.charge()
    try:
        value = device.execute(command, **kwargs)
    except Exception:
        if lease:
            lease.failed = True
        raise
    if lease:
        lease.check()
    return value


def _enable(device):
    lease = active_read.get()
    if lease:
        lease.charge(init=True)
    device.enable()


def _parse_capture(device, command, raw, *, allow_extra=True):
    lease = active_read.get()
    if not lease and allow_extra:
        return device.parse(command, output=raw)
    # Bound parser callbacks to the same worker. Avoid temporarily replacing a
    # pyATS connection's service in another device's process or task.
    original = device.execute

    def guarded(cmd, *args, **kwargs):
        if lease:
            lease.check()
        if cmd == command:
            return raw
        if not allow_extra or not lease or not isinstance(cmd, str) or validate_show_command(cmd):
            raise CollectionRefused("parser_read_refused")
        lease.charge()
        try:
            return original(cmd, *args, **kwargs)
        except Exception:
            lease.failed = True
            raise

    from contextlib import ExitStack

    with ExitStack() as stack:
        for owner in (device, getattr(device, "cli", None)):
            if owner is None or not callable(getattr(owner, "execute", None)):
                continue
            previous = owner.execute
            setattr(owner, "execute", guarded)
            stack.callback(setattr, owner, "execute", previous)
            if owner.execute is not guarded:
                raise CollectionRefused("parser_guard_unavailable")
        return device.parse(command, output=raw)


def _read_once(device, command: str, *, parse=True) -> Dict[str, Any]:
    """Capture exactly once. Genie may issue a new read for falsey output."""
    raw = _read_cli(device, command)
    if not isinstance(raw, str) or not raw.strip():
        reason = "EmptyOutput" if not raw else "NonTextOutput"
    elif parse:
        try:
            return {"parsed": True, "output": _parse_capture(device, command, raw)}
        except Exception as exc:
            # Genie exception messages can contain full device responses.
            reason = type(exc).__name__[:80]
    else:
        reason = "ParserUnavailable"
    return {
        "parsed": False,
        "parse_error": reason,
        "output": clean_output(raw) if isinstance(raw, str) else raw,
    }


def _execute_show_command(device_name: str, command: str) -> Dict[str, Any]:
    """One connection attempt and one capture. Never reissue on parse failure."""
    device = None
    try:
        device = _get_device(device_name)
        return {
            "status": "completed",
            "device": device_name,
            "command": command,
            **_read_once(device, command),
        }
    except Exception as exc:
        return {
            "status": "error",
            "device": device_name,
            "command": command,
            "error": type(exc).__name__,
            "outcome_unknown": device is not None,
        }
    finally:
        _disconnect_device(device)


def _execute_show_raw(device_name: str, command: str) -> Dict[str, Any]:
    """
    Thin wrapper around _execute_show_command used by multi-device fan-out.

    Skips show-command validation so it can also be called by health checks
    using non-standard commands (ping, etc.).
    """
    return _execute_show_command(device_name, command)


def _execute_config(
    device_name: str, config_commands: Union[str, List[Any], None]
) -> Dict[str, Any]:
    """
    Apply *config_commands* to *device_name* via device.configure().

    device.configure() handles entering/exiting config mode; callers must NOT
    include 'configure terminal' or 'end' in the payload.
    """
    device = None
    try:
        device = _get_device(device_name)
        lines = _normalize_config_lines(config_commands)
        if not lines:
            return {
                "status": "error",
                "device": device_name,
                "error": "No configuration lines after normalisation.",
            }
        guard = _config_guardrails(lines)
        if guard:
            return {"status": "error", "device": device_name, "error": guard}

        logger.info("Configuring %s: %s", device_name, lines)
        out = device.configure(lines)  # pass list — unicon handles submode correctly
        return {
            "status": "success",
            "device": device_name,
            "message": "Configuration applied successfully.",
            "commands_applied": lines,
            "output": clean_output(out) if isinstance(out, str) else out,
        }
    except Exception as exc:
        logger.error("_execute_config failed on %s: %s", device_name, exc, exc_info=True)
        return {"status": "error", "device": device_name, "error": str(exc)}
    finally:
        _disconnect_device(device)


def _execute_get_running_config_str(device_name: str) -> str:
    """
    Return the full running-config as a plain string.

    Used internally for diff generation and rollback snapshots.
    Raises on connection failure so callers can handle it explicitly.
    """
    device = None
    try:
        device = _get_device(device_name)
        _enable(device)
        return clean_output(_read_cli(device, "show running-config"))
    finally:
        _disconnect_device(device)


_ROLLBACK_FILE = "flash:pyats-mcp-rollback.cfg"
_REPLACE_OS = {"ios", "iosxe"}


def _config_lines(config: str) -> List[str]:
    """Return config lines without comments, blanks and 'show running-config' headers."""
    header = re.compile(r"^(!|Building configuration|Current configuration|ntp clock-period)")
    return [s for s in map(str.rstrip, config.splitlines()) if s and not header.match(s.strip())]


def _config_changes(before: str, after: str) -> List[str]:
    """Return the changed lines between two running-configs, marked '+' or '-'."""
    diff = difflib.unified_diff(_config_lines(before), _config_lines(after), lineterm="", n=0)
    return [line for line in list(diff)[2:] if line[0] in "+-"]


def _execute_save_rollback_point(device_name: str) -> Optional[str]:
    """
    Copy the running-config to a file on an IOS or IOS XE device.

    Returns the file name, or None on other platforms. Raises if the copy fails.
    """
    device = None
    try:
        device = _get_device(device_name)
        if device.os not in _REPLACE_OS:
            return None
        _enable(device)
        answer = Dialog(
            [
                [r"Destination filename.*\?\s*$", "sendline()", None, True, False],
                [r"[Oo]ver\s?write.*\[confirm\]\s*$", "sendline()", None, True, False],
            ]
        )
        output = device.execute(f"copy running-config {_ROLLBACK_FILE}", reply=answer, timeout=120)
        if not re.search(r"\d+ bytes copied", output):
            raise RuntimeError(f"Unexpected copy result: {clean_output(output)[-200:]}")
        return _ROLLBACK_FILE
    finally:
        _disconnect_device(device)


def _execute_replace_config(device_name: str, filename: str, snapshot: str) -> Dict[str, Any]:
    """Restore *filename* with 'configure replace' and compare the result with *snapshot*."""
    device = None
    try:
        device = _get_device(device_name)
        _enable(device)
        output = clean_output(device.execute(f"configure replace {filename} force", timeout=300))
        remaining = _config_changes(snapshot, clean_output(device.execute("show running-config")))
        result = {"device": device_name, "method": "configure replace", "output": output}
        if remaining:
            return {
                **result,
                "status": "error",
                "error": "The rollback ran, but the running-config still differs.",
                "remaining_diff": remaining,
            }
        try:
            device.execute(f"delete /force {filename}")
        except Exception as exc:
            result["warning"] = f"Could not delete {filename}: {exc}"
        return {**result, "status": "success", "verified": True}
    except Exception as exc:
        logger.error("_execute_replace_config failed on %s: %s", device_name, exc, exc_info=True)
        return {"status": "error", "device": device_name, "error": str(exc)}
    finally:
        _disconnect_device(device)


def _execute_health(device_name: str) -> Dict[str, Any]:
    """
    Collect a structured health snapshot from *device_name*.

    Gathers version, interfaces, CPU, memory, BGP summary, and OSPF neighbors.
    Each section is attempted independently; missing keys mean the feature is
    not running or no parser exists for that OS.
    """
    device = None
    try:
        device = _get_device(device_name)
        snap: Dict[str, Any] = {"status": "completed", "device": device_name}

        def _collect(cmds: List[str], key: str) -> None:
            """Try each command in *cmds*; store parsed or raw result under *key*."""
            for cmd in cmds:
                try:
                    result = _read_once(device, cmd)
                except Exception:
                    continue
                snap[key if result["parsed"] else f"{key}_raw"] = result["output"]
                return

        _collect(["show version", "show platform"], "version")
        _collect(["show interfaces summary", "show ip interface brief"], "interfaces")
        _collect(["show processes cpu"], "cpu")
        _collect(["show processes memory"], "memory")
        # Routing protocols are best-effort — not all devices run them
        _collect(["show ip bgp summary"], "bgp_summary")
        _collect(["show ip ospf neighbor"], "ospf_neighbors")

        return snap
    except Exception as exc:
        return {"status": "error", "device": device_name, "error": str(exc)}
    finally:
        _disconnect_device(device)


def _to_jsonable(obj: Any) -> Any:
    """
    Recursively strip *obj* down to something json.dumps can serialize.

    Genie Ops objects (and their vars()/__dict__ fallbacks) can hold live
    references alongside the plain data — e.g. a 'device' key pointing at
    the actual Device instance, or a bound method used as a callback. Those
    aren't useful to the caller anyway, so rather than trust every attribute
    to be JSON-safe, walk the structure and replace anything that isn't a
    plain value/dict/list with a short string representation.
    """
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if callable(obj):
        return f"<unserializable {type(obj).__name__}: {getattr(obj, '__name__', str(obj))}>"
    return str(obj)


def _execute_learn_feature(device_name: str, feature: str) -> Dict[str, Any]:
    """
    Run Genie's device.learn(feature) and return the learned Ops data.

    Unlike pyats_run_show_command's per-command parsing, device.learn()
    gathers and normalizes everything Genie knows about one feature (e.g.
    'interface', 'ospf', 'bgp') across whatever show commands that feature's
    Ops model needs, vendor-neutrally.
    """
    device = None
    try:
        device = _get_device(device_name)
        ops = device.learn(feature)
        learned = getattr(ops, "info", None)
        if learned is None:
            learned = {k: v for k, v in vars(ops).items() if not k.startswith("_")}
        learned = _to_jsonable(learned)
        return {
            "status": "completed",
            "device": device_name,
            "feature": feature,
            "learned": learned,
        }
    except Exception as exc:
        return {"status": "error", "device": device_name, "feature": feature, "error": str(exc)}
    finally:
        _disconnect_device(device)


def _execute_get_neighbors(device_name: str) -> Dict[str, Any]:
    """
    Return a clean adjacency list from CDP or LLDP neighbor tables.

    Tries CDP first (Cisco-native), falls back to LLDP (vendor-neutral).
    Flattens the Genie-parsed structure into a simple list of dicts so the
    agent does not need to know Genie's internal schema.
    """
    device = None
    try:
        device = _get_device(device_name)
        cmds = [
            ("show cdp neighbors detail", "cdp"),
            ("show lldp neighbors detail", "lldp"),
            ("show cdp neighbors", "cdp"),
            ("show lldp neighbors", "lldp"),
        ]
        for cmd, proto in cmds:
            try:
                result = _read_once(device, cmd)
            except Exception:
                continue
            if not result["parsed"]:
                return {
                    "status": "completed",
                    "device": device_name,
                    "protocol": proto,
                    "neighbors": [],
                    "raw_output": result["output"],
                    "parsed": False,
                    "parse_error": result["parse_error"],
                }
            try:
                parsed = result["output"]
                neighbors = [
                    {
                        "neighbor": e.get("device_id") or e.get("system_name") or str(idx),
                        "local_interface": e.get("local_interface") or e.get("port_id", ""),
                        "remote_interface": e.get("port_id") or e.get("remote_port_id", ""),
                        "platform": e.get("platform", ""),
                        "ip": (
                            e.get("management_addresses") or e.get("interface_addresses") or {}
                        ).get("ipv4", ""),
                        "protocol": proto,
                    }
                    for idx, e in parsed.get("index", {}).items()
                ]
                return {
                    "status": "completed",
                    "device": device_name,
                    "protocol": proto,
                    "neighbors": neighbors,
                    "raw_parsed": parsed,
                }
            except (AttributeError, TypeError):
                continue

        return {
            "status": "error",
            "device": device_name,
            "error": "Neither CDP nor LLDP commands succeeded on this device.",
        }
    except Exception as exc:
        return {"status": "error", "device": device_name, "error": str(exc)}
    finally:
        _disconnect_device(device)


def _execute_find_interface_by_ip(device_name: str, ip_address: str) -> Dict[str, Any]:
    """
    Search *device_name* for an interface whose address contains *ip_address*.

    Supports partial IP strings (e.g. '10.0.0' matches '10.0.0.1/24').
    Tries structured parsing first, falls back to raw text search.
    """
    device = None
    try:
        device = _get_device(device_name)
        matches: List[Dict[str, Any]] = []

        for cmd in ("show ip interface brief", "show interfaces"):
            try:
                result = _read_once(device, cmd)
                if not result["parsed"]:
                    for line in result["output"].splitlines():
                        if ip_address in line:
                            matches.append({"device": device_name, "line": line.strip()})
                    if matches:
                        break
                    continue
                parsed = result["output"]
                for intf, data in parsed.get("interface", {}).items():
                    addr = data.get("ip_address") or data.get("ipv4", {})
                    if isinstance(addr, dict):
                        for a in addr:
                            if ip_address in a:
                                matches.append(
                                    {"device": device_name, "interface": intf, "address": a}
                                )
                    elif isinstance(addr, str) and ip_address in addr:
                        matches.append({"device": device_name, "interface": intf, "address": addr})
                if matches:
                    break
            except Exception:
                continue

        return {
            "status": "completed",
            "device": device_name,
            "ip_searched": ip_address,
            "matches": matches,
        }
    except Exception as exc:
        return {"status": "error", "device": device_name, "error": str(exc)}
    finally:
        _disconnect_device(device)


# ---------------------------------------------------------------------------
# Async wrappers — offload blocking executors to the thread pool
# ---------------------------------------------------------------------------


async def _run_in_executor(fn, *args) -> Any:
    """Convenience wrapper: run *fn(*args)* in the default thread-pool executor."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, partial(fn, *args))


async def _reads(fn, names, *args, minimum=1):
    if not collection.enabled:
        return list(await asyncio.gather(*(_run_in_executor(fn, n, *args) for n in names)))
    return await collection.batch(fn, names, *args, minimum=minimum)


def _refusal(tool, exc):
    result = collection.annotate({"status": "error", "error": str(exc)})
    _log_op(tool, None, json.dumps(result.get("budget", {})), "error", str(exc))
    return result


async def _read(fn, name, *args, minimum=1):
    if not collection.enabled:
        return await _run_in_executor(fn, name, *args)
    try:
        values = await _reads(fn, [name], *args, minimum=minimum)
        return collection.annotate(values[0])
    except CollectionRefused as exc:
        return _refusal(fn.__name__, exc)


async def run_show_command_async(device_name: str, command: str) -> Dict[str, Any]:
    """Validate and execute a show command asynchronously."""
    err = validate_show_command(command)
    if err:
        return {"status": "error", "device": device_name, "command": command, "error": err}
    return await _read(_execute_show_command, device_name, command)


async def apply_device_configuration_async(
    device_name: str, config_commands: Union[str, List[Any], None]
) -> Dict[str, Any]:
    """Apply *config_commands* to *device_name* asynchronously."""
    return await _run_in_executor(_execute_config, device_name, config_commands)


async def _apply_config_with_diff(
    device_name: str,
    config_commands: Union[str, List[Any], None],
    save_snapshot: bool = True,
) -> Dict[str, Any]:
    """
    Apply *config_commands* and return a unified diff of the running-config.

    Steps:
    1. Capture running-config BEFORE change (optionally save as rollback snapshot).
    2. Apply the config.
    3. Capture running-config AFTER change.
    4. Return unified diff alongside the normal apply result.
    """
    try:
        before = await _run_in_executor(_execute_get_running_config_str, device_name)
    except Exception as exc:
        return _err(
            "pyats_configure_with_diff",
            device_name,
            None,
            f"Failed to capture pre-config snapshot: {exc}",
            "Check connectivity with pyats_device_health first.",
        )

    if save_snapshot:
        try:
            filename = await _run_in_executor(_execute_save_rollback_point, device_name)
        except Exception as exc:
            return _err(
                "pyats_configure_with_diff",
                device_name,
                None,
                f"Could not save a rollback point, so nothing was changed: {exc}",
                "Check free space on flash:, or pass save_rollback_snapshot=false "
                "to go ahead without a rollback point.",
            )
        with _STATE_LOCK:
            _config_snapshots[device_name] = before
            _rollback_files.pop(device_name, None)
            if filename:
                _rollback_files[device_name] = filename

    result = await apply_device_configuration_async(device_name, config_commands)
    if result.get("status") == "error":
        return result

    try:
        after = await _run_in_executor(_execute_get_running_config_str, device_name)
    except Exception as exc:
        result["diff_warning"] = f"Config applied but post-snapshot failed: {exc}"
        return result

    diff_lines = list(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"{device_name}:before",
            tofile=f"{device_name}:after",
        )
    )
    result["diff"] = (
        "".join(diff_lines) if diff_lines else "(no diff — lines may already be present)"
    )
    result["snapshot_saved"] = save_snapshot
    return result


# ---------------------------------------------------------------------------
# Dynamic test execution (pyATS AEtest)
# ---------------------------------------------------------------------------
_BANNED_IMPORTS: frozenset = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "pathlib",
        "pickle",
        "yaml",
        "requests",
        "urllib",
        "http",
        "ssl",
    }
)
_BANNED_PATTERNS: List[str] = [
    r"\b__import__\b",
    r"\beval\s*\(",
    r"\bexec\s*\(",
    r"\bcompile\s*\(",
    r"\bopen\s*\(",
    r"\bjson\.loads\s*\(",
]
_IMPORT_RE = re.compile(r"^\s*(import|from)\s+([a-zA-Z0-9_.]+)", re.MULTILINE)


def reject_unsafe_script(script: str) -> Optional[str]:
    """
    Return an error string if *script* contains unsafe imports or calls.

    Also enforces that the script defines TEST_DATA as a dict literal so all
    device data is embedded rather than fetched at runtime.
    """
    for match in _IMPORT_RE.finditer(script or ""):
        root = (match.group(2) or "").split(".")[0].lower()
        if root in _BANNED_IMPORTS:
            return f"Unsafe import blocked: '{root}'"
    for pattern in _BANNED_PATTERNS:
        if re.search(pattern, script or "", flags=re.IGNORECASE):
            return f"Unsafe pattern blocked: {pattern}"
    if "TEST_DATA" not in (script or ""):
        return "Script must define TEST_DATA as a Python dict literal (no json.loads)."
    return None


def _extract_overall_result(stdout: str) -> Optional[str]:
    """Parse the 'Result : PASSED/FAILED' line from pyATS job stdout."""
    match = re.search(r"Result\s+:\s+([A-Z]+)", stdout or "")
    return match.group(1) if match else None


_ARCHIVE_LINE_RE = re.compile(r"Archive\s*:\s*(\S+\.zip)")


def _extract_job_report(stdout: str) -> Dict[str, Any]:
    """
    Read the structured results.json out of the job's own archive zip.

    There is no working `--json-job <path>` flag in this pyATS version —
    it is silently accepted by the CLI's argument parser but never
    produces a report file (verified). pyATS does, however, always
    archive the run to a .zip under ~/.pyats/archive/ by default, and
    that archive contains a real results.json — this reads that instead.
    """
    match = _ARCHIVE_LINE_RE.search(stdout or "")
    if not match:
        return {"report": None, "archive_path": None}
    archive_path = match.group(1)
    try:
        with zipfile.ZipFile(archive_path) as zf:
            report = json.loads(zf.read("results.json"))
        return {"report": report, "archive_path": archive_path}
    except Exception as exc:
        logger.warning("Could not read results.json from archive %s: %s", archive_path, exc)
        return {"report": None, "archive_path": archive_path}


def _run_test_script(script_content: str, timeout_s: int = 300) -> Dict[str, Any]:
    """
    Write *script_content* to a temp directory, run it as a pyATS job, and
    return the structured result including stdout, stderr, and the JSON report.
    """
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = ARTIFACTS_DIR / f"run_{ts}_{os.getpid()}"
    run_dir.mkdir(parents=True, exist_ok=True)

    script_path = run_dir / "testscript.py"
    job_path = run_dir / "job.py"

    try:
        script_path.write_text(script_content, encoding="utf-8")
        job_path.write_text(
            f"from pyats.easypy import run\n"
            f"def main(runtime):\n"
            f"    run(testscript=r'{script_path}', runtime=runtime)\n",
            encoding="utf-8",
        )

        cmd = [shutil.which("pyats") or "pyats", "run", "job", str(job_path)]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env={**os.environ, "PYATS_TESTBED_PATH": _active_testbed_path()},
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "error",
                "error": f"pyATS job timed out after {timeout_s}s",
                "artifacts_dir": str(run_dir),
            }

        report_info = _extract_job_report(proc.stdout)

        payload = {
            "status": "completed",
            "returncode": proc.returncode,
            "overall_result": _extract_overall_result(proc.stdout),
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "report": report_info["report"],
            "artifacts_dir": str(run_dir),
            "paths": {
                "script": str(script_path),
                "job": str(job_path),
                "archive": report_info["archive_path"],
            },
        }
        if not KEEP_ARTIFACTS:
            shutil.rmtree(run_dir, ignore_errors=True)
        return payload
    except Exception as exc:
        logger.error("_run_test_script failed: %s", exc, exc_info=True)
        return {"status": "error", "error": str(exc), "artifacts_dir": str(run_dir)}


# ---------------------------------------------------------------------------
# MCP server instance
# ---------------------------------------------------------------------------
class _SharedTokenVerifier:
    async def verify_token(self, token: str) -> AccessToken | None:
        if token.isascii() and secrets.compare_digest(token, _HTTP_TOKEN):
            return AccessToken(token=token, client_id="pyats-mcp-shared", scopes=[])
        return None


task_runtime = PyatsTasks(
    Path(os.getenv("PYATS_MCP_TASK_DB", str(ARTIFACTS_DIR / "tasks.sqlite3"))),
    device_names=lambda: list(_load_testbed().devices),
    collection=collection,
    workers=_parse_int_env("PYATS_MCP_TASK_WORKERS", 4),
    max_tasks=_parse_int_env("PYATS_MCP_TASK_MAX", 1000),
    retention=_parse_int_env("PYATS_MCP_TASK_RETENTION", 86400),
)
mcp = MCPServer(
    "pyATS Network Automation Server",
    extensions=[task_runtime],
    lifespan=task_runtime.lifespan,
    # The SDK requires an issuer URL. A pre-shared token has no OAuth endpoints
    # to advertise, so leave resource metadata disabled.
    auth=(
        AuthSettings(issuer_url="http://localhost", resource_server_url=None)
        if _HTTP_TOKEN
        else None
    ),
    token_verifier=_SharedTokenVerifier() if _HTTP_TOKEN else None,
)


# Set at launch, never selected by a tool argument. Unsupported execution
# paths (including forking pcall, writes and arbitrary jobs) cannot skip a cap.
_READ_TOOLS = frozenset(
    {
        "pyats_run_show_command",
        "pyats_run_show_command_multi",
        "pyats_show_running_config",
        "pyats_device_health",
        "pyats_get_neighbors",
        "pyats_ping_from_network_device",
        "pyats_find_interface_by_ip",
        "pyats_show_logging",
        "pyats_disconnect_all",
        "pyats_list_devices",
        "pyats_search_devices",
        "pyats_get_operation_log",
        "pyats_testbed_list",
        "pyats_testbed_get",
        "pyats_testbed_sources",
        "pyats_diff_learned_snapshots",
        "pyats_search_parsers",
        "pyats_diagnostic_bundle",
    }
)
_RESULT_MODE = os.environ.get("PYATS_MCP_RESULT_MODE", "legacy")


def present(fn, name, mode=_RESULT_MODE):
    """Wrap at the MCP boundary only, after an embedding host's own guards."""
    if mode not in ("legacy", "compact", "structured"):
        raise ValueError("invalid PYATS_MCP_RESULT_MODE")
    sig = inspect.signature(fn)
    hints = typing.get_type_hints(fn, include_extras=True)

    # Advertise optional strings by omission for Gemini-compatible tool schemas.
    # Keep accepting explicit null at runtime for existing MCP clients.
    for param in sig.parameters.values():
        if param.default is None and hints.get(param.name) == Optional[str]:
            hints[param.name] = Union[str, SkipJsonSchema[None]]

    if name == "pyats_rest_request" and "payload" in hints:
        # Gemini requires typed array items. Advertise arbitrary arrays as JSON
        # strings, but keep accepting decoded arrays from existing clients.
        hints["payload"] = Union[
            str, Dict[str, Any], SkipJsonSchema[List[Any]], SkipJsonSchema[None]
        ]

    @wraps(fn)
    async def wire(*args, **kwargs):
        if collection.enabled and name not in _READ_TOOLS:
            raw = json.dumps(
                _refusal(name, CollectionRefused("requires_separate_authorized_runtime"))
            )
        else:
            raw = await fn(*args, **kwargs)
        if collection.budget:
            counted = json.loads(raw)
            if isinstance(counted, dict) and counted.get("budget"):
                for item in [
                    counted,
                    *counted.get("results", []),
                    *counted.get("device_results", []),
                ]:
                    if isinstance(item, dict) and item.get("error") in (
                        "budget_exhausted",
                        "budget_unavailable",
                    ):
                        _log_op(name, None, json.dumps(counted["budget"]), "error", item["error"])
                        break
        if mode == "legacy":
            return raw
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("expected tool result object")
        text = json.dumps(value, separators=(",", ":"), allow_nan=False)
        if mode == "compact":
            return text
        return CallToolResult(
            content=[TextContent(type="text", text=text)],
            structured_content=value,
            is_error=value.get("status") == "error",
        )

    wire.__signature__ = sig.replace(
        parameters=[
            p.replace(annotation=hints.get(p.name, p.annotation)) for p in sig.parameters.values()
        ],
        return_annotation=(
            typing.Annotated[CallToolResult, dict[str, Any]] if mode == "structured" else str
        ),
    )
    return wire


def _tool(**options):
    def register(fn):
        mcp.add_tool(present(fn, fn.__name__), **options)
        return fn

    return register


if collection.ttl:

    @_tool()
    async def pyats_disconnect_all() -> str:
        """Release this isolated request's cached reads. Check unconfirmed before exit."""
        return json.dumps(await collection.release(), indent=2)


# ===========================================================================
# DEVICE DISCOVERY TOOLS
# ===========================================================================


@_tool()
async def pyats_list_devices() -> str:
    """
    List every device in the testbed with its OS, type, platform, and connections.

    WHEN TO USE:
      Call this first when you do not know what devices are available.
      It gives you the exact names needed by all other tools.

    Returns:
        {
          "status": "completed",
          "devices": {
            "router-1": {"os": "iosxe", "type": "router", "platform": "...", "connections": [...]},
            ...
          }
        }
    """
    try:
        tb = await asyncio.to_thread(_load_testbed)
        devices = {
            name: {
                "os": getattr(dev, "os", None),
                "type": getattr(dev, "type", None),
                "platform": getattr(dev, "platform", None),
                "connections": list(getattr(dev, "connections", {}).keys()),
            }
            for name, dev in _descriptions(tb).items()
        }
        _log_op("pyats_list_devices", None, "list", "completed")
        return json.dumps({"status": "completed", "devices": devices}, indent=2)
    except Exception as exc:
        logger.error("pyats_list_devices failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_list_devices", None, None, str(exc)), indent=2)


@_tool()
async def pyats_search_devices(query: str, min_score: float = 0.4) -> str:
    """
    Find devices using a partial or approximate name — no exact match required.

    WHEN TO USE:
      Use instead of pyats_list_devices when you only know part of a device
      name (e.g. "core", "rtr-1", "border leaf").

    HOW SCORING WORKS:
      1. Exact substring match → score 1.0
      2. Token overlap (split on -_./space) → partial score
      3. Fuzzy SequenceMatcher ratio → catches typos / abbreviations
      The highest of the three scores is used.

    Args:
        query:     Partial or approximate device name.
        min_score: Minimum score threshold (0.0–1.0). Default 0.4.
                   Lower = more permissive; raise to 0.7+ for stricter matching.

    Returns:
        { "status": "completed", "query": "...", "matches": [ {name, score, os, ...}, ... ] }
        Results are sorted by score descending (best match first).
    """
    try:
        tb = await asyncio.to_thread(_load_testbed)
        q = (query or "").strip().lower()
        if not q:
            return json.dumps(
                _err("pyats_search_devices", None, None, "query must not be empty."), indent=2
            )

        q_tokens = set(re.split(r"[\s\-_./]+", q))
        results = []

        for name, dev in _descriptions(tb).items():
            name_lower = name.lower()
            if q in name_lower:
                score = 1.0
            else:
                name_tokens = set(re.split(r"[\s\-_./]+", name_lower))
                token_score = len(q_tokens & name_tokens) / max(len(q_tokens), 1)
                fuzzy_score = SequenceMatcher(None, q, name_lower).ratio()
                score = max(token_score, fuzzy_score)

            if score >= min_score:
                results.append(
                    {
                        "name": name,
                        "score": round(score, 3),
                        "os": getattr(dev, "os", None),
                        "type": getattr(dev, "type", None),
                        "platform": getattr(dev, "platform", None),
                        "connections": list(getattr(dev, "connections", {}).keys()),
                    }
                )

        results.sort(key=lambda x: x["score"], reverse=True)
        _log_op("pyats_search_devices", None, query, "completed")
        return json.dumps({"status": "completed", "query": query, "matches": results}, indent=2)
    except Exception as exc:
        logger.error("pyats_search_devices failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_search_devices", None, query, str(exc)), indent=2)


# ===========================================================================
# SHOW / READ TOOLS
# ===========================================================================


@_tool()
async def pyats_run_show_command(
    device_name: str,
    command: str,
    timeout: int = 60,
    retries: int = 1,
) -> str:
    """
    Execute a show command on one device and return parsed or raw output.

    WHEN TO USE:
      Use for any 'show' command not covered by a dedicated tool.
      For 'show running-config' use pyats_show_running_config.
      For 'show logging' use pyats_show_logging.

    RETRY BEHAVIOUR:
      A connection failure before dispatch may be retried. On failure the
      tool waits 2 seconds before retrying.  As soon as one attempt succeeds
      it returns immediately.  The final response includes "attempts_made"
      when all attempts were exhausted. Unknown outcomes are never retried.

    Args:
        device_name: Exact device name (use pyats_search_devices if unsure).
        command:     Must start with 'show'. No pipes, redirects, or
                     dangerous keywords (reload, delete, etc.).
        timeout:     Seconds to wait per attempt (default 60).
        retries:     Total attempts on failure/timeout (default 1 = no retry).

    Returns:
        { "status": "completed", "device": "...", "command": "...",
          "output": <dict if parsed, string if raw>, "parsed": true|false }
    """
    retries = max(retries, 1)
    last: Dict[str, Any] = {}

    for attempt in range(1, retries + 1):
        try:
            last = await asyncio.wait_for(
                run_show_command_async(device_name, command), timeout=timeout
            )
            if last.get("status") != "error":
                if attempt > 1:
                    last["attempt"] = attempt
                _log_op("pyats_run_show_command", device_name, command, "completed")
                return json.dumps(last, indent=2)
            if last.get("outcome_unknown") or collection.enabled:
                break
            logger.warning(
                "Attempt %d/%d failed for '%s' on %s: %s",
                attempt,
                retries,
                command,
                device_name,
                last.get("error"),
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Attempt %d/%d timed out (%ds) for '%s' on %s",
                attempt,
                retries,
                timeout,
                command,
                device_name,
            )
            last = {
                "status": "error",
                "error": f"Timed out after {timeout}s.",
                "outcome_unknown": True,
                "cleanup": "unconfirmed",
            }
            break
        except Exception as exc:
            logger.error("Attempt %d/%d error: %s", attempt, retries, exc, exc_info=True)
            last = {"status": "error", "error": type(exc).__name__, "outcome_unknown": True}
            break

        if attempt < retries:
            await asyncio.sleep(2)

    last["attempts_made"] = attempt
    _log_op("pyats_run_show_command", device_name, command, "error", last.get("error"))
    return json.dumps(collection.annotate(last), indent=2)


@_tool()
async def pyats_run_show_command_multi(device_names: List[str], command: str) -> str:
    """
    Run ONE show command across MULTIPLE devices in parallel.

    WHEN TO USE:
      Use instead of looping over pyats_run_show_command.  One call replaces N
      calls and runs all devices concurrently, saving significant time on large
      fleets.  A failure on one device does NOT stop the others.

    AGENT WORKFLOW:
      1. pyats_list_devices  →  collect names
      2. Filter to relevant subset
      3. pyats_run_show_command_multi  →  collect all results in one call

    Args:
        device_names: List of exact device names.
        command:      Show command to run on every device (same rules as
                      pyats_run_show_command — must start with 'show').

    Returns:
        {
          "status": "completed",
          "command": "show ip bgp summary",
          "summary": {"total": 3, "success": 2, "failed": 1},
          "results": [ {per-device result}, ... ]
        }
    """
    if not device_names:
        return json.dumps(
            _err(
                "pyats_run_show_command_multi",
                None,
                command,
                "device_names is empty.",
                "Call pyats_list_devices to get valid names.",
            ),
            indent=2,
        )
    err = validate_show_command(command)
    if err:
        return json.dumps(_err("pyats_run_show_command_multi", None, command, err), indent=2)

    try:
        results = await _reads(_execute_show_raw, device_names, command)
        success = sum(1 for r in results if r.get("status") == "completed")
        for r in results:
            _log_op(
                "pyats_run_show_command_multi",
                r.get("device"),
                command,
                r.get("status", "error"),
                r.get("error"),
            )
        return json.dumps(
            collection.annotate(
                {
                    "status": "completed",
                    "command": command,
                    "summary": {
                        "total": len(results),
                        "success": success,
                        "failed": len(results) - success,
                    },
                    "results": results,
                }
            ),
            indent=2,
        )
    except CollectionRefused as exc:
        return json.dumps(_refusal("pyats_run_show_command_multi", exc), indent=2)
    except Exception as exc:
        logger.error("pyats_run_show_command_multi failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_run_show_command_multi", None, command, str(exc)), indent=2)


def _pcall_show_command(device_names: List[str], command: str) -> List[Dict[str, Any]]:
    """
    Run _execute_show_raw once per device, each in its own forked OS process
    via pyats.async_.pcall — a process-isolated alternative to the thread
    pool used by pyats_run_show_command_multi.

    Each child process is a fork() of this one, so it starts with its own
    private copy of _testbed_cache / _conn_cache / _STATE_LOCK (fork gives
    every child independent memory — nothing it does propagates back to the
    parent). It always connects and disconnects fresh; it never reuses a
    connection from the parent's _conn_cache. Prefer this over the
    thread-pool version for very large device counts where true OS-level
    isolation (one process crashing can't affect another) matters more than
    the extra fork overhead.
    """
    results = pcall(_execute_show_raw, iargs=[(name, command) for name in device_names])
    return list(results)


@_tool()
async def pyats_pcall_show_command(device_names: List[str], command: str) -> str:
    """
    Run ONE show command across MULTIPLE devices, each in its own OS process
    (pyats.async_.pcall) rather than a shared thread pool.

    WHEN TO USE:
      Prefer pyats_run_show_command_multi for everyday fan-out — it has far
      less overhead. Reach for this tool instead when you specifically want
      process-level isolation across a large device count (e.g. a parser
      crash or a runaway command on one device cannot affect any other,
      since each device runs in its own forked process, not a shared
      thread pool).

    Args:
        device_names: List of exact device names.
        command:      Show command to run on every device (same rules as
                      pyats_run_show_command — must start with 'show').

    Returns:
        {
          "status": "completed",
          "command": "show ip bgp summary",
          "concurrency": "pcall (process per device)",
          "summary": {"total": 3, "success": 2, "failed": 1},
          "results": [ {per-device result}, ... ]
        }
    """
    if not device_names:
        return json.dumps(
            _err(
                "pyats_pcall_show_command",
                None,
                command,
                "device_names is empty.",
                "Call pyats_list_devices to get valid names.",
            ),
            indent=2,
        )
    err = validate_show_command(command)
    if err:
        return json.dumps(_err("pyats_pcall_show_command", None, command, err), indent=2)

    try:
        if collection.enabled:
            return json.dumps(
                _refusal(
                    "pyats_pcall_show_command",
                    CollectionRefused("bounded_collection_requires_threaded_multi"),
                ),
                indent=2,
            )
        results: List[Dict[str, Any]] = await _run_in_executor(
            _pcall_show_command, device_names, command
        )
        success = sum(1 for r in results if r.get("status") == "completed")
        for r in results:
            _log_op(
                "pyats_pcall_show_command",
                r.get("device"),
                command,
                r.get("status", "error"),
                r.get("error"),
            )
        return json.dumps(
            {
                "status": "completed",
                "command": command,
                "concurrency": "pcall (process per device)",
                "summary": {
                    "total": len(results),
                    "success": success,
                    "failed": len(results) - success,
                },
                "results": results,
            },
            indent=2,
        )
    except Exception as exc:
        logger.error("pyats_pcall_show_command failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_pcall_show_command", None, command, str(exc)), indent=2)


@_tool()
async def pyats_show_running_config(device_name: str) -> str:
    """
    Retrieve the full running configuration from a device.

    WHEN TO USE:
      Use when you need the complete config for analysis or before making
      changes.  Returns raw text (not parsed).

    Args:
        device_name: Exact device name.

    Returns:
        { "status": "completed", "device": "...", "output": "<full running-config>" }
    """
    try:
        result = await _read(
            lambda n: {
                "status": "completed",
                "device": n,
                "output": _execute_get_running_config_str(n),
            },
            device_name,
        )
        _log_op(
            "pyats_show_running_config",
            device_name,
            "show running-config",
            result.get("status", "error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_show_running_config failed: %s", exc, exc_info=True)
        return json.dumps(
            _err("pyats_show_running_config", device_name, "show running-config", str(exc)),
            indent=2,
        )


@_tool()
async def pyats_show_logging(device_name: str) -> str:
    """
    Retrieve device system logs via 'show logging'.

    WHEN TO USE:
      Use when investigating errors, interface flaps, or protocol restarts.
      Returns raw text output.

    Args:
        device_name: Exact device name.

    Returns:
        { "status": "completed", "device": "...", "output": "<log text>" }
    """

    def _get_logs(name: str) -> Dict[str, Any]:
        device = None
        try:
            device = _get_device(name)
            _enable(device)
            return {
                "status": "completed",
                "device": name,
                "output": clean_output(_read_cli(device, "show logging")),
            }
        except Exception as exc:
            return {"status": "error", "device": name, "error": str(exc)}
        finally:
            _disconnect_device(device)

    try:
        result = await _read(_get_logs, device_name)
        _log_op("pyats_show_logging", device_name, "show logging", result.get("status", "error"))
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_show_logging failed: %s", exc, exc_info=True)
        return json.dumps(
            _err("pyats_show_logging", device_name, "show logging", str(exc)), indent=2
        )


@_tool()
async def pyats_device_health(device_name: str) -> str:
    """
    Collect a full structured health snapshot from a device in one call.

    WHEN TO USE:
      Call this FIRST when starting any investigation or troubleshooting task.
      It returns version, interfaces, CPU, memory, BGP, and OSPF in a single
      round-trip — replacing 5–6 individual show-command calls.

    WHAT IS COLLECTED (all best-effort; missing keys = feature not running):
      - version       : platform & software version
      - interfaces    : interface summary with IP and status
      - cpu           : process CPU utilization
      - memory        : process memory utilization
      - bgp_summary   : BGP peer table (omitted if BGP not configured)
      - ospf_neighbors: OSPF adjacency table (omitted if OSPF not configured)

    Each key is either a parsed dict or a <key>_raw string fallback.

    Args:
        device_name: Exact device name (use pyats_search_devices if unsure).

    Returns:
        { "status": "completed", "device": "...", "version": {...},
          "interfaces": {...}, "cpu": {...}, ... }

    NEXT STEPS:
      - Interface errors?  →  pyats_run_show_command("show interfaces <name>")
      - BGP down?          →  pyats_run_show_command("show ip bgp neighbors")
      - Want full config?  →  pyats_show_running_config
    """
    try:
        result = await _read(_execute_health, device_name, minimum=6)
        _log_op(
            "pyats_device_health",
            device_name,
            "health_snapshot",
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_device_health failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_device_health", device_name, None, str(exc)), indent=2)


@_tool()
async def pyats_learn_feature(
    device_name: str,
    feature: str,
    snapshot_label: Optional[str] = None,
) -> str:
    """
    Run Genie's device.learn(feature) and optionally save the result as a
    named snapshot for later comparison with pyats_diff_learned_snapshots.

    WHEN TO USE:
      Use for a vendor-neutral, structured view of an entire feature (e.g.
      'interface', 'ospf', 'bgp', 'routing', 'platform') rather than parsing
      individual show commands one at a time. Also the first half of a
      before/after comparison — call once before a change with
      snapshot_label="before", again after with snapshot_label="after",
      then pyats_diff_learned_snapshots("before", "after").

    Args:
        device_name:    Exact device name.
        feature:        Genie feature name (e.g. "interface", "ospf", "bgp").
        snapshot_label: If given, store this learn result under this label
                        for this device+feature so it can be diffed later.
                        Labels are process-global and overwrite any prior
                        snapshot with the same device+feature+label.

    Returns:
        { "status": "completed", "device": "...", "feature": "ospf",
          "learned": {...}, "snapshot_saved": "before" }
    """
    try:
        result = await _run_in_executor(_execute_learn_feature, device_name, feature)
        if result.get("status") == "completed" and snapshot_label:
            with _STATE_LOCK:
                _learn_snapshots[f"{device_name}:{feature}:{snapshot_label}"] = result["learned"]
            result["snapshot_saved"] = snapshot_label
        _log_op(
            "pyats_learn_feature",
            device_name,
            feature,
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_learn_feature failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_learn_feature", device_name, feature, str(exc)), indent=2)


@_tool()
async def pyats_diff_learned_snapshots(
    device_name: str,
    feature: str,
    label_a: str,
    label_b: str,
) -> str:
    """
    Compare two previously saved pyats_learn_feature snapshots for one
    device+feature and return a unified diff.

    PRECONDITION:
      Both snapshots must already exist — call pyats_learn_feature twice
      first, once per label, for the same device_name and feature.

    Args:
        device_name: Exact device name.
        feature:     Genie feature name — must match what was learned.
        label_a:     Label of the "before" snapshot.
        label_b:     Label of the "after" snapshot.

    Returns:
        { "status": "completed", "device": "...", "feature": "ospf",
          "diff": "  neighbors:\\n-  10.0.0.1: up\\n+  10.0.0.1: down" }
      diff is empty string if the two snapshots are identical.
    """
    key_a = f"{device_name}:{feature}:{label_a}"
    key_b = f"{device_name}:{feature}:{label_b}"
    with _STATE_LOCK:
        snap_a = _learn_snapshots.get(key_a)
        snap_b = _learn_snapshots.get(key_b)

    missing = [lbl for lbl, snap in ((label_a, snap_a), (label_b, snap_b)) if snap is None]
    if missing:
        return json.dumps(
            _err(
                "pyats_diff_learned_snapshots",
                device_name,
                feature,
                f"No snapshot found for label(s): {', '.join(missing)}.",
                "Call pyats_learn_feature with snapshot_label set for each label first.",
            ),
            indent=2,
        )

    try:
        diff = Diff(snap_a, snap_b)
        diff.findDiff()
        diff_text = str(diff)
        _log_op(
            "pyats_diff_learned_snapshots",
            device_name,
            f"{feature}:{label_a}->{label_b}",
            "completed",
        )
        return json.dumps(
            {
                "status": "completed",
                "device": device_name,
                "feature": feature,
                "label_a": label_a,
                "label_b": label_b,
                "diff": diff_text,
            },
            indent=2,
        )
    except Exception as exc:
        logger.error("pyats_diff_learned_snapshots failed: %s", exc, exc_info=True)
        return json.dumps(
            _err("pyats_diff_learned_snapshots", device_name, feature, str(exc)), indent=2
        )


@_tool()
async def pyats_ping_from_network_device(device_name: str, command: str) -> str:
    """
    Execute a ping from a network device and return parsed or raw results.

    WHEN TO USE:
      Use for connectivity testing FROM a device (not to it).
      Preferred over pyats_run_show_command for reachability checks because
      the server enters Privileged EXEC mode first.

    Args:
        device_name: Exact device name.
        command:     Ping command string, e.g. 'ping 1.1.1.1' or
                     'ping 1.1.1.1 repeat 100 source Loopback0'.

    Returns:
        Parsed JSON (success rate, RTT) when a Genie parser exists,
        otherwise raw text output.
        { "status": "completed", "device": "...", "command": "...",
          "output": <dict|str>, "parsed": true|false }
    """
    cmd = (command or "").strip()
    if not re.match(r"^ping(?:\s|$)", cmd, re.IGNORECASE) or re.search(
        r"[\r\n;\x00]", command or ""
    ):
        return json.dumps(
            _err(
                "pyats_ping_from_network_device",
                device_name,
                command,
                f"'{command}' is not a ping command.",
            ),
            indent=2,
        )

    def _ping(name: str, c: str) -> Dict[str, Any]:
        device = None
        try:
            device = _get_device(name)
            try:
                _enable(device)
            except Exception as exc:
                logger.warning("Could not enable %s: %s", name, exc)
            return {"status": "completed", "device": name, "command": c, **_read_once(device, c)}
        except Exception as exc:
            return {"status": "error", "device": name, "command": c, "error": str(exc)}
        finally:
            _disconnect_device(device)

    try:
        result = await _read(_ping, device_name, cmd)
        _log_op(
            "pyats_ping_from_network_device",
            device_name,
            cmd,
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_ping_from_network_device failed: %s", exc, exc_info=True)
        return json.dumps(
            _err("pyats_ping_from_network_device", device_name, cmd, str(exc)), indent=2
        )


@_tool()
async def pyats_get_neighbors(device_name: str) -> str:
    """
    Discover directly connected neighbors via CDP or LLDP.

    WHEN TO USE:
      Use when you need to know what is adjacent to a device — either to map
      the topology or to identify the next hop to investigate.

    HOW IT WORKS:
      Tries CDP first (Cisco-native), then LLDP (vendor-neutral).
      Returns a normalised adjacency list regardless of which protocol replies.

    Args:
        device_name: Exact device name.

    Returns:
        {
          "status": "completed", "device": "router-1", "protocol": "cdp",
          "neighbors": [
            { "neighbor": "switch-1", "local_interface": "Gi0/0",
              "remote_interface": "Gi1/0/24", "platform": "WS-C3850",
              "ip": "10.0.0.2", "protocol": "cdp" },
            ...
          ]
        }

    TOPOLOGY TRAVERSAL PATTERN:
      pyats_get_neighbors("router-1")       →  find neighbor "switch-1"
      pyats_search_devices("switch-1")      →  confirm exact name in testbed
      pyats_get_neighbors("switch-1")       →  continue hop by hop
    """
    try:
        result = await _read(_execute_get_neighbors, device_name)
        _log_op(
            "pyats_get_neighbors",
            device_name,
            "get_neighbors",
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_get_neighbors failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_get_neighbors", device_name, None, str(exc)), indent=2)


@_tool()
async def pyats_find_interface_by_ip(
    ip_address: str,
    device_names: Optional[List[str]] = None,
) -> str:
    """
    Find which device and interface is associated with a given IP address.

    WHEN TO USE:
      Use when you have an IP and need to locate it in the network without
      knowing which device owns it.  Partial IP strings work (e.g. '10.0.0'
      will match '10.0.0.1/24').

    HOW IT WORKS:
      Queries all specified devices concurrently.  Tries structured parsing
      first; falls back to raw text search.  If device_names is omitted,
      searches every device in the testbed.

    Args:
        ip_address:   IP address or prefix to search for (partial match OK).
        device_names: Optional list of device names to search.
                      Omit to search all devices.

    Returns:
        {
          "status": "completed",
          "ip_searched": "10.0.0.1",
          "total_devices_searched": 5,
          "matches": [
            { "device": "router-1", "interface": "GigabitEthernet0/0", "address": "10.0.0.1/24" }
          ],
          "device_results": [ ... ]   ← per-device detail
        }

    NOTE:
      Empty matches means the IP is not assigned to any interface on the
      searched devices.  For routing lookups use:
        pyats_run_show_command(device, "show ip route <ip>")
    """
    try:
        tb = await asyncio.to_thread(_load_testbed)
        names = device_names if device_names else list(tb.devices.keys())
        device_results = await _reads(_execute_find_interface_by_ip, names, ip_address)
        all_matches = [m for dr in device_results for m in dr.get("matches", [])]
        _log_op("pyats_find_interface_by_ip", None, ip_address, "completed")
        return json.dumps(
            collection.annotate(
                {
                    "status": "completed",
                    "ip_searched": ip_address,
                    "total_devices_searched": len(names),
                    "matches": all_matches,
                    "device_results": device_results,
                }
            ),
            indent=2,
        )
    except CollectionRefused as exc:
        return json.dumps(_refusal("pyats_find_interface_by_ip", exc), indent=2)
    except Exception as exc:
        logger.error("pyats_find_interface_by_ip failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_find_interface_by_ip", None, ip_address, str(exc)), indent=2)


@_tool()
async def pyats_run_linux_command(device_name: str, command: str) -> str:
    """
    Execute a Linux shell command on a Linux-based network device.

    WHEN TO USE:
      Use for Linux-based devices (e.g. iosxr, nxos in bash mode, servers)
      where standard IOS show commands do not apply.

    Args:
        device_name: Exact device name.
        command:     Shell command. Pipes and redirects are wrapped in
                     'sh -c "..."' automatically.

    Returns:
        { "status": "completed", "device": "...", "command": "...", "output": "..." }
    """

    def _linux(name: str, cmd: str) -> Dict[str, Any]:
        device = None
        try:
            tb = _load_testbed()
            if name not in tb.devices:
                return {
                    "status": "error",
                    "device": name,
                    "error": f"Device '{name}' not found in testbed.",
                }
            device = tb.devices[name]
            if not device.is_connected():
                device.connect()
            # Wrap piped/redirected commands for shell execution
            exec_cmd = f'sh -c "{cmd}"' if (">" in cmd or "|" in cmd) else cmd
            try:
                parse = bool(get_parser(exec_cmd, device))
            except Exception:
                parse = False
            output = _read_once(device, exec_cmd, parse=parse)["output"]
            return {
                "status": "completed",
                "device": name,
                "command": cmd,
                "output": clean_output(output) if isinstance(output, str) else output,
            }
        except Exception as exc:
            return {"status": "error", "device": name, "error": str(exc)}
        finally:
            _disconnect_device(device)

    try:
        result = await _run_in_executor(_linux, device_name, command)
        _log_op(
            "pyats_run_linux_command",
            device_name,
            command,
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_run_linux_command failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_run_linux_command", device_name, command, str(exc)), indent=2)


# ===========================================================================
# CONFIGURATION TOOLS
# ===========================================================================


@_tool()
async def pyats_configure_device(device_name: str, config_commands: Any) -> str:
    """
    Apply configuration to a device.

    WHEN TO USE:
      Use for simple config pushes where you do not need a diff or rollback.
      For audited/reversible changes use pyats_configure_with_diff instead.

    IMPORTANT RULES:
      - Do NOT include 'configure terminal', 'conf t', or 'end' — the server
        handles config mode entry/exit automatically.
      - Preserve indentation for submode commands (interface, router ospf, etc.).
      - Dangerous commands (reload, erase, delete, format) are blocked.

    Args:
        device_name:     Exact device name.
        config_commands: List of strings OR a multiline string.
            List:   ["interface Gi0/0", " description WAN", " no shutdown"]
            String: "interface Gi0/0\\n description WAN\\n no shutdown"

    Returns:
        { "status": "success", "device": "...", "commands_applied": [...], "output": "..." }
    """
    try:
        result = await apply_device_configuration_async(device_name, config_commands)
        _log_op(
            "pyats_configure_device",
            device_name,
            str(config_commands)[:120],
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_configure_device failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_configure_device", device_name, None, str(exc)), indent=2)


@_tool()
async def pyats_configure_with_diff(
    device_name: str,
    config_commands: Any,
    save_rollback_snapshot: bool = True,
) -> str:
    """
    Apply configuration AND return a unified diff of what changed.

    WHEN TO USE:
      Prefer this over pyats_configure_device whenever you want to:
        - Verify exactly which lines were added or removed
        - Keep a rollback point in case something goes wrong
        - Produce a change audit trail

    HOW IT WORKS:
      1. Captures running-config BEFORE the change.
         (Saves as rollback snapshot when save_rollback_snapshot=True.
         On IOS and IOS XE this also writes flash:pyats-mcp-rollback.cfg,
         replacing the previous one. If that fails, nothing is changed.)
      2. Applies the config.
      3. Captures running-config AFTER the change.
      4. Returns a unified diff ('+' = added, '-' = removed).

    ROLLBACK:
      If the diff shows unexpected lines, call pyats_rollback_config
      immediately to restore the pre-change state.

    Args:
        device_name:            Exact device name.
        config_commands:        Same format as pyats_configure_device.
        save_rollback_snapshot: Save a snapshot for rollback (default True).

    Returns:
        { "status": "success", ..., "diff": "+ip route ...", "snapshot_saved": true }
    """
    try:
        result = await _apply_config_with_diff(device_name, config_commands, save_rollback_snapshot)
        _log_op(
            "pyats_configure_with_diff",
            device_name,
            str(config_commands)[:120],
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_configure_with_diff failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_configure_with_diff", device_name, None, str(exc)), indent=2)


@_tool()
async def pyats_rollback_config(device_name: str) -> str:
    """
    Restore a device to the state captured before the last pyats_configure_with_diff call.

    WHEN TO USE:
      Call immediately when pyats_configure_with_diff produced unexpected
      changes or when a subsequent show command reveals a problem.

    HOW IT WORKS:
      IOS and IOS XE: runs 'configure replace' with the saved file, which also
      removes added lines, then compares the running-config with the snapshot.
      "success" means they match. If not, "remaining_diff" lists what differs.
      This undoes EVERY change since the snapshot, including other people's.
      Other platforms: re-applies the old lines only. Lines that were added
      stay, and "verified" is false. Check them yourself.

    PRECONDITION:
      A snapshot must exist for the device.  It is created automatically
      when pyats_configure_with_diff is called with save_rollback_snapshot=True
      (the default).  If no snapshot exists this tool returns an error.

    Args:
        device_name: Exact device name to roll back.

    Returns:
        { "status": "success", "device": "...", "message": "Rollback applied.",
          "snapshot_lines": 142 }

    AFTER ROLLBACK:
      Confirm success with pyats_show_running_config or pyats_device_health.
    """
    with _STATE_LOCK:
        snapshot = _config_snapshots.get(device_name)
        filename = _rollback_files.get(device_name)

    if snapshot is None:
        return json.dumps(
            _err(
                "pyats_rollback_config",
                device_name,
                None,
                f"No rollback snapshot found for '{device_name}'.",
                "Snapshots are saved automatically by pyats_configure_with_diff. "
                "If you used pyats_configure_device no snapshot was created.",
            ),
            indent=2,
        )
    lines = _config_lines(snapshot)

    try:
        if filename:
            result = await _run_in_executor(
                _execute_replace_config, device_name, filename, snapshot
            )
            if result["status"] == "success":
                result["message"] = "Rollback applied and verified."
                with _STATE_LOCK:
                    _config_snapshots.pop(device_name, None)
                    _rollback_files.pop(device_name, None)
        else:
            result = await apply_device_configuration_async(device_name, lines)
            result["verified"] = False
            if result.get("status") == "success":
                result["message"] = "Old lines re-applied. Lines added since then may remain."
        result["snapshot_lines"] = len(lines)
        _log_op(
            "pyats_rollback_config",
            device_name,
            "rollback",
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_rollback_config failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_rollback_config", device_name, None, str(exc)), indent=2)


@_tool()
async def pyats_configure_devices_multi(
    device_names: List[str],
    config_commands: Any,
) -> str:
    """
    Push the SAME configuration to MULTIPLE devices in parallel.

    WHEN TO USE:
      Use for fleet-wide uniform changes:
        - Adding an NTP server to all devices
        - Pushing a new ACL or prefix-list everywhere
        - Updating SNMP community strings
      A failure on one device does NOT prevent others from being configured.

    IMPORTANT:
      - The identical config is sent to every device — only use for changes
        that are truly uniform across all target devices.
      - Verify OS compatibility first with pyats_list_devices (IOS vs NX-OS
        syntax differs).
      - For changes that need diff/rollback, use pyats_configure_with_diff
        individually per device instead.

    Args:
        device_names:    List of exact device names.
        config_commands: Config payload applied identically to all devices.
                         Same format rules as pyats_configure_device.

    Returns:
        {
          "status": "completed",
          "summary": {"total": 3, "success": 2, "failed": 1},
          "results": [ {per-device result}, ... ]
        }
    """
    if not device_names:
        return json.dumps(
            _err(
                "pyats_configure_devices_multi",
                None,
                None,
                "device_names is empty.",
                "Call pyats_list_devices to get valid names.",
            ),
            indent=2,
        )
    try:
        loop = asyncio.get_running_loop()
        tasks = [
            loop.run_in_executor(None, partial(_execute_config, n, config_commands))
            for n in device_names
        ]
        results: List[Dict[str, Any]] = list(await asyncio.gather(*tasks))
        success = sum(1 for r in results if r.get("status") == "success")
        for r in results:
            _log_op(
                "pyats_configure_devices_multi",
                r.get("device"),
                str(config_commands)[:80],
                r.get("status", "error"),
                r.get("error"),
            )
        return json.dumps(
            {
                "status": "completed",
                "summary": {
                    "total": len(results),
                    "success": success,
                    "failed": len(results) - success,
                },
                "results": results,
            },
            indent=2,
        )
    except Exception as exc:
        logger.error("pyats_configure_devices_multi failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_configure_devices_multi", None, None, str(exc)), indent=2)


def _pcall_configure_devices(device_names: List[str], config_commands: Any) -> List[Dict[str, Any]]:
    """Process-isolated sibling of pyats_configure_devices_multi — see _pcall_show_command."""
    results = pcall(_execute_config, iargs=[(name, config_commands) for name in device_names])
    return list(results)


@_tool()
async def pyats_pcall_configure_devices(
    device_names: List[str],
    config_commands: Any,
) -> str:
    """
    Push the SAME configuration to MULTIPLE devices, each in its own OS
    process (pyats.async_.pcall) rather than a shared thread pool.

    WHEN TO USE:
      Same use case as pyats_configure_devices_multi (uniform fleet-wide
      config push) — reach for this variant instead when you want process-
      level isolation across a large device count, at the cost of fork
      overhead per device. Guardrails (_config_guardrails) still apply
      identically inside each child process.

    Args:
        device_names:    List of exact device names.
        config_commands: Config payload applied identically to all devices.
                         Same format rules as pyats_configure_device.

    Returns:
        {
          "status": "completed",
          "concurrency": "pcall (process per device)",
          "summary": {"total": 3, "success": 2, "failed": 1},
          "results": [ {per-device result}, ... ]
        }
    """
    if not device_names:
        return json.dumps(
            _err(
                "pyats_pcall_configure_devices",
                None,
                None,
                "device_names is empty.",
                "Call pyats_list_devices to get valid names.",
            ),
            indent=2,
        )
    try:
        results: List[Dict[str, Any]] = await _run_in_executor(
            _pcall_configure_devices, device_names, config_commands
        )
        success = sum(1 for r in results if r.get("status") == "success")
        for r in results:
            _log_op(
                "pyats_pcall_configure_devices",
                r.get("device"),
                str(config_commands)[:80],
                r.get("status", "error"),
                r.get("error"),
            )
        return json.dumps(
            {
                "status": "completed",
                "concurrency": "pcall (process per device)",
                "summary": {
                    "total": len(results),
                    "success": success,
                    "failed": len(results) - success,
                },
                "results": results,
            },
            indent=2,
        )
    except Exception as exc:
        logger.error("pyats_pcall_configure_devices failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_pcall_configure_devices", None, None, str(exc)), indent=2)


# ===========================================================================
# REST / RESTCONF TOOL
#
# Separate from the CLI/SSH tools above — uses pyATS's rest.connector.Rest
# instead of Unicon. Requires the testbed device to define its own 'rest'
# connection block (class: rest.connector.Rest); does NOT reuse _get_device
# / _conn_cache, which are Unicon/CLI-specific. RESTCONF's connect() is a
# no-op per the connector's own docs (no real handshake), so there is no
# connection-caching complexity to add here — each call just reuses
# device.rest's underlying requests.Session if already connected, or
# connects once on first use.
# ===========================================================================
_REST_METHODS: frozenset = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})


def _get_rest_device(device_name: str):
    """Return device.rest, connecting via the testbed's 'rest' alias if needed."""
    tb = _load_testbed()
    device = tb.devices.get(device_name)
    if not device:
        raise ValueError(
            f"Device '{device_name}' not found in testbed. "
            "Use pyats_list_devices or pyats_search_devices to find valid names."
        )
    connections = getattr(device, "connections", {}) or {}
    if "rest" not in connections:
        raise ValueError(
            f"Device '{device_name}' has no 'rest' connection block in the testbed. "
            "Add connections.rest with class: rest.connector.Rest (see README)."
        )
    conn = getattr(device, "rest", None)
    if conn is None or not getattr(conn, "connected", False):
        device.connect(alias="rest", via="rest")
    return device.rest


def _execute_rest_request(
    device_name: str,
    method: str,
    api_url: str,
    payload: Optional[str] = None,
    content_type: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 30,
) -> Dict[str, Any]:
    method_u = (method or "").upper()
    if method_u not in _REST_METHODS:
        return {
            "status": "error",
            "device": device_name,
            "method": method,
            "api_url": api_url,
            "error": f"Unsupported method '{method}'. Use one of {sorted(_REST_METHODS)}.",
        }
    try:
        rest = _get_rest_device(device_name)
        kwargs: Dict[str, Any] = {"timeout": timeout}
        if content_type:
            kwargs["content_type"] = content_type
        if headers:
            kwargs["headers"] = headers

        if method_u == "GET":
            resp = rest.get(api_url, **kwargs)
        elif method_u == "DELETE":
            resp = rest.delete(api_url, **kwargs)
        else:
            fn = {"POST": rest.post, "PUT": rest.put, "PATCH": rest.patch}[method_u]
            resp = fn(api_url, payload=payload or "", **kwargs)

        body_text = resp.text
        try:
            body: Any = json.loads(body_text) if body_text else None
        except ValueError:
            body = body_text

        return {
            "status": "completed",
            "device": device_name,
            "method": method_u,
            "api_url": api_url,
            "status_code": resp.status_code,
            "body": body,
        }
    except Exception as exc:
        return {
            "status": "error",
            "device": device_name,
            "method": method_u,
            "api_url": api_url,
            "error": str(exc),
        }


@_tool()
async def pyats_rest_request(
    device_name: str,
    method: str,
    api_url: str,
    payload: Union[str, Dict[str, Any], List[Any], None] = None,
    content_type: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 30,
) -> str:
    """
    Make a generic REST/RESTCONF API call against a device using pyATS's
    REST connector, for devices or controllers better automated over a
    REST API than the CLI (RESTCONF on IOS-XE, NX-API on NX-OS, or any
    other generic JSON/XML REST endpoint pyATS's rest.connector supports).

    PRECONDITION:
      The device's testbed entry must define a 'rest' connection block:
        connections:
          rest:
            class: rest.connector.Rest
            ip: <address>
            port: "443"
            protocol: https
            credentials:
              rest:
                username: ...
                password: ...

    Args:
        device_name:  Exact device name (must have a 'rest' connection block).
        method:       One of GET, POST, PUT, PATCH, DELETE.
        api_url:      Path portion of the URL, e.g.
                      "/restconf/data/ietf-interfaces:interfaces".
        payload:      Body for POST/PUT/PATCH: a JSON object or a JSON/XML
                      string. Encode arrays as JSON strings. Ignored for GET/DELETE.
        content_type: "json" or "xml" (defaults to the connector's default).
        headers:      Extra HTTP headers as a dict.
        timeout:      Request timeout in seconds (default 30).

    Returns:
        { "status": "completed", "device": "...", "method": "GET",
          "api_url": "...", "status_code": 200, "body": {...} }
    """
    if not (device_name or "").strip():
        return json.dumps(
            _err("pyats_rest_request", device_name, api_url, "device_name is empty."), indent=2
        )
    if not (api_url or "").strip():
        return json.dumps(
            _err("pyats_rest_request", device_name, api_url, "api_url is empty."), indent=2
        )
    # MCP clients and the SDK may deliver a JSON body already decoded.
    if payload is not None and not isinstance(payload, str):
        payload = json.dumps(payload)
    try:
        result = await _run_in_executor(
            _execute_rest_request,
            device_name,
            method,
            api_url,
            payload,
            content_type,
            headers,
            timeout,
        )
        _log_op(
            "pyats_rest_request",
            device_name,
            f"{method} {api_url}",
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_rest_request failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_rest_request", device_name, api_url, str(exc)), indent=2)


# ===========================================================================
# DEVICE CLEAN TOOL (Genie / Kleenex)
#
# Genie's clean/Kleenex engine has no supported public in-process API — the
# DeviceClean class is an internal implementation detail tightly coupled to
# pyats.aetest's global executer state, normally driven only by the `pyats
# clean` CLI. That CLI *is* a fully supported entry point, so this tool
# shells out to it (subprocess, timeout-bounded) rather than reaching into
# genie.libs.clean internals directly.
#
# Genie's real clean stage catalog (ChangeBootVariable, Reload, WriteErase,
# InstallImage, CopyToDevice, ...) is inherently destructive — that is the
# point of "clean" (staged device reset/reprovisioning). This tool does not
# expose those stages. It only ever generates a clean.yaml with the
# 'connect' and 'execute_command' stages (schema confirmed against the
# installed genie.libs.clean package's own test fixtures), so the worst
# this tool can do is run read/exec-style commands on the device through
# the clean framework — the same commands are still screened by
# _config_guardrails. dry_run defaults to True, and running for real
# requires an explicit literal confirm string.
# ===========================================================================
_CLEAN_CONFIRM_PHRASE = "I UNDERSTAND THIS IS A REAL DEVICE OPERATION"


def _build_clean_yaml(device_name: str, commands: List[str]) -> str:
    """Build a minimal, non-destructive clean.yaml (connect + execute_command only)."""
    doc = {
        "cleaners": {
            "DeviceClean": {
                "module": "genie.libs.clean",
                "devices": [device_name],
            },
        },
        "devices": {
            device_name: {
                "connect": None,
                "execute_command": {"commands": commands},
                "order": ["connect", "execute_command"],
            },
        },
    }
    return yaml.safe_dump(doc, sort_keys=False)


def _execute_clean_device(
    device_name: str, commands: List[str], timeout_s: int = 300
) -> Dict[str, Any]:
    """Write the generated clean.yaml and run `pyats clean` against it."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = ARTIFACTS_DIR / f"clean_{ts}_{os.getpid()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    clean_path = run_dir / "clean.yaml"

    try:
        clean_yaml = _build_clean_yaml(device_name, commands)
        clean_path.write_text(clean_yaml, encoding="utf-8")

        cmd = [
            shutil.which("pyats") or "pyats",
            "clean",
            "--testbed-file",
            _active_testbed_path(),
            "--clean-file",
            str(clean_path),
            "--clean-devices",
            device_name,
            "--no-mail",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {
                "status": "error",
                "device": device_name,
                "error": f"pyats clean timed out after {timeout_s}s",
                "clean_yaml": clean_yaml,
                "artifacts_dir": str(run_dir),
            }

        payload = {
            "status": "completed" if proc.returncode == 0 else "error",
            "device": device_name,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "clean_yaml": clean_yaml,
            "artifacts_dir": str(run_dir),
        }
        if proc.returncode != 0:
            payload["error"] = f"pyats clean exited with code {proc.returncode}"
        if not KEEP_ARTIFACTS:
            shutil.rmtree(run_dir, ignore_errors=True)
        return payload
    except Exception as exc:
        logger.error("_execute_clean_device failed: %s", exc, exc_info=True)
        return {
            "status": "error",
            "device": device_name,
            "error": str(exc),
            "artifacts_dir": str(run_dir),
        }


@_tool()
async def pyats_clean_device(
    device_name: str,
    commands: List[str],
    dry_run: bool = True,
    confirm: Optional[str] = None,
) -> str:
    """
    Run a conservative Genie Clean (Kleenex) stage sequence against a device:
    connect, then execute a list of commands. Real Genie clean stages that
    reboot, erase, or reimage a device are NOT exposed by this tool — only
    'connect' + 'execute_command' are ever generated.

    WHEN TO USE:
      Use to validate the Genie clean/Kleenex pipeline itself (testbed
      wiring, clean-file schema, CLI invocation) against a real device
      without risking a reload or config wipe — e.g. as a smoke test before
      trusting clean in a bigger workflow, or to run a batch of commands
      through the clean framework specifically (as opposed to
      pyats_run_show_command, which does not use Kleenex at all).

    SAFETY:
      - dry_run=True (default): returns the generated clean.yaml and does
        NOT touch the device or spawn any subprocess.
      - dry_run=False: requires confirm to exactly equal
        "I UNDERSTAND THIS IS A REAL DEVICE OPERATION", then shells out to
        `pyats clean` for real. Commands are still screened by the same
        guardrails as pyats_configure_device (reload/erase/delete/format
        are blocked).

    Args:
        device_name: Exact device name.
        commands:    List of commands to run via the clean execute_command
                     stage (e.g. ["show version", "show boot"]).
        dry_run:     If True (default), only generate and return the
                     clean.yaml — no device contact.
        confirm:     Required literal string when dry_run=False:
                     "I UNDERSTAND THIS IS A REAL DEVICE OPERATION"

    Returns:
        { "status": "completed", "device": "...", "returncode": 0,
          "stdout": "...", "clean_yaml": "...", "artifacts_dir": "..." }
    """
    if not commands:
        return json.dumps(
            _err("pyats_clean_device", device_name, None, "commands is empty."), indent=2
        )
    guard = _config_guardrails(commands)
    if guard:
        return json.dumps(_err("pyats_clean_device", device_name, None, guard), indent=2)

    if dry_run:
        clean_yaml = _build_clean_yaml(device_name, commands)
        _log_op("pyats_clean_device", device_name, "dry_run", "completed")
        return json.dumps(
            {
                "status": "completed",
                "device": device_name,
                "dry_run": True,
                "clean_yaml": clean_yaml,
                "message": "Dry run only — no subprocess spawned, device not contacted.",
            },
            indent=2,
        )

    if confirm != _CLEAN_CONFIRM_PHRASE:
        return json.dumps(
            _err(
                "pyats_clean_device",
                device_name,
                None,
                "confirm did not match the required phrase.",
                f'Pass confirm="{_CLEAN_CONFIRM_PHRASE}" to run for real, or leave dry_run=True.',
            ),
            indent=2,
        )

    try:
        result = await _run_in_executor(_execute_clean_device, device_name, commands, 300)
        _log_op(
            "pyats_clean_device",
            device_name,
            "clean_execute_command",
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_clean_device failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_clean_device", device_name, None, str(exc)), indent=2)


# ===========================================================================
# TESTING TOOL
# ===========================================================================


@_tool()
async def pyats_run_dynamic_test(test_script_content: str) -> str:
    """
    Execute a standalone pyATS AEtest script for programmatic validation.

    WHEN TO USE:
      Use when you need structured PASS/FAIL validation logic that goes beyond
      a simple show command — e.g. comparing BGP peer counts, verifying route
      prefixes, checking interface error thresholds.

    CRITICAL REQUIREMENTS:
      - Script must NOT connect to devices.  Embed all data in TEST_DATA.
      - Script must define TEST_DATA as a Python dict literal (no json.loads).
      - The following imports are blocked for security:
          os, sys, subprocess, shutil, socket, pathlib, pickle,
          yaml, requests, urllib, http, ssl
      - eval(), exec(), compile(), open() are also blocked.

    Args:
        test_script_content: Complete pyATS AEtest script as a string.
                             Must contain 'TEST_DATA = {...}'.

    Returns:
        { "status": "completed", "overall_result": "PASSED|FAILED",
          "returncode": 0, "stdout": "...", "stderr": "...",
          "report": {...}, "artifacts_dir": "/path/to/run_dir" }
    """
    if not (test_script_content or "").strip():
        return json.dumps(
            _err("pyats_run_dynamic_test", None, None, "Empty test script content."), indent=2
        )
    reason = reject_unsafe_script(test_script_content)
    if reason:
        return json.dumps(_err("pyats_run_dynamic_test", None, None, reason), indent=2)
    try:
        result = await _run_in_executor(_run_test_script, test_script_content, 300)
        _log_op(
            "pyats_run_dynamic_test",
            None,
            "dynamic_test",
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_run_dynamic_test failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_run_dynamic_test", None, None, str(exc)), indent=2)


# ===========================================================================
# DECLARATIVE TEST TOOL (pyATS Blitz)
#
# Blitz (genie.libs.sdk.triggers.blitz.blitz.Blitz) has no supported
# in-process API — its class imports the global pyats.easypy.runtime
# singleton, so like Genie clean it must run inside a real job/easypy
# runner. This tool generates a trigger datafile + job file and shells out
# to `pyats run job`, the same subprocess-with-timeout shape as
# pyats_run_dynamic_test/_run_test_script above — including the structured
# report, read via _extract_job_report() from the job's own archive zip
# rather than the CLI's `--json-job` flag (verified dead: silently
# accepted, never produces a report file in this pyATS version).
# ===========================================================================
_BLITZ_TRIGGER_NAME = "PyatsMcpBlitz"


def _blitz_guardrails(actions_yaml: str) -> Optional[str]:
    """Best-effort denylist scan over raw blitz YAML text, same spirit as _config_guardrails."""
    lowered = (actions_yaml or "").lower()
    dangerous = [
        (r"\bwrite\s+erase\b", "write erase"),
        (r"\breload\b", "reload"),
        (r"\berase\b", "erase"),
        (r"\bformat\b", "format"),
    ]
    for pattern, label in dangerous:
        if re.search(pattern, lowered, flags=re.MULTILINE):
            return f"Dangerous command detected in blitz actions: '{label}'. Operation aborted."
    return None


def _build_scoped_testbed(device_names: List[str], run_dir: Path) -> str:
    """
    Write a trimmed copy of the real testbed containing only *device_names*.

    genie.harness's common_setup (used by `pyats run job`) connects to
    EVERY device in whatever testbed it's given, not just the ones a
    specific trigger targets — so a full-testbed run fails outright the
    moment any device in the testbed (even one this call doesn't care
    about) is unreachable. Scoping the testbed file itself is the fix.

    Any %ENV{...} placeholders are left untouched (this is a plain YAML
    read/filter/write, not a pyats.topology.loader.load() — substitution
    still happens normally when the scoped file is loaded by the
    subprocess, which inherits this process's environment).
    """
    with open(_active_testbed_path(), "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    all_devices = raw.get("devices", {}) or {}
    raw["devices"] = {name: all_devices[name] for name in device_names if name in all_devices}
    scoped_path = run_dir / "scoped_testbed.yaml"
    scoped_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return str(scoped_path)


def _run_blitz(actions_yaml: str, device_names: List[str], timeout_s: int = 300) -> Dict[str, Any]:
    """
    Wrap *actions_yaml* (a YAML list matching Blitz's test_sections schema)
    into a trigger datafile and run it via `pyats run job` + genie.harness's
    gRun, against a testbed scoped to just *device_names*.
    """
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = ARTIFACTS_DIR / f"blitz_{ts}_{os.getpid()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    trigger_path = run_dir / "trigger_datafile.yaml"
    job_path = run_dir / "blitz_job.py"

    try:
        try:
            sections = yaml.safe_load(actions_yaml)
        except Exception as exc:
            return {
                "status": "error",
                "error": f"actions_yaml is not valid YAML: {exc}",
                "artifacts_dir": str(run_dir),
            }
        if not isinstance(sections, list):
            return {
                "status": "error",
                "error": "actions_yaml must parse to a YAML list (Blitz test_sections).",
                "artifacts_dir": str(run_dir),
            }

        trigger_doc = {
            _BLITZ_TRIGGER_NAME: {
                "source": {"pkg": "genie.libs.sdk", "class": "triggers.blitz.blitz.Blitz"},
                "devices": device_names,
                "test_sections": sections,
            },
        }
        trigger_path.write_text(yaml.safe_dump(trigger_doc, sort_keys=False), encoding="utf-8")
        job_path.write_text(
            "from genie.harness.main import gRun\n"
            "def main(runtime):\n"
            f"    gRun(trigger_datafile=r'{trigger_path}', "
            f"trigger_uids=['{_BLITZ_TRIGGER_NAME}'])\n",
            encoding="utf-8",
        )
        scoped_testbed_path = _build_scoped_testbed(device_names, run_dir)

        cmd = [
            shutil.which("pyats") or "pyats",
            "run",
            "job",
            str(job_path),
            "--testbed-file",
            scoped_testbed_path,
            "--no-mail",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {
                "status": "error",
                "error": f"blitz job timed out after {timeout_s}s",
                "artifacts_dir": str(run_dir),
            }

        report_info = _extract_job_report(proc.stdout)
        payload = {
            "status": "completed",
            "returncode": proc.returncode,
            "overall_result": _extract_overall_result(proc.stdout),
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "report": report_info["report"],
            "trigger_datafile": str(trigger_path),
            "archive": report_info["archive_path"],
            "artifacts_dir": str(run_dir),
        }
        if not KEEP_ARTIFACTS:
            shutil.rmtree(run_dir, ignore_errors=True)
        return payload
    except Exception as exc:
        logger.error("_run_blitz failed: %s", exc, exc_info=True)
        return {"status": "error", "error": str(exc), "artifacts_dir": str(run_dir)}


@_tool()
async def pyats_run_blitz(actions_yaml: str, device_names: List[str]) -> str:
    """
    Run a declarative pyATS Blitz test against one or more devices.

    WHEN TO USE:
      Multi-step, declarative device workflows (execute, configure, parse,
      learn, and more, chained across named steps) expressed as data rather
      than code — e.g. "run show version, then configure an ACL, then
      verify it applied." For pure PASS/FAIL logic over already-known data
      use pyats_run_dynamic_test instead; for one ad-hoc command use
      pyats_run_show_command.

    Args:
        actions_yaml: YAML text for Blitz's test_sections — a list of named
                      steps, each a list of actions. Example:
                        - step1:
                          - execute:
                              device: R1
                              command: show version
        device_names: Devices this blitz trigger runs against (the
                      trigger's top-level 'devices:' list).

    Returns:
        { "status": "completed", "overall_result": "PASSED|FAILED",
          "returncode": 0, "stdout": "...", "stderr": "...",
          "trigger_datafile": "/path/...", "artifacts_dir": "..." }
    """
    if not (actions_yaml or "").strip():
        return json.dumps(_err("pyats_run_blitz", None, None, "actions_yaml is empty."), indent=2)
    if not device_names:
        return json.dumps(
            _err(
                "pyats_run_blitz",
                None,
                None,
                "device_names is empty.",
                "Call pyats_list_devices to get valid names.",
            ),
            indent=2,
        )
    guard = _blitz_guardrails(actions_yaml)
    if guard:
        return json.dumps(_err("pyats_run_blitz", None, None, guard), indent=2)

    try:
        result = await _run_in_executor(_run_blitz, actions_yaml, device_names, 300)
        _log_op(
            "pyats_run_blitz",
            ",".join(device_names),
            "blitz",
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_run_blitz failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_run_blitz", None, None, str(exc)), indent=2)


# ===========================================================================
# ROBOT FRAMEWORK TOOL
#
# This pyATS version has no `pyats robot` CLI subcommand — pyats.robot and
# genie.libs.robot are Robot Framework *libraries*, imported from inside
# the .robot suite itself (verified installed: robotframework 7.4.2,
# pyats.robot.pyATSRobot, genie.libs.robot.GenieRobot). So this tool runs
# the suite via the standalone `robot` CLI (subprocess, timeout-bounded),
# the same shape as the other external-runner tools above. Keyword syntax
# below is confirmed against the installed libraries' @keyword decorators,
# not guessed: 'Use Testbed "${testbed}"', 'Connect To Device "${device}"',
# 'Parse "${parser}" on device "${device}"', 'Learn "${feature}" on device
# "${device}"'.
# ===========================================================================


def _robot_guardrails(script: str) -> Optional[str]:
    """Best-effort denylist scan over raw Robot script text, same spirit as _config_guardrails."""
    lowered = (script or "").lower()
    dangerous = [
        (r"\bwrite\s+erase\b", "write erase"),
        (r"\breload\b", "reload"),
        (r"\berase\b", "erase"),
        (r"\bformat\b", "format"),
    ]
    for pattern, label in dangerous:
        if re.search(pattern, lowered, flags=re.MULTILINE):
            return f"Dangerous command detected in robot script: '{label}'. Operation aborted."
    return None


def _run_robot_script(script_content: str, timeout_s: int = 300) -> Dict[str, Any]:
    """
    Write *script_content* to a .robot file — substituting the literal
    token {{TESTBED_PATH}} with this server's real, absolute testbed
    path — and run it via the `robot` CLI.
    """
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = ARTIFACTS_DIR / f"robot_{ts}_{os.getpid()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    suite_path = run_dir / "suite.robot"

    try:
        rendered = script_content.replace("{{TESTBED_PATH}}", _active_testbed_path())
        suite_path.write_text(rendered, encoding="utf-8")

        cmd = [shutil.which("robot") or "robot", "--outputdir", str(run_dir), str(suite_path)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {
                "status": "error",
                "error": f"robot run timed out after {timeout_s}s",
                "artifacts_dir": str(run_dir),
            }

        payload = {
            "status": "completed",
            "overall_result": "PASSED" if proc.returncode == 0 else "FAILED",
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "artifacts_dir": str(run_dir),
            "paths": {
                "suite": str(suite_path),
                "output_xml": str(run_dir / "output.xml"),
                "log_html": str(run_dir / "log.html"),
                "report_html": str(run_dir / "report.html"),
            },
        }
        if not KEEP_ARTIFACTS:
            shutil.rmtree(run_dir, ignore_errors=True)
        return payload
    except Exception as exc:
        logger.error("_run_robot_script failed: %s", exc, exc_info=True)
        return {"status": "error", "error": str(exc), "artifacts_dir": str(run_dir)}


@_tool()
async def pyats_run_robot(robot_script_content: str) -> str:
    """
    Run a Robot Framework test suite with pyATS/Genie keyword libraries
    against the real testbed.

    WHEN TO USE:
      Keyword-driven, non-Python test suites — a good fit if your team
      already standardizes on Robot Framework for authoring/reporting.
      For Python logic use pyats_run_dynamic_test; for declarative YAML
      actions use pyats_run_blitz.

    HOW IT WORKS:
      Writes robot_script_content to a .robot file and runs it via the
      standalone `robot` CLI (subprocess, timeout-bounded). Example
      suite content:

        *** Settings ***
        Library    pyats.robot.pyATSRobot
        Library    genie.libs.robot.GenieRobot

        *** Test Cases ***
        Check Version
            Use Testbed "{{TESTBED_PATH}}"
            Connect To Device "R1"
            ${result}=    Parse "show version" on device "R1"
            Disconnect From Device "R1"

      The literal token {{TESTBED_PATH}} is substituted with this
      server's real, absolute testbed path before the suite runs — you
      never need to know or hard-code that path yourself.

      IMPORTANT — Robot's embedded-argument keywords (Use Testbed "...",
      Connect To Device "...", Parse "..." on device "...", etc.) must
      have exactly ONE space before each quoted part, not the usual
      multi-space/tab column separator — extra spaces make Robot split
      it into a bogus multi-cell call and fail with "No keyword with
      name '...' found" (verified against the installed library).

    Args:
        robot_script_content: Complete .robot suite text (Settings +
                              Test Cases sections).

    Returns:
        { "status": "completed", "overall_result": "PASSED|FAILED",
          "returncode": 0, "stdout": "...", "stderr": "...",
          "artifacts_dir": "...", "paths": {"output_xml": "...", ...} }
    """
    if not (robot_script_content or "").strip():
        return json.dumps(
            _err("pyats_run_robot", None, None, "robot_script_content is empty."), indent=2
        )
    guard = _robot_guardrails(robot_script_content)
    if guard:
        return json.dumps(_err("pyats_run_robot", None, None, guard), indent=2)
    try:
        result = await _run_in_executor(_run_robot_script, robot_script_content, 300)
        _log_op(
            "pyats_run_robot",
            None,
            "robot_suite",
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_run_robot failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_run_robot", None, None, str(exc)), indent=2)


# ===========================================================================
# XPRESSO REST API TOOL
#
# CAUTION — UNVERIFIED: built directly from Cisco's published XPresso REST
# API v2 documentation (Authorization: Jwt <token> + Group: <name> headers,
# offset/limit pagination), but not exercised against a live XPresso
# instance — none was available while writing this tool. Treat the first
# real call against your XPresso server as the actual verification step,
# and expect to adjust header/path details if your instance's behavior
# differs from the published docs.
# ===========================================================================

_XPRESSO_METHODS: frozenset = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})


def _execute_xpresso_request(
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = 30,
) -> Dict[str, Any]:
    if not XPRESSO_URL or not XPRESSO_API_TOKEN or not XPRESSO_GROUP:
        return {
            "status": "error",
            "error": "XPresso is not configured — set XPRESSO_URL, XPRESSO_API_TOKEN, "
            "and XPRESSO_GROUP in .env.",
        }
    method_u = (method or "").upper()
    if method_u not in _XPRESSO_METHODS:
        return {
            "status": "error",
            "error": f"Unsupported method '{method}'. Use one of {sorted(_XPRESSO_METHODS)}.",
        }

    url = f"{XPRESSO_URL}{path if path.startswith('/') else '/' + path}"
    headers = {
        "Authorization": f"Jwt {XPRESSO_API_TOKEN}",
        "Group": XPRESSO_GROUP,
    }
    try:
        resp = requests.request(
            method_u,
            url,
            headers=headers,
            params=params,
            json=payload if payload is not None else None,
            timeout=timeout,
        )
        try:
            body: Any = resp.json()
        except ValueError:
            body = resp.text
        return {
            "status": "completed",
            "method": method_u,
            "url": url,
            "status_code": resp.status_code,
            "body": body,
        }
    except Exception as exc:
        return {"status": "error", "method": method_u, "url": url, "error": str(exc)}


@_tool()
async def pyats_xpresso_request(
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = 30,
) -> str:
    """
    Make an authenticated call to Cisco XPresso's REST API v2 (test
    request/bundle submission and retrieval, job/bundle/profile lookup,
    lab equipment — testbeds, clean instructions, topologies — test
    harness/execution engine lookup, and image retrieval/pull/build).

    UNVERIFIED: built from XPresso's published REST API v2 docs, not
    tested against a live instance. Validate your first real call
    carefully.

    PRECONDITION:
      Set in .env: XPRESSO_URL (e.g. https://xpresso.example.com),
      XPRESSO_API_TOKEN (your API automation token, from XPresso's
      Profile > API Token menu), XPRESSO_GROUP (your XPresso group name).

    Args:
        method:  One of GET, POST, PUT, PATCH, DELETE.
        path:    API path, e.g. "/api/v2/testbeds" or "/api/v2/requests".
        payload: JSON body dict for POST/PUT/PATCH (ignored for GET/DELETE).
        params:  Query-string params dict — XPresso list/search endpoints
                 use offset/limit pagination, e.g. {"offset": 50, "limit": 100}.
        timeout: Request timeout in seconds (default 30).

    Returns:
        { "status": "completed", "method": "GET", "url": "...",
          "status_code": 200, "body": {...} }
    """
    if not (path or "").strip():
        return json.dumps(_err("pyats_xpresso_request", None, path, "path is empty."), indent=2)
    try:
        result = await _run_in_executor(
            _execute_xpresso_request, method, path, payload, params, timeout
        )
        _log_op(
            "pyats_xpresso_request",
            None,
            f"{method} {path}",
            result.get("status", "error"),
            result.get("error"),
        )
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("pyats_xpresso_request failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_xpresso_request", None, path, str(exc)), indent=2)


# ===========================================================================
# SESSION / AUDIT TOOL
# ===========================================================================


@_tool()
async def pyats_get_operation_log(
    limit: int = 50,
    device_filter: Optional[str] = None,
) -> str:
    """
    Return a log of every tool call made in the current server session.

    WHEN TO USE:
      - Review what has already been tried before deciding the next step.
      - Avoid re-running commands already executed earlier in the session.
      - Check whether a previous config change succeeded or failed.
      - Produce an audit trail of all operations performed during a session.

    HOW IT WORKS:
      Every tool in this server writes an entry to an in-memory log on each
      call.  The log persists for the lifetime of the server process and is
      cleared on restart.  Entries are in chronological order, newest last.

    Args:
        limit:         Maximum entries to return (default 50, hard cap 500).
        device_filter: Return only entries for this device name.
                       Omit or pass null to return entries for all devices.

    Returns:
        {
          "status": "completed",
          "total_entries": 24,
          "returned": 10,
          "log": [
            { "ts": "2024-01-15T10:30:00Z", "tool": "pyats_run_show_command",
              "device": "router-1", "detail": "show ip bgp summary",
              "status": "completed" },
            ...
          ]
        }

    AGENT PATTERN:
      At the start of a long session call this tool to check what was already
      investigated and avoid redundant round-trips.
    """
    with _STATE_LOCK:
        entries = _OP_LOG[:]
        total_entries = len(_OP_LOG)
    if device_filter:
        entries = [e for e in entries if e.get("device") == device_filter]
    entries = entries[-min(limit, _OP_LOG_MAX) :]
    return json.dumps(
        {
            "status": "completed",
            "total_entries": total_entries,
            "returned": len(entries),
            "filter_device": device_filter,
            "log": entries,
        },
        indent=2,
    )


# ===========================================================================
# DYNAMIC TESTBED TOOLS
#
# Build pyATS testbeds in memory from any inventory source (Itential
# Inventory Manager, NetBox, Nautobot, Catalyst Center, CSV/JSON/YAML/XML,
# generic REST) and switch every other tool onto them — no testbed.yaml
# round-trip. Device credentials are always %ENV{} references; secrets never
# pass through tool arguments or results.
# ===========================================================================

_RO = ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
)
_RO_REMOTE = ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=True
)
_BUILD = ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=True
)
_STATEFUL = ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False
)
_DELETE = ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False
)
_CAPTURE = ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=True
)
_CHANGE_REMOTE = ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True
)


# ===========================================================================
# GUEST SHELL (a small Linux container on IOS XE)
#
# `guestshell run` drops quoted words and has a short line limit. A script is
# therefore sent as base64 through one shell session, and read back the same way.
# ===========================================================================
_GUEST_MAX_SCRIPT = 16_384
_GUEST_MAX_OUTPUT = 16_384
_GUEST_CHUNK = 900
# Unlike _config_guardrails, this must allow Python's str.format().
_GUEST_REFUSED = re.compile(r"\b(reload|erase|delete\s+\S|format\s+\w+:)", re.I)


def _guest_section(text: str, name: str) -> str:
    """Decode the base64 lines between two marker lines."""
    found = re.search(rf"^{name}\s*$(.*?)^{name}-END\s*$", text, re.M | re.S)
    if not found:
        raise ValueError("The script ran, but its output could not be read back.")
    data = base64.b64decode(re.sub(r"\s", "", found[1]), validate=True)
    return data.decode("utf-8", "replace")


def _execute_guest_script(device_name: str, script: str, seconds: int) -> Dict[str, Any]:
    base: Dict[str, Any] = {"device": device_name}
    device, folder, started, ended, removed = None, None, False, False, False
    try:
        device = _get_device(device_name)
        if getattr(device, "os", None) != "iosxe":
            return {**base, "status": "error", "error": "Guest Shell needs IOS XE."}
        _enable(device)
        apps = clean_output(str(_read_cli(device, "show app-hosting list")))
        if not re.search(r"^guestshell\s+RUNNING\s*$", apps, re.M):
            return {
                **base,
                "status": "not_running",
                "apps": apps[:1000],
                "note": "Guest Shell is not running. Enabling it is a separate, approved change.",
            }
        # Without enable_guestshell=False, Unicon would configure IOx by itself.
        with device.guestshell(enable_guestshell=False, timeout=30) as shell:

            def run(command: str, timeout: int = 30) -> str:
                return clean_output(str(shell.execute(command, timeout=timeout)))

            made = re.search(
                r"^(/tmp/pyats-mcp\.\w{6})\s*$", run("mktemp -d /tmp/pyats-mcp.XXXXXX"), re.M
            )
            if not made:
                raise ValueError("Guest Shell could not create a temporary directory.")
            folder = made[1]
            try:
                data = script.encode()
                text = base64.b64encode(data).decode()
                for i in range(0, len(text), _GUEST_CHUNK):
                    run(f"echo {text[i:i + _GUEST_CHUNK]} >> {folder}/b64")
                run(f"base64 -d {folder}/b64 > {folder}/script.py")
                digest = hashlib.sha256(data).hexdigest()
                if not re.search(rf"^{digest}\b", run(f"sha256sum {folder}/script.py"), re.M):
                    raise ValueError("The script arrived damaged and was not run.")
                started = True
                reply = run(
                    # Python 3.6 in Guest Shell would otherwise fail on any non-ASCII output.
                    f"PYTHONIOENCODING=utf-8 timeout -k 2 {seconds} python3 {folder}/script.py"
                    f" > {folder}/out 2> {folder}/err < /dev/null; echo exit=$?",
                    seconds + 20,
                )
                code = re.search(r"^exit=(\d+)\s*$", reply, re.M)
                if not code:
                    raise ValueError("The script was started, but its exit status is unknown.")
                ended, status = True, int(code[1])
                result = {**base, "exit_status": status}
                # 124: stopped by `timeout`. 137: it ignored that and was killed.
                result["status"] = "stopped" if status in (124, 137) else "completed"
                for key in ("out", "err"):
                    name = f"MCP-{key.upper()}"
                    body = _guest_section(
                        run(
                            f"echo {name}; head -c {_GUEST_MAX_OUTPUT + 1} {folder}/{key}"
                            f" | base64 -w 76; echo {name}-END"
                        ),
                        name,
                    )
                    label = "output" if key == "out" else "errors"
                    result[label] = body[:_GUEST_MAX_OUTPUT]
                    if len(body.encode()) > _GUEST_MAX_OUTPUT:
                        result[f"{label}_cut"] = True
                return result
            finally:
                try:
                    check = run(f"rm -rf {folder}; test -e {folder} || echo removed")
                    removed = bool(re.search(r"^removed\s*$", check, re.M))
                except Exception:
                    logger.warning("Directory %s may be left on %s", folder, device_name)
    except Exception as exc:
        result = {**base, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}
        if started and not ended:
            result["status"] = "outcome_unknown"
            result["note"] = "The script may have run or may still run. Check before you repeat it."
        if folder and not removed:
            result["left_on_device"] = folder
        return result
    finally:
        _disconnect_device(device)


@_tool(annotations=_CHANGE_REMOTE)
async def pyats_guestshell_run(device_name: str, script: str, seconds: int = 30) -> str:
    """
    Run one short Python 3 script in Guest Shell on an IOS XE device.

    WHEN TO USE:
      The work must happen on the device itself, for example a check that polls
      faster than a remote session can. For one show command, use
      pyats_run_show_command.

    SAFETY:
      A script can change the device: Guest Shell's `cli` module has full
      configuration rights. Show the exact script and get approval first.
      Scripts that mention reload, erase, 'delete ...' or 'format flash:' are
      refused, but that check is NOT a sandbox. This tool never enables IOx or Guest Shell and
      never stops another app.

    Args:
        device_name: Exact device name.
        script:      Python source, at most 16 KB. No input is available. Guest
                     Shell may have an old Python, such as 3.6.
        seconds:     Time limit, 1 to 120. A longer script is stopped.

    Returns:
        { "status": "completed", "exit_status": 0, "output": "...", "errors": "" }
        status: completed (also for a non-zero exit_status), stopped (time
        limit), not_running, outcome_unknown or error.
    """
    tool = "pyats_guestshell_run"
    refusal = None
    if not script.strip() or len(script.encode()) > _GUEST_MAX_SCRIPT:
        refusal = "The script must be 1 byte to 16 KB."
    elif not 1 <= seconds <= 120:
        refusal = "seconds must be 1 to 120."
    elif found := _GUEST_REFUSED.search(script):
        refusal = f"The script mentions '{found[0].strip()}', which this tool refuses."
    if refusal:
        return json.dumps(_err(tool, device_name, None, refusal), indent=2)
    result = await _run_in_executor(_execute_guest_script, device_name, script, seconds)
    digest = hashlib.sha256(script.encode()).hexdigest()[:12]
    _log_op(tool, device_name, f"script sha256 {digest}", result["status"], result.get("error"))
    return json.dumps(result, indent=2)


# ===========================================================================
# PACKET CAPTURE ON THE DEVICE (IOS XE Embedded Packet Capture)
#
# The device keeps a small capture in memory. It is read back as text and
# turned into a pcap here, so no file server or device flash is needed.
# ===========================================================================
_PCAP_DIR = Path(
    os.environ.get("PYATS_MCP_PCAP_DIR") or Path.home() / ".pyats-mcp" / "pcap"
).expanduser()
_CAPTURE_POLL_SECONDS = 2.0
_CAPTURE_PROTOCOLS = {"tcp", "udp", "icmp"}
_HEX_ROW = re.compile(r"^([0-9a-f]{4,8})  ((?:[0-9a-f]{2} )*[0-9a-f]{2})(?:\s{2,}.*)?$")
_BRIEF_ROW = re.compile(r"^\s*(\d+)\s+(\d+\.\d+)\s+(\S.*?)\s*$")


def _parse_hex_dump(text: str) -> List[bytes]:
    """Return the packets in 'show monitor capture <name> buffer dump'."""
    packets: List[bytearray] = []
    for line in text.splitlines():
        row = _HEX_ROW.match(line.rstrip())
        if not row:
            continue
        offset = int(row[1], 16)
        if offset == 0:
            packets.append(bytearray())
        if not packets or len(packets[-1]) != offset:
            raise ValueError("The packet dump is incomplete or out of order.")
        packets[-1] += bytes.fromhex(row[2])
    return [bytes(p) for p in packets]


def _write_pcap(
    path: Path, packets: List[bytes], offsets: List[float], sizes: List[int], start: float
) -> None:
    """Write a private pcap file with microsecond timestamps (Ethernet)."""
    data = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    for packet, offset, size in zip(packets, offsets, sizes):
        micros = round((start + offset) * 1_000_000)
        kept = len(packet)
        head = (micros // 1_000_000, micros % 1_000_000, kept, max(kept, size))
        data += struct.pack("<IIII", *head) + packet
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(data)


def _capture_match(protocol: str, source: str, destination: str) -> str:
    """Build the device's one-way match, or raise ValueError."""
    if (protocol, source, destination) == ("any", "any", "any"):
        return "any"
    if protocol != "any" and protocol not in _CAPTURE_PROTOCOLS:
        raise ValueError("protocol must be any, tcp, udp or icmp.")
    ends = []
    for value in (source, destination):
        ends.append("any" if value == "any" else f"host {ipaddress.IPv4Address(value)}")
    kind = "" if protocol == "any" else f"protocol {protocol} "
    return f"ipv4 {kind}{ends[0]} {ends[1]}"


def _execute_capture(
    device_name: str, where: str, match: str, direction: str, seconds: int, count: int, size: int
) -> Dict[str, Any]:
    name = f"MCP{secrets.token_hex(2)}"
    base = {"device": device_name, "interface": where, "match": match, "direction": direction}
    device, defined = None, False

    def run(command: str) -> str:
        return clean_output(str(_read_cli(device, command)))

    try:
        device = _get_device(device_name)
        if getattr(device, "os", None) != "iosxe":
            return {**base, "status": "error", "error": "Packet capture needs IOS XE."}
        _enable(device)
        source = where if where == "control-plane" else f"interface {where}"
        defined = True
        reply = run(
            f"monitor capture {name} {source} {direction} match {match} "
            f"limit duration {seconds} packets {count} packet-len {size}"
        )
        if not reply.strip():
            reply = run(f"monitor capture {name} buffer size 1")
        if not reply.strip():
            started = time.time()
            reply = run(f"monitor capture {name} start")
        if "Started capture point" not in reply:
            return {**base, "status": "error", "error": f"The device refused: {reply[:300]}"}
        deadline = time.monotonic() + seconds + 15
        while not re.search(r"Status\s*:\s*Inactive", run(f"show monitor capture {name}")):
            if time.monotonic() > deadline:
                run(f"monitor capture {name} stop")
                break
            time.sleep(_CAPTURE_POLL_SECONDS)

        brief = [
            row
            for row in map(
                _BRIEF_ROW.match, run(f"show monitor capture {name} buffer brief").splitlines()
            )
            if row
        ]
        packets = _parse_hex_dump(run(f"show monitor capture {name} buffer dump"))
        result = {**base, "status": "completed", "packets": len(packets)}
        result["stopped_by"] = "packet limit" if len(packets) >= count else "time limit"
        if not packets:
            return {**result, "note": "No packet matched. This does not prove that none was sent."}
        timed = len(brief) == len(packets)
        offsets = [float(row[2]) for row in brief] if timed else [0.0] * len(packets)
        # "A -> B CDP 328 ...": 328 is the size on the wire, also for a shortened packet.
        found = [re.search(r"-> +\S+ +\S+ +(\d+)\b", row[3]) for row in brief]
        sizes = [int(m[1]) if m else 0 for m in found] if timed else [0] * len(packets)
        path = _PCAP_DIR / f"{device_name}-{time.strftime('%Y%m%dT%H%M%S')}-{name}.pcap"
        _write_pcap(path, packets, offsets, sizes, started)
        return {
            **result,
            "pcap": str(path),
            "timestamps": "approximate start, exact spacing" if timed else "not available",
            "packet_bytes_kept": size,
            "summary": [f"{row[2]} {row[3]}"[:200] for row in brief[:50]],
        }
    except Exception as exc:
        return {**base, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}
    finally:
        if defined:
            try:
                run(f"no monitor capture {name}")
            except Exception:
                logger.warning("Capture %s may still be defined on %s", name, device_name)
        _disconnect_device(device)


@_tool(annotations=_CAPTURE)
async def pyats_packet_capture(
    device_name: str,
    interface: str,
    seconds: int = 10,
    max_packets: int = 50,
    protocol: str = "any",
    source: str = "any",
    destination: str = "any",
    direction: str = "both",
    packet_bytes: int = 128,
) -> str:
    """
    Capture a few packets on one IOS XE port, or to and from its CPU, as a pcap.

    WHEN TO USE:
      You need to see whether packets arrive, leave, or reach the CPU. The
      capture is small, stops by itself and is removed afterwards. It is not
      written to the device's config or flash.

    SAFETY:
      Packets can contain personal data and passwords. Get approval for the
      port and purpose first, and keep packet_bytes low. On a busy port, use a
      filter: without one, the limit is reached within milliseconds.

    Args:
        device_name:  Exact device name.
        interface:    One physical port such as 'Gi1/0/1', or 'control-plane'
                      (traffic to and from the CPU). On a Catalyst 9300 the
                      control plane does not show the management port's traffic.
        seconds:      1 to 60.
        max_packets:  1 to 500.
        protocol:     any, tcp, udp or icmp.
        source:       'any' or one IPv4 address.
        destination:  'any' or one IPv4 address. The filter is ONE-WAY: replies
                      need a second capture with the addresses swapped.
        direction:    both, in or out.
        packet_bytes: Bytes kept per packet, 64 to 1518 (default 128, headers).

    Returns:
        { "status": "completed", "packets": 14, "stopped_by": "time limit",
          "pcap": "/path/file.pcap", "summary": ["0.523 A -> B STP ..."] }
    """
    tool = "pyats_packet_capture"
    where = "control-plane" if interface == "control-plane" else _physical_port(interface)
    try:
        match = _capture_match(protocol, source, destination)
        if where is None:
            raise ValueError("interface must be one physical port or 'control-plane'.")
        if direction not in ("both", "in", "out"):
            raise ValueError("direction must be both, in or out.")
        if not (1 <= seconds <= 60 and 1 <= max_packets <= 500 and 64 <= packet_bytes <= 1518):
            raise ValueError("Limits: 1-60 seconds, 1-500 packets, 64-1518 bytes.")
    except ValueError as exc:
        return json.dumps(_err(tool, device_name, interface, str(exc)), indent=2)
    result = await _run_in_executor(
        _execute_capture, device_name, where, match, direction, seconds, max_packets, packet_bytes
    )
    _log_op(tool, device_name, f"capture {where} {match}", result["status"], result.get("error"))
    return json.dumps(result, indent=2)


# ===========================================================================
# BEFORE AND AFTER STATE
#
# Snapshots are files, so the "after" call may come from another process.
# ===========================================================================
_STATE_DIR = Path(
    os.environ.get("PYATS_MCP_STATE_DIR") or Path.home() / ".pyats-mcp" / "state"
).expanduser()
_STATE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_STATE_FEATURE = re.compile(r"[a-z][a-z0-9_]{0,40}")
_STATE_MAX_CHANGES = 200
_ERROR_FIELD = re.compile(r"err|crc|drop|discard|collision|runt|giant|frame|overrun|loss|flap")
# Volatile fields that Genie's own exclude lists miss on some platforms.
_VOLATILE = re.compile(
    r"(_pkts|_octets|_rate|_received|_sent|_time|uptime|_age|_timer)$"
    r"|^(chars|pkts|counters|time|age|expires|last)_|^(age|uptime|hold_time|updated)$"
)


_OPS_INTERNAL = {"attributes", "callables", "commands", "connections", "context_manager"} | {
    "device",
    "diff_ignore",
    "maker",
    "ops_schema",
    "raw_data",
}


def _ops_state(ops: Any) -> Any:
    """Return what Genie learned. Most features use .info; platform uses plain attributes."""
    info = getattr(ops, "info", None)
    if info is None:
        info = {k: v for k, v in vars(ops).items() if k not in _OPS_INTERNAL | {"info", "exclude"}}
    return _to_jsonable(info)


def _state_leaves(value: Any, path: tuple = ()) -> Dict[tuple, Any]:
    """Flatten nested state to {path: value}."""
    if isinstance(value, (dict, list)) and value:
        items = value.items() if isinstance(value, dict) else enumerate(value)
        return {
            k: v for key, sub in items for k, v in _state_leaves(sub, path + (str(key),)).items()
        }
    return {path: value}


def _state_compare(before: Any, after: Any, exclude: List[str]) -> Dict[str, Any]:
    """Return changed values, risen error counters, and the names of ignored fields."""
    old, new = _state_leaves(before), _state_leaves(after)
    changes, errors, ignored = [], [], set()
    for path in sorted(old.keys() | new.keys()):
        a, b = old.get(path), new.get(path)
        if a == b and (path in old) == (path in new):
            continue
        name, where = path[-1] if path else "", "/".join(path)
        line = f"{where}: {json.dumps(a)} -> {json.dumps(b)}"
        if path not in old:
            line = f"{where}: added {json.dumps(b)}"
        elif path not in new:
            line = f"{where}: removed (was {json.dumps(a)})"
        numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b))
        if numbers and _ERROR_FIELD.search(name):
            (errors.append(line) if b > a else ignored.add(name))
        elif name in exclude or _VOLATILE.search(name):
            ignored.add(name)
        else:
            changes.append(line)
    return {
        "state": "changed" if changes or errors else "unchanged",
        "changes": changes[:_STATE_MAX_CHANGES],
        "changes_total": len(changes),
        "error_counters_up": errors[:_STATE_MAX_CHANGES],
        "ignored_fields": sorted(ignored),
    }


def _learn_state(device_name: str, features: List[str]) -> Dict[str, Any]:
    """Learn several features over one connection. A failed feature does not stop the rest."""
    device, results = None, {}
    try:
        device = _get_device(device_name)
        for feature in features:
            try:
                ops = device.learn(feature)
                info = _ops_state(ops)
                exclude = [x for x in getattr(ops, "exclude", None) or [] if isinstance(x, str)]
                results[feature] = {"info": info, "exclude": exclude}
            except Exception as exc:
                results[feature] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
                if not device.is_connected():
                    break
        for feature in features:
            results.setdefault(feature, {"error": "not run: the connection was lost"})
        return results
    finally:
        _disconnect_device(device)


def _state_path(device_name: str, name: str) -> Path:
    if not _STATE_NAME.fullmatch(name or "") or not _STATE_NAME.fullmatch(device_name or ""):
        raise ValueError("Names may use letters, digits, '.', '_' and '-', up to 64 characters.")
    return _STATE_DIR / f"{device_name}@{name}.json"


def _state_save(device_name: str, name: str, features: List[str]) -> Dict[str, Any]:
    path = _state_path(device_name, name)
    if path.exists():
        raise ValueError(f"Snapshot '{name}' already exists. Choose a new name.")
    learned = _learn_state(device_name, features)
    states = {
        f: "failed" if "error" in r else "saved" if r["info"] else "empty"
        for f, r in learned.items()
    }
    result = {"device": device_name, "name": name, "features": states}
    failed = {f: r["error"] for f, r in learned.items() if "error" in r}
    if len(failed) == len(learned):
        return {**result, "status": "error", "error": "Nothing was learned.", "failed": failed}
    _STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    taken = time.time()
    data = json.dumps({"device": device_name, "taken": taken, "learned": learned})
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as handle:
        handle.write(data)
    status = "partial" if failed else "completed"
    return {**result, "status": status, "taken": taken, **({"failed": failed} if failed else {})}


def _state_check(device_name: str, name: str) -> Dict[str, Any]:
    path = _state_path(device_name, name)
    if not path.exists():
        raise ValueError(f"No snapshot '{name}' for {device_name}.")
    saved = json.loads(path.read_text())
    before = saved["learned"]
    after = _learn_state(device_name, list(before))
    results = {}
    for feature, old in before.items():
        new = after[feature]
        if "error" in old or "error" in new:
            side = "before" if "error" in old else "after"
            reason = old.get("error") or new.get("error")
            results[feature] = {"state": "unknown", "failed": side, "error": reason}
        elif not old["info"] and not new["info"]:
            results[feature] = {"state": "empty"}
        else:
            results[feature] = _state_compare(old["info"], new["info"], new["exclude"])
    states = {r["state"] for r in results.values()}
    overall = "changed" if "changed" in states else "unchanged"
    if "unknown" in states:
        overall = "incomplete" if overall == "unchanged" else "changed_and_incomplete"
    elif states == {"empty"}:
        overall = "no_data"
    return {
        "status": "completed",
        "device": device_name,
        "name": name,
        "seconds_since_snapshot": round(time.time() - saved["taken"]),
        "overall": overall,
        "results": results,
    }


@_tool(annotations=_RO_REMOTE)
async def pyats_state_snapshot(device_name: str, name: str, features: List[str]) -> str:
    """
    Save a device's learned state before a change, to compare with pyats_state_compare.

    WHEN TO USE:
      Before a change or a maintenance window. The snapshot is a file, so the
      comparison can run later and from another process. Reads only.

    Args:
        device_name: Exact device name.
        name:        A new name, such as "CHG123". An existing one is refused.
        features:    1 to 8 Genie features, such as "interface", "vlan", "stp",
                     "routing", "ospf", "bgp", "lldp", "arp", "platform". Each
                     takes several seconds.

    Returns:
        { "status": "completed|partial|error",
          "features": {"vlan": "saved|empty|failed"}, "failed": {...} }
        "empty" usually means that the feature is not configured.
    """
    tool = "pyats_state_snapshot"
    features = list(dict.fromkeys(features or []))
    if not 1 <= len(features) <= 8 or not all(_STATE_FEATURE.fullmatch(f) for f in features):
        return json.dumps(_err(tool, device_name, None, "Give 1 to 8 Genie feature names."))
    return await _state_tool(tool, _state_save, device_name, name, features)


@_tool(annotations=_RO_REMOTE)
async def pyats_state_compare(device_name: str, name: str) -> str:
    """
    Learn the same features again and compare them with a saved snapshot.

    Args:
        device_name: Exact device name.
        name:        The name used with pyats_state_snapshot.

    Returns:
        { "status": "completed", "overall":
            "unchanged|changed|incomplete|changed_and_incomplete|no_data",
          "results": {"vlan": {"state": "changed", "changes": ["path: a -> b"],
                               "error_counters_up": [...], "ignored_fields": [...]}} }
        Traffic counters and timers are ignored, and their names are listed.
        Error counters that rose are always reported. "unknown" means that a
        feature could not be read, not that it is unchanged.
    """
    return await _state_tool("pyats_state_compare", _state_check, device_name, name)


async def _state_tool(tool: str, action, device_name: str, *args) -> str:
    try:
        result = await _run_in_executor(action, device_name, *args)
    except Exception as exc:
        logger.error("%s failed: %s", tool, exc, exc_info=True)
        return json.dumps(_err(tool, device_name, None, str(exc)), indent=2)
    _log_op(tool, device_name, str(args[0]), result["status"], result.get("error"))
    return json.dumps(result, indent=2)


# ===========================================================================
# NETCONF TOOLS
#
# Changes go through the candidate datastore and a confirmed commit with a
# persist ID (RFC 6241 section 8.4). The device itself undoes the change
# unless it is confirmed in time, so a change that cuts off access is
# recovered. The ID lets a later call, or another process, finish it.
# ===========================================================================
_NETCONF_NS = "{urn:ietf:params:xml:ns:netconf:base:1.0}"
_YANG_KEYS = {"name", "id", "number", "index", "key"}
_NETCONF_MAX_CHARS = 100_000


def _xml_elements(text: str, wrapper: str) -> List[Any]:
    """Parse *text*, without its optional <wrapper>, and return the top-level elements."""
    if re.search(r"<!(DOCTYPE|ENTITY)", text or "", re.IGNORECASE):
        raise ValueError("DTDs and entities are not allowed.")
    parser = etree.XMLParser(resolve_entities=False, no_network=True, remove_blank_text=True)
    # Declare "nc" so that callers can write nc:operation="remove".
    opening = f'<{wrapper} xmlns:nc="{_NETCONF_NS[1:-1]}">'
    root = etree.fromstring(f"{opening}{(text or '').strip()}</{wrapper}>".encode(), parser)
    tops = [e for e in root if isinstance(e.tag, str)]
    if len(tops) == 1 and etree.QName(tops[0]).localname == wrapper:
        tops = [e for e in tops[0] if isinstance(e.tag, str)]
    if not tops:
        raise ValueError(f"The {wrapper} has no XML elements.")
    if any(not etree.QName(e).namespace for e in tops):
        raise ValueError("Each top-level element needs its YANG namespace (xmlns).")
    return tops


def _netconf_guardrails(tops: List[Any]) -> Optional[str]:
    """Refuse operations that replace or remove whole sections of the configuration."""
    for top in tops:
        for element in top.iter():
            operation = element.get(f"{_NETCONF_NS}operation")
            depth = len(list(element.iterancestors())) - len(list(top.iterancestors()))
            if operation == "replace":
                return "operation='replace' is not allowed. Merge or remove single items."
            if operation in ("delete", "remove") and depth < 2:
                name = etree.QName(element).localname
                return f"Removing the whole <{name}> section is not allowed."
    return None


def _netconf_wrap(tops: List[Any], wrapper: str) -> Any:
    root = etree.Element(f"{_NETCONF_NS}{wrapper}")
    root.extend(tops)
    return root


def _netconf_leaves(root: Any) -> List[str]:
    """Flatten a config to 'path = value' lines, so that a diff shows where each value is."""
    lines: List[str] = []

    def walk(element: Any, path: str) -> None:
        children = [c for c in element if isinstance(c.tag, str)]
        if not children:
            text = (element.text or "").strip()
            lines.append(f"{path} = {text}" if text else path)
        names = [etree.QName(c).localname for c in children]
        for child, name in zip(children, names):
            label = name
            first = next((c for c in child if isinstance(c.tag, str)), None)
            if first is not None and not len(first):
                if etree.QName(first).localname in _YANG_KEYS or names.count(name) > 1:
                    label = f"{name}[{(first.text or '').strip()}]"
            walk(child, f"{path}/{label}")

    walk(root, "")
    return sorted(lines)


def _netconf_scope(session: Any, tops: List[Any]) -> Any:
    """
    Return a filter for the whole configuration, or None to read every model.

    IOS XE repeats its configuration in the native, OpenConfig and IETF models.
    The native model has all of it, and reading only that is about ten times faster.
    """
    native = "http://cisco.com/ns/yang/Cisco-IOS-XE-native"
    if session.device.os != "iosxe":
        return None
    tags = {f"{{{native}}}native"} | {top.tag for top in tops}
    scope = _netconf_wrap([etree.Element(tag) for tag in sorted(tags)], "filter")
    scope.set("type", "subtree")
    return scope


def _netconf_config(session: Any, source: str, scope: Any) -> List[str]:
    return _netconf_leaves(session.get_config(source=source, filter=scope).data_ele)


def _netconf_error(exc: Exception) -> str:
    """Return a short message for an <rpc-error>, or the plain exception text."""
    tag = getattr(exc, "tag", None)
    if not tag:
        return str(exc)
    bad = re.search(r"<bad-element>([^<]+)</bad-element>", str(getattr(exc, "info", "") or ""))
    parts = [
        str(tag),
        (getattr(exc, "message", None) or "").strip(),
        f"element {bad[1]}" if bad else "",
        f"at {exc.path.strip()}" if getattr(exc, "path", None) else "",
    ]
    return ", ".join(part for part in parts if part)


def _netconf_diff(before: List[str], after: List[str]) -> List[str]:
    diff = difflib.unified_diff(before, after, lineterm="", n=0)
    return [line for line in list(diff)[2:] if line[0] in "+-"]


def _get_netconf_session(device_name: str):
    """Return a connected NETCONF session from the testbed's 'netconf' connection."""
    device = _load_testbed().devices.get(device_name)
    if not device:
        raise ValueError(
            f"Device '{device_name}' not found in testbed. Use pyats_list_devices for valid names."
        )
    if "netconf" not in (getattr(device, "connections", {}) or {}):
        raise ValueError(
            f"Device '{device_name}' has no 'netconf' connection block in the testbed. "
            "Add connections.netconf with class: yang.connector.Netconf (see README)."
        )
    session = getattr(device, "netconf", None)
    if session is None or not getattr(session, "connected", False):
        device.connect(alias="netconf", via="netconf")
    return device.netconf


def _with_netconf(device_name: str, action) -> Dict[str, Any]:
    """Run action(session) on a NETCONF session that is always closed again."""
    session = None
    try:
        session = _get_netconf_session(device_name)
        return {"device": device_name, **action(session)}
    except Exception as exc:
        logger.error("NETCONF failed on %s: %s", device_name, exc, exc_info=True)
        return {"status": "error", "device": device_name, "error": _netconf_error(exc)}
    finally:
        if session is not None:
            try:
                session.disconnect()
            except Exception as exc:
                logger.warning("Error closing NETCONF to %s: %s", device_name, exc)


def _netconf_get(session: Any, tops: List[Any], source: str) -> Dict[str, Any]:
    query = _netconf_wrap(tops, "filter")
    query.set("type", "subtree")
    if source == "operational":
        reply = session.get(filter=query)
    else:
        reply = session.get_config(source=source, filter=query)
    items = [c for c in reply.data_ele if isinstance(c.tag, str)]
    text = "\n".join(etree.tostring(c, encoding="unicode", pretty_print=True) for c in items)
    if len(text) > _NETCONF_MAX_CHARS:
        return {
            "status": "error",
            "error": f"The result has {len(text)} characters. Limit: {_NETCONF_MAX_CHARS}.",
            "suggestion": "Add list keys or leaf names to the filter.",
        }
    return {"status": "completed" if text else "no_data", "source": source, "data": text}


def _netconf_change(session: Any, tops: List[Any], preview: bool, seconds: int) -> Dict[str, Any]:
    capabilities = " ".join(session.server_capabilities)
    if ":candidate:" not in capabilities or ":confirmed-commit:1.1" not in capabilities:
        return {
            "status": "error",
            "error": "The device does not offer a candidate datastore with confirmed commit.",
            "suggestion": "On IOS XE an administrator can add "
            "'netconf-yang feature candidate-datastore'. NETCONF then restarts.",
        }
    with session.locked("candidate"):
        scope = _netconf_scope(session, tops)
        running = _netconf_config(session, "running", scope)
        if _netconf_config(session, "candidate", scope) != running:
            return {
                "status": "error",
                "error": "Someone has uncommitted edits in the candidate datastore. A commit "
                "would apply them too, so nothing was changed.",
            }
        committed = False
        try:
            session.edit_config(
                target="candidate",
                config=_netconf_wrap(tops, "config"),
                default_operation="merge",
            )
            session.validate(source="candidate")
            diff = _netconf_diff(running, _netconf_config(session, "candidate", scope))
            if not diff:
                return {"status": "no_change", "diff": []}
            if preview:
                return {"status": "preview", "validated": True, "diff": diff}
            change_id = f"pyats-mcp-{secrets.token_hex(8)}"
            session.commit(confirmed=True, timeout=str(seconds), persist=change_id)
            committed = True
        finally:
            if not committed:
                session.discard_changes()
    return {
        "status": "pending",
        "change_id": change_id,
        "undone_unless_kept_within_seconds": seconds,
        "diff": diff,
    }


def _netconf_finish(session: Any, change_id: str, action: str) -> Dict[str, Any]:
    if action == "keep":
        session.commit(persist_id=change_id)
    else:
        session.cancel_commit(persist_id=change_id)
    return {"status": "kept" if action == "keep" else "undone", "change_id": change_id}


async def _netconf_tool(tool: str, device_name: str, detail: str, action) -> str:
    result = await _run_in_executor(_with_netconf, device_name, action)
    _log_op(tool, device_name, detail, result["status"], result.get("error"))
    return json.dumps(result, indent=2)


@_tool(annotations=_RO_REMOTE)
async def pyats_netconf_get(device_name: str, filter_xml: str, source: str = "operational") -> str:
    """
    Read selected YANG data from a device over NETCONF.

    PRECONDITION:
      The device needs NETCONF and a 'netconf' connection block in the testbed:
        connections:
          netconf:
            class: yang.connector.Netconf
            ip: <address>
            port: 830
            credentials: {netconf: {username: ..., password: ...}}
      The connector does not check the SSH host key by default. Set
      'hostkey_verify: true' to check it against ~/.ssh/known_hosts.

    Args:
        device_name: Exact device name.
        filter_xml:  Subtree filter with YANG namespaces. Select list entries by
                     key and name the leaves you need. Results are limited to
                     100,000 characters.
        source:      "operational" (state and running config), "running" or
                     "candidate".

    Returns:
        { "status": "completed|no_data|error", "data": "<xml...>" }
        "no_data" can also mean that the namespace or path is wrong.
    """
    if source not in ("operational", "running", "candidate"):
        return json.dumps(_err("pyats_netconf_get", device_name, None, f"Bad source '{source}'."))
    try:
        tops = _xml_elements(filter_xml, "filter")
    except (ValueError, etree.XMLSyntaxError) as exc:
        return json.dumps(_err("pyats_netconf_get", device_name, None, f"Bad filter: {exc}"))
    return await _netconf_tool(
        "pyats_netconf_get", device_name, source, lambda s: _netconf_get(s, tops, source)
    )


@_tool(annotations=_CHANGE_REMOTE)
async def pyats_netconf_change(
    device_name: str, config_xml: str, preview: bool = True, undo_after_seconds: int = 120
) -> str:
    """
    Preview a NETCONF change, or apply it so that the DEVICE undoes it unless kept.

    WHEN TO USE:
      Changes that could cut off access or need a check before they stay.
      1. Call with preview=true. The device validates the change and the diff
         shows what would change. Nothing is applied.
      2. After approval, call with preview=false. The change is live at once
         and the result has a change_id.
      3. Check the network, then call pyats_netconf_finish with action="keep".
         If nobody does so in time, the device restores the earlier config.

    IMPORTANT:
      An undo or timeout restores the whole configuration from before this
      change, so edits made by others in the meantime are lost too. Keep the
      window short and tell anyone else who is working on the device.
      Nothing is saved to startup-config.

    Args:
        device_name:        Exact device name.
        config_xml:         Config elements with YANG namespaces. They are merged.
                            To remove one item, set nc:operation="remove" on it.
                            Replacing, or removing whole sections, is refused.
        preview:            true (default) applies nothing.
        undo_after_seconds: 30 to 3600 (default 120).

    Returns:
        { "status": "preview|pending|no_change|error", "diff": ["+/path = value"],
          "change_id": "..." }
        If a "preview=false" call fails or times out, the change may still be
        live. The device undoes it at the end of the window.
    """
    tool = "pyats_netconf_change"
    if not 30 <= undo_after_seconds <= 3600:
        return json.dumps(
            _err(tool, device_name, None, "undo_after_seconds must be from 30 to 3600.")
        )
    try:
        tops = _xml_elements(config_xml, "config")
        guard = _netconf_guardrails(tops)
    except (ValueError, etree.XMLSyntaxError) as exc:
        guard = f"Bad config: {exc}"
    if guard:
        return json.dumps(_err(tool, device_name, None, guard))
    return await _netconf_tool(
        tool,
        device_name,
        "preview" if preview else "apply",
        lambda s: _netconf_change(s, tops, preview, undo_after_seconds),
    )


@_tool(annotations=_CHANGE_REMOTE)
async def pyats_netconf_finish(device_name: str, change_id: str, action: str) -> str:
    """
    Keep or undo a pending change made by pyats_netconf_change.

    Args:
        device_name: Exact device name.
        change_id:   The change_id from pyats_netconf_change.
        action:      "keep" makes the change permanent in the running config.
                     "undo" restores the config from before it, right away.

    Returns:
        { "status": "kept|undone|error" }
        An error about the persist-id usually means the time ran out and the
        device already undid the change. Read the config to be sure.
    """
    if action not in ("keep", "undo") or not (change_id or "").strip():
        return json.dumps(
            _err(
                "pyats_netconf_finish",
                device_name,
                None,
                "Give a change_id and action 'keep' or 'undo'.",
            )
        )
    return await _netconf_tool(
        "pyats_netconf_finish",
        device_name,
        f"{action} {change_id}",
        lambda s: _netconf_finish(s, change_id.strip(), action),
    )


def _static_raw() -> Dict[str, Any]:
    if not TESTBED_PATH:
        raise tbb.TestbedBuildError("no static testbed is configured (PYATS_TESTBED_PATH is unset)")
    with open(TESTBED_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _set_active_testbed(name: Optional[str]) -> None:
    """Switch the active testbed and drop connections that belonged to the old one."""
    with _INVENTORY_LOCK:
        if collection.busy or collection.idle:
            raise tbb.TestbedBuildError("release collection leases before switching inventory")
        _dynamic_testbeds.activate(name)
        _testbed_cache.update(tb=None, identity=None)
        with _STATE_LOCK:
            stale = list(_conn_cache.values())
            _conn_cache.clear()
            _config_snapshots.clear()
            _rollback_files.clear()
            _learn_snapshots.clear()
    for entry in stale:
        dev = entry.get("device")
        try:
            if dev and getattr(dev, "is_connected", lambda: False)():
                dev.disconnect()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error disconnecting during testbed switch: %s", exc)


def _device_rows(raw: Dict[str, Any], offset: int, limit: int) -> List[Dict[str, Any]]:
    rows = []
    for name in list(raw.get("devices", {}))[offset : offset + limit]:
        dev = raw["devices"][name]
        conns = dev.get("connections") or {}
        via = (conns.get("defaults") or {}).get("via") or next(
            (k for k in conns if k != "defaults"), None
        )
        c = conns.get(via) or {}
        rows.append(
            {
                "name": name,
                "os": dev.get("os"),
                "type": dev.get("type"),
                "ip": c.get("ip") or c.get("host"),
                "port": c.get("port"),
                "protocol": c.get("protocol"),
                "tags": (dev.get("custom") or {}).get("tags"),
            }
        )
    return rows


def _testbed_summary(entry: "tbb.Entry") -> Dict[str, Any]:
    devs = entry.raw.get("devices", {})
    os_counts: Dict[str, int] = {}
    for d in devs.values():
        os_counts[d.get("os", "?")] = os_counts.get(d.get("os", "?"), 0) + 1
    return {
        "name": entry.name,
        "devices": len(devs),
        "os_counts": os_counts,
        "source": entry.source,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(entry.created)),
        "active": _dynamic_testbeds.active_name == entry.name,
    }


def _fetch_records(
    source: str,
    inventory: Optional[Union[str, List[str]]],
    profile: Optional[str],
    data: Optional[Any],
    file_path: Optional[str],
    fmt: Optional[str],
    rest: Optional[Dict[str, Any]],
    records_path: Optional[str],
    max_devices: int,
) -> List[Dict[str, Any]]:
    """Blocking: fetch + normalize source records. Runs in the executor."""
    if source == "itential_inventory":
        invs = [inventory] if isinstance(inventory, str) else list(inventory or [])
        if not invs:
            raise tbb.TestbedBuildError(
                "inventory is required for source='itential_inventory'; "
                "call pyats_testbed_source_inventories to list them"
            )
        return tbb.fetch_itential(invs, profile, max_devices)
    if source == "catalyst_center":
        return tbb.extract_records({"response": tbb.fetch_catalyst_center(max_devices)}, "response")
    if source in ("netbox", "nautobot"):
        return tbb.extract_records({"results": tbb.fetch_token_api(source, max_devices, query=(rest or {}).get("params"))}, "results")
    if source == "inline":
        if not data:
            raise tbb.TestbedBuildError("data is required for source='inline'")
        # MCP clients may hand structured JSON over as an object/array, not text.
        parsed = data if isinstance(data, (list, dict)) else tbb.parse_payload(data, fmt)
        return tbb.extract_records(parsed, records_path)
    if source == "file":
        if not file_path:
            raise tbb.TestbedBuildError("file_path is required for source='file'")
        dirs = tbb.allowed_dirs(
            [ARTIFACTS_DIR] + ([Path(TESTBED_PATH).parent] if TESTBED_PATH else [])
        )
        return tbb.extract_records(
            tbb.parse_payload(tbb.read_source_file(file_path, dirs), fmt), records_path
        )
    if source == "rest":
        r = dict(rest or {})
        if not r.get("url"):
            raise tbb.TestbedBuildError("rest.url is required for source='rest'")
        return tbb.fetch_rest(
            r["url"],
            params=r.get("params"),
            headers_env=r.get("headers_env"),
            pagination=r.get("pagination"),
            records_path=records_path,
            max_records=max_devices,
            verify_tls=bool(r.get("verify_tls", True)),
        )
    raise tbb.TestbedBuildError(
        f"unknown source {source!r}; use itential_inventory, netbox, nautobot, "
        "catalyst_center, inline, file or rest"
    )


@_tool(annotations=_RO)
async def pyats_testbed_sources() -> str:
    """
    Show which testbed sources this server can build from, and the active testbed.

    WHEN TO USE:
      Call first when asked to build a testbed dynamically. It tells you which
      sources are configured on the server (credentials live in server env
      vars, never in tool arguments), which Itential profiles exist, and
      which hosts/directories the generic rest/file sources may touch.

    Returns:
        {"status": "completed", "active": "<name>|static|none",
         "sources": {...}, "itential_profiles": [...], "mapping_presets": [...]}
    """
    try:
        e = os.environ
        profiles = sorted(
            {
                m.group(1).lower()
                for k in e
                if (m := re.match(r"^ITENTIAL_([A-Z0-9_]+)_URL$", k)) and e[k]
            }
        )
        active = _dynamic_testbeds.active_name or ("static" if TESTBED_PATH else "none")
        payload = {
            "status": "completed",
            "active": active,
            "dynamic_testbeds": _dynamic_testbeds.names(),
            "sources": {
                "itential_inventory": {
                    "configured": bool(e.get("PLATFORM_URL")) or bool(profiles),
                    "default_platform": e.get("PLATFORM_URL", "").split("//")[-1] or None,
                },
                "netbox": {"configured": bool(e.get("NETBOX_URL") and e.get("NETBOX_TOKEN"))},
                "nautobot": {"configured": bool(e.get("NAUTOBOT_URL") and e.get("NAUTOBOT_TOKEN"))},
                "catalyst_center": {
                    "configured": bool(
                        e.get("CATALYST_CENTER_URL") and e.get("CATALYST_CENTER_USERNAME")
                    )
                },
                "inline": {"configured": True, "formats": ["csv", "json", "yaml", "xml"]},
                "file": {
                    "configured": True,
                    "allowed_dirs": [str(p) for p in tbb.allowed_dirs([ARTIFACTS_DIR])],
                },
                "rest": {"configured": True, "allowed_hosts": sorted(tbb.allowed_hosts())},
            },
            "itential_profiles": profiles,
            "mapping_presets": sorted(tbb.PRESETS),
        }
        _log_op("pyats_testbed_sources", None, "list", "completed")
        return json.dumps(payload, indent=2)
    except Exception as exc:
        logger.error("pyats_testbed_sources failed: %s", exc, exc_info=True)
        return json.dumps(_err("pyats_testbed_sources", None, None, str(exc)), indent=2)


@_tool(annotations=_RO_REMOTE)
async def pyats_testbed_source_inventories(profile: Optional[str] = None) -> str:
    """
    List the Itential Inventory Manager inventories available as testbed sources.

    WHEN TO USE:
      Before pyats_testbed_build(source="itential_inventory") when you do not
      know the inventory name. Shows node counts and tags so you can size and
      filter the build.

    Args:
        profile: Optional named Itential Platform (reads ITENTIAL_<PROFILE>_URL
                 etc.). Omit to use the default PLATFORM_URL.
    """
    try:
        cl = tbb.ItentialClient(profile)
        invs = await _run_in_executor(cl.list_inventories)
        return json.dumps(
            {
                "status": "completed",
                "platform": cl.cfg["URL"].split("//")[-1],
                "inventories": [
                    {
                        "name": i["name"],
                        "nodes": i.get("nodeCount"),
                        "tags": i.get("tags", [])[:10],
                        "tags_total": len(i.get("tags", [])),
                        "description": i.get("description", ""),
                    }
                    for i in invs
                ],
            },
            indent=2,
        )
    except tbb.TestbedBuildError as exc:
        return json.dumps(_err("pyats_testbed_source_inventories", None, None, str(exc)), indent=2)
    except Exception as exc:
        logger.error("pyats_testbed_source_inventories failed: %s", exc, exc_info=True)
        return json.dumps(
            _err(
                "pyats_testbed_source_inventories",
                None,
                None,
                f"{type(exc).__name__}: {exc}",
                "Check the Platform URL/credentials configured on the server.",
            ),
            indent=2,
        )


@_tool(annotations=_BUILD)
async def pyats_testbed_build(
    name: str,
    source: str = "itential_inventory",
    inventory: Optional[Union[str, List[str]]] = None,
    profile: Optional[str] = None,
    data: Optional[Any] = None,
    file_path: Optional[str] = None,
    format: str = "auto",
    rest: Optional[Dict[str, Any]] = None,
    preset: Optional[str] = None,
    records_path: Optional[str] = None,
    mapping: Optional[Dict[str, Any]] = None,
    filters: Optional[Dict[str, Any]] = None,
    tags: Optional[List[str]] = None,
    os_map: Optional[Dict[str, str]] = None,
    default_os: Optional[str] = None,
    default_protocol: str = "ssh",
    default_port: int = 22,
    credentials: Optional[Dict[str, Any]] = None,
    max_devices: int = 5000,
    merge_with: Optional[str] = None,
    activate: bool = False,
    dry_run: bool = False,
) -> str:
    """
    Build a pyATS testbed in memory from an inventory source and (optionally)
    make every other tool use it. No YAML file is written.

    SOURCES (source=):
      itential_inventory  Itential Inventory Manager (set inventory=<name or list>;
                          profile=<name> picks a non-default Platform, e.g. devstack)
      netbox / nautobot   DCIM devices via NETBOX_URL/NETBOX_TOKEN (server env)
      catalyst_center     Network devices via CATALYST_CENTER_URL/_USERNAME/_PASSWORD
      inline              csv/json/yaml/xml text in `data` (format auto-detected)
      file                a file under an allowed source directory (file_path)
      rest                any JSON REST API: rest={"url":..., "params":{...},
                          "headers_env":{"Authorization":"ENV_VAR_NAME"},
                          "pagination":{"type":"next_url|offset|page", ...}}
                          Host must be allowed (see pyats_testbed_sources).
      netbox/nautobot     rest={"params":{...}} is sent as server-side API filters,
                          e.g. {"name":"SW1"} or {"site":"montreal","role":"oob"}.
                          Use it on large inventories: the max_devices cap applies
                          before any client-side filter.

    MAPPING (how a record becomes a device) — presets cover the named sources;
    for inline/file/rest set preset=<name> (e.g. "netbox") or pass mapping:
      {"name":"hostname", "ip":"mgmt.address", "os":"platform",
       "port":"ssh_port", "type":"role", "platform":..., "model":..., "series":...,
       "custom":{"site":"site.name"}}
    Each value is a dotted path ("a.b[0].c", "tags[*].slug"), a template
    ("{site}-{name}"), "literal:xyz", or {"path":..,"map":{..},"default":..,"regex":..}.
    `os` values are normalized to pyATS names (IOS-XE->iosxe, NX-OS->nxos,
    frr->linux, ...); use os_map={"vendor value":"pyats os"} for others, or
    default_os when the source has no platform field.

    FILTERS: filters={"include":[{"field":"tags","contains":"leaf"}],
      "exclude":[{"field":"os","equals":"x"}]}; ops: equals|in|contains|regex.
    `tags` is shorthand for an include rule on the record's tags.

    CREDENTIALS: never pass secrets. Devices reference server env vars:
      credentials={"username_env":"LAB_USER","password_env":"LAB_PASS","enable_env":"LAB_ENABLE"}
      (defaults PYATS_DEVICE_USERNAME/_PASSWORD/_ENABLE_PASSWORD) or
      credentials={"from":"static"} to reuse the static testbed's credentials block.

    MODES: dry_run=True previews without storing. merge_with="static" (or the
    name of another dynamic testbed) adds those devices too (existing names win).
    activate=True switches all tools to this testbed immediately; otherwise
    call pyats_testbed_activate. Existing device connections are dropped on a
    switch. Run pyats_testbed_validate afterwards (optionally with reachability).

    Returns a summary: devices built/skipped (with reasons), OS counts, warnings,
    unresolved credential env vars, and a sample of devices.
    """
    tool = "pyats_testbed_build"
    try:
        if not tbb.NAME_RE.match(name):
            raise tbb.TestbedBuildError("name must match [A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
        max_devices = max(1, min(int(max_devices), 20000))
        preset_name = preset or (source if source in tbb.PRESETS else "generic")
        if preset_name not in tbb.PRESETS:
            raise tbb.TestbedBuildError(
                f"unknown preset {preset_name!r}; choose from {sorted(tbb.PRESETS)}"
            )
        pre = tbb.PRESETS[preset_name]

        merged_map = {**pre["mapping"], **(mapping or {})}
        if mapping and "custom" in mapping and "custom" in pre["mapping"]:
            merged_map["custom"] = {**pre["mapping"]["custom"], **mapping["custom"]}
        flt: Dict[str, Any] = {
            "include": list((pre.get("filters") or {}).get("include", []))
            + list((filters or {}).get("include", [])),
            "exclude": list((pre.get("filters") or {}).get("exclude", []))
            + list((filters or {}).get("exclude", [])),
        }
        if tags:
            flt["include"].append({"field": "tags", "in": list(tags)})

        records = await _run_in_executor(
            _fetch_records,
            source,
            inventory,
            profile,
            data,
            file_path,
            format,
            rest,
            records_path or pre.get("records_path"),
            max_devices,
        )
        total_fetched = len(records)
        records = tbb.apply_filters(records, flt)
        if not records:
            raise tbb.TestbedBuildError(
                f"{total_fetched} record(s) fetched but none passed the filters"
            )

        needs_static = (credentials or {}).get("from") == "static" or merge_with == "static"
        static_raw = _static_raw() if needs_static else None
        creds = tbb.build_credentials(credentials, static_raw)
        raw, report = tbb.build_testbed(
            records,
            merged_map,
            name=name,
            credentials=creds,
            os_map=os_map,
            default_os=default_os,
            default_protocol=default_protocol,
            default_port=default_port,
            max_devices=max_devices,
        )
        report["records_fetched"] = total_fetched

        if merge_with:
            base = static_raw if merge_with == "static" else _dynamic_testbeds.get(merge_with).raw
            raw, clashes = tbb.merge_raw(base, raw, name)
            report["merged_with"] = merge_with
            report["name_clashes_kept_from_base"] = clashes[:20]

        src_meta = {
            "source": source,
            "preset": preset_name,
            "inventory": inventory,
            "profile": profile,
        }
        if not dry_run:
            entry = _dynamic_testbeds.put(name, raw, src_meta)
            if activate:
                _set_active_testbed(name)
            summary = _testbed_summary(entry)
        else:
            summary = {"name": name, "devices": len(raw["devices"]), "stored": False}

        unresolved = tbb.unresolved_env(raw)
        warnings = list(report.get("warnings", []))
        if unresolved:
            warnings.append(
                f"credential env var(s) not set on the server: {unresolved}. "
                "Devices will fail to log in until they are set."
            )
        _log_op(tool, None, f"{source}:{inventory or ''}", "completed")
        return json.dumps(
            {
                "status": "completed",
                "testbed": summary,
                "report": {**report, "warnings": warnings},
                "unresolved_env": unresolved,
                "sample_devices": _device_rows(raw, 0, 5),
                "next_steps": (
                    ["pyats_testbed_activate(name)"] if not (activate or dry_run) else []
                )
                + ["pyats_testbed_validate(name, check_reachability=True)"],
            },
            indent=2,
        )
    except tbb.TestbedBuildError as exc:
        return json.dumps(_err(tool, None, source, str(exc)), indent=2)
    except Exception as exc:
        logger.error("%s failed: %s", tool, exc, exc_info=True)
        return json.dumps(
            _err(
                tool,
                None,
                source,
                f"{type(exc).__name__}: {exc}",
                "Check the source configuration on the server.",
            ),
            indent=2,
        )


@_tool(annotations=_RO)
async def pyats_testbed_list() -> str:
    """List the in-memory dynamic testbeds, which one is active, and the static testbed."""
    try:
        entries = [_testbed_summary(_dynamic_testbeds.get(n)) for n in _dynamic_testbeds.names()]
        return json.dumps(
            {
                "status": "completed",
                "active": _dynamic_testbeds.active_name or ("static" if TESTBED_PATH else "none"),
                "static": {"path": TESTBED_PATH or None},
                "dynamic": entries,
            },
            indent=2,
        )
    except Exception as exc:
        return json.dumps(_err("pyats_testbed_list", None, None, str(exc)), indent=2)


@_tool(annotations=_RO)
async def pyats_testbed_get(
    name: str, device: Optional[str] = None, offset: int = 0, limit: int = 50, as_yaml: bool = False
) -> str:
    """
    Inspect a dynamic testbed: a page of device rows, one device in full
    (device=<name>), or the page as pyATS YAML (as_yaml=True). Contains only
    %ENV{} credential references — never secrets.
    """
    try:
        entry = _dynamic_testbeds.get(name)
        raw = entry.raw
        if device:
            if device not in raw["devices"]:
                raise tbb.TestbedBuildError(f"device {device!r} not in testbed {name!r}")
            return json.dumps(
                {"status": "completed", "device": device, "definition": raw["devices"][device]},
                indent=2,
            )
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        if as_yaml:
            page = {n: raw["devices"][n] for n in list(raw["devices"])[offset : offset + limit]}
            doc = {"testbed": raw.get("testbed", {}), "devices": page}
            return json.dumps(
                {
                    "status": "completed",
                    "yaml": yaml.safe_dump(doc, sort_keys=False),
                    "offset": offset,
                    "limit": limit,
                    "total_devices": len(raw["devices"]),
                },
                indent=2,
            )
        return json.dumps(
            {
                "status": "completed",
                **_testbed_summary(entry),
                "offset": offset,
                "limit": limit,
                "rows": _device_rows(raw, offset, limit),
            },
            indent=2,
        )
    except Exception as exc:
        return json.dumps(_err("pyats_testbed_get", device, name, str(exc)), indent=2)


@_tool(annotations=_STATEFUL)
async def pyats_testbed_activate(name: str) -> str:
    """
    Make a dynamic testbed the one every pyATS tool operates on (list devices,
    show commands, configure, learn, ...). Use name="static" to return to the
    PYATS_TESTBED_PATH testbed. Open device connections from the previous
    testbed are closed.
    """
    try:
        if name == "static":
            if not TESTBED_PATH:
                raise tbb.TestbedBuildError("no static testbed configured on this server")
            _set_active_testbed(None)
            devices = len(_load_testbed().devices)
        else:
            _set_active_testbed(name)
            devices = len(_dynamic_testbeds.get(name).raw["devices"])
        _log_op("pyats_testbed_activate", None, name, "completed")
        return json.dumps({"status": "completed", "active": name, "devices": devices}, indent=2)
    except Exception as exc:
        return json.dumps(_err("pyats_testbed_activate", None, name, str(exc)), indent=2)


@_tool(annotations=_DELETE)
async def pyats_testbed_delete(name: str) -> str:
    """Delete a dynamic testbed and its file. If active, restore the static testbed."""
    try:
        was_active = _dynamic_testbeds.active_name == name
        if was_active:
            _set_active_testbed(None)
        _dynamic_testbeds.delete(name)
        _log_op("pyats_testbed_delete", None, name, "completed")
        return json.dumps(
            {"status": "completed", "deleted": name, "reverted_to_static": was_active}, indent=2
        )
    except Exception as exc:
        return json.dumps(_err("pyats_testbed_delete", None, name, str(exc)), indent=2)


def _validate_testbed(
    name: str, devices: Optional[List[str]], check_reachability: bool
) -> Dict[str, Any]:
    entry = _dynamic_testbeds.get(name)
    raw = entry.raw
    result: Dict[str, Any] = {"status": "completed", "name": name, "devices": len(raw["devices"])}
    try:
        tb = loader.load(json.loads(json.dumps(raw)))
        result["pyats_schema"] = f"ok ({len(tb.devices)} devices loaded)"
    except Exception as exc:  # noqa: BLE001
        result["pyats_schema"] = f"FAILED: {type(exc).__name__}: {exc}"
        result["status"] = "invalid"
    unresolved = tbb.unresolved_env(raw)
    result["credential_env"] = {"referenced": tbb.env_refs(raw), "unset_on_server": unresolved}
    if unresolved and result["status"] == "completed":
        result["status"] = "warning"
    if check_reachability:
        result["reachability"] = tbb.tcp_probe(raw, devices)
    return result


@_tool(annotations=_RO_REMOTE)
async def pyats_testbed_validate(
    name: str, check_reachability: bool = False, devices: Optional[List[str]] = None
) -> str:
    """
    Validate a dynamic testbed: (1) it loads under the real pyATS schema,
    (2) every %ENV{} credential variable is set on the server, and optionally
    (3) a TCP connect to each device's management address/port (no login,
    nothing sent). Use `devices` to probe a subset of a large testbed.
    """
    try:
        res = await _run_in_executor(_validate_testbed, name, devices, check_reachability)
        return json.dumps(res, indent=2)
    except tbb.TestbedBuildError as exc:
        return json.dumps(_err("pyats_testbed_validate", None, name, str(exc)), indent=2)
    except Exception as exc:
        logger.error("pyats_testbed_validate failed: %s", exc, exc_info=True)
        return json.dumps(
            _err("pyats_testbed_validate", None, name, f"{type(exc).__name__}: {exc}"), indent=2
        )


# ===========================================================================
# PHYSICAL LAYER, PARSER DISCOVERY AND DIAGNOSTIC BUNDLES
# ===========================================================================

_TDR_TEST = ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True
)

# One physical port. No ranges, lists, VLANs, port-channels or extra words: the
# value is placed in an exec command.
_PHYSICAL_PORT_RE = re.compile(r"[A-Za-z][A-Za-z-]{1,30} ?\d{1,3}(?:/\d{1,3}){1,3}")
_TDR_PAIR_RE = re.compile(r"[A-D]|\d-\d")
_TDR_REMOTE_RE = re.compile(r"(?:Pair [A-D]|N/A|Unknown)", re.IGNORECASE)
_TDR_POLL_SECONDS = 2.0


def _physical_port(interface: str) -> Optional[str]:
    """Return a safe physical port name, or None."""
    name = (interface or "").strip()
    return name if _PHYSICAL_PORT_RE.fullmatch(name) else None


def _tdr_number(value: Any) -> Optional[int]:
    match = re.fullmatch(r"(\d+)m?", str(value or ""))
    return int(match.group(1)) if match else None


def _summarize_tdr(parsed: Any) -> Optional[Dict[str, Any]]:
    """
    Normalise Genie's TDR output, or return None when it cannot be trusted.

    Genie releases before the parser rewrite put text such as
    "meters Pair A      Normal" in the status field instead of failing, so the
    values are checked here rather than assumed to be right.
    """
    ports = parsed.get("interface") if isinstance(parsed, dict) else None
    if not isinstance(ports, dict) or len(ports) != 1:
        return None
    port, data = next(iter(ports.items()))
    pairs = {}
    for pair, row in (data.get("pairs") or {}).items():
        status = " ".join(str(row.get("status", "")).split())
        remote = str(row.get("remote_pair", ""))
        if (
            not _TDR_PAIR_RE.fullmatch(str(pair))
            or not _TDR_REMOTE_RE.fullmatch(remote)
            or not status
            or "meters" in status.lower()
            or "pair " in status.lower()
        ):
            return None
        pairs[pair] = {
            "status": status,
            "length_m": _tdr_number(row.get("length")),
            "tolerance_m": _tdr_number(row.get("tolerance")),
            "remote_pair": None if remote.upper() == "N/A" else remote,
        }
    if not pairs:
        return None

    states = {row["status"].lower() for row in pairs.values()}
    faults = [name for name, row in pairs.items() if row["status"].lower() != "normal"]
    if "not completed" in states:
        verdict = "incomplete"
    elif not faults:
        verdict = "normal"
    elif states == {"open"} and all(
        row["length_m"] is not None and row["length_m"] <= (row["tolerance_m"] or 0)
        for row in pairs.values()
    ):
        verdict = "open_at_port"
    else:
        verdict = "fault"
    ran_at = " ".join(str(data[k]) for k in ("date", "time") if data.get(k))
    return {
        "interface": port,
        "speed": data.get("speed"),
        "last_run": ran_at or None,
        "verdict": verdict,
        "fault_pairs": [] if verdict == "incomplete" else faults,
        "pairs": pairs,
    }


def _read_tdr(device, port: str) -> Dict[str, Any]:
    """Read the switch's stored TDR result once."""
    raw = _read_cli(device, f"show cable-diagnostics tdr interface {port}")
    text = clean_output(raw) if isinstance(raw, str) else ""
    if re.search(r"never run", text, re.IGNORECASE):
        return {"state": "never_run", "raw": text}
    if text.lstrip().startswith("%"):
        return {"state": "rejected", "raw": text}
    try:
        parsed = _parse_capture(device, f"show cable-diagnostics tdr interface {port}", raw)
    except Exception as exc:
        return {"state": "unparsed", "raw": text, "parse_error": type(exc).__name__[:80]}
    summary = _summarize_tdr(parsed)
    if summary is None:
        return {"state": "unparsed", "raw": text, "parse_error": "UnexpectedParserValues"}
    return {"state": "result", "result": summary}


def _port_status(device, port: str) -> Optional[str]:
    """Return the port's status word (connected, notconnect, ...) or None if unknown."""
    captured = _read_once(device, f"show interfaces {port} status")
    ports = captured["output"].get("interfaces") if captured["parsed"] else None
    if not isinstance(ports, dict) or len(ports) != 1:
        return None
    return next(iter(ports.values())).get("status")


def _execute_cable_diagnostics(
    device_name: str, port: str, run_test: bool, allow_link_disruption: bool, timeout: int
) -> Dict[str, Any]:
    base = {"device": device_name, "interface": port, "test_started": False}
    device = None
    try:
        device = _get_device(device_name)
        if getattr(device, "os", None) not in ("iosxe", "ios"):
            return {**base, "status": "error", "error": "TDR is supported here for IOS and IOS XE."}
        _enable(device)
        before = _read_tdr(device, port)
        if before["state"] == "rejected":
            return {**base, "status": "error", "error": "The port does not support TDR.", **before}
        if not run_test:
            return {**base, "status": "completed", **before}

        link = _port_status(device, port)
        base["link_status_before"] = link
        if link != "notconnect" and not allow_link_disruption:
            return {
                **base,
                "status": "confirmation_required",
                "error": f"Port status is {link or 'unknown'}. TDR can drop the link.",
                "suggestion": "Get approval, then repeat with allow_link_disruption=true.",
            }

        command = f"test cable-diagnostics tdr interface {port}"
        base["test_started"] = True
        reply = clean_output(str(_read_cli(device, command)))
        if re.search(r"^\s*%", reply, re.MULTILINE):
            return {
                **base,
                "status": "error",
                "error": "The device rejected the test.",
                "raw": reply,
            }

        # The switch lists the port as "Not Completed" until every pair is
        # measured. That took about 13 seconds on a Catalyst 9300, so poll.
        previous = before.get("result", {}).get("last_run")
        started = time.monotonic()
        while True:
            now = _read_tdr(device, port)
            result = now.get("result", {})
            fresh = result.get("last_run") is None or result["last_run"] != previous
            if now["state"] == "unparsed":
                return {**base, "status": "completed", **now}
            if now["state"] == "result" and fresh and result["verdict"] != "incomplete":
                elapsed = round(time.monotonic() - started, 1)
                return {**base, "status": "completed", "elapsed_seconds": elapsed, **now}
            if time.monotonic() - started >= timeout:
                return {
                    **base,
                    "status": "incomplete",
                    "error": f"No finished result after {timeout}s. Do not start it again yet.",
                    "suggestion": "Call again with run_test=false to read the result.",
                    **now,
                }
            time.sleep(_TDR_POLL_SECONDS)
    except Exception as exc:
        return {
            **base,
            "status": "error",
            "error": type(exc).__name__,
            "outcome_unknown": base["test_started"],
        }
    finally:
        _disconnect_device(device)


@_tool(annotations=_TDR_TEST)
async def pyats_cable_diagnostics(
    device_name: str,
    interface: str,
    run_test: bool = False,
    allow_link_disruption: bool = False,
    timeout: int = 45,
) -> str:
    """
    Read or run a copper cable test (TDR) on one switch port, as structured JSON.

    WHEN TO USE:
      A copper port is down, flapping, erroring or stuck at a low speed and you
      need to know whether the cable is at fault and roughly where.
      Copper ports on IOS and IOS XE switches only; not fibre or virtual devices.

    SAFETY:
      The default only reads the last stored result. run_test=true starts a new
      test, which CAN DROP THE LINK for a few seconds. Unless the port is
      'notconnect', it is refused until allow_link_disruption=true. Set that only
      after the user has approved the interruption on that exact port.

    Args:
        device_name:           Exact device name.
        interface:             One physical port, e.g. 'Gi1/0/37'. No ranges.
        run_test:              Start a new test and wait for it (default false).
        allow_link_disruption: Approve testing a port that may be in use.
        timeout:               Seconds to wait for the result (15-120).

    Returns:
        { "status": "completed", "state": "result", "result": { "verdict":
          "normal|open_at_port|fault|incomplete", "fault_pairs": [...],
          "last_run": "...", "pairs": { "A": { "status", "length_m",
          "tolerance_m", "remote_pair" } } } }
        "open_at_port" (every pair open at about 0 m) usually means no cable is
        plugged in. Compare "last_run" with the device clock when reading an old
        result. Other statuses: confirmation_required, incomplete, error.
    """
    tool = "pyats_cable_diagnostics"
    port = _physical_port(interface)
    if port is None:
        message = "interface must be one physical port such as 'Gi1/0/37'."
        return json.dumps(_err(tool, device_name, interface, message), indent=2)
    result = await _run_in_executor(
        _execute_cable_diagnostics,
        device_name,
        port,
        run_test,
        allow_link_disruption,
        min(max(timeout, 15), 120),
    )
    action = "test" if result["test_started"] else "show"
    _log_op(
        tool,
        device_name,
        f"{action} cable-diagnostics tdr interface {port}",
        result["status"],
        result.get("error"),
    )
    return json.dumps(result, indent=2)


_parser_index: Optional[List[Dict[str, Any]]] = None


def _load_parser_index() -> List[Dict[str, Any]]:
    """Flatten the parser catalogue that ships with the installed Genie release."""
    global _parser_index
    if _parser_index is None:
        import genie.libs.parser as package

        catalogue = json.loads((Path(package.__file__).parent / "parsers.json").read_text())
        rows: Dict[tuple, Dict[str, Any]] = {}

        def walk(command, os_name, node):
            if node.get("class"):
                rows.setdefault(
                    (command, os_name),
                    {
                        "command": command,
                        "os": os_name,
                        "parser": node["class"],
                        "schema": node.get("schema"),
                    },
                )
            for child in (node.get("folders") or {}).values():
                walk(command, os_name, child)

        for command, entry in catalogue.items():
            if not isinstance(entry, dict):  # catalogue metadata, not a command
                continue
            for os_name, node in (entry.get("folders") or {}).items():
                walk(command, os_name, node)
        _parser_index = list(rows.values())
    return _parser_index


def _search_parsers(
    query: str, os_name: Optional[str], device_name: Optional[str], limit: int, schema: bool
) -> Dict[str, Any]:
    if device_name:
        device = _descriptions(_load_testbed()).get(device_name)
        if device is None:
            raise ValueError(f"Device '{device_name}' not found in testbed.")
        os_name = getattr(device, "os", None)
    words = re.findall(r"[a-z0-9]+", query.lower())
    if not words:
        raise ValueError("query must contain a word to search for.")

    scored = []
    for row in _load_parser_index():
        if os_name and row["os"] != os_name.lower():
            continue
        tokens = re.findall(r"[a-z0-9]+", row["command"].lower())
        exact = sum(word in tokens for word in words)
        partial = sum(any(t.startswith(word) for t in tokens) for word in words)
        if partial < len(words):
            continue
        first = min(i for i, t in enumerate(tokens) if any(t.startswith(w) for w in words))
        scored.append((-exact, first, len(tokens), row["command"], row["os"], row))
    scored.sort(key=lambda item: item[:5])
    keys = ("command", "os", "parser") + (("schema",) if schema else ())
    return {
        "status": "completed",
        "query": query,
        "os": os_name,
        "total_matches": len(scored),
        "matches": [{key: item[5][key] for key in keys} for item in scored[:limit]],
    }


@_tool(annotations=_RO)
async def pyats_search_parsers(
    query: str,
    os: Optional[str] = None,
    device_name: Optional[str] = None,
    limit: int = 20,
    include_schema: bool = False,
) -> str:
    """
    Search the installed Genie library for commands that return structured JSON.

    WHEN TO USE:
      Before pyats_run_show_command, when you are unsure of the exact command or
      whether its output will be parsed. Genie ships thousands of parsers.
      Nothing is sent to any device.

    Args:
        query:          Words that must all appear in the command, e.g. 'power inline'.
        os:             Limit to one OS, e.g. 'iosxe', 'nxos', 'iosxr', 'junos'.
        device_name:    Use this testbed device's OS instead.
        limit:          Maximum matches to return (1-50).
        include_schema: Also return the output schema. Use with a small limit.

    Returns:
        { "status": "completed", "total_matches": 9,
          "matches": [ {"command": "show power inline {interface}", "os": "iosxe",
                        "parser": "ShowPowerInline"} ] }
        Replace {placeholders} before running. Some parsers match commands that
        pyats_run_show_command refuses, such as those containing a pipe.
    """
    tool = "pyats_search_parsers"
    try:
        result = await _run_in_executor(
            _search_parsers, query, os, device_name, min(max(limit, 1), 50), include_schema
        )
        _log_op(tool, device_name, query, "completed")
        return json.dumps(result, indent=2)
    except Exception as exc:
        return json.dumps(_err(tool, device_name, query, str(exc)), indent=2)


# Every command has an IOS XE Genie parser; test_pyats_diagnostics.py checks that.
_BUNDLES: Dict[str, List[str]] = {
    "interface": [
        "show interfaces {interface}",
        "show interfaces {interface} status",
        "show interfaces {interface} counters errors",
        "show interfaces {interface} transceiver detail",
        "show power inline {interface}",
    ],
    "layer2": [
        "show spanning-tree summary",
        "show spanning-tree inconsistentports",
        "show etherchannel summary",
        "show interfaces trunk",
        "show interfaces status err-disabled",
        "show errdisable recovery",
    ],
    "hardware": [
        "show environment all",
        "show inventory",
        "show switch",
        "show redundancy",
        "show diagnostic post",
    ],
    "platform_health": [
        "show environment all",
        "show environment power all",
        "show environment fan",
        "show platform software status control-processor brief",
        "show logging onboard switch active uptime",
        "show logging onboard switch active temperature",
    ],
    "stack": [
        "show switch detail",
        "show switch stack-ports summary",
        "show switch stack-ring speed",
        "show redundancy states",
        "show stack-power budgeting",
        "show stack-power detail",
        "show stackwise-virtual",
    ],
    "licensing": [
        "show clock",
        "show ntp status",
        "show license summary",
        "show license usage",
        "show license status",
        "show license authorization",
    ],
    "eem": [
        "show event manager policy registered",
        "show event manager history events",
        "show event manager statistics policy",
        "show event manager policy active",
        "show event manager policy pending",
        "show event manager environment all",
    ],
    "forwarding": [
        "show platform hardware fed switch active fwd-asic resource tcam utilization",
        "show platform hardware fed switch active fwd-asic resource utilization",
        "show platform software fed switch active ip route summary",
        "show platform software object-manager switch active f0 statistics",
        "show platform hardware fed switch active fwd-asic drops exceptions",
        "show platform software fed switch active punt cpuq rates",
        "show platform hardware fed switch active qos queue stats internal cpu policer",
    ],
    "upgrade": [
        "show version",
        "show boot",
        "show install summary",
        "show install rollback",
        "show file systems",
        "show platform",
        "show redundancy states",
        "show issu state detail",
    ],
    "capacity": [
        "show processes cpu sorted",
        "show processes memory sorted",
        "show platform resources",
        "show platform hardware fed switch active fwd-asic resource tcam utilization",
    ],
    "access_security": [
        "show authentication sessions",
        "show device-tracking database",
        "show macsec summary",
        "show mka sessions",
    ],
}


def _execute_bundle(device_name: str, commands: List[str]) -> Dict[str, Any]:
    device = None
    try:
        device = _get_device(device_name)
        if getattr(device, "os", None) != "iosxe":
            return {
                "status": "error",
                "device": device_name,
                "error": "Diagnostic bundles are defined for IOS XE only.",
                "suggestion": "Use pyats_search_parsers to find commands for this OS.",
            }
        results = {}
        for command in commands:
            try:
                captured = _read_once(device, command)
            except CollectionRefused:
                raise
            except Exception as exc:
                results[command] = {"state": "failed", "error": type(exc).__name__}
                if not device.is_connected():
                    break
                continue
            if captured["parsed"]:
                results[command] = {"state": "parsed", "output": captured["output"]}
            elif captured["parse_error"] in ("EmptyOutput", "SchemaEmptyParserError"):
                # Usually "nothing to report", but keep the text so it can be checked.
                results[command] = {"state": "no_data", "output": captured["output"]}
            else:
                results[command] = {"state": "raw", **captured}
        for command in commands:
            results.setdefault(command, {"state": "not_run"})
        states = [row["state"] for row in results.values()]
        gaps = sum(state in ("failed", "not_run") for state in states)
        return {
            "status": "error" if gaps == len(states) else "partial" if gaps else "completed",
            "device": device_name,
            "summary": {state: states.count(state) for state in sorted(set(states))},
            "results": results,
        }
    except CollectionRefused:
        raise
    except Exception as exc:
        return {"status": "error", "device": device_name, "error": type(exc).__name__}
    finally:
        _disconnect_device(device)


@_tool(annotations=_RO_REMOTE)
async def pyats_diagnostic_bundle(
    device_name: str, bundle: str, interface: Optional[str] = None
) -> str:
    """
    Run a fixed set of related show commands over one connection (IOS XE).

    WHEN TO USE:
      To collect the usual evidence for one kind of problem in a single call.
      Read-only. For a cable test use pyats_cable_diagnostics.

    BUNDLES:
      interface        one port: state, errors, optics, PoE (needs interface)
      layer2           spanning tree, port-channels, trunks, err-disabled ports
      hardware         power, fans, temperature, inventory, stack, POST
      platform_health  power, fans, sensors, CPU and memory, reset and
                       temperature history (Catalyst switches). Compare the
                       power sources: a parser can omit a supply with no input
      stack            members, stack ports, ring, redundancy, StackPower and
                       StackWise Virtual. Take port state from 'show switch
                       detail': the port summary can parse as no_data when
                       ports are down
      licensing        licenses in use, enforcement, transport and reporting
                       deadlines. "IN USE" does not mean reporting is current:
                       compare the deadline with the device clock
      eem              Embedded Event Manager policies, run history,
                       statistics, running and queued jobs, and variables
      forwarding       Catalyst 9000 ASIC tables, routes installed in hardware,
                       pending or failed objects, ASIC drops and CPU queues.
                       Reads the active switch only
      upgrade          software, boot settings, uncommitted install state,
                       free space, members and ISSU support before an upgrade
      capacity         CPU, memory, platform resources, TCAM
      access_security  802.1X/MAB sessions, device tracking, MACsec

    Args:
        device_name: Exact device name.
        bundle:      One of the names above.
        interface:   One physical port, only for the 'interface' bundle.

    Returns:
        { "status": "completed|partial|error", "summary": {"parsed": 4},
          "results": { "<command>": {"state": "...", "output": ...} } }
        States: parsed; raw (text, no usable parser result); no_data (no entries
        found); failed (rejected or errored, so NOT evidence of health); not_run.
    """
    tool = "pyats_diagnostic_bundle"
    if bundle not in _BUNDLES:
        message = f"Unknown bundle. Choose one of: {', '.join(_BUNDLES)}."
        return json.dumps(_err(tool, device_name, bundle, message), indent=2)
    port = _physical_port(interface) if interface else None
    if (bundle == "interface") != bool(interface) or (interface and port is None):
        message = "Give one physical port such as 'Gi1/0/37' with the 'interface' bundle only."
        return json.dumps(_err(tool, device_name, bundle, message), indent=2)
    commands = [command.format(interface=port) for command in _BUNDLES[bundle]]
    result = await _read(_execute_bundle, device_name, commands, minimum=len(commands))
    _log_op(tool, device_name, bundle, result.get("status", "error"), result.get("error"))
    return json.dumps({"bundle": bundle, **result}, indent=2)


# ---------------------------------------------------------------------------
# Entry point
#
# Streamable HTTP only (STDIO removed). PYATS_MCP_TRANSPORT_MODE selects:
#   stateful  (default) — stateless_http=False, server retains HTTP-session
#                          state for clients still on the pre-SEP-2575 (legacy
#                          2025-06-18) handshake-based protocol.
#   stateless           — stateless_http=True, no HTTP-session state kept
#                          between requests even for legacy-protocol clients.
# Clients speaking the current 2026-07-28 protocol core are handshake-free
# and per-request-metadata-based regardless of this flag — that behavior
# comes from the mcp>=2.0.0 SDK itself, not from anything configured here.
# ---------------------------------------------------------------------------
_TRANSPORT_MODE: str = os.getenv("PYATS_MCP_TRANSPORT_MODE", "stateful").strip().lower()
if _TRANSPORT_MODE not in ("stateful", "stateless"):
    logger.warning("Invalid PYATS_MCP_TRANSPORT_MODE=%r; defaulting to 'stateful'", _TRANSPORT_MODE)
    _TRANSPORT_MODE = "stateful"

_HTTP_PORT: int = _parse_int_env("PYATS_MCP_HTTP_PORT", 8080)

if __name__ == "__main__":
    logger.info(
        "Starting pyATS MCP Server — transport=streamable-http mode=%s host=%s port=%d",
        _TRANSPORT_MODE,
        _HTTP_HOST,
        _HTTP_PORT,
    )
    mcp.run(
        transport="streamable-http",
        host=_HTTP_HOST,
        port=_HTTP_PORT,
        json_response=True,
        stateless_http=(_TRANSPORT_MODE == "stateless"),
    )
