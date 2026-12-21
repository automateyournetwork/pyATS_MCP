"""Offline collection contracts. Real Genie parity runs in benchmark/collection.py."""

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest

from test_pyats_mcp_server import _mock_device, srv


def device_with_output():
    device = _mock_device()
    device.execute.return_value = "\x1b[32manswer\x1b[0m"
    device.parse.side_effect = ValueError("sensitive parser detail")
    return device


@pytest.mark.parametrize("reader", ["show", "ping", "health", "neighbors", "find", "linux"])
def test_capture_survives_parser_failure(reader):
    d = device_with_output()
    tb = MagicMock()
    tb.devices = {"router-1": d}
    command = "show version"
    with (
        patch.object(srv, "_get_device", return_value=d),
        patch.object(srv, "_load_testbed", return_value=tb),
        patch.object(srv, "get_parser", return_value=True),
    ):
        if reader == "show":
            result = srv._execute_show_command(d.name, command)
            assert result["parse_error"] == "ValueError"
            assert result["parsed"] is False
        elif reader == "ping":
            result = json.loads(
                asyncio.run(srv.pyats_ping_from_network_device(d.name, "ping 192.0.2.5"))
            )
        elif reader == "health":
            result = srv._execute_health(d.name)
        elif reader == "neighbors":
            result = srv._execute_get_neighbors(d.name)
        elif reader == "find":
            result = srv._execute_find_interface_by_ip(d.name, "answer")
        else:
            result = json.loads(asyncio.run(srv.pyats_run_linux_command(d.name, "uptime")))
    assert "answer" in json.dumps(result)
    assert "sensitive" not in json.dumps(result)
    assert result["status"] == "completed"
    commands = [call.args[0] for call in d.execute.call_args_list]
    assert len(set(commands)) == len(commands) == (6 if reader == "health" else 1)
    assert [call.args[0] for call in d.parse.call_args_list] == commands
    assert all(call.kwargs["output"] == d.execute.return_value for call in d.parse.call_args_list)
    d.disconnect.assert_called_once()


def test_empty_capture_never_invokes_genie_and_device_error_stays_error():
    d = device_with_output()
    d.execute.return_value = ""
    with patch.object(srv, "_get_device", return_value=d):
        out = srv._execute_show_command(d.name, "show version")
        assert not out["parsed"] and out["parse_error"] == "EmptyOutput"
        d.parse.assert_not_called()
        d.execute.side_effect = TimeoutError("unknown")
        out = asyncio.run(srv.pyats_run_show_command(d.name, "show version", retries=2))
        assert json.loads(out)["status"] == "error"
        assert d.execute.call_count == 2
        assert d.disconnect.call_count == 2


def test_parse_uses_original_bytes():
    d = device_with_output()
    d.parse.side_effect = None
    d.parse.return_value = {"version": "7"}
    with patch.object(srv, "_get_device", return_value=d):
        out = srv._execute_show_command(d.name, "show version")
    assert out["output"] == {"version": "7"} and out["parsed"]
    d.execute.assert_called_once_with("show version")
    d.parse.assert_called_once_with("show version", output=d.execute.return_value)


def test_selective_inventory_revalidates_all_rows_and_does_not_reuse_bad_generation(
    tmp_path, monkeypatch
):
    import os
    from types import SimpleNamespace

    class Device(SimpleNamespace):
        pass

    path = tmp_path / "devices.yaml"
    monkeypatch.setenv("UNIT_NAME", "blue")
    first = """testbed:
  credentials:
    default:
      username: '%ENV{UNIT_NAME}'
devices:
  r1: {os: iosxe}
  r2: {os: nxos}
"""
    path.write_text(first)

    def load(doc):
        assert isinstance(doc, dict)
        assert all("os" in v for v in doc["devices"].values())
        return SimpleNamespace(
            devices={
                k: Device(
                    name=k,
                    os=v["os"],
                    type=None,
                    platform=None,
                    connections={},
                    user=os.environ["UNIT_NAME"],
                )
                for k, v in doc["devices"].items()
            }
        )

    load_spy = MagicMock(side_effect=load)
    monkeypatch.setattr(srv.loader, "load", load_spy)
    monkeypatch.setattr(srv, "TESTBED_PATH", str(path))
    monkeypatch.setattr(srv, "_SELECTIVE", True)
    monkeypatch.setattr(srv, "_testbed_cache", {"tb": None, "loaded_at": 0.0})
    tb = srv._load_testbed()
    assert [*tb.devices] == ["r1", "r2"]
    assert load_spy.call_count == 1
    dev = tb.devices["r1"]
    assert list(load_spy.call_args.args[0]["devices"]) == ["r1"]
    assert tb.devices.get("r1") is dev
    assert tb.devices.get("missing") is None
    assert dev.user == "blue"
    srv._testbed_cache["loaded_at"] = 0
    assert srv._load_testbed() is tb
    assert load_spy.call_count == 2
    monkeypatch.setenv("UNIT_NAME", "green")
    assert srv._load_testbed().devices["r1"].user == "green"
    stamp = path.stat()
    path.write_text(first.replace("iosxe", "iosxr"))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    current = srv._load_testbed()
    assert current.devices["r1"].os == "iosxr"
    path.write_text(first.replace("os: nxos", "bad: nxos"))
    with pytest.raises(ValueError, match="inventory"):
        srv._load_testbed()
    assert srv._testbed_cache["tb"] is current
    path.write_text("malformed: [")
    with pytest.raises(ValueError, match="inventory"):
        srv._load_testbed()
    assert srv._testbed_cache["tb"] is current


@pytest.mark.parametrize(
    "extra", ["alias: alt", "connections: {cli: {proxy: hop}}", "custom: {x: '%{devices.r1.os}'}"]
)
def test_native_loader_handles_references_and_aliases(tmp_path, extra):
    path = tmp_path / "data.yaml"
    path.write_text("devices:\n  r1:\n    os: iosxe\n    " + extra + "\n")
    full = MagicMock()
    native = MagicMock(return_value=full)
    loaded, _ = srv.tbb.static_candidate(path, native, selective=True)
    assert loaded is full
    native.assert_called_once_with(str(path))


def test_slow_loader_does_not_hold_state_lock(monkeypatch):
    from threading import Event, Thread

    entry, release = Event(), Event()

    def wait(path):
        entry.set()
        assert release.wait(2)
        return "loaded"

    monkeypatch.setattr(srv.loader, "load", wait)
    monkeypatch.setattr(srv, "_testbed_cache", {"tb": None, "loaded_at": 0.0})
    thread = Thread(target=srv._load_testbed)
    thread.start()
    try:
        assert entry.wait(1)
        assert srv._STATE_LOCK.acquire(timeout=0.2)
        srv._STATE_LOCK.release()
    finally:
        release.set()
        thread.join(3)
    assert srv._testbed_cache["tb"] == "loaded"


@pytest.mark.asyncio
async def test_budget_before_connection_and_implicit_dispatch(monkeypatch):
    policy = srv.Collection({"PYATS_MCP_MAX_CLI": "10", "PYATS_MCP_MAX_DEVICES": "3"})
    monkeypatch.setattr(srv, "collection", policy)
    devices = {n: device_with_output() for n in "abcd"}
    for name, d in devices.items():
        d.name = name
        d.is_connected.return_value = False
        d.parse.side_effect = None
        d.parse.return_value = {"ok": True}
    tb = MagicMock()
    tb.devices = devices
    monkeypatch.setattr(srv, "_load_testbed", lambda: tb)
    rejected = json.loads(await srv.pyats_run_show_command_multi(list("abcd"), "show version"))
    assert rejected["error"] == "budget_exhausted"
    assert rejected["budget"]["devices_used"] == 0
    assert sum(d.connect.call_count for d in devices.values()) == 0
    first = json.loads(await srv.pyats_run_show_command_multi(list("abc"), "show version"))
    assert first["summary"]["success"] == 3
    assert first["budget"]["cli_used"] == 3
    denied = json.loads(await srv.pyats_run_show_command("d", "show version"))
    assert denied["error"] == "budget_exhausted" and not devices["d"].connect.called
    for i in range(6):
        assert (
            json.loads(await srv.pyats_run_show_command("a", "show version"))["status"]
            == "completed"
        )
    d = devices["a"]
    before = d.execute.call_count
    d.parse.side_effect = lambda cmd, **kw: d.execute("show clock")
    last = json.loads(await srv.pyats_run_show_command("a", "show version"))
    assert last["budget"]["cli_used"] == 10
    assert last["budget"]["init_cli"] == 0
    assert last["error"] == "budget_exhausted"
    assert last["partial"] and last["cli_executions"] == 1
    assert not last["partial_evidence"]["parsed"]
    assert last["partial_evidence"]["output"] == "answer"
    assert d.execute.call_count == before + 1
    attempts = d.connect.call_count
    assert (
        json.loads(await srv.pyats_run_show_command("a", "show version"))["error"]
        == "budget_exhausted"
    )
    assert d.connect.call_count == attempts


def test_shared_reservations_are_atomic_and_cannot_change_scope(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    tmp_path.chmod(0o700)
    env = {
        "PYATS_MCP_BUDGET_DB": str(tmp_path / "ledger"),
        "PYATS_MCP_REQUEST_SCOPE": "a" * 32,
        "PYATS_MCP_MAX_CLI": "3",
        "PYATS_MCP_MAX_DEVICES": "2",
    }
    workers = [srv.Collection(env) for _ in range(2)]

    def try_budget(worker):
        try:
            worker.budget.reserve(["a", "b"], 1)
        except srv.CollectionRefused:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(try_budget, workers)) == [False, True]
    assert workers[0].budget.summary()["cli_reserved"] == 2
    for changes in (
        {"PYATS_MCP_REQUEST_SCOPE": ""},
        {"PYATS_MCP_REQUEST_SCOPE": "b" * 32},
        {"PYATS_MCP_MAX_CLI": "4"},
    ):
        with pytest.raises(ValueError):
            srv.Collection({**env, **changes})


@pytest.mark.asyncio
async def test_partial_batch_timeout_and_quarantine(monkeypatch):
    from threading import Event

    started, release = Event(), Event()
    policy = srv.Collection(
        {"PYATS_MCP_MAX_PARALLEL": "2", "PYATS_MCP_CALL_TIMEOUT": "0.12", "PYATS_MCP_MAX_CLI": "8"}
    )
    monkeypatch.setattr(srv, "collection", policy)

    def blocked(command):
        started.set()
        release.wait(3)
        return "slow response"

    slow, fast = device_with_output(), device_with_output()
    slow.name = "slow"
    fast.name = "fast"
    for d in (slow, fast):
        d.is_connected.return_value = False
        d.connect.side_effect = lambda d=d, **k: setattr(d.is_connected, "return_value", True)
        d.disconnect.side_effect = lambda d=d: setattr(d.is_connected, "return_value", False)
    slow.execute.side_effect = blocked
    tb = MagicMock()
    tb.devices = {"slow": slow, "fast": fast}
    monkeypatch.setattr(srv, "_load_testbed", lambda: tb)
    try:
        result = json.loads(
            await asyncio.wait_for(
                srv.pyats_run_show_command_multi(["slow", "fast"], "show version"), 0.7
            )
        )
        assert started.is_set()
        assert result["summary"] == {"success": 1, "failed": 1, "total": 2}
        assert result["results"][0]["error"] == "timeout"
        assert result["results"][0]["cleanup"] == "unconfirmed"
        assert policy.busy and not slow.disconnect.called
        assert (
            json.loads(await srv.pyats_run_show_command("slow", "show version"))["status"]
            == "error"
        )
        assert slow.execute.call_count == 1
    finally:
        release.set()
    for _ in range(100):
        if not policy.busy:
            break
        await asyncio.sleep(0.01)
    assert not policy.busy and slow.disconnect.call_count == 1
    slow.parse.assert_not_called()


@pytest.mark.asyncio
async def test_worker_limit_and_cancel_before_next_command(monkeypatch):
    import threading
    import time

    profile = srv.Collection({"PYATS_MCP_MAX_PARALLEL": "2", "PYATS_MCP_CALL_TIMEOUT": "1"})
    monkeypatch.setattr(srv, "collection", profile)
    active = 0
    peak = 0
    lock = threading.Lock()

    def work(name, cmd):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return {"status": "completed", "device": name}

    monkeypatch.setattr(srv, "_execute_show_raw", work)
    batch = json.loads(await srv.pyats_run_show_command_multi(list("abcdef"), "show version"))
    assert peak == 2 and batch["summary"]["success"] == 6
    assert "budget" not in batch
    stop, go = threading.Event(), threading.Event()

    def read(cmd):
        stop.set()
        go.wait(2)
        return "data"

    dev = device_with_output()
    dev.execute.side_effect = read
    monkeypatch.setattr(srv, "_get_device", lambda name: dev)
    task = asyncio.create_task(srv.pyats_device_health("a"))
    assert await asyncio.to_thread(stop.wait, 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    go.set()
    for _ in range(100):
        if not profile.busy:
            break
        await asyncio.sleep(0.01)
    assert dev.execute.call_count == 1
    assert not profile.busy


@pytest.mark.asyncio
async def test_scoped_connection_release_expiry_and_error(monkeypatch):
    policy = srv.Collection({"PYATS_MCP_CONN_CACHE_TTL": "1", "PYATS_MCP_REQUEST_SCOPE": "a" * 32})
    monkeypatch.setattr(srv, "collection", policy)
    d = device_with_output()
    d.name = "r"
    d.is_connected.return_value = False
    d.connect.side_effect = lambda **k: setattr(d.is_connected, "return_value", True)
    d.disconnect.side_effect = lambda: setattr(d.is_connected, "return_value", False)
    tb = MagicMock()
    tb.devices = {"r": d}
    monkeypatch.setattr(srv, "_load_testbed", lambda: tb)
    for _ in range(2):
        assert (
            json.loads(await srv.pyats_run_show_command("r", "show version"))["status"]
            == "completed"
        )
    assert d.connect.call_count == 1 and not d.disconnect.called
    await policy.release()
    assert d.disconnect.call_count == 1
    await srv.pyats_run_show_command("r", "show version")
    assert d.connect.call_count == 2
    for _ in range(180):
        if d.disconnect.call_count == 2:
            break
        await asyncio.sleep(0.01)
    assert d.disconnect.call_count == 2
    d.execute.side_effect = RuntimeError("unconfirmed")
    assert json.loads(await srv.pyats_run_show_command("r", "show version"))["status"] == "error"
    assert d.connect.call_count == d.disconnect.call_count == 3
    await policy.release(closing=True)


@pytest.mark.asyncio
async def test_native_and_compact_wire_values():
    from mcp.server.mcpserver import MCPServer

    payload = {
        "status": "completed",
        "device": "lab",
        "parsed": True,
        "output": {"ports": [{"port": i, "state": "up", "errors": i * 3} for i in range(50)]},
    }

    async def tool(read: bool = True) -> str:
        return json.dumps(
            payload if read else {"status": "error", "error": "unavailable"}, indent=2
        )

    sizes = []
    for mode in ("legacy", "compact", "structured"):
        server = MCPServer("offline")
        server.add_tool(srv.present(tool, "pyats_list_devices", mode))
        result = await server.call_tool("tool", {})
        assert json.loads(result.content[0].text) == payload
        assert not result.is_error
        sizes.append(len(result.model_dump_json(by_alias=True, exclude_none=True).encode()))
        if mode == "structured":
            assert result.structured_content == payload
            assert (await server.list_tools())[0].output_schema["type"] == "object"
        else:
            assert json.loads(result.structured_content["result"]) == payload
        error = await server.call_tool("tool", {"read": False})
        assert json.loads(error.content[0].text) == {"status": "error", "error": "unavailable"}
        if mode == "structured":
            assert error.is_error
    assert sizes[0] > sizes[1] > sizes[2]


@pytest.mark.asyncio
async def test_bounded_mode_refuses_unaccounted_calls_and_keeps_legacy_schema(monkeypatch):
    policy = srv.Collection({"PYATS_MCP_MAX_CLI": "1"})
    monkeypatch.setattr(srv, "collection", policy)

    async def forbidden(device_name: str = "x") -> str:
        raise AssertionError("unmetered dispatch")

    for name in (
        "pyats_configure_device",
        "pyats_run_linux_command",
        "pyats_pcall_show_command",
        "pyats_learn_feature",
        "pyats_clean_device",
        "pyats_run_dynamic_test",
        "pyats_testbed_validate",
        "unregistered",
    ):
        value = await srv.present(forbidden, name, "legacy")()
        assert json.loads(value)["error"] == "requires_separate_authorized_runtime"


@pytest.mark.asyncio
async def test_timeout_does_not_retry_or_unlock_active_worker(monkeypatch):
    import threading

    end = threading.Event()
    policy = srv.Collection({"PYATS_MCP_MAX_PARALLEL": "1", "PYATS_MCP_CALL_TIMEOUT": "0.06"})
    monkeypatch.setattr(srv, "collection", policy)
    work = MagicMock(side_effect=lambda name, cmd: (end.wait(3), {"status": "completed"})[1])
    monkeypatch.setattr(srv, "_execute_show_command", work)
    try:
        answer = json.loads(await srv.pyats_run_show_command("a", "show version", retries=3))
        assert answer["outcome_unknown"] and answer["attempts_made"] == 1 and policy.busy
        assert (await policy.release(wait=0.03))["unconfirmed"] == 1
        denied = json.loads(await srv.pyats_run_show_command("b", "show version"))
        assert denied["status"] == "error" and work.call_count == 1
    finally:
        end.set()
    assert (await policy.release())["unconfirmed"] == 0


def test_invalid_limits_and_scope_do_not_fall_back():
    for key, value in {
        "CALL_TIMEOUT": "nan",
        "MAX_PARALLEL": "-1",
        "MAX_DEVICES": "0",
        "MAX_CLI": "no",
        "CONN_CACHE_TTL": "30",
        "MAX_CACHED": "0",
    }.items():
        with pytest.raises(ValueError):
            srv.Collection({"PYATS_MCP_" + key: value})


def test_trusted_budget_across_actual_worker_processes(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    tmp_path.chmod(0o700)
    env = dict(
        os.environ,
        PYATS_MCP_BUDGET_DB=str(tmp_path.resolve() / "limit.sqlite3"),
        PYATS_MCP_MAX_CLI="10",
        PYATS_MCP_MAX_DEVICES="3",
        PYATS_MCP_REQUEST_SCOPE="r" * 32,
    )
    worker = """
from pyats_tasks import CommandBudget, CollectionRefused
import sys, os
budget = CommandBudget(os.environ)
print("ready",flush=True)
sys.stdin.readline()
try:
    budget.reserve(["router"], 6)
except CollectionRefused:
    print("denied")
else:
    for _ in range(6):
        budget.charge(True)
    print("ok")
"""
    with (
        subprocess.Popen(
            [sys.executable, "-c", worker],
            cwd=Path(__file__).parent,
            env=env,
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as a,
        subprocess.Popen(
            [sys.executable, "-c", worker],
            cwd=Path(__file__).parent,
            env=env,
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as b,
    ):
        try:
            assert a.stdout.readline().strip() == b.stdout.readline().strip() == "ready"
            for process in (a, b):
                process.stdin.write("go\n")
                process.stdin.flush()
            assert sorted(p.communicate(timeout=10)[0].strip() for p in (a, b)) == ["denied", "ok"]
        finally:
            for process in (a, b):
                if process.poll() is None:
                    process.terminate()
    policy = srv.Collection(env)
    assert policy.budget.summary()["cli_used"] == 6
    with pytest.raises(ValueError):
        srv.Collection({**env, "PYATS_MCP_REQUEST_SCOPE": "x" * 32})
    with pytest.raises(ValueError):
        srv.Collection({**env, "PYATS_MCP_REQUEST_SCOPE": ""})


@pytest.mark.asyncio
async def test_queue_deadline_includes_job_admission(tmp_path):
    from types import SimpleNamespace

    from mcp import MCPError

    from pyats_tasks import PyatsTasks

    policy = srv.Collection({"PYATS_MCP_CALL_TIMEOUT": "0.05"})
    runtime = PyatsTasks(tmp_path / "tasks.db", lambda: [], workers=1, collection=policy)

    async def should_not_run(ctx):
        pytest.fail("deadline already expired")

    params = SimpleNamespace(name="pyats_run_show_command", arguments={"device_name": "r1"})
    async with runtime.slots:
        with pytest.raises(MCPError, match="deadline"):
            await asyncio.wait_for(runtime._invoke(params, None, should_not_run), 0.5)


@pytest.mark.asyncio
async def test_explicit_release_quarantines_in_flight_call_and_fences_bad_cleanup(monkeypatch):
    import threading

    policy = srv.Collection({"PYATS_MCP_REQUEST_SCOPE": "a" * 32, "PYATS_MCP_CONN_CACHE_TTL": "20"})
    monkeypatch.setattr(srv, "collection", policy)
    d = device_with_output()
    d.name = "r"
    d.is_connected.return_value = False
    d.connect.side_effect = lambda **kw: setattr(d.is_connected, "return_value", True)
    d.disconnect.side_effect = TimeoutError
    blocked, unblock = threading.Event(), threading.Event()

    def wait(cmd):
        blocked.set()
        unblock.wait(4)
        return "fixture"

    d.execute.side_effect = wait
    bed = MagicMock()
    bed.devices = {"r": d}
    monkeypatch.setattr(srv, "_load_testbed", lambda: bed)
    running = asyncio.create_task(srv.pyats_run_show_command("r", "show version"))
    try:
        assert await asyncio.to_thread(blocked.wait, 1)
        assert (await policy.release(wait=0.05))["unconfirmed"] == 1
        assert not d.disconnect.called
        assert json.loads(await running)["outcome_unknown"]
    finally:
        unblock.set()
    assert (await policy.release())["unconfirmed"] == 1
    assert d.disconnect.call_count == 1 and not d.parse.called
    assert (
        json.loads(await srv.pyats_run_show_command("r", "show version"))["error"]
        == "device_quarantined"
    )
    assert d.execute.call_count == 1


@pytest.mark.asyncio
async def test_modes_preserve_logical_text_for_every_registered_tool():
    # The transport wrapper receives finalized JSON after tool-specific guards.
    # Cover every registered name, including error, multi and non-ASCII payloads,
    # without invoking device, job or configuration tools.
    for tool in await srv.mcp.list_tools():
        for item in (
            {"status": "error", "tool": tool.name, "error": "unavailable"},
            {
                "status": "completed",
                "tool": tool.name,
                "results": [
                    {"device": "r1", "parsed": False, "output": "Δ\nok"},
                    {"device": "r2", "parsed": True, "output": {"errors": 0}},
                ],
            },
        ):

            async def response() -> str:
                return json.dumps(item, indent=2)

            old = await srv.present(response, tool.name, "legacy")()
            short = await srv.present(response, tool.name, "compact")()
            obj = await srv.present(response, tool.name, "structured")()
            assert old == await response()
            assert json.loads(old) == json.loads(short) == obj.structured_content == item
            assert json.loads(obj.content[0].text) == item
            assert obj.is_error == (item["status"] == "error")
            assert "budget" not in item


@pytest.mark.asyncio
async def test_controlled_parser_callbacks_and_init_cost(monkeypatch):
    policy = srv.Collection({"PYATS_MCP_MAX_CLI": "4"})
    monkeypatch.setattr(srv, "collection", policy)
    device = device_with_output()
    device.name = "edge"
    device.is_connected.return_value = False
    tb = MagicMock()
    tb.devices = {"edge": device}
    monkeypatch.setattr(srv, "_load_testbed", lambda: tb)

    def parser(command, *, output):
        assert device.execute(command) == output
        assert device.cli.execute("show clock")
        return {"clock": True}

    device.parse.side_effect = parser
    one = json.loads(await srv.pyats_run_show_command("edge", "show version"))
    assert one["budget"]["cli_used"] == 2 and one["parsed"]
    assert one["budget"]["init_cli"] == 0
    two = json.loads(await srv.pyats_ping_from_network_device("edge", "ping 192.0.2.2"))
    assert two["budget"]["cli_used"] == 4 and two["budget"]["init_cli"] == 1
    assert device.execute.call_count == 4 and not device.cli.execute.called
