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
