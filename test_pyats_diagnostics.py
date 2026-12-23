"""
Tests for cable diagnostics, parser search and diagnostic bundles.

Most tests use a scripted device. GENIE_CHECK runs in its own process because
test_pyats_mcp_server.py replaces Genie with stubs; it uses the real parsers on
output captured from a Catalyst 9300 (IOS XE 26.02.01).
"""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from test_pyats_mcp_server import srv

SHOW = "show cable-diagnostics tdr interface Gi1/0/37"
TEST = "test cable-diagnostics tdr interface Gi1/0/37"
STATUS = "show interfaces Gi1/0/37 status"


def tdr(status="Normal", length="5", when="10:00:00", tolerance="5", remote="N/A", **override):
    row = {"length": length, "tolerance": tolerance, "remote_pair": remote, "status": status}
    pairs = {name: {**row, **override.get(name, {})} for name in "ABCD"}
    port = {"speed": "auto", "date": "December 23", "time": when, "pairs": pairs}
    return {"interface": {"Gi1/0/37": port}}


NEVER = "% TDR test was never run on Gi1/0/37"
PENDING = tdr("Not Completed", "N/A", "11:00:00", "")
DONE = tdr("Normal", when="11:00:00")


class Device:
    """Replies come from a script; the last reply for a command repeats."""

    def __init__(self, link="notconnect", os_name="iosxe", **script):
        self.name, self.os, self.sent, self.up = "sw1", os_name, [], True
        self.script = {SHOW: [NEVER], TEST: ["TDR started"], STATUS: [self.link(link)]}
        self.script.update({k: list(v) for k, v in script.pop("replies", {}).items()})
        self.last = None

    @staticmethod
    def link(status):
        return {"interfaces": {"GigabitEthernet1/0/37": {"status": status}}} if status else "junk"

    def execute(self, command, **_):
        self.sent.append(command)
        queue = self.script[command]
        self.last = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(self.last, Exception):
            raise self.last
        return self.last if isinstance(self.last, str) else "table text"

    def parse(self, command, output=None):
        if isinstance(self.last, str):
            raise type("SchemaEmptyParserError", (Exception,), {})()
        return self.last

    def enable(self):
        pass

    def is_connected(self):
        return self.up

    def disconnect(self):
        self.up = False


@pytest.fixture
def clock():
    now = SimpleNamespace(t=0.0)
    with (
        patch.object(srv.time, "monotonic", lambda: now.t),
        patch.object(srv.time, "sleep", lambda s: setattr(now, "t", now.t + s)),
    ):
        yield now


def cable(device, port="Gi1/0/37", **kwargs):
    with patch.object(srv, "_get_device", return_value=device):
        run_test = kwargs.pop("run_test", False)
        allow = kwargs.pop("allow", False)
        return srv._execute_cable_diagnostics("sw1", port, run_test, allow, kwargs.pop("t", 45))


# --- interface validation --------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["Gi1/0/37", "gi1/0/1", "GigabitEthernet1/0/37", "Te1/1/1", "Fa0/1", "Gi 1/0/1", " Gi1/0/2 "],
)
def test_physical_ports_accepted(name):
    assert srv._physical_port(name) == name.strip()


@pytest.mark.parametrize(
    "name",
    [
        "",
        None,
        "Vlan1",
        "Po1",
        "Gi1/0/1-4",
        "Gi1/0/1,Gi1/0/2",
        "Gi1/0/1 | redirect flash:x",
        "Gi1/0/1\nreload",
        "Gi1/0/1\n",
        "Gi1/0/1;reload",
        "all",
        "Gi1/0/1 extra",
        "Gi１/0/1x",
    ],
)
def test_unsafe_ports_never_reach_a_device(name):
    if name != "Gi1/0/1\n":  # surrounding whitespace is stripped
        assert srv._physical_port(name) is None
    with patch.object(srv, "_get_device", side_effect=AssertionError("connected")):
        if name != "Gi1/0/1\n":
            out = json.loads(asyncio.run(srv.pyats_cable_diagnostics("sw1", name, run_test=True)))
            assert out["status"] == "error"


# --- TDR -------------------------------------------------------------------


def test_default_only_reads():
    device = Device(link="connected", replies={SHOW: [DONE]})
    out = cable(device)
    assert device.sent == [SHOW]
    assert (out["status"], out["result"]["verdict"]) == ("completed", "normal")
    assert out["test_started"] is False and device.up is False


def test_never_run_is_not_a_result():
    out = cable(Device())
    assert out["state"] == "never_run" and "result" not in out


@pytest.mark.parametrize("link", ["connected", "err-disabled", "disabled", None])
def test_port_that_may_be_in_use_needs_approval(link):
    device = Device(link=link)
    out = cable(device, run_test=True)
    assert out["status"] == "confirmation_required"
    assert TEST not in device.sent


def test_approved_test_on_live_port(clock):
    device = Device(link="connected", replies={SHOW: [NEVER, DONE]})
    assert cable(device, run_test=True, allow=True)["result"]["verdict"] == "normal"
    assert device.sent.count(TEST) == 1


def test_polls_past_not_completed(clock):
    device = Device(replies={SHOW: [NEVER] + [PENDING] * 6 + [DONE]})
    out = cable(device, run_test=True)
    assert out["status"] == "completed" and out["elapsed_seconds"] == 12.0
    assert device.sent.count(TEST) == 1


def test_previous_result_is_not_returned_as_new(clock):
    old = tdr("Open", when="09:00:00")
    out = cable(Device(replies={SHOW: [old, old, old, DONE]}), run_test=True)
    assert out["result"]["last_run"] == "December 23 11:00:00"
    assert out["result"]["verdict"] == "normal"


def test_only_stale_result_ends_incomplete(clock):
    out = cable(Device(replies={SHOW: [tdr("Open", when="09:00:00")]}), run_test=True, t=15)
    assert out["status"] == "incomplete"


def test_timeout_does_not_restart_test(clock):
    device = Device(replies={SHOW: [NEVER, PENDING]})
    out = cable(device, run_test=True, t=15)
    assert out["status"] == "incomplete" and out["result"]["fault_pairs"] == []
    assert device.sent.count(TEST) == 1 and clock.t <= 17


def test_device_rejection_is_an_error(clock):
    out = cable(Device(replies={TEST: ["% TDR test is not supported on Gi1/0/37"]}), run_test=True)
    assert out["status"] == "error" and "not supported" in out["raw"]


@pytest.mark.parametrize("run_test", [False, True])
def test_unsupported_port_is_an_error(run_test):
    device = Device(replies={SHOW: ["% TDR test is not supported on interfaceGigabitEthernet0/0"]})
    out = cable(device, run_test=run_test, allow=True)
    assert (out["status"], out["state"]) == ("error", "rejected")
    assert device.sent == [SHOW]


def test_failure_after_dispatch_is_unknown(clock):
    device = Device(replies={TEST: [TimeoutError("secret device text")]})
    out = cable(device, run_test=True)
    assert out["outcome_unknown"] is True and device.sent.count(TEST) == 1
    assert "secret" not in json.dumps(out)


def test_failure_before_dispatch_is_known():
    out = cable(Device(replies={SHOW: [ConnectionError()]}), run_test=True)
    assert out["outcome_unknown"] is False and out["test_started"] is False


def test_other_platforms_are_refused():
    device = Device(os_name="nxos")
    assert cable(device, run_test=True)["status"] == "error" and device.sent == []


@pytest.mark.parametrize(
    "parsed, verdict, faults",
    [
        (tdr("Normal", "12", remote="Pair A"), "normal", []),
        (tdr("Open", "0"), "open_at_port", list("ABCD")),
        (tdr("Open", "5"), "open_at_port", list("ABCD")),
        (tdr("Open", "46"), "fault", list("ABCD")),
        (tdr("Open", "N/A"), "fault", list("ABCD")),
        (tdr("Normal", C={"status": "Short", "length": "3"}), "fault", ["C"]),
        (tdr("Normal", D={"status": "Not Completed", "length": "N/A"}), "incomplete", []),
    ],
)
def test_verdicts(parsed, verdict, faults):
    out = srv._summarize_tdr(parsed)
    assert (out["verdict"], out["fault_pairs"]) == (verdict, faults)


@pytest.mark.parametrize(
    "parsed",
    [
        {},
        None,
        {"interface": {}},
        {"interface": {"Gi1/0/37": {"pairs": {}}}},
        tdr("meters Pair A      Normal", remote="10"),  # what Genie 25.2 returned
        tdr("Normal", remote="10"),
    ],
)
def test_untrusted_parser_values_are_rejected(parsed):
    assert srv._summarize_tdr(parsed) is None


def test_operation_log_separates_test_from_show(clock):
    srv._OP_LOG.clear()
    device = Device(replies={SHOW: [NEVER, DONE]})
    with patch.object(srv, "_get_device", return_value=device):
        asyncio.run(srv.pyats_cable_diagnostics("sw1", "Gi1/0/37", run_test=True))
    assert srv._OP_LOG[-1]["detail"] == TEST


# --- bundles ---------------------------------------------------------------


def bundle(device, commands):
    with patch.object(srv, "_get_device", return_value=device):
        return srv._execute_bundle("sw1", commands)


def test_bundle_states_are_distinct():
    device = Device(replies={"a": [{"x": 1}], "b": [""], "c": ["none found"], "d": [ValueError()]})
    out = bundle(device, list("abcd"))
    states = {name: row["state"] for name, row in out["results"].items()}
    assert states == {"a": "parsed", "b": "no_data", "c": "no_data", "d": "failed"}
    assert out["status"] == "partial" and device.up is False


def test_stack_bundle_keeps_down_ports_visible():
    # Genie 26.9 raises "empty" for a port summary whose ports are all down.
    row = "1/1        DOWN         NONE/NONE         No cable       No        No"
    detail = {"switch": {"stack": {"1": {"ports": {"1": {"stack_port_status": "down"}}}}}}
    replies = {command: [{"ok": 1}] for command in srv._BUNDLES["stack"]}
    replies["show switch detail"] = [detail]
    replies["show switch stack-ports summary"] = [row]
    out = bundle(Device(replies=replies), srv._BUNDLES["stack"])
    summary = out["results"]["show switch stack-ports summary"]
    assert summary["state"] == "no_data" and "DOWN" in summary["output"]
    assert out["results"]["show switch detail"]["output"] == detail


def test_bundle_stops_when_connection_is_lost():
    device = Device(replies={"a": [ConnectionError()], "b": [{"x": 1}]})
    device.is_connected = lambda: False
    out = bundle(device, ["a", "b"])
    assert device.sent == ["a"] and out["results"]["b"]["state"] == "not_run"
    assert out["status"] == "error"


@pytest.mark.parametrize(
    "name, port",
    [("nope", None), ("interface", None), ("hardware", "Gi1/0/1"), ("interface", "Gi1/0/1-4")],
)
def test_bundle_arguments(name, port):
    with patch.object(srv, "_get_device", side_effect=AssertionError("connected")):
        out = json.loads(asyncio.run(srv.pyats_diagnostic_bundle("sw1", name, port)))
    assert out["status"] == "error"


def test_bundle_commands_are_safe_reads():
    for commands in srv._BUNDLES.values():
        for command in commands:
            assert srv.validate_show_command(command.format(interface="Gi1/0/1")) is None


# --- parser search ---------------------------------------------------------

ROWS = [
    {"command": c, "os": o, "parser": "P", "schema": "{}"}
    for c, o in [
        ("show power inline", "iosxe"),
        ("show power inline {interface}", "iosxe"),
        ("show controllers power inline", "iosxe"),
        ("show interface status", "nxos"),
    ]
]


def search(*args, **kwargs):
    with patch.object(srv, "_parser_index", ROWS):
        return json.loads(asyncio.run(srv.pyats_search_parsers(*args, **kwargs)))


def test_search_ranks_filters_and_limits():
    out = search("power inline", os="IOSXE", limit=2)
    assert out["total_matches"] == 3
    assert [m["command"] for m in out["matches"]] == [ROWS[0]["command"], ROWS[1]["command"]]
    assert "schema" not in out["matches"][0]
    assert search("power inline", os="nxos")["matches"] == []
    assert search("status", include_schema=True)["matches"][0]["schema"] == "{}"


def test_search_uses_device_os():
    with (
        patch.object(srv, "_load_testbed"),
        patch.object(srv, "_descriptions", return_value={"n9k": SimpleNamespace(os="nxos")}),
    ):
        assert search("status", device_name="n9k")["os"] == "nxos"
        assert search("status", device_name="gone")["status"] == "error"
    assert search("!!")["status"] == "error"


# --- registration and the installed Genie release --------------------------


def test_annotations():
    tools = {tool.name: tool.annotations for tool in asyncio.run(srv.mcp.list_tools())}
    assert len(tools) == 44
    assert tools["pyats_cable_diagnostics"].read_only_hint is False
    assert tools["pyats_cable_diagnostics"].destructive_hint is True
    assert tools["pyats_diagnostic_bundle"].read_only_hint is True
    assert tools["pyats_netconf_get"].read_only_hint is True
    assert tools["pyats_netconf_change"].destructive_hint is True
    assert tools["pyats_guestshell_run"].destructive_hint is True
    assert tools["pyats_netconf_finish"].destructive_hint is True
    assert "pyats_cable_diagnostics" not in srv._READ_TOOLS


GENIE_CHECK = r'''
import json, re, sys
import pyats_mcp_server as srv
from genie.libs.parser.iosxe.show_cable import ShowCableDiagnosticsTdrInt as Tdr

HEAD = """TDR test last run on: December 23 16:52:26

Interface   Speed Local pair Pair length        Remote pair Pair status
---------   ----- ---------- ------------------ ----------- --------------------
"""
def table(cells):
    rows = [("Gi1/0/37    auto  " if i == 0 else " " * 18) + f"Pair {p}     {c}"
            for i, (p, c) in enumerate(zip("ABCD", cells))]
    return HEAD + "\r\n".join(rows)
def verdict(cells):
    return srv._summarize_tdr(Tdr(device=None).cli(interface="gi1/0/37", output=table(cells)))

commands = {(r["command"], r["os"]) for r in srv._load_parser_index()}
# Genie lists some commands as templates, e.g. "... switch {switch_num} {feature}".
templates = [re.compile(re.sub(r"\\{\w+\\}", r"\\S+", re.escape(name)))
             for name, os_name in commands if os_name == "iosxe" and "{" in name
             and not name.startswith("show {")]
# These return text. Genie parses EEM policies on IOS XR only.
TEXT = {"show platform software object-manager switch active f0 statistics"}
TEXT |= set(srv._BUNDLES["eem"])
missing = [c for group in srv._BUNDLES.values() for c in group if c not in TEXT
           if (c, "iosxe") not in commands and not any(t.fullmatch(c) for t in templates)]
top = srv._search_parsers("cable tdr", "iosxe", None, 5, True)["matches"]
print(json.dumps({
    "missing": missing, "count": len(commands), "top": [m["command"] for m in top],
    "open": verdict(["0    +/- 5  meters N/A         Open                "] * 4),
    "pending": verdict(["N/A                N/A         Not Completed       "] * 4),
    "normal": verdict([f"5    +/- 10 meters Pair {p}      Normal" for p in "ABCD"]),
}))
'''


def test_real_genie_parsers():
    env = {
        **os.environ,
        "PYATS_MCP_DYNAMIC_ONLY": "1",
        "PYATS_TESTBED_PATH": "",
        "PYATS_MCP_HTTP_HOST": "127.0.0.1",
        "PYATS_MCP_HTTP_TOKEN": "",
    }
    done = subprocess.run(
        [sys.executable, "-c", GENIE_CHECK],
        cwd=Path(__file__).parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.splitlines()[-1])
    assert out["missing"] == []
    assert out["count"] > 5000
    assert "show cable-diagnostics tdr interface {interface}" in out["top"]
    assert out["open"]["verdict"] == "open_at_port"
    assert out["open"]["last_run"] == "December 23 16:52:26"
    assert out["pending"]["verdict"] == "incomplete"
    assert out["normal"]["verdict"] == "normal"
    assert out["normal"]["pairs"]["B"] == {
        "status": "Normal",
        "length_m": 5,
        "tolerance_m": 10,
        "remote_pair": "Pair B",
    }


# --- collection limits -----------------------------------------------------


def limited(monkeypatch, device, **limits):
    policy = srv.Collection({f"PYATS_MCP_{key}": str(value) for key, value in limits.items()})
    monkeypatch.setattr(srv, "collection", policy)
    testbed = SimpleNamespace(devices={"sw1": device})
    monkeypatch.setattr(srv, "_load_testbed", lambda: testbed)


def test_bundle_respects_command_budget(monkeypatch):
    names = srv._BUNDLES["capacity"]
    device = Device(replies={name: [{"x": 1}] for name in names})
    device.connections, device.custom, device.up = {}, {}, False
    device.connect = lambda **_: setattr(device, "up", True)
    limited(monkeypatch, device, MAX_CLI=len(names), MAX_DEVICES=1, CALL_TIMEOUT=5)

    first = json.loads(asyncio.run(srv.pyats_diagnostic_bundle("sw1", "capacity")))
    assert first["summary"] == {"parsed": len(names)}
    assert first["budget"]["cli_used"] == len(names)

    denied = json.loads(asyncio.run(srv.pyats_diagnostic_bundle("sw1", "capacity")))
    assert denied["error"] == "budget_exhausted" and denied["bundle"] == "capacity"
    assert device.sent == names


def test_cable_tool_is_refused_under_limits(monkeypatch):
    limited(monkeypatch, None, MAX_CLI=5, MAX_DEVICES=1)
    wire = srv.present(srv.pyats_cable_diagnostics, "pyats_cable_diagnostics")
    out = json.loads(asyncio.run(wire("sw1", "Gi1/0/37")))
    assert out["error"] == "requires_separate_authorized_runtime"
