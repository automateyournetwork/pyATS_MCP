"""Guest Shell scripts must arrive intact, stop in time, clean up, and never enable anything."""

import asyncio
import base64
import hashlib
import json
import re
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from test_pyats_mcp_server import srv

APPS = """App id                                   State
---------------------------------------------------------
other_app                                RUNNING
guestshell                               RUNNING
"""
FOLDER = "/tmp/pyats-mcp.Ab12Cd"


class Shell:
    """Answers like bash in Guest Shell, which also repeats each command."""

    def __init__(self, out=b"", err=b"", code=0, damage=False, lost=False, stuck=False):
        self.out, self.err, self.code = out, err, code
        self.damage, self.lost, self.stuck = damage, lost, stuck
        self.b64, self.script, self.sent = "", None, []

    def execute(self, command, timeout=None):
        self.sent.append(command)
        return f"{command}\r\n{self.answer(command)}\r\n"

    def answer(self, command):
        if command.startswith("mktemp"):
            return FOLDER
        if chunk := re.match(r"echo (\S+) >> ", command):
            self.b64 += chunk[1]
        elif command.startswith("base64 -d"):
            self.script = base64.b64decode(self.b64) + (b"x" if self.damage else b"")
        elif command.startswith("sha256sum"):
            return f"{hashlib.sha256(self.script).hexdigest()}  {FOLDER}/script.py"
        elif " timeout " in command:
            if self.lost:
                raise TimeoutError("connection lost")
            return f"exit={self.code}"
        elif part := re.match(r"echo (MCP-\w+); head -c (\d+) \S+/(out|err)", command):
            data = getattr(self, part[3])[: int(part[2])]
            return f"{part[1]}\r\n{base64.encodebytes(data).decode()}{part[1]}-END"
        elif command.startswith("rm -rf"):
            return "" if self.stuck else "removed"
        return ""


class Device:
    def __init__(self, shell, apps=APPS, os="iosxe"):
        self.shell, self.apps, self.os, self.entered = shell, apps, os, []

    def execute(self, command, **_):
        assert command == "show app-hosting list"
        return self.apps

    @contextmanager
    def guestshell(self, **options):
        self.entered.append(options)
        yield self.shell


def run(device, script="print(1)", **args):
    with (
        patch.object(srv, "_get_device", return_value=device) as connect,
        patch.object(srv, "_enable"),
        patch.object(srv, "_disconnect_device"),
    ):
        call = srv.pyats_guestshell_run(device_name="sw1", script=script, **args)
        result = json.loads(asyncio.run(call))
    return result, connect.called


def test_script_arrives_intact_and_everything_is_removed():
    shell = Shell(out="gr\u00fc\u00df dich\n".encode(), err=b"warn\n", code=3)
    script = "print('a \"b\" $HOME; `x`')\n" + "# \u00e9 filler\n" * 300
    result, _ = run(Device(shell), script)
    assert shell.script == script.encode()
    assert (result["status"], result["exit_status"]) == ("completed", 3)
    assert (result["output"], result["errors"]) == ("gr\u00fc\u00df dich\n", "warn\n")
    assert shell.sent[-1].startswith(f"rm -rf {FOLDER};")
    assert "left_on_device" not in result


def test_guest_shell_is_never_enabled():
    device = Device(Shell())
    run(device)
    assert device.entered[0]["enable_guestshell"] is False
    device = Device(
        Shell(), apps=APPS.replace("guestshell                               RUNNING", "")
    )
    result, _ = run(device)
    assert result["status"] == "not_running" and "other_app" in result["apps"]
    assert device.entered == []


@pytest.mark.parametrize("code", [124, 137])
def test_time_limit(code):
    shell = Shell(out=b"partial", code=code)
    result, _ = run(Device(shell), seconds=7)
    assert result["status"] == "stopped" and result["output"] == "partial"
    assert any("utf-8 timeout -k 2 7 python3 " in command for command in shell.sent)


def test_damaged_script_is_not_run():
    shell = Shell(damage=True)
    result, _ = run(Device(shell))
    assert result["status"] == "error" and "not run" in result["error"]
    assert not any(" timeout " in command for command in shell.sent)
    assert shell.sent[-1].startswith("rm -rf")


def test_lost_contact_is_not_reported_as_failure_or_success():
    result, _ = run(Device(Shell(lost=True, stuck=True)))
    assert result["status"] == "outcome_unknown"
    assert result["left_on_device"] == FOLDER


def test_long_output_is_cut_and_says_so():
    result, _ = run(Device(Shell(out=b"a" * 40_000)))
    assert len(result["output"]) == 16_384 and result["output_cut"] is True
    assert "errors_cut" not in result


@pytest.mark.parametrize(
    "bad",
    [
        {"script": " "},
        {"script": "#" * 16_385},
        {"seconds": 0},
        {"seconds": 121},
        {"script": "from cli import cli\ncli('reload')"},
        {"script": "cli('write erase')"},
        {"script": "cli('delete flash:a')"},
        {"script": "cli('format flash:')"},
    ],
)
def test_bad_input_never_reaches_the_device(bad):
    result, connected = run(Device(Shell()), **bad)
    assert result["status"] == "error" and not connected


def test_python_formatting_is_allowed():
    assert run(Device(Shell()), "print('{}'.format(1))")[0]["status"] == "completed"


def test_other_platforms_are_refused():
    assert run(Device(Shell(), os="nxos"))[0]["status"] == "error"
