"""Measure native vs selective resolution and Genie parity. No device I/O.

Run from an isolated checkout with the pinned real dependencies installed.
All inputs are synthetic and the Python audit hook denies network connections.
"""

import asyncio
import gc
import json
import logging
import os
import statistics
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import yaml


def offline(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.bind"}:
        raise RuntimeError("offline only")


def inventory(n):
    return {
        "testbed": {
            "name": "offline",
            "credentials": {
                "default": {"username": "%ENV{OFFLINE_USER}", "password": "%ENV{OFFLINE_SYNTHETIC}"}
            },
        },
        "devices": {
            f"router-{i:03}": {
                "os": ("iosxe", "nxos", "asa")[i % 3],
                "type": ("router", "switch", "firewall")[i % 3],
                "connections": {
                    "defaults": {"class": "unicon.Unicon"},
                    "cli": {
                        "protocol": "ssh",
                        "ip": f"198.18.{i//250}.{i % 250 + 1}",
                        "ssh_options": "-o StrictHostKeyChecking=yes",
                        "settings": {"POST_DISCONNECT_WAIT_SEC": 0},
                        "arguments": {
                            "init_config_commands": [],
                            "init_exec_commands": [],
                            "log_stdout": False,
                            "reconnect": False,
                            "logfile": os.devnull,
                        },
                    },
                },
            }
            for i in range(n)
        },
    }


SAMPLES = [
    (
        "iosxe",
        "show version",
        """Cisco IOS XE Software, Version 17.09.04
Cisco IOS Software [Cupertino], ISR Software (LAB-UNIVERSALK9-M), Version 17.9.4, RELEASE SOFTWARE
Copyright (c) 2001-2024
test1 uptime is 2 hours
""",
    ),
    (
        "nxos",
        "show interface brief",
        """Port VRF Status IP Address Speed MTU
mgmt0 -- up 192.0.2.5 1000 1500
""",
    ),
    (
        "asa",
        "show version",
        """Cisco Adaptive Security Appliance Software Version 9.14(2)
Device Manager Version 7.14(1)
Compiled on Thu 11-Jan-24 04:05 by builder
test1 up 2 hours
Hardware: ASAv, 2048 MB RAM, CPU Virtual 2200 MHz
""",
    ),
]


def parity(server, device_class):
    cases = {}
    for platform, cmd, raw in SAMPLES:
        device = device_class(name="offline", os=platform)
        calls = []

        def execute(command, **kwargs):
            calls.append(command)
            return raw

        device.is_connected = lambda *a, **kw: True
        device.cli = type("OfflineCLI", (), {"execute": staticmethod(execute)})()
        device.execute = execute
        original = device.parse(cmd)
        assert calls == [cmd] and original
        calls.clear()
        with (
            patch.object(server, "_get_device", return_value=device),
            patch.object(server, "_disconnect_device"),
        ):
            result = server._execute_show_command("offline", cmd)
            assert result["parsed"] and original == result["output"] and calls == [cmd], platform
            calls.clear()
            raw = "synthetic unrecognized line"
            failed = server._execute_show_command("offline", cmd)
            assert not failed["parsed"] and failed["output"] == raw and calls == [cmd], platform
        cases[platform] = {"equal": True, "success_calls": 1, "fallback_calls": 1}
    return cases


def check(server, path):
    from genie.conf.base import Device

    metrics = {
        "pyats": version("pyats"),
        "genie": version("genie.libs.parser"),
        "parsers": parity(server, Device),
    }
    server.loader.load(inventory(1))
    reference = None
    for selective in (False, True):
        label = "selective" if selective else "native"
        times = []
        server._SELECTIVE = selective
        for _ in range(5):
            server._testbed_cache = {"tb": None, "loaded_at": 0}
            gc.collect()
            start = time.perf_counter()
            tb = server._load_testbed()
            selected = tb.devices.get("router-001")
            times.append(round(time.perf_counter() - start, 5))
            gc.collect()
            assert selected.credentials.default.username == "synthetic"
        metrics[label] = {"repetitions_s": times, "median_s": statistics.median(times)}
        listed = json.loads(asyncio.run(server.pyats_list_devices()))
        found = json.loads(asyncio.run(server.pyats_search_devices("router")))
        assert len(listed["devices"]) == len(found["matches"]) == 300
        actual = {}
        for name in listed["devices"]:
            dev = tb.devices.get(name)
            assert dev is tb.devices.get(name)
            cli = dev.connections.cli
            actual[name] = (
                dev.name,
                dev.os,
                dev.type,
                dev.platform,
                str(cli.ip),
                dict(cli.arguments),
                dict(cli.settings),
                cli.ssh_options,
                dev.credentials.default.username,
            )
        if reference is None:
            reference = (actual, listed, found)
        else:
            assert reference == (actual, listed, found)
    metrics["matched_rows"] = len(actual)
    return metrics


def main():
    sys.addaudithook(offline)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    logging.disable(logging.WARNING)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "testbed.yaml"
        path.write_text(yaml.safe_dump(inventory(300), sort_keys=False))
        for key in list(os.environ):
            if key.startswith("PYATS_"):
                os.environ.pop(key)
        os.environ.update(
            OFFLINE_USER="synthetic",
            OFFLINE_SYNTHETIC="fixture",
            PYATS_TESTBED_PATH=str(path),
            PYATS_MCP_ARTIFACTS_DIR=tmp,
            PYTHON_DOTENV_DISABLED="1",
        )
        import pyats_mcp_server as server

        print(json.dumps(check(server, path), indent=2))


if __name__ == "__main__":
    main()
