"""Packet capture must stay small, clean up, and never invent packets."""

import asyncio
import json
import struct
from unittest.mock import patch

import pytest

from test_pyats_mcp_server import srv

# Layout copied from a Catalyst 9300 with IOS XE 26.02.01. The addresses are made up.
BRIEF = """Starting the packet display ........ Press Ctrl + Shift + 6 to exit

    1   0.000000 02:00:00:00:00:01 -> 02:00:00:00:00:01 LOOP 60 Reply
    2   0.523583   192.0.2.1 -> 192.0.2.2    ICMP 114 Echo (ping) request
"""
DUMP = """Starting the packet display ........ Press Ctrl + Shift + 6 to exit

0000  02 00 00 00 00 01 02 00 00 00 00 01 90 00 00 00   ................
0010  61 62 63 64                                       abcd

0000  02 00 00 00 00 02 02 00 00 00 00 01 08 00 20 20   ..............
"""


class Device:
    os = "iosxe"

    def __init__(self, **replies):
        self.sent, self.replies = [], {"brief": BRIEF, "dump": DUMP, "start": "", **replies}

    def execute(self, command, **_):
        self.sent.append(command)
        last = command.split()[-1]
        if last == "start":
            return self.replies["start"] or "Started capture point : X"
        if last in ("brief", "dump"):
            return self.replies[last]
        if command.startswith("show"):
            return "   Status : Inactive"
        return self.replies.get("define", "") if "limit" in command else ""


def capture(device, tmp_path, **args):
    call = {"device_name": "sw1", "interface": "Gi1/0/1", **args}
    with (
        patch.object(srv, "_get_device", return_value=device),
        patch.object(srv, "_enable"),
        patch.object(srv, "_disconnect_device"),
        patch.object(srv, "_PCAP_DIR", tmp_path / "pcap"),
    ):
        return json.loads(asyncio.run(srv.pyats_packet_capture(**call)))


def removed(device):
    name = device.sent[0].split()[2]
    return device.sent[-1] == f"no monitor capture {name}"


def test_capture_becomes_a_private_pcap(tmp_path):
    device = Device()
    out = capture(device, tmp_path)
    assert out["status"] == "completed" and out["packets"] == 2
    assert out["stopped_by"] == "time limit" and len(out["summary"]) == 2
    (pcap,) = (tmp_path / "pcap").iterdir()
    assert str(pcap) == out["pcap"] and pcap.stat().st_mode & 0o777 == 0o600
    data = pcap.read_bytes()
    assert struct.unpack("<IHHiIII", data[:24])[0] == 0xA1B2C3D4
    first = struct.unpack("<IIII", data[24:40])
    second = struct.unpack("<IIII", data[60:76])
    assert (first[2], second[2], len(data)) == (20, 16, 92)
    assert (first[3], second[3]) == (60, 114)  # size on the wire, not the size kept
    gap = (second[0] - first[0]) * 1_000_000 + second[1] - first[1]
    assert abs(gap - 523583) <= 1
    assert data[56:60] == b"abcd" and removed(device)


def test_command_has_every_limit(tmp_path):
    device = Device()
    capture(
        device,
        tmp_path,
        protocol="tcp",
        source="192.0.2.1",
        direction="in",
        seconds=5,
        max_packets=9,
    )
    assert device.sent[0].split(maxsplit=3)[3] == (
        "interface Gi1/0/1 in match ipv4 protocol tcp host 192.0.2.1 any "
        "limit duration 5 packets 9 packet-len 128"
    )


@pytest.mark.parametrize(
    "replies",
    [{"define": "% busy"}, {"start": "Unable to activate Capture."}, {"dump": "0010  00 01   .."}],
)
def test_failures_are_errors_and_clean_up(tmp_path, replies):
    device = Device(**replies)
    assert capture(device, tmp_path)["status"] == "error"
    assert removed(device) and not (tmp_path / "pcap").exists()


def test_no_packets_is_not_proof(tmp_path):
    out = capture(Device(brief="", dump=""), tmp_path)
    assert out["packets"] == 0 and "does not prove" in out["note"] and "pcap" not in out


def test_unmatched_summary_gives_no_times(tmp_path):
    out = capture(Device(brief=""), tmp_path)
    assert out["packets"] == 2 and out["timestamps"] == "not available"


@pytest.mark.parametrize(
    "bad",
    [
        {"interface": "Gi1/0/1 both match any"},
        {"interface": "Vlan1"},
        {"protocol": "gre"},
        {"source": "192.0.2.1 any"},
        {"destination": "192.0.2.0/24"},
        {"direction": "sideways"},
        {"seconds": 61},
        {"max_packets": 501},
        {"packet_bytes": 32},
    ],
)
def test_bad_input_never_reaches_the_device(tmp_path, bad):
    device = Device()
    assert capture(device, tmp_path, **bad)["status"] == "error" and not device.sent


def test_other_platforms_are_refused(tmp_path):
    device = Device()
    device.os = "nxos"
    assert "IOS XE" in capture(device, tmp_path)["error"] and not device.sent


def test_control_plane_is_allowed(tmp_path):
    device = Device()
    capture(device, tmp_path, interface="control-plane")
    assert " control-plane both match any " in device.sent[0]
