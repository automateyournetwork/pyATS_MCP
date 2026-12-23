"""Before and after state must survive a restart and never hide a failed read."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from test_pyats_mcp_server import srv


class Device:
    def __init__(self, **state):
        self.state, self.up = state, True

    def learn(self, feature):
        value = self.state[feature]
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(info=value, exclude=["last_change"])

    def is_connected(self):
        return self.up


@pytest.fixture(autouse=True)
def state_dir(tmp_path):
    with (
        patch.object(srv, "_STATE_DIR", tmp_path / "state"),
        patch.object(srv, "_disconnect_device"),
    ):
        yield tmp_path / "state"


def call(device, name, *args):
    with patch.object(srv, "_get_device", return_value=device):
        return json.loads(asyncio.run(getattr(srv, name)("sw1", *args)))


def port(status="up", **counters):
    return {"Gi1": {"oper_status": status, "last_change": 1, "counters": counters}}


def compare(before, after):
    assert call(before, "pyats_state_snapshot", "chg", list(before.state))["status"] != "error"
    return call(after, "pyats_state_compare", "chg")


def test_change_is_found_and_noise_is_named():
    out = compare(Device(interface=port(in_pkts=1)), Device(interface=port("down", in_pkts=9)))
    result = out["results"]["interface"]
    assert out["overall"] == "changed"
    assert result["changes"] == ['Gi1/oper_status: "up" -> "down"']
    assert result["ignored_fields"] == ["in_pkts"]


def test_only_noise_is_unchanged_but_rising_errors_are_not():
    before = Device(interface=port(in_pkts=1, in_crc_errors=0))
    assert compare(before, Device(interface=port(in_pkts=5, in_crc_errors=0)))["overall"] == (
        "unchanged"
    )
    out = call(Device(interface=port(in_pkts=5, in_crc_errors=7)), "pyats_state_compare", "chg")
    assert out["results"]["interface"]["error_counters_up"] == [
        "Gi1/counters/in_crc_errors: 0 -> 7"
    ]
    assert out["overall"] == "changed"


def test_failed_read_is_never_unchanged():
    out = compare(Device(vlan={"1": "a"}, bgp={}), Device(vlan=ValueError("x"), bgp={}))
    assert out["overall"] == "incomplete"
    assert out["results"]["vlan"]["state"] == "unknown"
    assert out["results"]["bgp"]["state"] == "empty"


def test_state_that_disappears_is_a_change():
    out = compare(Device(bgp={"peer": "up"}), Device(bgp={}))
    assert out["overall"] == "changed"
    assert 'peer: removed (was "up")' in out["results"]["bgp"]["changes"]


def test_snapshot_is_private_and_not_overwritten(state_dir):
    device = Device(vlan={"1": "a"})
    assert call(device, "pyats_state_snapshot", "chg", ["vlan"])["features"] == {"vlan": "saved"}
    (saved,) = state_dir.iterdir()
    assert saved.stat().st_mode & 0o777 == 0o600 and state_dir.stat().st_mode & 0o777 == 0o700
    again = call(device, "pyats_state_snapshot", "chg", ["vlan"])
    assert again["status"] == "error" and "exists" in again["error"]


def test_nothing_learned_saves_nothing(state_dir):
    out = call(Device(vlan=ValueError("x")), "pyats_state_snapshot", "chg", ["vlan"])
    assert out["status"] == "error" and not state_dir.exists()


@pytest.mark.parametrize("name", ["", "../x", "a/b", ".hidden", "x" * 65])
def test_names_cannot_leave_the_directory(name):
    out = call(None, "pyats_state_snapshot", name, ["vlan"])
    assert out["status"] == "error" and "Names" in out["error"]


@pytest.mark.parametrize("features", [[], ["a"] * 0, ["../x"], [f"f{i}" for i in range(9)]])
def test_features_are_bounded(features):
    assert call(None, "pyats_state_snapshot", "chg", features)["status"] == "error"


def test_platform_style_features_are_read_from_attributes():
    ops = SimpleNamespace(maker=object(), device=object(), exclude=["x"], chassis="C9300-48T")
    assert srv._ops_state(ops) == {"chassis": "C9300-48T"}
    assert srv._ops_state(SimpleNamespace(maker=object(), raw_data=False)) == {}
