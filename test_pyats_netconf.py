"""NETCONF changes must be previewed, isolated and undone unless kept."""

import asyncio
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from lxml import etree

from test_pyats_mcp_server import srv

NS = "http://cisco.com/ns/yang/Cisco-IOS-XE-native"
NC = "urn:ietf:params:xml:ns:netconf:base:1.0"


def native(inner):
    return f'<native xmlns="{NS}">{inner}</native>'


def port(leaf=""):
    entry = f"<GigabitEthernet><name>1/0/37</name>{leaf}</GigabitEthernet>"
    return native(f"<interface>{entry}</interface>")


class Session:
    """A device with running and candidate datastores and confirmed commit."""

    def __init__(self, candidate=None, capabilities=(":candidate:1.0", ":confirmed-commit:1.1")):
        self.running = port()
        self.candidate = candidate or self.running
        self.server_capabilities = capabilities
        self.device = SimpleNamespace(os="other")
        self.pending, self.calls, self.fail = None, [], None

    @contextmanager
    def locked(self, target):
        self.calls.append(f"lock {target}")
        yield
        self.calls.append("unlock")

    def get_config(self, source, filter=None):
        text = getattr(self, source)
        return SimpleNamespace(data_ele=etree.fromstring(f"<data>{text}</data>"))

    def get(self, filter):
        self.filter = etree.tostring(filter, encoding="unicode")
        return SimpleNamespace(data_ele=etree.fromstring(f"<data>{self.running}</data>"))

    def edit_config(self, target, config, default_operation):
        assert target == "candidate" and default_operation == "merge"
        self.candidate = etree.tostring(config[0], encoding="unicode")

    def validate(self, source):
        if self.fail:
            raise RuntimeError(self.fail)

    def commit(self, confirmed=False, timeout=None, persist=None, persist_id=None):
        if confirmed:
            self.pending = (persist, self.running)
            self.running, self.timeout = self.candidate, timeout
        elif not self.pending or persist_id != self.pending[0]:
            raise RuntimeError("incorrect persist-id")
        else:
            self.pending = None

    def cancel_commit(self, persist_id):
        if not self.pending or persist_id != self.pending[0]:
            raise RuntimeError("incorrect persist-id")
        self.running, self.pending = self.pending[1], None

    def discard_changes(self):
        self.calls.append("discard")
        self.candidate = self.running

    def disconnect(self):
        self.calls.append("closed")


def call(session, name, *args, **kwargs):
    with patch.object(srv, "_get_netconf_session", return_value=session):
        return json.loads(asyncio.run(getattr(srv, name)("sw1", *args, **kwargs)))


CHANGE = port("<description>test</description>")
LEAF = "/native/interface/GigabitEthernet[1/0/37]/description = test"


def test_preview_is_the_default_and_applies_nothing():
    session = Session()
    out = call(session, "pyats_netconf_change", CHANGE)
    assert out["status"] == "preview" and out["diff"] == [f"+{LEAF}"]
    assert session.running == port() and session.pending is None
    assert session.calls == ["lock candidate", "discard", "unlock", "closed"]


@pytest.mark.parametrize("action, status", [("keep", "kept"), ("undo", "undone")])
def test_change_is_pending_until_finished_from_another_session(action, status):
    session = Session()
    out = call(session, "pyats_netconf_change", CHANGE, preview=False, undo_after_seconds=60)
    assert out["status"] == "pending" and session.timeout == "60"
    assert "discard" not in session.calls
    wrong = call(session, "pyats_netconf_finish", "other", action)
    assert wrong["status"] == "error" and "persist-id" in wrong["error"]
    done = call(session, "pyats_netconf_finish", out["change_id"], action)
    assert done["status"] == status
    assert ("test" in session.running) is (action == "keep")


def test_other_peoples_uncommitted_edits_are_left_alone():
    session = Session(candidate=port("<description>theirs</description>"))
    out = call(session, "pyats_netconf_change", CHANGE, preview=False)
    assert out["status"] == "error" and "uncommitted" in out["error"]
    assert "theirs" in session.candidate and session.pending is None
    assert "discard" not in session.calls


def test_rejected_change_is_discarded_and_the_session_closed():
    session = Session()
    session.fail = "invalid value"
    out = call(session, "pyats_netconf_change", CHANGE, preview=False)
    assert out["status"] == "error" and "invalid value" in out["error"]
    assert session.candidate == session.running == port()
    assert session.calls[-1] == "closed" and "discard" in session.calls


def test_ios_xe_reads_the_native_model_and_the_edited_one():
    session = Session()
    assert srv._netconf_scope(session, []) is None
    session.device.os = "iosxe"
    tops = srv._xml_elements('<interfaces xmlns="http://openconfig.net/x"/>', "config")
    tags = [etree.QName(e).localname for e in srv._netconf_scope(session, tops)]
    assert sorted(tags) == ["interfaces", "native"]


def test_device_errors_are_short():
    error = SimpleNamespace(
        tag="unknown-element", message=None, info="<bad-element>x</bad-element>", path="\n /rpc "
    )
    assert srv._netconf_error(error) == "unknown-element, element x, at /rpc"
    assert srv._netconf_error(ValueError("plain")) == "plain"


def test_device_without_confirmed_commit_is_refused():
    session = Session(capabilities=(":writable-running:1.0",))
    out = call(session, "pyats_netconf_change", CHANGE, preview=False)
    assert out["status"] == "error" and session.running == port()


@pytest.mark.parametrize(
    "config",
    [
        "",
        "<native/>",
        "not xml",
        '<!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]>'
        + port("<description>&e;</description>"),
        f'<native xmlns="{NS}" nc:operation="remove"/>',
        native('<interface nc:operation="delete"/>'),
        native('<interface><GigabitEthernet nc:operation="replace"/></interface>'),
    ],
)
def test_unsafe_or_bad_config_never_connects(config):
    with patch.object(srv, "_get_netconf_session", side_effect=AssertionError("connected")):
        out = json.loads(asyncio.run(srv.pyats_netconf_change("sw1", config, preview=False)))
    assert out["status"] == "error"


def test_one_item_can_be_removed():
    tops = srv._xml_elements(port('<description nc:operation="remove"/>'), "config")
    assert srv._netconf_guardrails(tops) is None


@pytest.mark.parametrize("seconds", [0, 29, 3601])
def test_window_is_bounded(seconds):
    out = call(Session(), "pyats_netconf_change", CHANGE, undo_after_seconds=seconds)
    assert out["status"] == "error"


def test_get_uses_a_subtree_filter_and_limits_the_result():
    session = Session()
    out = call(session, "pyats_netconf_get", port("<description/>"))
    assert out["status"] == "completed" and "1/0/37" in out["data"]
    assert 'type="subtree"' in session.filter and NC in session.filter
    with patch.object(srv, "_NETCONF_MAX_CHARS", 10):
        assert "Limit" in call(session, "pyats_netconf_get", port())["error"]
    session.running = ""
    assert call(session, "pyats_netconf_get", port())["status"] == "no_data"
    assert call(session, "pyats_netconf_get", port(), source="startup")["status"] == "error"
