# pyATS MCP Server
[![Trust Score](https://archestra.ai/mcp-catalog/api/badge/quality/automateyournetwork/pyATS_MCP)](https://archestra.ai/mcp-catalog/automateyournetwork__pyats_mcp)

[![Available on CodeGuilds](https://img.shields.io/badge/Available_on-CodeGuilds-6366f1)](https://codeguilds.dev/packages/pyats-mcp)

Cisco pyATS and Genie already know how to talk to a network — parsing show commands, pushing configuration, learning feature state, running declarative tests. What they didn't have was a way for an AI agent to drive any of it directly. This server closes that gap: it wraps pyATS/Genie as a set of structured, guarded MCP tools that an agent like Claude can call against a real testbed, over the Model Context Protocol's current Streamable HTTP transport.

Point an agent at it and it can look up a device, run and parse a show command, apply configuration with a rollback point, learn and diff a feature's state before and after a change, fan a command out across a fleet — one thread pool or one process per device — run a declarative Blitz or Robot Framework test, or call a device's REST/RESTCONF API directly. Every risky path is guarded before it reaches a device, and every call lands in an in-memory audit log the agent can review mid-session.

---

> [!TIP]
> ### Testbed-free: build testbeds dynamically, in memory
> You don't need a `testbed.yaml`. The `pyats_testbed_*` tools build a pyATS testbed **on the fly** from Itential Inventory Manager (the default source), NetBox, Nautobot, Catalyst Center, any JSON REST API, or inline/file CSV, JSON, YAML and XML, using a declarative field mapping. The testbed lives in server memory, is activated with one call, and every existing tool (`pyats_run_show_command`, `pyats_configure_device`, ...) uses it immediately. Start the server with `PYATS_MCP_DYNAMIC_ONLY=1` and no YAML at all. Credentials stay on the server as `%ENV{}` references and never pass through the model. See [Dynamic Testbeds](#dynamic-testbeds) and the [technical write-up](docs/dynamic-testbeds.md).

---

## At a glance

- **Transport** — Streamable HTTP (`mcp>=2.3.0`), stateful or stateless, chosen with one environment variable. STDIO is gone.
- **44 tools** across discovery, show commands, cable tests, configuration, NETCONF, Genie learn/diff, Genie Clean, declarative testing (Blitz, Robot Framework, AEtest), generic REST/RESTCONF, and Cisco XPresso.
- **Two ways to fan out** a command across many devices — a shared thread pool for everyday use, or one OS process per device (`pyats.async_.pcall`) when you want real isolation at scale.
- **Guardrails, not honor systems** — dangerous commands are blocked before they reach a device, Genie Clean can never run a stage that reboots or reimages one, and destructive actions require an exact confirmation phrase.
- **Nothing hard-coded** — every credential and device detail lives in `.env`, pulled into `testbed.yaml` at runtime via `%ENV{}` substitution.

---

## Prerequisites

- Python 3.10+
- A pyATS `testbed.yaml` pointed at real or virtual network devices — a physical lab, Cisco Modeling Labs / VIRL / GNS3, or anything else Unicon can reach over SSH/Telnet. pyATS MCP doesn't simulate a network; it drives one. A static `testbed.yaml` is optional: see [Dynamic Testbeds](#dynamic-testbeds).
- An MCP-capable client to talk to it — see [Connect Your Agent](#connect-your-agent) below.

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/automateyournetwork/pyATS_MCP
cd pyATS_MCP
pip install -r requirements.txt

# 2. Configure your environment
cp .env.example .env
# Edit .env — see Configuration below

# 3. Run locally on 127.0.0.1:8080
python3 pyats_mcp_server.py
```

The local MCP endpoint is `http://127.0.0.1:8080/mcp`. For remote access, configure a bearer token and HTTPS as described under [Security](#security).

### With [uv](https://docs.astral.sh/uv/)

```bash
git clone https://github.com/automateyournetwork/pyATS_MCP
cd pyATS_MCP
cp .env.example .env   # edit — see Configuration below

uv sync                              # creates .venv and installs dependencies
uv run python pyats_mcp_server.py    # serves http://127.0.0.1:8080/mcp
```

Requires Python 3.10+ (3.12 or older is the safest fit for `pyats[full]`). For development, add the dev extras with `uv sync --extra dev` and run `uv run pytest`.

---

## Configuration

All device details and credentials live in a `.env` file — nothing is hard-coded in the repo.

### 1. Copy the template

```bash
cp .env.example .env
```

### 2. Set the server variables

```dotenv
PYATS_TESTBED_PATH=/absolute/path/to/your/testbed.yaml
PYATS_MCP_ARTIFACTS_DIR=          # default: ~/.pyats-mcp/artifacts
PYATS_MCP_KEEP_ARTIFACTS=1        # 1 = keep, 0 = delete after each run
PYATS_MCP_TESTBED_CACHE_TTL=30    # seconds before testbed reloads from disk
PYATS_MCP_CONN_CACHE_TTL=0        # seconds to keep connections alive (0 = off)
PYATS_MCP_OP_LOG_MAX=500          # max entries in the in-memory operation log

# Transport (Streamable HTTP only — STDIO is not supported)
PYATS_MCP_TRANSPORT_MODE=stateful # stateful (default) | stateless
# PYATS_MCP_HTTP_HOST=127.0.0.1   # native default
PYATS_MCP_HTTP_PORT=8080
# PYATS_MCP_HTTP_TOKEN=           # required for remote access and Docker

# Optional — only needed for pyats_xpresso_request
XPRESSO_URL=
XPRESSO_API_TOKEN=
XPRESSO_GROUP=
```

`PYATS_MCP_TRANSPORT_MODE=stateless` sets `stateless_http=True` on the Streamable HTTP transport, so no server-side session state is retained between requests from clients still negotiating the older, handshake-based protocol. Clients speaking the current MCP protocol (2026-07-28, SEP-2575) are handshake-free by default regardless of this setting — that comes from the `mcp>=2.3.0` SDK itself, not anything configured here.

### 3. Add a block for each device

Every device in your `testbed.yaml` uses `%ENV{VAR}` substitution, so credentials and connection details are read from `.env` at runtime.

Use the `{DEVICENAME}_{FIELD}` naming convention:

```dotenv
# Supported os values: iosxe | iosxr | nxos | ios | eos | junos | panos | linux | windows
# Set os=generic and platform="" to let Unicon autodetect on first connect.

CORE1_IP=10.1.1.1
CORE1_PORT=22
CORE1_OS=iosxe
CORE1_PLATFORM=cat9k
CORE1_USERNAME=admin
CORE1_PASSWORD=s3cr3t
CORE1_ENABLE_PASSWORD=s3cr3t

FW1_IP=10.1.1.2
FW1_PORT=22
FW1_OS=panos
FW1_PLATFORM=
FW1_USERNAME=admin
FW1_PASSWORD=s3cr3t
# (no enable password for Palo Alto)

LINUX1_IP=10.1.1.3
LINUX1_PORT=22
LINUX1_OS=linux
LINUX1_PLATFORM=ubuntu
LINUX1_USERNAME=admin
LINUX1_PASSWORD=s3cr3t
# (no enable password for Linux)
```

If a group of devices shares credentials, define group-level vars and reference them across devices:

```dotenv
SITE_A_USERNAME=netops
SITE_A_PASSWORD=s3cr3t
SITE_A_ENABLE_PASSWORD=s3cr3t
```

### 4. Reference the variables in testbed.yaml

```yaml
devices:
  CORE1:
    alias: "Core Switch 1"
    type: "switch"
    os: "%ENV{CORE1_OS}"
    platform: "%ENV{CORE1_PLATFORM}"
    credentials:
      default:
        username: "%ENV{CORE1_USERNAME}"
        password: "%ENV{CORE1_PASSWORD}"
      enable:
        password: "%ENV{CORE1_ENABLE_PASSWORD}"
    connections:
      cli:
        protocol: ssh
        ip: "%ENV{CORE1_IP}"
        port: "%ENV{CORE1_PORT}"
        arguments:
          connection_timeout: 360
```

> For devices with unknown OS, set `os: "%ENV{DEVICE_OS}"` with `DEVICE_OS=generic` in `.env`
> and optionally add `learn_os: true` under `arguments:` — Unicon will detect and cache the OS
> after the first connection.

---

## Docker

### Build

```bash
docker build -t pyats-mcp-server .
```

### Run

Set `PYATS_MCP_HTTP_TOKEN` in your private `.env` and leave `PYATS_MCP_HTTP_HOST` unset in that file. The image sets the bind address to `0.0.0.0` inside the container, so it requires the token even when Docker publishes the port only on the host's loopback interface.

```bash
docker run -p 127.0.0.1:8080:8080 --rm \
  --env-file /absolute/path/to/.env \
  -e PYATS_TESTBED_PATH=/app/testbed.yaml \
  -v /absolute/path/to/testbed.yaml:/app/testbed.yaml \
  pyats-mcp-server
```

Connect to `http://127.0.0.1:8080/mcp` and send the configured bearer token.

---

## Connect Your Agent

The examples below use a local Streamable HTTP endpoint. For Docker or any server with a token configured, send `Authorization: Bearer <token>` on every request. For a remote server, use its HTTPS URL.

### Claude Code

```bash
claude mcp add --transport http pyats http://localhost:8080/mcp

# With the server token exported in your shell (user-local client configuration)
claude mcp add --transport http pyats http://localhost:8080/mcp \
  --header "Authorization: Bearer ${PYATS_MCP_HTTP_TOKEN:?export the server token}"
```

Or drop it straight into `.mcp.json` (project-scoped, committed to the repo) or `~/.claude.json` (user-scoped):

```json
{
  "mcpServers": {
    "pyats": { "type": "http", "url": "http://localhost:8080/mcp" }
  }
}
```

### VS Code (GitHub Copilot Chat)

Add a `.vscode/mcp.json` in the workspace (or run **MCP: Add Server** from the Command Palette):

```json
{
  "servers": {
    "pyats": { "type": "http", "url": "http://localhost:8080/mcp" }
  }
}
```

### OpenAI Codex CLI

```bash
codex mcp add pyats --url http://localhost:8080/mcp

# With the server token exported in the Codex client's environment
codex mcp add pyats --url http://localhost:8080/mcp --bearer-token-env-var PYATS_MCP_HTTP_TOKEN
```

Or in `~/.codex/config.toml`:

```toml
[mcp_servers.pyats]
url = "http://localhost:8080/mcp"
```

### Claude Desktop

Claude Desktop's `claude_desktop_config.json` is stdio-only — putting a `url` field in it doesn't work (it's a known issue, not a supported path). Remote/HTTP servers are added instead as a **Custom Connector** under Settings → Connectors, and Desktop connects to it from Anthropic's cloud, not your local machine — so it needs a real, publicly-reachable HTTPS URL, not `localhost`.

To point Desktop at a server running on your own machine anyway, bridge it through [`mcp-remote`](https://www.npmjs.com/package/mcp-remote) as a local stdio proxy:

```json
{
  "mcpServers": {
    "pyats": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "http://localhost:8080/mcp", "--transport", "http-only"]
    }
  }
}
```

### Raw Python (LangGraph, custom agents, anything else)

```python
import os

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

async def main():
    url = "http://127.0.0.1:8080/mcp"
    token = os.getenv("PYATS_MCP_HTTP_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with httpx2.AsyncClient(headers=headers) as http:
        async with Client(streamable_http_client(url, http_client=http)) as client:
            tools = await client.list_tools()
            result = await client.call_tool(
                "pyats_run_show_command",
                arguments={"device_name": "CORE1", "command": "show version"},
            )
```

---

## Asynchronous MCP Tasks

MCP supports returning a task handle immediately and retrieving the result later.
This server implements the **2026-07-28 `io.modelcontextprotocol/tasks` extension**
using the Python SDK's extension hooks (`mcp>=2.3.0`). It does not implement the
older experimental 2025-11-25 `tasks/result` / `tasks/list` protocol.
See the [Tasks specification](https://tasks.extensions.modelcontextprotocol.io/specification/2026-07-28/tasks)
and [Python SDK extension API](https://py.sdk.modelcontextprotocol.io/advanced/extensions/).

All 22 device I/O, remote request and test execution tools use tasks when the client
advertises this extension on the request. Device inventory/search, snapshot diffs,
and operation history remain immediate. Existing clients that do not advertise
Tasks keep the ordinary tool result behavior. Client support must match this
extension; merely supporting the older experimental Tasks API is insufficient.

The initial `tools/call` request includes this metadata (alongside `name` and `arguments`):

```json
{
  "_meta": {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {
      "extensions": {"io.modelcontextprotocol/tasks": {}}
    }
  }
}
```

The response has `resultType: "task"`, `taskId`, `status: "working"`, timestamps,
and `pollIntervalMs`. Poll `tasks/get` with `{"taskId": "..."}` and the same metadata.
Its response has `resultType: "complete"`; inspect **status** to determine whether
the work has finished. A completed task contains the original MCP tool response in
`result`. A protocol failure uses `status: "failed"` and `error`; a tool error still
uses `status: "completed"` and preserves the tool's error payload. HTTP requests use
`Mcp-Method` and `Mcp-Name` headers; for task methods `Mcp-Name` is the task ID.

Run the [example polling client](examples/task_client.py):

```bash
python examples/task_client.py http://localhost:8080/mcp pyats_run_show_command \
  '{"device_name":"router-1","command":"show version"}'
```

For authenticated servers, export `PYATS_MCP_HTTP_TOKEN` in the client shell and add `--auth` to the command.

`tasks/cancel` acknowledges cancellation intent. Queued work is cancelled before
execution. Once a tool starts, it finishes and retains its result: cancelling an
await cannot safely stop an SSH command, reverse a configuration change, or kill
a test subprocess. `tasks/update` acknowledges and ignores input response keys;
these tools do not request interactive input. Notifications are not implemented;
clients use polling and honor `pollIntervalMs` (1 second).

| Variable | Default | Meaning |
|---|---|---|
| `PYATS_MCP_TASK_DB` | `<artifacts directory>/tasks.sqlite3` | Persistent task/result store |
| `PYATS_MCP_TASK_WORKERS` | `4` | Maximum simultaneous long-running tool calls |
| `PYATS_MCP_TASK_MAX` | `1000` | Maximum retained tasks, including queued/running tasks |
| `PYATS_MCP_TASK_RETENTION` | `86400` | Seconds to retain terminal results |

The worker limit applies to ordinary calls too. Multi-device tools retain their
internal fan-out. Calls targeting the same device are serialized for the full tool
operation, including config snapshots and diffs; independent devices can execute
concurrently. Dynamic Python/Robot tests reserve all testbed devices. Scripts that
connect to devices outside the supplied testbed remain responsible for their own
concurrency. Scoped TTL eviction runs on an idle timer.

Tasks survive HTTP disconnects in both stateful and stateless modes. SQLite commits
the handle before returning it and preserves terminal results across restarts.
Running tasks have `ttlMs: null`; completion sets a TTL measured from creation that
includes the retention period. Expired results are removed on subsequent task
submission. Admission is rejected when the retained-task limit is reached.
On restart, unfinished tasks become failed with an unknown-outcome message; they
are **never automatically replayed**. Inspect device state before retrying changes.
Graceful shutdown cancels queued tasks and drains active operations.

Run **one server process per task database**; a file lock enforces this. For Docker,
mount a persistent directory and point `PYATS_MCP_TASK_DB` into it. Horizontal
replicas require separate stores and routing each task ID back to its owning
replica. This implementation is not a distributed task queue.

The database contains tool results, potentially including configurations, and is
created with owner-only permissions. Authenticated tasks are bound to the verified
client/issuer/subject identity. Clients using the shared token have the same identity.
On a token-free loopback server, possession of a task ID grants access to that task.
Retrieve outstanding results before enabling a token on an existing server, since those
tasks belong to the anonymous identity. Keep task IDs and the database private.

## What To Ask It

Once connected, talk to it like you'd talk to someone who already knows the network:

- *"What devices are in the testbed?"* → `pyats_list_devices`
- *"Show me the BGP summary on CORE1"* → `pyats_run_show_command`, parsed into structured JSON
- *"Snapshot CORE1's OSPF state, then apply this config and show me what changed"* → `pyats_learn_feature` (before) → `pyats_configure_with_diff` → `pyats_learn_feature` (after) → `pyats_diff_learned_snapshots`
- *"Run `show ip interface brief` across every switch"* → `pyats_run_show_command_multi` (or `pyats_pcall_show_command` for process-per-device isolation at real scale)
- *"If that config change breaks anything, roll it back"* → `pyats_rollback_config`
- *"Run this Blitz test against R1 and R2"* / *"Run this Robot Framework suite"* → `pyats_run_blitz` / `pyats_run_robot`

The agent chains these itself — you describe the outcome, it picks the tools.

---

## Available Tools

44 tools, grouped by what they do.

**Discovery**

| Tool | Description |
|------|-------------|
| `pyats_list_devices` | List all devices in the testbed |
| `pyats_search_devices` | Fuzzy-search devices by name or alias |
| `pyats_search_parsers` | Search the installed Genie library for commands that return structured JSON, with optional schemas |

**Show commands**

| Tool | Description |
|------|-------------|
| `pyats_run_show_command` | Run a validated show command; returns parsed JSON or raw output |
| `pyats_run_show_command_multi` | Run a show command across multiple devices concurrently (thread pool) |
| `pyats_pcall_show_command` | Same, but one OS process per device (`pyats.async_.pcall`) instead of a shared thread pool |
| `pyats_show_running_config` | Retrieve the full running configuration (raw text) |
| `pyats_show_logging` | Retrieve device system logs via `show logging` |
| `pyats_ping_from_network_device` | Execute a ping from a network device |
| `pyats_run_linux_command` | Run a command on a Linux host |

**Configuration**

| Tool | Description |
|------|-------------|
| `pyats_configure_device` | Apply configuration commands with safety guardrails |
| `pyats_configure_devices_multi` | Apply configuration across multiple devices concurrently (thread pool) |
| `pyats_pcall_configure_devices` | Same, but one OS process per device |
| `pyats_configure_with_diff` | Apply config and return a before/after diff |
| `pyats_rollback_config` | Roll back to the last saved snapshot. On IOS and IOS XE it uses `configure replace` and checks the result. Other platforms only get the old lines re-applied |

**State & diagnostics**

| Tool | Description |
|------|-------------|
| `pyats_device_health` | Snapshot CPU, memory, interfaces, and routing state |
| `pyats_get_neighbors` | Retrieve CDP/LLDP neighbors |
| `pyats_find_interface_by_ip` | Find which interface owns a given IP address |
| `pyats_learn_feature` | Genie `device.learn()` for a whole feature (interface, ospf, bgp, …), optionally saved as a named snapshot |
| `pyats_diff_learned_snapshots` | Diff two snapshots saved by `pyats_learn_feature` |
| `pyats_state_snapshot` | Save learned features before a change. The snapshot is a private file in `PYATS_MCP_STATE_DIR` (default `~/.pyats-mcp/state`), so it survives a restart |
| `pyats_state_compare` | Learn the same features again and list what changed. Ignores traffic counters and timers, and always reports rising error counters and failed reads |
| `pyats_packet_capture` | Take a small, limited capture on one IOS XE port or its control plane, and save it as a private pcap in `PYATS_MCP_PCAP_DIR` (default `~/.pyats-mcp/pcap`). Uses no file server or device flash |
| `pyats_guestshell_run` | Run one short, approved Python 3 script in Guest Shell on IOS XE, with a time limit. Returns output, errors and exit status, and removes the script afterwards. Never enables IOx or Guest Shell. A script can change the device, so treat it like a configuration change |
| `pyats_cable_diagnostics` | Read or run a copper cable test (TDR) on one IOS or IOS XE switch port. See [Cable tests](#cable-tests) |
| `pyats_diagnostic_bundle` | Run a fixed set of read-only IOS XE commands over one connection: `interface`, `layer2`, `hardware`, `platform_health`, `stack`, `licensing`, `eem`, `forwarding`, `upgrade`, `capacity` or `access_security` |

**Testing & automation**

| Tool | Description |
|------|-------------|
| `pyats_clean_device` | Genie Clean (Kleenex), restricted to non-destructive `connect`+`execute_command` stages; `dry_run=True` by default |
| `pyats_run_blitz` | Run a declarative pyATS Blitz YAML test |
| `pyats_run_robot` | Run a Robot Framework suite using the `pyats.robot`/`genie.libs.robot` keyword libraries |
| `pyats_run_dynamic_test` | Execute a sandboxed pyATS AEtest script |

**APIs**

| Tool | Description |
|------|-------------|
| `pyats_rest_request` | Generic REST/RESTCONF/NX-API call via pyATS's `rest.connector` (a separate connection type from CLI/SSH). If a device has both `ssh` and `rest` connections, set `via: ssh` under `connections.defaults` so the CLI tools know which to use |
| `pyats_netconf_get` | Read selected YANG data over NETCONF. Needs a `netconf` connection block with `class: yang.connector.Netconf` |
| `pyats_netconf_change` | Preview a NETCONF change, or apply it with a time limit. The device undoes it unless it is kept. Needs a candidate datastore and confirmed commit; on IOS XE, `netconf-yang feature candidate-datastore` |
| `pyats_netconf_finish` | Keep or undo a pending NETCONF change by its ID |
| `pyats_xpresso_request` | Authenticated call to Cisco XPresso's REST API v2 (test requests, jobs, testbeds, images, …) |

**Dynamic testbeds** — see [Dynamic Testbeds](#dynamic-testbeds)

| Tool | Description |
|------|-------------|
| `pyats_testbed_sources` | Which sources are configured on the server, allow-lists, active testbed |
| `pyats_testbed_source_inventories` | List Itential Inventory Manager inventories with node counts |
| `pyats_testbed_build` | Build an in-memory testbed from Itential, NetBox, Nautobot, Catalyst Center, csv/json/yaml/xml or any REST API |
| `pyats_testbed_validate` | pyATS schema check, credential env check, optional TCP reachability |
| `pyats_testbed_activate` | Switch every other tool to a dynamic testbed (or back to `static`) |
| `pyats_testbed_list` / `pyats_testbed_get` / `pyats_testbed_delete` | Inspect and manage in-memory testbeds |

**Session**

| Tool | Description |
|------|-------------|
| `pyats_get_operation_log` | Retrieve the in-memory operation log |

---

## Cable tests

`pyats_cable_diagnostics` returns each wire pair's status and length, plus a verdict: `normal`, `open_at_port`, `fault` or `incomplete`.

```json
{"device_name": "sw1", "interface": "Gi1/0/37", "run_test": true}
```

- By default the tool only reads the last stored result. `run_test=true` starts a new test.
- **A test can drop the link.** Unless the port is `notconnect`, the tool refuses until the caller sends `allow_link_disruption=true`. Get approval for that exact port first.
- The switch reports `Not Completed` until every pair is measured, so the tool polls. This took about 13 seconds on a Catalyst 9300.
- `open_at_port` means every pair is open at about 0 m, which usually means no cable is plugged in.
- If a call ends as `incomplete` or `outcome_unknown`, read the result with `run_test=false` before starting another test.
- When collection limits are enabled, this tool is refused. Read a stored result with `pyats_run_show_command` instead.

Parsing needs the pinned pyATS 26.9. Genie 25.2 cannot parse Catalyst 9300 TDR output correctly.

---

## Dynamic Testbeds

Build a testbed **in memory, at runtime, from whatever your source of truth is** — no
`testbed.yaml` round-trip. A testbed is a plain pyATS testbed dict handed straight to
`pyats.topology.loader.load()`; a file is only materialized (mode `0600`) when a
subprocess tool such as `pyats run job` or `pyats clean` needs a path.

```
pyats_testbed_sources              what can I build from, and what is active?
pyats_testbed_source_inventories   list Itential Inventory Manager inventories (+ node counts)
pyats_testbed_build                fetch -> map -> filter -> build (dry_run / activate / merge_with)
pyats_testbed_validate             pyATS schema load + credential env check (+ TCP reachability)
pyats_testbed_activate             make every other tool use it ("static" switches back)
pyats_testbed_list / _get / _delete
```

| `source=` | Reads from | Server config |
|-----------|-----------|---------------|
| `itential_inventory` (default) | Itential Platform **Inventory Manager** (`/inventory_manager/v1`) | `PLATFORM_URL`, `AUTH_METHOD`, `CLIENT_ID`/`CLIENT_SECRET` (oauth) or `PLATFORM_USERNAME`/`PLATFORM_PASSWORD` (local) |
| `netbox` / `nautobot` | `/api/dcim/devices/` | `NETBOX_URL`+`NETBOX_TOKEN` / `NAUTOBOT_URL`+`NAUTOBOT_TOKEN` |
| `catalyst_center` | `/dna/intent/api/v1/network-device` | `CATALYST_CENTER_URL`, `_USERNAME`, `_PASSWORD` |
| `inline` / `file` | csv, json, yaml or xml text / file | file must live under `PYATS_MCP_TESTBED_SOURCE_DIRS` |
| `rest` | any JSON REST API (offset, page or next-URL pagination) | host must be listed in `PYATS_MCP_TESTBED_SOURCE_HOSTS` |

Run more than one Itential Platform (for example a local devstack and a cloud SE
Platform) with named profiles: `ITENTIAL_DEVSTACK_URL`, `ITENTIAL_DEVSTACK_AUTH_METHOD`,
`ITENTIAL_DEVSTACK_CLIENT_ID`, `ITENTIAL_DEVSTACK_CLIENT_SECRET` (or `_USERNAME`/`_PASSWORD`),
then `pyats_testbed_build(..., profile="devstack")`. Set `ITENTIAL_<PROFILE>_VERIFY_TLS=0`
for self-signed lab certificates.

**Mapping.** Presets map each source's records to devices. For anything else pass a
declarative `mapping` — dotted paths (`a.b[0].c`, `tags[*].slug`), templates
(`{site}-{name}`), `literal:` values or `{"path", "map", "regex", "default"}` objects:

```json
{"name": "build", "source": "inline", "format": "csv",
 "data": "host,addr,nos\nr1,10.0.0.1,ios-xe\nr2,10.0.0.2,nx-os\n",
 "mapping": {"name": "host", "ip": "addr", "os": "nos"}}
```

`os` values are normalized to pyATS names (`IOS-XE`→`iosxe`, `NX-OS`→`nxos`, `frr`→`linux`,
...); use `os_map` for vendor-specific values or `default_os` when the source has no platform
field (several real Itential inventories leave `itential_platform` blank). `filters` and `tags`
narrow large sources, e.g. `tags=["firewall"]` against a 1,340-node inventory.

**Credentials never pass through the model.** Generated devices reference server
environment variables (`%ENV{PYATS_DEVICE_USERNAME}` / `_PASSWORD` / `_ENABLE_PASSWORD` by
default; override with `credentials={"username_env": ..., "password_env": ...}`, or reuse the
static testbed's block with `credentials={"from": "static"}`). Inline secrets are rejected,
source-API tokens come from server env vars, and anything credential-shaped is redacted from
previews. `merge_with="static"` adds the static testbed's devices to a dynamic one.

`pyats_testbed_build` and `pyats_testbed_validate` do network I/O and run as
[Asynchronous MCP Tasks](#asynchronous-mcp-tasks) when the client supports them. Set
`PYATS_MCP_DYNAMIC_ONLY=1` to start the server without any static testbed file.

---

## Security

Anyone with access to the tools can use the testbed's credentials to read device output, run Linux commands, and change router or switch configurations. Keep the endpoint off untrusted networks and give the token only to operators who should have that access.

The native server binds to `127.0.0.1:8080` by default. Token-free access is available on `127.0.0.1`, `::1`, or `localhost`. For any other bind address, including `0.0.0.0`, startup requires `PYATS_MCP_HTTP_TOKEN`. Setting it on loopback also enables authentication. This applies to existing deployments with an explicit bind address when they upgrade.

Generate a private token with `python -c "import secrets; print(secrets.token_urlsafe(32))"` and store it in the server's environment or private `.env`. Configure the client with the same token. For remote access, terminate HTTPS at a reverse proxy, forward the Authorization header, and restrict the backend port to that proxy. Set the token even when the proxy connects to a loopback backend. To rotate the token, replace it, restart the server, and update clients.

- Show commands are validated — pipes, redirects, and dangerous keywords are blocked.
- Config changes are checked for `reload`, `erase`, `write erase`, `delete`, `format` — the same check runs inside `pyats_clean_device`, `pyats_run_blitz`, and `pyats_run_robot`.
- Dynamic test scripts run in a restricted sandbox (banned imports: `os`, `sys`, `subprocess`, etc.).
- `pyats_clean_device` never runs a real Genie Clean stage that reboots, erases, or reimages a device — only `connect`+`execute_command` are ever generated — and defaults to `dry_run=True`; running for real also requires an exact confirmation phrase.
- Every process-global cache (connection cache, testbed cache, config/learn snapshots, operation log) is protected by a lock, so concurrent HTTP clients can't corrupt shared state.
- All credentials come from `.env` — never stored in the testbed file or source code.
- Dynamic testbeds hold only `%ENV{}` credential references; the generic `rest` source can only call allow-listed hosts, `file` only allow-listed directories, and pagination never follows a `next` link to another host.

**Security credit.** [Dmitry Sergeev](https://github.com/SergeevDmitry) discovered and reported the unauthenticated HTTP listener using [mcp-scanner](https://github.com/devlab-group/mcp-scanner).

---

## Project Structure

```
.
├── pyats_mcp_server.py      # MCP server
├── pyats_tasks.py           # MCP Tasks extension
├── pyats_testbed_builder.py # Dynamic testbed sources, mapping and registry
├── test_pyats_*.py          # Unit tests
├── benchmark/               # Pre/post, stateful/stateless transport benchmark
├── Dockerfile               # Container definition
├── requirements.txt         # Pinned runtime dependencies
├── requirements-dev.txt     # Dev/test dependencies
├── pyproject.toml           # Tool config (black, isort, pytest, mypy)
├── .env.example             # Configuration template — copy to .env
├── .gitignore
├── LICENSE
└── CONTRIBUTING.md
```

---

## Development

```bash
# Install dev dependencies with uv
uv venv .venv && uv pip install -r requirements-dev.txt

# Run tests
.venv/bin/python -m pytest

# Lint and format
.venv/bin/black .
.venv/bin/isort .
.venv/bin/flake8 . --max-line-length=100
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full setup and PR workflow.

---

## Benchmark

`benchmark/` compares STDIO (legacy) against Streamable HTTP in both stateful and stateless mode, against a real testbed. See `benchmark/scenarios.py` for the scenario list and `benchmark/aggregate.py` for building the comparison report; `benchmark/results/summary.md` has the most recent run's numbers.

---

## License

[MIT](LICENSE)

## Efficient inventory, capture and collection

Ordinary show, ping and diagnostic helpers capture a response once and parse that text. A supported parser failure returns the cleaned text with `parsed: false` and a short `parse_error`. A transport error after dispatch remains an uncertain outcome. Reconcile it before scheduling further work. A parser can ask for additional, distinct commands. The limited profile accounts for these separately.

| Optional setting | Default | Effect |
|---|---|---|
| `PYATS_MCP_TESTBED_LAZY=1` | off | Validate independent static rows in small native batches. Construct and retain one native parent per selected name within a generation. |
| `PYATS_MCP_TESTBED_RELOAD=change` | ttl | Recheck file content and environment references on access. Selective loading and scoped caching also do this. |
| `PYATS_MCP_RESULT_MODE` | legacy | `compact` removes JSON whitespace. `structured` supplies the object in structuredContent and compact JSON in text. Structured tool errors set isError. |
| `PYATS_MCP_CALL_TIMEOUT` | unset | Positive seconds through job admission, worker queueing and reads, up to 3600. Keep the HTTP client timeout longer. |
| `PYATS_MCP_MAX_PARALLEL` | unset | Bound simultaneous device workers to 1–256. In the limited profile the fallback cap is 32. |
| `PYATS_MCP_MAX_ABANDONED` | unset | Further cap simultaneous workers to limit how many can be stranded. A stalled worker continues to occupy capacity. |
| `PYATS_MCP_MAX_CLI`, `PYATS_MCP_MAX_DEVICES` | unset | Positive limits for diagnostic commands and distinct device attempts. |
| `PYATS_MCP_CONN_CACHE_TTL` | 0 | Authenticated single-request reuse for up to 3600 idle seconds. Active timers expire unused connections. |
| `PYATS_MCP_MAX_CACHED` | 8 | Maximum idle connections per scoped service, up to 256. |

Aliases, anchors, topology references, extensions and unsupported inventory shapes use native loading. External dependencies can require native reloading on each access. A failed replacement leaves the last generation in memory and refuses new access until the inventory is valid. The normal time-based loader and dynamic activation are unchanged when the options are off.

### Limited read profile

A deadline, worker limit, device or CLI budget, shared ledger or positive connection TTL selects the read profile. It accepts single and multi show, diagnostic bundles, parser search, health, neighbor, interface, ping, logging, inline running configuration, inventory inspection, operation history and snapshot comparison. Use `pyats_run_show_command_multi` for bounded fan-out. Mutations, private changes, forked pCalls, external jobs, arbitrary shell, dynamic activation and opaque learners need their own separately authorized environment. These limits supplement existing permissions and SSH verification. Specify canonical device names.

A budget reserves the entire minimum batch before connecting, charges actual CLI attempts at dispatch and releases unused command capacity. Distinct resource attempts count even on connection failure. Implicit parser commands and alternate commands must obtain capacity before dispatch. A refused extra command can return partial evidence with an error. Check individual device results for mixed batches. Default setup commands are disabled and explicit enable attempts are counted separately under `budget.init_cli`. Avoid connection plugins that send independent CLI outside this execution boundary.

For one service, set the two limits as needed. For delegated workers on one host, have the trusted launcher inject the **same** unique `PYATS_MCP_REQUEST_SCOPE` (32–128 ASCII letters, digits, underscore or hyphen), immutable limits and absolute `PYATS_MCP_BUDGET_DB` file in a dedicated owner-only directory. One private SQLite ledger belongs to one authorized principal, request, inventory and device context. Place it on a local filesystem with locking. A fresh scope needs a new file. Use distinct task stores per worker. Keep ledgers for reconciliation after interruptions. Do not return the ID or file path to a model or accept either as an RPC argument.

For reuse, isolate the service to that one authorized request with its own bearer token and scope. Do not share a bearer, process or cached connection between principals, tenants, contexts or requests. With limits also provide the matching budget ledger. Only an unchanged inventory and the same physical device can borrow a live cached session. Use `pyats_disconnect_all` on completion and check for zero `unconfirmed`. End the dedicated process. TTL expiry, errors and graceful shutdown also initiate cleanup. A deadline stops further commands and reports an unconfirmed running worker until it exits. A failed disconnect fences that device. Inspect the transport before replacing a fenced process. A forced kill or blocked transport provides no proof of remote logout.

[Offline reproduction and measured examples](benchmark/README.md)
