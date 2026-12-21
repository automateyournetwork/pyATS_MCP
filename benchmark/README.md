# Offline pyATS qualification

Run in a clean checkout with Python 3.12 and the real dependencies in requirements.txt. Do not point this at a live testbed. The script generates a temporary synthetic inventory, disables dotenv, clears pyATS settings and denies network connections.

```bash
python benchmark/collection.py
```

Timing covers reading the same file and resolving one of 300 devices, before connection establishment. Imports are warm. Each of five runs starts with a cold inventory cache. All list, search and device attributes are compared using the real loader. The test forces collection of temporary objects before checking inherited credentials. It also runs Genie against synthetic IOS XE, NX-OS and ASA samples and compares direct parsing, capture-based parsing, malformed-output fallback and metered parsing.

On one macOS host with pyATS and Genie 25.2 and MCP 2.3.0, five-run medians were 1.58049 seconds for native resolution and 0.20557 seconds for selective resolution. The identical 50-interface result serialized to 19,133 bytes in legacy mode, 12,071 in compact mode and 11,242 in structured mode, including the MCP text and structured content. Measurements apply to these fixtures. Deployment timing, transport overhead and model usage depend on the environment.

Run `pytest -q` for budget exhaustion, two independent worker processes sharing a ledger, deadlines including admission, cancellation, quarantine, expiration, explicit release, refusal, result equality and HTTP task behavior. NetClaw's managed tests also exercise authenticated concurrent requests, signal handling and EOF against simulated devices. Check actual transport teardown separately if your environment needs device-side evidence.
