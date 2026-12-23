"""Polling-only MCP Tasks extension (2026-07-28) for pyATS operations.

One server process owns a SQLite task store. Work survives HTTP disconnects;
results survive process restarts, but interrupted commands are never replayed.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import secrets
import sqlite3
import stat
import threading
import time
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from mcp import MCPError
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import principal_components
from mcp.server.extension import Extension, MethodBinding
from mcp.server.mcpserver import require_client_extension
from mcp_types import RequestParams
from pydantic import Field

EXTENSION_ID = "io.modelcontextprotocol/tasks"
PROTOCOL = "2026-07-28"
logger = logging.getLogger(__name__)

# Inventory, local snapshot diffs, operation history and in-memory testbed
# management remain immediate; testbed build/validate do network I/O.
TASK_TOOLS = frozenset(
    {
        "pyats_run_show_command",
        "pyats_run_show_command_multi",
        "pyats_pcall_show_command",
        "pyats_show_running_config",
        "pyats_show_logging",
        "pyats_device_health",
        "pyats_learn_feature",
        "pyats_ping_from_network_device",
        "pyats_get_neighbors",
        "pyats_find_interface_by_ip",
        "pyats_run_linux_command",
        "pyats_configure_device",
        "pyats_configure_with_diff",
        "pyats_rollback_config",
        "pyats_configure_devices_multi",
        "pyats_pcall_configure_devices",
        "pyats_rest_request",
        "pyats_clean_device",
        "pyats_run_dynamic_test",
        "pyats_run_blitz",
        "pyats_run_robot",
        "pyats_xpresso_request",
        "pyats_testbed_build",
        "pyats_testbed_validate",
        "pyats_cable_diagnostics",
        "pyats_diagnostic_bundle",
    }
)


class TaskParams(RequestParams):
    task_id: str = Field(alias="taskId", min_length=1, max_length=256)


class UpdateParams(TaskParams):
    input_responses: dict[str, Any] = Field(alias="inputResponses")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _owner() -> str:
    token = get_access_token()
    if token is None:
        # In token-free loopback mode, the random task ID is a bearer credential.
        return "anonymous"
    return hashlib.sha256(json.dumps(principal_components(token)).encode()).hexdigest()


class TaskStore:
    def __init__(self, path: Path):
        self.path = path
        self.lock_file = None

    def start(self, retention=86400):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_file = open(str(self.path) + ".lock", "a")
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fd = os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
            os.chmod(self.path, 0o600)
            with self.connect() as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS tasks "
                    "(id TEXT PRIMARY KEY, owner TEXT, expires REAL, payload TEXT)"
                )
                rows = db.execute("SELECT id, payload FROM tasks").fetchall()
                for task_id, payload in rows:
                    task = json.loads(payload)
                    if task["status"] == "working":
                        task.update(
                            status="failed",
                            lastUpdatedAt=_now(),
                            error={
                                "code": -32603,
                                "message": "Server restarted during execution; "
                                "device outcome may be "
                                "unknown. Inspect the device before retrying.",
                            },
                        )
                        task["ttlMs"] = max(
                            1,
                            int(
                                (
                                    time.time()
                                    + retention
                                    - datetime.fromisoformat(
                                        task["createdAt"].replace("Z", "+00:00")
                                    ).timestamp()
                                )
                                * 1000
                            ),
                        )
                        db.execute(
                            "UPDATE tasks SET payload=?, expires=? WHERE id=?",
                            (json.dumps(task), time.time() + retention, task_id),
                        )
            os.chmod(self.path, 0o600)
        except BaseException:
            self.close()
            raise

    def connect(self):
        # sqlite's own context manager does not close a connection.
        @contextmanager
        def connection():
            db = sqlite3.connect(self.path)
            try:
                with db:
                    yield db
            finally:
                db.close()

        return connection()

    def put(self, task: dict, owner: str, expires=None):
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO tasks VALUES (?, ?, ?, ?)",
                (task["taskId"], owner, expires, json.dumps(task)),
            )

    def get(self, task_id: str, owner: str):
        with self.connect() as db:
            row = db.execute(
                "SELECT payload FROM tasks WHERE id=? AND owner=? "
                "AND (expires IS NULL OR expires>?)",
                (task_id, owner, time.time()),
            ).fetchone()
        if row is None:
            raise MCPError(code=-32602, message="Task not found or expired")
        return json.loads(row[0])

    def count(self):
        with self.connect() as db:
            db.execute("DELETE FROM tasks WHERE expires IS NOT NULL AND expires<=?", (time.time(),))
            return db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]

    def close(self):
        if self.lock_file is not None:
            self.lock_file.close()
            self.lock_file = None


class PyatsTasks(Extension):
    identifier = EXTENSION_ID

    def __init__(
        self,
        path: Path,
        device_names: Callable,
        *,
        workers=4,
        max_tasks=1000,
        retention=86400,
        collection=None,
    ):
        if min(workers, max_tasks, retention) < 1:
            raise ValueError("Task workers, max_tasks and retention must be positive")
        self.store = TaskStore(path)
        self.device_names = device_names
        self.retention = retention
        self.max_tasks = max_tasks
        self.slots = asyncio.Semaphore(workers)
        self.admission = asyncio.Lock()
        self.device_locks: dict[str, asyncio.Lock] = {}
        self.jobs: dict[str, asyncio.Task] = {}
        self.running: set[str] = set()
        self.waiting: set[str] = set()
        self.cancel_requested: set[str] = set()
        self.collection = collection
        self.signals = {}
        self.background: set[asyncio.Task] = set()
        self.closing = False
        self.started = False

    @asynccontextmanager
    async def lifespan(self, server):
        await asyncio.to_thread(self.store.start, self.retention)
        self.started = True
        self.closing = False
        try:
            yield {}
        finally:
            self.closing = True
            if self.collection and self.collection.enabled:
                for signal in self.signals.values():
                    signal.set()
                closed = await self.collection.release(closing=True)
                if closed["unconfirmed"]:
                    logger.warning(
                        "Collection closed with %d unresolved leases", closed["unconfirmed"]
                    )
            # Finish admission before draining workers. Never release an SSH
            # device lock while its blocking thread may still be using it.
            if self.background:
                await asyncio.gather(*self.background, return_exceptions=True)
            for task_id, job in list(self.jobs.items()):
                if task_id not in self.running:
                    self._cancel(task_id)
            if self.jobs:
                await asyncio.gather(*self.jobs.values(), return_exceptions=True)
            await asyncio.to_thread(self.store.close)
            self.started = False

    def methods(self):
        return [
            MethodBinding(name, model, handler, protocol_versions=frozenset({PROTOCOL}))
            for name, model, handler in [
                ("tasks/get", TaskParams, self.get),
                ("tasks/cancel", TaskParams, self.cancel),
                ("tasks/update", UpdateParams, self.update),
            ]
        ]

    def _spawn(self, coro):
        task = asyncio.create_task(coro)
        self.background.add(task)

        def finished(job):
            self.background.discard(job)
            if not job.cancelled() and job.exception() is not None:
                logger.error("Background request failed: %s", job.exception())

        task.add_done_callback(finished)
        return task

    async def intercept_tool_call(self, params, ctx, call_next):
        if params.name not in TASK_TOOLS:
            return await call_next(ctx)
        capabilities = ctx.session.client_capabilities
        supported = (
            ctx.protocol_version == PROTOCOL
            and capabilities is not None
            and EXTENSION_ID in (capabilities.extensions or {})
        )
        if not self.started or self.closing:
            raise MCPError(code=-32603, message="Task runtime is not accepting work")
        if not supported:
            # Legacy calls share device locks with task calls and retain their
            # original result shape. A disconnected client cannot release a
            # lock before its SSH thread actually finishes.
            return await asyncio.shield(self._spawn(self._invoke(params, ctx, call_next)))
        return await asyncio.shield(self._spawn(self._submit(params, ctx, call_next, _owner())))

    async def _submit(self, params, ctx, call_next, owner):
        async with self.admission:
            if await asyncio.to_thread(self.store.count) >= self.max_tasks:
                raise MCPError(
                    code=-32000, message="Task capacity reached; retry after tasks expire"
                )
            stamp = _now()
            task = dict(
                taskId=secrets.token_urlsafe(32),
                status="working",
                statusMessage="Accepted for execution",
                createdAt=stamp,
                lastUpdatedAt=stamp,
                ttlMs=None,
                pollIntervalMs=1000,
            )
            await asyncio.to_thread(self.store.put, task, owner)
            task_id = task["taskId"]
            job = asyncio.create_task(self._work(task, owner, params, ctx, call_next))
            self.jobs[task_id] = job

            def finished(job):
                self.jobs.pop(task_id, None)
                self.cancel_requested.discard(task_id)
                if not job.cancelled() and job.exception() is not None:
                    logger.error("Could not finalize task %s: %s", task_id, job.exception())

            job.add_done_callback(finished)
            return {"resultType": "task", **task}

    async def _invoke(self, params, ctx, call_next, task_id=None):
        if self.collection and self.collection.enabled:
            # Count admission time in the same deadline as collection. Per-device
            # exclusion is held by the actual worker, even after a call returns.
            signal = cancel_signal.get() or threading.Event()
            deadline = (
                time.monotonic() + self.collection.timeout if self.collection.timeout else math.inf
            )
            while True:
                if signal.is_set() or self.closing:
                    raise MCPError(code=-32603, message="Read cancelled before dispatch")
                left = deadline - time.monotonic()
                if left <= 0:
                    raise MCPError(code=-32603, message="Read deadline before dispatch")
                try:
                    await asyncio.wait_for(self.slots.acquire(), min(0.05, left))
                    break
                except asyncio.TimeoutError:
                    pass
            if task_id:
                self.waiting.discard(task_id)
                self.running.add(task_id)
                self.signals[task_id] = signal
            token = cancel_signal.set(signal)
            limit = read_deadline.set(deadline)
            try:
                return await call_next(ctx)
            finally:
                read_deadline.reset(limit)
                cancel_signal.reset(token)
                self.slots.release()
                if task_id:
                    self.signals.pop(task_id, None)

        async with self.slots:
            args = params.arguments or {}
            names = args.get("device_names") or (
                [args["device_name"]] if args.get("device_name") else []
            )
            if params.name in {"pyats_run_dynamic_test", "pyats_run_robot"} or (
                params.name == "pyats_find_interface_by_ip" and not names
            ):
                names = await asyncio.to_thread(self.device_names)
            # Invalid argument shapes are left to the SDK's tool validation.
            names = names if isinstance(names, list) else []
            async with AsyncExitStack() as stack:
                for name in sorted({n for n in names if isinstance(n, str)}):
                    lock = self.device_locks.setdefault(name, asyncio.Lock())
                    await stack.enter_async_context(lock)
                if task_id:
                    self.waiting.discard(task_id)
                    self.running.add(task_id)
                return await call_next(ctx)

    async def _work(self, task, owner, params, ctx, call_next):
        task_id = task["taskId"]
        self.waiting.add(task_id)
        try:
            if task_id in self.cancel_requested:
                raise asyncio.CancelledError
            result = await self._invoke(params, ctx, call_next, task_id)
            if hasattr(result, "model_dump"):
                result = result.model_dump(mode="json", by_alias=True, exclude_none=True)
            task.update(status="completed", statusMessage="Execution finished", result=result)
        except asyncio.CancelledError:
            if task_id in self.running:
                task.update(
                    status="failed",
                    error={
                        "code": -32603,
                        "message": "Execution interrupted; device outcome may be unknown",
                    },
                )
            else:
                task.update(status="cancelled", statusMessage="Cancelled before execution")
        except MCPError as exc:
            task.update(
                status="failed",
                error=exc.error.model_dump(mode="json", by_alias=True, exclude_none=True),
            )
        except Exception as exc:
            task.update(status="failed", error={"code": -32603, "message": str(exc)})
        finally:
            self.running.discard(task_id)
            self.waiting.discard(task_id)
            self.cancel_requested.discard(task_id)
        task["lastUpdatedAt"] = _now()
        expires = time.time() + self.retention
        created = datetime.fromisoformat(task["createdAt"].replace("Z", "+00:00")).timestamp()
        task["ttlMs"] = int((expires - created) * 1000)
        await asyncio.to_thread(self.store.put, task, owner, expires)

    async def get(self, ctx, params):
        require_client_extension(ctx, EXTENSION_ID)
        task = await asyncio.to_thread(self.store.get, params.task_id, _owner())
        return {"resultType": "complete", **task}

    async def cancel(self, ctx, params):
        require_client_extension(ctx, EXTENSION_ID)
        await asyncio.to_thread(self.store.get, params.task_id, _owner())
        job = self.jobs.get(params.task_id)
        # A bounded read checks this flag at dispatch. Other running tools,
        # especially writes, keep their existing no-interruption contract.
        if params.task_id in self.signals:
            self.signals[params.task_id].set()
        elif job is not None and params.task_id not in self.running:
            self._cancel(params.task_id)
        return {"resultType": "complete"}

    def _cancel(self, task_id):
        # Also handles cancellation before the coroutine gets its first turn,
        # and avoids cancelling a second time while the final state is saved.
        self.cancel_requested.add(task_id)
        if task_id in self.waiting:
            self.waiting.discard(task_id)
            self.jobs[task_id].cancel()

    async def update(self, ctx, params):
        require_client_extension(ctx, EXTENSION_ID)
        await asyncio.to_thread(self.store.get, params.task_id, _owner())
        # These tools never request client input. The spec says to ignore
        # unknown/already-answered input response keys.
        return {"resultType": "complete"}


# Collection controls. Keep this in the attested three-module runtime. Device
# worker lifetimes can exceed the lifetime of an MCP call or a durable task.
class CollectionRefused(ValueError):
    pass


def _number(env, key, default=0, upper=1000000, kind=int):
    raw = env.get("PYATS_MCP_" + key)
    if raw is None:
        return default
    value = kind(raw)
    if not 0 < value <= upper or not math.isfinite(value):
        raise ValueError("invalid collection limit: " + key)
    return value


class CommandBudget:
    """One immutable scope per private ledger. A crash strands reserved capacity."""

    def __init__(self, env):
        self.limits = {"cli": _number(env, "MAX_CLI"), "devices": _number(env, "MAX_DEVICES")}
        self.lock = threading.Lock()
        path = env.get("PYATS_MCP_BUDGET_DB")
        scope = env.get("PYATS_MCP_REQUEST_SCOPE", "")
        if path is not None:
            if not re.fullmatch(r"[a-zA-Z0-9_-]{32,128}", scope):
                raise ValueError("trusted request scope required")
            target = Path(path)
            folder = target.parent.stat()
            if (
                not target.is_absolute()
                or target.parent.resolve() != target.parent
                or folder.st_uid != os.getuid()
                or folder.st_mode & 0o077
            ):
                raise ValueError("private budget directory required")
            fd = os.open(target, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
            try:
                attr = os.fstat(fd)
                if (
                    not stat.S_ISREG(attr.st_mode)
                    or attr.st_uid != os.getuid()
                    or attr.st_nlink != 1
                    or attr.st_mode & 0o077
                ):
                    raise ValueError("private budget file required")
            finally:
                os.close(fd)
        self.db = sqlite3.connect(
            path or ":memory:", check_same_thread=False, isolation_level=None, timeout=0.2
        )
        binding = hashlib.sha256(json.dumps([scope, self.limits], sort_keys=True).encode()).digest()
        with self.transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS budget "
                "(binding BLOB, used INTEGER, reserved INTEGER, init INTEGER)"
            )
            db.execute("CREATE TABLE IF NOT EXISTS resources (name TEXT PRIMARY KEY)")
            row = db.execute("SELECT binding FROM budget").fetchone()
            if row is None:
                db.execute("INSERT INTO budget VALUES(?,0,0,0)", (binding,))
            elif row[0] != binding:
                raise ValueError("budget scope or limits changed")

    @contextmanager
    def transaction(self):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise

    def _stats(self, db):
        used, reserved, init = db.execute("SELECT used,reserved,init FROM budget").fetchone()
        return dict(
            cli_used=used,
            cli_reserved=reserved,
            init_cli=init,
            devices_used=db.execute("SELECT COUNT(*) FROM resources").fetchone()[0],
            limits=self.limits.copy(),
        )

    def summary(self):
        with self.lock:
            return self._stats(self.db)

    def reserve(self, names, count):
        with self.transaction() as db:
            db.executemany(
                "INSERT OR IGNORE INTO resources VALUES(?)",
                ((hashlib.sha256(name.encode()).hexdigest(),) for name in names),
            )
            db.execute("UPDATE budget SET reserved=reserved+?", (len(names) * count,))
            self.check(self._stats(db))

    def check(self, row):
        devices, cli = self.limits["devices"], self.limits["cli"]
        if (devices and row["devices_used"] > devices) or (
            cli and row["cli_used"] + row["cli_reserved"] > cli
        ):
            raise CollectionRefused("budget_exhausted")

    def charge(self, reserved, *, init=False):
        with self.transaction() as db:
            if init:
                db.execute("UPDATE budget SET init=init+1")
            else:
                db.execute("UPDATE budget SET used=used+1,reserved=reserved-?", (int(reserved),))
                self.check(self._stats(db))

    def refund(self, count):
        if count:
            with self.transaction() as db:
                db.execute("UPDATE budget SET reserved=reserved-?", (count,))


# The transport owns this signal. Neither tool arguments nor metadata set it.
cancel_signal = ContextVar("pyats_collection_cancel", default=None)
read_deadline = ContextVar("pyats_read_deadline", default=math.inf)
active_read = ContextVar("pyats_active_read", default=None)


def _disconnect(device):
    try:
        if device.is_connected():
            device.disconnect()
        return not device.is_connected()
    except Exception:
        return False


class ReadLease:
    """One physical worker. Only that worker may touch a borrowed transport."""

    def __init__(self, pool, name, reserved, deadline, signal):
        self.pool, self.name, self.reserved = pool, name, reserved
        self.deadline, self.signal = deadline, signal
        self.cancelled = threading.Event()
        self.done = threading.Event()
        self.result = None
        self.device = None
        self.generation = None
        self.failed = False
        self.denied = None
        self.executions = 0
        self.epoch = pool.epoch
        self.previous = None

    def expired(self):
        return time.monotonic() >= self.deadline

    def stopped(self):
        return self.cancelled.is_set() or self.signal.is_set() or self.expired()

    def check(self):
        if self.stopped():
            raise CollectionRefused("timeout" if self.expired() else "cancelled")
        if self.denied:
            raise CollectionRefused(self.denied)

    def charge(self, *, init=False):
        self.check()
        if self.pool.budget:
            try:
                self.pool.budget.charge(bool(self.reserved), init=init)
                if self.reserved and not init:
                    self.reserved -= 1
            except (CollectionRefused, sqlite3.Error) as exc:
                self.denied = (
                    "budget_exhausted"
                    if isinstance(exc, CollectionRefused)
                    else "budget_unavailable"
                )
                raise CollectionRefused(self.denied) from None
        self.check()
        if not init:
            self.executions += 1

    def refund(self):
        if self.pool.budget and self.reserved:
            self.pool.budget.refund(self.reserved)
            self.reserved = 0

    def checkout(self, tb, device):
        self.check()
        self.generation = tb
        if self.pool.ttl:
            if self.previous:
                old, owner, until, _ = self.previous
                if (
                    owner is tb
                    and old is device
                    and time.monotonic() < until
                    and old.is_connected()
                ):
                    self.previous = None
                    self.device = device
                    return True
                self.previous = None
                if not _disconnect(old):
                    with self.pool.lock:
                        self.pool.fenced.add(self.name)
                    raise CollectionRefused("cleanup_unconfirmed")
        if device.is_connected():
            raise CollectionRefused("unowned_connection")
        self.device = device
        self.check()
        return False

    def run(self, fn, args):
        token = active_read.set(self)
        try:
            self.check()
            self.result = fn(self.name, *args)
            self.check()
        except CollectionRefused as exc:
            observed = self.result
            self.result = self.error(str(exc))
            if self.denied and self.executions:
                self.result.update(partial=True, cli_executions=self.executions)
                if isinstance(observed, dict) and observed.get("status") == "completed":
                    self.result["partial_evidence"] = {
                        k: v for k, v in observed.items() if k not in {"status", "budget"}
                    }
        except Exception as exc:
            self.result = self.error(type(exc).__name__)
        finally:
            active_read.reset(token)
            try:
                self.refund()
            except sqlite3.Error:
                self.result = self.error("budget_unavailable")
            self.pool.finish(self)

    def error(self, reason):
        return {"status": "error", "device": self.name, "error": reason}

    def abort(self):
        self.cancelled.set()
        return {
            **self.error("timeout" if self.expired() else "cancelled"),
            "cleanup": "unconfirmed",
            "outcome_unknown": True,
        }


class Collection:
    """Bound submitted reads and keep quarantined device leases until actual exit."""

    def __init__(self, env):
        self.timeout = _number(env, "CALL_TIMEOUT", upper=3600, kind=float)
        cap = _number(env, "MAX_PARALLEL", upper=256)
        abandoned = _number(env, "MAX_ABANDONED", upper=256)
        self.parallel = min(cap or 32, abandoned or cap or 32)
        self.budget = None
        if any("PYATS_MCP_" + k in env for k in ("MAX_CLI", "MAX_DEVICES", "BUDGET_DB")):
            if "PYATS_MCP_REQUEST_SCOPE" in env and not env.get("PYATS_MCP_BUDGET_DB"):
                raise ValueError("delegated limits require a shared ledger")
            self.budget = CommandBudget(env)
        self.ttl = 0
        if env.get("PYATS_MCP_CONN_CACHE_TTL", "0") != "0":
            self.ttl = _number(env, "CONN_CACHE_TTL", upper=3600)
            if not re.fullmatch(r"[a-zA-Z0-9_-]{32,128}", env.get("PYATS_MCP_REQUEST_SCOPE", "")):
                raise ValueError("connection reuse needs a trusted single-request scope")
        self.max_idle = _number(env, "MAX_CACHED", default=8, upper=256)
        self.enabled = bool(self.timeout or cap or abandoned or self.ttl or self.budget)
        self.lock = threading.Lock()
        self.running = {}
        self.idle = {}
        self.fenced = set()
        self.retiring = set()
        self.epoch = 0
        self.closing = False
        self.releasing = 0

    @property
    def busy(self):
        with self.lock:
            return bool(self.running or self.retiring or self.fenced)

    def annotate(self, result):
        if self.budget:
            result["budget"] = self.budget.summary()
        return result

    def _retire(self, name, marker):
        with self.lock:
            current = self.idle.get(name)
            if not current or current[3] is not marker:
                return
            device = self.idle.pop(name)[0]
            marker.cancel()
            self.retiring.add(name)
        ok = _disconnect(device)
        with self.lock:
            if not ok:
                self.fenced.add(name)
            self.retiring.discard(name)

    def finish(self, lease):
        name, device = lease.name, lease.device
        if lease.previous and not _disconnect(lease.previous[0]):
            with self.lock:
                self.fenced.add(name)
            lease.result = lease.error("cleanup_unconfirmed")
        keep = False
        with self.lock:
            if (
                self.ttl
                and device is not None
                and not self.closing
                and self.epoch == lease.epoch
                and not lease.stopped()
                and not lease.failed
                and lease.result.get("status") == "completed"
                and len(self.idle) < self.max_idle
            ):
                timer = threading.Timer(self.ttl, lambda: self._retire(name, timer))
                timer.daemon = True
                self.idle[name] = (device, lease.generation, time.monotonic() + self.ttl, timer)
                try:
                    timer.start()
                    keep = True
                except RuntimeError:
                    self.idle.pop(name)
            if keep:
                self.running.pop(name, None)
                lease.done.set()
        if keep:
            return
        ok = device is None or _disconnect(device)
        with self.lock:
            if not ok:
                self.fenced.add(name)
                lease.result = {**lease.error("cleanup_unconfirmed"), "outcome_unknown": True}
            self.running.pop(name, None)
            lease.done.set()

    async def release(self, *, closing=False, wait=2):
        with self.lock:
            self.releasing += 1
        try:
            return await self._drain(closing, wait)
        finally:
            with self.lock:
                self.releasing -= 1

    async def _drain(self, closing, wait):
        with self.lock:
            self.epoch += 1
            self.closing |= closing
            for worker in self.running.values():
                worker.cancelled.set()
            retiring = [(n, r[3]) for n, r in self.idle.items()]
        for pair in retiring:
            threading.Thread(target=self._retire, args=pair, daemon=True).start()
        end = time.monotonic() + wait
        while time.monotonic() < end:
            with self.lock:
                if not self.idle and not self.running and not self.retiring:
                    break
            await asyncio.sleep(0.01)
        with self.lock:
            outstanding = len(self.running) + len(self.retiring) + len(self.idle) + len(self.fenced)
        return {"status": "error" if outstanding else "completed", "unconfirmed": outstanding}

    async def batch(self, fn, names, *args, minimum=1):
        if (
            not names
            or len(names) > 5000
            or not all(isinstance(n, str) and 0 < len(n) <= 256 for n in names)
        ):
            raise CollectionRefused("invalid_device_batch")
        with self.lock:
            if self.releasing or self.closing:
                raise CollectionRefused("collection_closing")
            epoch = self.epoch
        deadline = min(
            read_deadline.get(), time.monotonic() + self.timeout if self.timeout else math.inf
        )
        signal = cancel_signal.get() or threading.Event()
        if self.budget:
            try:
                self.budget.reserve(names, minimum)
            except sqlite3.Error:
                raise CollectionRefused("budget_unavailable") from None
        leases = [ReadLease(self, n, minimum, deadline, signal) for n in names]
        for lease in leases:
            lease.epoch = epoch
        waiting = list(leases)
        try:
            while True:
                with self.lock:
                    for lease in list(waiting):
                        name = lease.name
                        if lease.done.is_set():
                            continue
                        if lease.stopped() or self.closing or self.epoch != lease.epoch:
                            break
                        if (
                            (
                                len(self.running) >= self.parallel
                                and all(r.stopped() for r in self.running.values())
                            )
                            or name in self.fenced
                            or name in self.retiring
                            or (name in self.running and self.running[name].stopped())
                        ):
                            lease.result = lease.error("device_quarantined")
                            lease.done.set()
                            continue
                        if len(self.running) >= self.parallel:
                            break
                        if name in self.running:
                            continue
                        self.running[name] = lease
                        lease.previous = self.idle.pop(name, None)
                        if lease.previous:
                            lease.previous[3].cancel()
                        try:
                            threading.Thread(target=lease.run, args=(fn, args), daemon=True).start()
                        except Exception:
                            self.running.pop(name)
                            if lease.previous:
                                self.fenced.add(name)
                            raise
                        waiting.remove(lease)
                if all(lease.done.is_set() for lease in leases):
                    break
                if (
                    time.monotonic() >= deadline
                    or signal.is_set()
                    or self.closing
                    or any(lease.epoch != self.epoch for lease in leases)
                ):
                    break
                await asyncio.sleep(0.005)
        finally:
            for lease in waiting:
                try:
                    lease.refund()
                except sqlite3.Error:
                    lease.result = lease.error("budget_unavailable")
                    lease.done.set()
                if not lease.done.is_set():
                    lease.result = lease.error("timeout" if lease.expired() else "cancelled")
                    lease.done.set()
            answers = [lease.result if lease.done.is_set() else lease.abort() for lease in leases]
        return answers
