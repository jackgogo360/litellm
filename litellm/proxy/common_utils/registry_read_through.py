"""Read-through recovery for in-memory registries in multi-replica deployments.

A management write (POST /model/new, /guardrails, /v1/agents, /vector_store/new,
/v1/indexes) lands on one replica and reaches Postgres, but sibling replicas only
refresh their in-memory registries on the periodic config reload, so a request
using the new object immediately can land on a sibling that has never heard of it
and fail 400/404.
On a registry miss, callers here fetch the missing row from the DB and load it
into the local registry before giving up. A short negative-result TTL per key
plus a global resync budget per window bound the DB load from lookups of
genuinely unknown names. Vector store indexes instead reload their whole table,
at most once per TTL, because the Azure passthrough looks up every index name it
relays, so a burst of unknown names must neither cost a DB read each nor use up
a budget that a real index created on a sibling then misses. An auto router's
tiers are deployment rows of their own, so a miss on an auto router reconciles
every row instead of just its own, or the first routed request on this replica
would pick a tier it has not loaded.
"""

import asyncio
import contextlib
import time
import weakref
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, TypeAlias

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from prisma import models as prisma_models
    from prisma.types import (
        LiteLLM_AgentsTableInclude,
        LiteLLM_AgentsTableWhereUniqueInput,
        LiteLLM_GuardrailsTableWhereInput,
        LiteLLM_ProxyModelTableWhereInput,
    )

    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy.common_utils.credential_hydration import SecretsRead
    from litellm.repositories.prisma_protocols import TableActions
    from litellm.types.agents import AgentResponse
    from litellm.types.utils import CredentialItem
    from litellm.types.vector_stores import LiteLLM_ManagedVectorStore, LiteLLM_ManagedVectorStoreIndex

    _ModelTable: TypeAlias = TableActions[prisma_models.LiteLLM_ProxyModelTable]
    _ModelRows: TypeAlias = Sequence[prisma_models.LiteLLM_ProxyModelTable]

ModelLoadOutcome: TypeAlias = Literal["loaded", "missing", "no_router", "auto_router"]

READ_THROUGH_MISS_TTL_SECONDS: Final = 2.0
READ_THROUGH_RESYNC_WINDOW_SECONDS: Final = 5.0
READ_THROUGH_MAX_RESYNCS_PER_WINDOW: Final = 20
READ_THROUGH_MAX_WAIT_SECONDS: Final = 1.0

VectorStoreIndexLookup: TypeAlias = Literal["managed", "unmanaged", "unknown"]


class RegistryReadThrough:
    __slots__ = (
        "_is_loaded",
        "_lock",
        "_max_resyncs_per_window",
        "_miss_ttl_seconds",
        "_recent_misses",
        "_resync",
        "_resync_window_seconds",
        "_window_resyncs",
        "_window_started_at",
    )

    def __init__(
        self,
        resync: Callable[[str], Awaitable[bool]],
        is_loaded: Callable[[str], bool],
        miss_ttl_seconds: float = READ_THROUGH_MISS_TTL_SECONDS,
        max_resyncs_per_window: int = READ_THROUGH_MAX_RESYNCS_PER_WINDOW,
        resync_window_seconds: float = READ_THROUGH_RESYNC_WINDOW_SECONDS,
    ) -> None:
        self._resync = resync
        self._is_loaded = is_loaded
        self._miss_ttl_seconds = miss_ttl_seconds
        self._max_resyncs_per_window = max_resyncs_per_window
        self._resync_window_seconds = resync_window_seconds
        self._lock = asyncio.Lock()
        self._recent_misses = InMemoryCache(max_size_in_memory=1000)
        self._window_started_at = float("-inf")
        self._window_resyncs = 0

    def _resync_budget_left(self) -> bool:
        now: Final = time.monotonic()
        if now - self._window_started_at >= self._resync_window_seconds:
            self._window_started_at = now
            self._window_resyncs = 0
        return self._window_resyncs < self._max_resyncs_per_window

    def _consume_resync_budget(self, key: str) -> bool:
        if not self._resync_budget_left():
            verbose_proxy_logger.warning(
                "registry read-through for %r skipped: resync budget of %s per %ss exhausted",
                key,
                self._max_resyncs_per_window,
                self._resync_window_seconds,
            )
            return False
        self._window_resyncs += 1
        return True

    def _needs_a_resync(self, key: str) -> bool | None:
        """Under the lock: None to resync, spending a unit of the budget, or the result when no resync is needed or the
        budget is spent."""
        if self._recent_misses.get_cache(key) is not None:
            return False
        if self._is_loaded(key):
            return True
        return None if self._consume_resync_budget(key) else False

    async def _found(self, key: str, resync: Awaitable[bool]) -> bool:
        try:
            found: Final = await resync
        except Exception as e:  # noqa: BLE001  # a failed read-through must surface the original miss error, not a 500
            verbose_proxy_logger.warning("registry read-through for %r failed: %s", key, e)
            return False
        if not found:
            self._recent_misses.set_cache(key, True, ttl=self._miss_ttl_seconds)
        return found

    async def attempt(self, key: str) -> bool:
        if self._recent_misses.get_cache(key) is not None:
            return False
        async with self._lock:
            settled: Final = self._needs_a_resync(key)
            return settled if settled is not None else await self._found(key, self._resync(key))


async def _released(lock: asyncio.Lock) -> None:
    async with lock:
        pass


class _SecretWait(NamedTuple):
    credentials: "tuple[CredentialItem, ...]"
    unit_taken_in_window: float | None


class _ModelRegistryReadThrough(RegistryReadThrough):
    """With a secret manager set, a model whose rows name stored credentials holding a reference new to this worker, or
    one that has never given a secret, takes a unit of the resync budget on arrival and waits for their secrets outside
    the lock every model read-through shares, holding a lock of its own, then is looked up again and installed under
    the shared lock, also when another load installed it meanwhile with a credential still holding a reference those
    reads gave a secret for. The unit goes back to the budget when another load installed the model meanwhile. With no
    router, where one install reloads every model, such a model arriving while another holds a unit takes none and
    spends one only when no load installed it meanwhile. After its secrets are read, such a model waits for a running
    load to end before it takes the shared lock. A read-through that finds the budget spent first gives back the units
    of waiting models another load installed. If the budget is still spent, it waits once and checks again: with no
    router, for the read-throughs holding units; with a router, for the end of each load during which a model still
    waiting took its unit; either way at most until the budget window ends. Otherwise it is refused at once. Other
    models resync as RegistryReadThrough does, waiting on no secret and installing the rows the first lookup found."""

    __slots__ = ("_load_end", "_load_ends_by_model", "_model_locks", "_units_held_for_reads")

    def __init__(self) -> None:
        super().__init__(resync=_resync_model_deployments, is_loaded=_model_is_loaded)
        self._model_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self._units_held_for_reads: dict[str, float | None] = {}  # mutable-ok: by model, the window of its held unit
        self._load_end: asyncio.Task[None] | None = None
        self._load_ends_by_model: dict[str, asyncio.Task[None]] = {}  # mutable-ok: by model, its unit's load's end

    async def attempt(self, key: str) -> bool:
        if self._recent_misses.get_cache(key) is not None:
            return False
        async with self._model_locks.setdefault(key, asyncio.Lock()):
            started: Final = await self._started(key)
            if isinstance(started, bool):
                return started
            return await self._read_then_installed(key, started)

    async def _started(self, key: str, *, after_waiting: bool = False) -> "bool | _SecretWait":
        """The result when no resync is needed, when the model is installed now or when the budget is spent, or the wait
        for the model's secrets. When the budget is spent, it first waits once for what _spent_budget_wait returns."""
        async with self._lock:
            if self._recent_misses.get_cache(key) is not None:
                return False
            if self._is_loaded(key):
                return True
            if not self._resync_budget_left():
                self._give_back_units_of_installed_models()
            if self._resync_budget_left():
                return await self._started_with_budget(key)
            wait: Final = None if after_waiting else self._spent_budget_wait()
            if wait is None:
                return self._consume_resync_budget(key)
        with contextlib.suppress(asyncio.TimeoutError):
            await wait
        return await self._started(key, after_waiting=True)

    def _spent_budget_wait(self) -> "Awaitable[object] | None":
        """Under the shared lock, with the budget spent: the end of the budget window or, if it comes first, with no
        router the end of the read-throughs holding units, and with a router the end of each load still running during
        which a model still waiting took its unit; otherwise None."""
        from litellm.proxy import proxy_server

        window_left: Final = self._window_started_at + self._resync_window_seconds - time.monotonic()
        if proxy_server.llm_router is not None:
            loads: Final = {end for end in self._load_ends_by_model.values() if not end.done()}
            return asyncio.wait(loads, timeout=window_left) if loads else None
        holders: Final = tuple(
            lock for held in self._units_held_for_reads if (lock := self._model_locks.get(held)) is not None
        )
        if not holders:
            return None
        return asyncio.wait_for(asyncio.gather(*(_released(holder) for holder in holders)), timeout=window_left)

    def _give_back_units_of_installed_models(self) -> None:
        """Under the shared lock: gives back the units models waiting for secrets took in the current window once
        another load installed them."""
        for held, window in tuple(self._units_held_for_reads.items()):
            if window == self._window_started_at and self._is_loaded(held):
                self._window_resyncs -= 1
                self._units_held_for_reads[held] = None

    async def _started_with_budget(self, key: str) -> "bool | _SecretWait":
        """Under the shared lock, with budget left: installs a model with no secret to wait for, or takes a unit for the
        wait for its secrets unless, with no router, another model waiting for secrets holds one."""
        from litellm.proxy import proxy_server

        rows, credentials = await _rows_and_credentials_to_read_first(key)
        if not credentials:
            return await self._installed(key, None, spend=True, rows=rows)
        if proxy_server.llm_router is None and self._units_held_for_reads:
            return _SecretWait(credentials, None)
        _ = self._consume_resync_budget(key)
        self._units_held_for_reads[key] = self._window_started_at
        if proxy_server.DB_RECONCILE_LOCK.locked():
            self._load_ends_by_model[key] = self._end_of_the_running_load(proxy_server.DB_RECONCILE_LOCK)
        return _SecretWait(credentials, self._window_started_at)

    def _end_of_the_running_load(self, load: asyncio.Lock) -> "asyncio.Task[None]":
        """The task that takes and frees `load` once the load holding it ends, shared by the models taking a unit
        during it."""
        if self._load_end is None or self._load_end.done():
            self._load_end = asyncio.ensure_future(_released(load))
        return self._load_end

    async def _read_then_installed(self, key: str, wait: _SecretWait) -> bool:
        from litellm.proxy import proxy_server

        try:
            read_first: Final = await _read_first(key, wait.credentials)
            await _released(proxy_server.DB_RECONCILE_LOCK)
            async with self._lock:
                loaded: Final = self._is_loaded(key)
                if loaded and self._units_held_for_reads.get(key, None) == self._window_started_at:
                    self._window_resyncs -= 1
                    self._units_held_for_reads[key] = None
                if loaded and not _misses_a_secret_read(wait.credentials, read_first):
                    return True
                return await self._installed(key, read_first, spend=not loaded and wait.unit_taken_in_window is None)
        finally:
            if wait.unit_taken_in_window is not None:
                _ = self._units_held_for_reads.pop(key, None)
                _ = self._load_ends_by_model.pop(key, None)

    async def _installed(
        self, key: str, read_first: "SecretsRead | None", *, spend: bool, rows: "_ModelRows | None" = None
    ) -> bool:
        """Under the shared lock: resyncs `key` inside loading_with(read_first), installing `rows` when given instead of
        looking the model up again, first spending a unit of the resync budget when `spend`."""
        if spend and not self._consume_resync_budget(key):
            return False
        async with _loading_with(read_first):
            return await self._found(key, self._resync(key) if rows is None else _installed_rows(key, rows))


class ThrottledTableReload:
    __slots__ = (
        "_clock",
        "_finished_at",
        "_max_wait_seconds",
        "_min_interval_seconds",
        "_reload",
        "_started_at",
        "_succeeded",
        "_task",
    )

    def __init__(
        self,
        reload: Callable[[], Awaitable[None]],
        min_interval_seconds: float = READ_THROUGH_MISS_TTL_SECONDS,
        max_wait_seconds: float = READ_THROUGH_MAX_WAIT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._reload = reload
        self._clock = clock
        self._min_interval_seconds = min_interval_seconds
        self._max_wait_seconds = max_wait_seconds
        self._task: asyncio.Task[bool] | None = None
        self._started_at = float("-inf")
        self._finished_at = float("-inf")
        self._succeeded = False

    async def reload_if_stale(self) -> bool:
        if self._task is None and self._clock() - self._finished_at >= self._min_interval_seconds:
            self._started_at = self._clock()
            self._task = asyncio.create_task(self._run())
        task: Final = self._task
        if task is None:
            return self._succeeded
        wait_seconds: Final = max(self._started_at + self._max_wait_seconds - self._clock(), 0.0)
        done, _ = await asyncio.wait((task,), timeout=wait_seconds)
        return task in done and not task.cancelled() and task.result()

    async def _run(self) -> bool:
        try:
            await self._reload()
            self._succeeded = True
        except Exception as e:  # noqa: BLE001  # a failed reload must answer "unknown" to callers, not a 500
            verbose_proxy_logger.warning("registry table reload failed: %s", e)
            self._succeeded = False
        finally:
            self._finished_at = self._clock()
            self._task = None
        return self._succeeded


def _db_backed_registries_enabled(object_type: str) -> bool:
    from litellm.proxy import proxy_server

    if proxy_server.prisma_client is None or proxy_server.store_model_in_db is not True:
        return False
    return proxy_server.should_load_db_object(object_type=object_type)


async def _resync_model_deployments(model_name: str) -> bool:
    from litellm.proxy import proxy_server
    from litellm.repositories.model_repository import ModelRepository

    if not _db_backed_registries_enabled("models"):
        return False
    prisma_client: Final = proxy_server.prisma_client
    assert prisma_client is not None
    return await _installed_rows(
        model_name, await _find_rows_by_name_or_id(model_name, ModelRepository(prisma_client).table)
    )


async def _installed_rows(model_name: str, rows: "_ModelRows") -> bool:
    from litellm.proxy import proxy_server

    if not rows:
        return False
    async with proxy_server.DB_RECONCILE_LOCK:
        outcome: Final = await _install_model_rows(rows, _always)
    if outcome in ("no_router", "auto_router"):
        await _reload_every_model()
    return outcome == "loaded" or _model_is_loaded(model_name)


async def _rows_and_credentials_to_read_first(
    model_name: str,
) -> "tuple[_ModelRows | None, tuple[CredentialItem, ...]]":
    """A model's rows, and the stored credentials they name that hold a reference to read or wait for; no rows and no
    credentials without a secret manager or when they cannot be looked up."""
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.credential_hydration import has_a_read_to_wait_for, stored_credentials
    from litellm.repositories.model_repository import ModelRepository

    prisma_client: Final = proxy_server.prisma_client
    if litellm.secret_manager_client is None or prisma_client is None or not _db_backed_registries_enabled("models"):
        return None, ()
    try:
        rows: Final = await _find_rows_by_name_or_id(model_name, ModelRepository(prisma_client).table)
        credentials: Final = await stored_credentials(prisma_client, _credential_names(rows)) or ()
    except Exception as e:  # noqa: BLE001  # the resync that follows looks the model up itself
        verbose_proxy_logger.warning(
            "registry read-through for %r could not look up its credentials: %s", model_name, e
        )
        return None, ()
    return rows, credentials if has_a_read_to_wait_for(credentials) else ()


async def _read_first(model_name: str, credentials: "tuple[CredentialItem, ...]") -> "SecretsRead | None":
    from litellm.proxy.common_utils.credential_hydration import read_new_references

    try:
        return await read_new_references(credentials, running_too=True)
    except Exception as e:  # noqa: BLE001  # the install that follows reads them in the background
        verbose_proxy_logger.warning("registry read-through for %r could not read credentials first: %s", model_name, e)
        return None


def _misses_a_secret_read(credentials: "tuple[CredentialItem, ...]", read_first: "SecretsRead | None") -> bool:
    from litellm.proxy.common_utils.credential_hydration import misses_a_secret_read

    names: Final = frozenset(credential.credential_name for credential in credentials)
    return read_first is not None and misses_a_secret_read(names, read_first)


def _loading_with(read_first: "SecretsRead | None") -> "AbstractAsyncContextManager[None]":
    from litellm.proxy.common_utils.credential_hydration import loading_with

    return loading_with(read_first)


async def resync_model_deployments_by_ids(model_ids: tuple[str, ...]) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.credential_hydration import loading_with, read_new_stored_references
    from litellm.proxy.db.routing_prisma_wrapper import WriterPinnedClient
    from litellm.repositories.model_repository import ModelRepository

    if not _db_backed_registries_enabled("models"):
        return
    prisma_client: Final = proxy_server.prisma_client
    assert prisma_client is not None
    writer_table: Final = ModelRepository(WriterPinnedClient(prisma_client.db)).table
    read_first: Final = (
        None
        if litellm.secret_manager_client is None
        else await read_new_stored_references(
            prisma_client,
            frozenset(
                name
                for name in _credential_names(await _find_rows_by_ids(model_ids, writer_table))
                if CredentialAccessor.find_credential(name) is None
            ),
        )
    )
    async with loading_with(read_first), proxy_server.DB_RECONCILE_LOCK:
        rows: Final = await _find_rows_by_ids(model_ids, writer_table)
        _ = await _install_model_rows(_without_auto_routers(rows), _names_a_credential_to_load)


async def _find_rows_by_name_or_id(model_name: str, table: "_ModelTable") -> "_ModelRows":
    name_filter: Final[LiteLLM_ProxyModelTableWhereInput] = {"model_name": model_name}
    id_filter: Final[LiteLLM_ProxyModelTableWhereInput] = {"model_id": model_name}
    return await table.find_many(where=name_filter) or await table.find_many(where=id_filter)


async def _find_rows_by_ids(model_ids: tuple[str, ...], table: "_ModelTable") -> "_ModelRows":
    from litellm.repositories.chunked_in import find_many_in

    return list(await find_many_in(table, "model_id", model_ids))


async def _install_model_rows(
    rows: "_ModelRows",
    needs_credentials: Callable[["_ModelRows"], bool],
) -> ModelLoadOutcome:
    from litellm.proxy import proxy_server

    router: Final = proxy_server.llm_router
    if not rows:
        return "missing"
    if router is None:
        return "no_router"
    if _holds_an_auto_router(rows):
        return "auto_router"
    if needs_credentials(rows):
        prisma_client: Final = proxy_server.prisma_client
        assert prisma_client is not None
        await proxy_server.proxy_config.get_credentials(prisma_client=prisma_client)
    proxy_server.proxy_config.add_deployments_and_refresh_model_info(db_models=rows)
    proxy_server.llm_model_list = router.registry().deployments()
    return "loaded"


async def _reload_every_model() -> None:
    from litellm.proxy import proxy_server

    prisma_client: Final = proxy_server.prisma_client
    assert prisma_client is not None
    await proxy_server.proxy_config.add_deployment(
        prisma_client=prisma_client, proxy_logging_obj=proxy_server.proxy_logging_obj
    )


def _always(rows: "_ModelRows") -> bool:
    return True


def _holds_an_auto_router(rows: "_ModelRows") -> bool:
    return any(_names_an_auto_router(row.litellm_params) for row in rows)


def _without_auto_routers(rows: "_ModelRows") -> "_ModelRows":
    return list(row for row in rows if not _names_an_auto_router(row.litellm_params))


def _credential_names(rows: "_ModelRows") -> frozenset[str]:
    return frozenset(
        name for row in rows if (name := _decrypted_param(row.litellm_params, "litellm_credential_name")) is not None
    )


def _names_a_credential_to_load(rows: "_ModelRows") -> bool:
    return any(_names_a_credential_to_load_param(row.litellm_params) for row in rows)


_STORED_LITELLM_PARAMS: Final = TypeAdapter(Mapping[str, object])


def _decrypted_param(stored_litellm_params: object, key: str) -> str | None:
    try:
        params: Final = _STORED_LITELLM_PARAMS.validate_python(stored_litellm_params)
    except ValidationError:
        return None
    stored_value: Final = params.get(key)
    if not isinstance(stored_value, str):
        return None
    value: Final = decrypt_value_helper(value=stored_value, key=key, return_original_value=True)
    return value if isinstance(value, str) else None


def _names_an_auto_router(stored_litellm_params: object) -> bool:
    model: Final = _decrypted_param(stored_litellm_params, "model")
    return model is not None and model.startswith("auto_router/")


def _names_a_credential_to_load_param(stored_litellm_params: object) -> bool:
    """Names a credential this worker has not loaded, or one holding a secret manager reference that has never given a
    secret, whose read has since finished with one."""
    from litellm.proxy.common_utils.credential_hydration import has_an_unused_secret

    credential_name: Final = _decrypted_param(stored_litellm_params, "litellm_credential_name")
    if credential_name is None:
        return False
    loaded: Final = CredentialAccessor.find_credential(credential_name)
    return loaded is None or has_an_unused_secret(loaded)


async def _resync_guardrails(guardrail_name: str) -> bool:
    from litellm.proxy import proxy_server
    from litellm.proxy.guardrails.guardrail_registry import (
        GUARDRAIL_RECONCILE_LOCK,
        IN_MEMORY_GUARDRAIL_HANDLER,
        guardrail_from_db_row,
    )
    from litellm.repositories.table_repositories import GuardrailsRepository

    if not _db_backed_registries_enabled("guardrails"):
        return False
    prisma_client: Final = proxy_server.prisma_client
    assert prisma_client is not None
    active_row_filter: Final[LiteLLM_GuardrailsTableWhereInput] = {
        "guardrail_name": guardrail_name,
        "status": "active",
    }
    row: Final = await GuardrailsRepository(prisma_client).table.find_first(where=active_row_filter)
    if row is None:
        return False
    async with GUARDRAIL_RECONCILE_LOCK:
        IN_MEMORY_GUARDRAIL_HANDLER.sync_guardrail_from_db(guardrail=guardrail_from_db_row(row))
    return _initialized_guardrail(guardrail_name) is not None


async def _resync_agents(agent_id_or_name: str) -> bool:
    from litellm.proxy import proxy_server
    from litellm.proxy.agent_endpoints.agent_registry import (
        AGENT_RECONCILE_LOCK,
        agents_table,
        global_agent_registry,
    )

    if not _db_backed_registries_enabled("agents"):
        return False
    if _agent_from_registry(agent_id_or_name) is not None:
        return True
    prisma_client: Final = proxy_server.prisma_client
    assert prisma_client is not None
    table: Final = agents_table(prisma_client)
    id_filter: Final[LiteLLM_AgentsTableWhereUniqueInput] = {"agent_id": agent_id_or_name}
    name_filter: Final[LiteLLM_AgentsTableWhereUniqueInput] = {"agent_name": agent_id_or_name}
    include_permission: Final[LiteLLM_AgentsTableInclude] = {
        "object_permission": True,
        "identity": True,
    }
    async with AGENT_RECONCILE_LOCK:
        if _agent_from_registry(agent_id_or_name) is not None:
            return True
        row: Final = await table.find_unique(where=id_filter, include=include_permission) or await table.find_unique(
            where=name_filter, include=include_permission
        )
        if row is None:
            return False
        return global_agent_registry.register_agent_from_db(row.model_dump())


async def _reload_vector_store_indexes() -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.db.routing_prisma_wrapper import WriterPinnedClient
    from litellm.vector_stores.vector_store_registry import VectorStoreIndexRegistry

    prisma_client: Final = proxy_server.prisma_client
    assert prisma_client is not None
    _load_missing_vector_store_indexes(
        await VectorStoreIndexRegistry.get_vector_store_indexes_from_db_writer(WriterPinnedClient(prisma_client.db))
    )


def _load_missing_vector_store_indexes(indexes: "Sequence[LiteLLM_ManagedVectorStoreIndex]") -> None:
    import litellm
    from litellm.vector_stores.vector_store_registry import VectorStoreIndexRegistry

    if not indexes:
        return
    registry: Final = litellm.vector_store_index_registry
    if registry is None:
        litellm.vector_store_index_registry = VectorStoreIndexRegistry(vector_store_indexes=list(indexes))
        return
    loaded_names: Final = frozenset(index.index_name for index in registry.vector_store_indexes)
    for index in tuple(index for index in indexes if index.index_name not in loaded_names):
        registry.upsert_vector_store_index(vector_store_index=index)


def register_created_vector_store_index(row: "Iterable[tuple[str, object]]") -> None:
    from litellm.vector_stores.vector_store_registry import VectorStoreIndexRegistry

    if _db_backed_registries_enabled("vector_store_indexes"):
        _load_missing_vector_store_indexes((VectorStoreIndexRegistry.index_from_db_row(row),))


async def _resync_vector_stores(vector_store_name: str) -> bool:
    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.db.routing_prisma_wrapper import WriterPinnedClient
    from litellm.vector_stores.vector_store_registry import VectorStoreRegistry

    if not _db_backed_registries_enabled("vector_stores"):
        return False
    prisma_client: Final = proxy_server.prisma_client
    assert prisma_client is not None
    stores: Final = await VectorStoreRegistry.get_vector_stores_by_name_from_db(
        WriterPinnedClient(prisma_client.db), vector_store_name
    )
    if not stores:
        return False
    if litellm.vector_store_registry is None:
        litellm.vector_store_registry = VectorStoreRegistry(vector_stores=list(stores))
        return True
    registry: Final = litellm.vector_store_registry
    for store in stores:
        if (vector_store_id := store.get("vector_store_id")) is None:
            continue
        if registry.is_config_vector_store(vector_store_id):
            continue
        registry.delete_vector_store_from_registry(vector_store_id)
        registry.add_vector_store_to_registry(store)
    return _vector_store_is_loaded(vector_store_name)


def _model_is_loaded(model_name_or_id: str) -> bool:
    from litellm.proxy import proxy_server

    router: Final = proxy_server.llm_router
    if router is None:
        return False
    registry: Final = router.registry()
    return model_name_or_id in registry.names(kind="group_set") or registry.has_deployment(model_name_or_id)


def _guardrail_is_loaded(guardrail_name: str) -> bool:
    return _initialized_guardrail(guardrail_name) is not None


def _agent_is_loaded(agent_id_or_name: str) -> bool:
    return _agent_from_registry(agent_id_or_name) is not None


def _vector_store_index_is_loaded(index_name: str) -> bool:
    import litellm

    registry: Final = litellm.vector_store_index_registry
    return registry is not None and registry.is_vector_store_index(vector_store_index_name=index_name)


def _vector_store_from_registry(vector_store_name: str) -> "LiteLLM_ManagedVectorStore | None":
    import litellm

    registry: Final = litellm.vector_store_registry
    if registry is None:
        return None
    return registry.get_litellm_managed_vector_store_from_registry_by_name(vector_store_name=vector_store_name)


def _vector_store_is_loaded(vector_store_name: str) -> bool:
    return _vector_store_from_registry(vector_store_name) is not None


model_registry_read_through: Final = _ModelRegistryReadThrough()
guardrail_registry_read_through: Final = RegistryReadThrough(resync=_resync_guardrails, is_loaded=_guardrail_is_loaded)
agent_registry_read_through: Final = RegistryReadThrough(resync=_resync_agents, is_loaded=_agent_is_loaded)
vector_store_index_table_reload: Final = ThrottledTableReload(reload=_reload_vector_store_indexes)
vector_store_registry_read_through: Final = RegistryReadThrough(
    resync=_resync_vector_stores, is_loaded=_vector_store_is_loaded
)


async def lookup_vector_store_index(index_name: str) -> VectorStoreIndexLookup:
    if _vector_store_index_is_loaded(index_name):
        return "managed"
    if not _db_backed_registries_enabled("vector_store_indexes"):
        return "unmanaged"
    reloaded: Final = await vector_store_index_table_reload.reload_if_stale()
    if _vector_store_index_is_loaded(index_name):
        return "managed"
    return "unmanaged" if reloaded else "unknown"


async def get_vector_store_with_read_through(vector_store_name: str) -> "LiteLLM_ManagedVectorStore | None":
    vector_store: Final = _vector_store_from_registry(vector_store_name)
    if vector_store is not None:
        return vector_store
    if not await vector_store_registry_read_through.attempt(vector_store_name):
        return None
    return _vector_store_from_registry(vector_store_name)


def _agent_from_registry(agent_id_or_name: str) -> "AgentResponse | None":
    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

    by_id: Final = global_agent_registry.get_agent_by_id(agent_id=agent_id_or_name)
    if by_id is not None:
        return by_id
    return global_agent_registry.get_agent_by_name(agent_name=agent_id_or_name)


async def get_agent_with_read_through(agent_id_or_name: str) -> "AgentResponse | None":
    agent: Final = _agent_from_registry(agent_id_or_name)
    if agent is not None:
        return agent
    if not await agent_registry_read_through.attempt(agent_id_or_name):
        return None
    return _agent_from_registry(agent_id_or_name)


def _initialized_guardrail(guardrail_name: str) -> "CustomGuardrail | None":
    from litellm.proxy.guardrails import guardrail_endpoints

    return guardrail_endpoints.GUARDRAIL_REGISTRY.get_initialized_guardrail_callback(guardrail_name=guardrail_name)


async def get_initialized_guardrail_with_read_through(guardrail_name: str) -> "CustomGuardrail | None":
    active: Final = _initialized_guardrail(guardrail_name)
    if active is not None:
        return active
    if not await guardrail_registry_read_through.attempt(guardrail_name):
        return None
    return _initialized_guardrail(guardrail_name)
