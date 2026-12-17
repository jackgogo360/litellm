import asyncio
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy.common_utils.registry_read_through import RegistryReadThrough, ThrottledTableReload

if TYPE_CHECKING:
    from litellm import Router
    from litellm.proxy._types import LiteLLM_ProxyModelTable
    from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
    from litellm.types.utils import CredentialItem
    from tests.unit.proxy.conftest import FakeVectorStoreRow


def nothing_loaded(_key: str) -> bool:
    return False


class ResyncSpy:
    def __init__(self, found: bool = True, error: Exception | None = None) -> None:
        self.found = found
        self.error = error
        self.calls: list[str] = []

    async def __call__(self, key: str) -> bool:
        self.calls.append(key)
        if self.error is not None:
            raise self.error
        return self.found


@pytest.mark.asyncio
async def test_attempt_returns_true_when_resync_finds_object():
    spy: Final = ResyncSpy(found=True)
    read_through: Final = RegistryReadThrough(resync=spy, is_loaded=nothing_loaded)

    assert await read_through.attempt("new-model") is True
    assert spy.calls == ["new-model"]


@pytest.mark.asyncio
async def test_attempt_found_key_is_not_negative_cached():
    spy: Final = ResyncSpy(found=True)
    read_through: Final = RegistryReadThrough(resync=spy, is_loaded=nothing_loaded)

    assert await read_through.attempt("new-model") is True
    assert await read_through.attempt("new-model") is True
    assert spy.calls == ["new-model", "new-model"]


@pytest.mark.asyncio
async def test_missing_key_is_negative_cached_within_ttl():
    spy: Final = ResyncSpy(found=False)
    read_through: Final = RegistryReadThrough(resync=spy, is_loaded=nothing_loaded, miss_ttl_seconds=60.0)

    assert await read_through.attempt("ghost-model") is False
    assert await read_through.attempt("ghost-model") is False
    assert spy.calls == ["ghost-model"]


@pytest.mark.asyncio
async def test_negative_cache_expires_and_resync_runs_again():
    spy: Final = ResyncSpy(found=False)
    read_through: Final = RegistryReadThrough(resync=spy, is_loaded=nothing_loaded, miss_ttl_seconds=0.05)

    assert await read_through.attempt("ghost-model") is False
    await asyncio.sleep(0.1)
    assert await read_through.attempt("ghost-model") is False
    assert spy.calls == ["ghost-model", "ghost-model"]


@pytest.mark.asyncio
async def test_resync_exception_returns_false_without_negative_caching():
    spy: Final = ResyncSpy(error=RuntimeError("db down"))
    read_through: Final = RegistryReadThrough(resync=spy, is_loaded=nothing_loaded)

    assert await read_through.attempt("new-model") is False
    assert await read_through.attempt("new-model") is False
    assert spy.calls == ["new-model", "new-model"]


@pytest.mark.asyncio
async def test_concurrent_attempts_for_missing_key_resync_once():
    class SlowResyncSpy(ResyncSpy):
        async def __call__(self, key: str) -> bool:
            await asyncio.sleep(0.05)
            return await super().__call__(key)

    spy: Final = SlowResyncSpy(found=False)
    read_through: Final = RegistryReadThrough(resync=spy, is_loaded=nothing_loaded, miss_ttl_seconds=60.0)

    results: Final = await asyncio.gather(*(read_through.attempt("ghost-model") for _ in range(5)))
    assert results == [False] * 5
    assert spy.calls == ["ghost-model"]


@pytest.mark.asyncio
async def test_distinct_keys_do_not_share_negative_cache():
    spy: Final = ResyncSpy(found=False)
    read_through: Final = RegistryReadThrough(resync=spy, is_loaded=nothing_loaded, miss_ttl_seconds=60.0)

    assert await read_through.attempt("ghost-a") is False
    assert await read_through.attempt("ghost-b") is False
    assert spy.calls == ["ghost-a", "ghost-b"]


@pytest.mark.asyncio
async def test_resync_budget_exhausted_blocks_resync_without_negative_caching():
    spy: Final = ResyncSpy(found=False)
    read_through: Final = RegistryReadThrough(
        resync=spy,
        is_loaded=nothing_loaded,
        miss_ttl_seconds=60.0,
        max_resyncs_per_window=2,
        resync_window_seconds=60.0,
    )

    assert await read_through.attempt("ghost-a") is False
    assert await read_through.attempt("ghost-b") is False
    assert await read_through.attempt("ghost-c") is False
    assert spy.calls == ["ghost-a", "ghost-b"]
    assert read_through._recent_misses.get_cache("ghost-c") is None


@pytest.mark.asyncio
async def test_requests_queued_behind_a_successful_resync_spend_no_budget():
    from unittest.mock import AsyncMock, call

    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()
    new_model_loaded: Final = asyncio.Event()

    async def gated_load(key: str) -> bool:
        entered.set()
        await release.wait()
        if key == "new-model":
            new_model_loaded.set()
        return True

    def is_loaded(key: str) -> bool:
        return key == "new-model" and new_model_loaded.is_set()

    resync: Final = AsyncMock(side_effect=gated_load)
    read_through: Final = RegistryReadThrough(
        resync=resync,
        is_loaded=is_loaded,
        max_resyncs_per_window=2,
        resync_window_seconds=60.0,
    )

    burst: Final = asyncio.gather(*(read_through.attempt("new-model") for _ in range(25)))
    await entered.wait()
    release.set()

    assert await burst == [True] * 25
    assert resync.await_args_list == [call("new-model")]
    assert await read_through.attempt("other-model") is True
    assert resync.await_args_list == [call("new-model"), call("other-model")]


@pytest.mark.asyncio
async def test_resync_budget_replenishes_after_window():
    spy: Final = ResyncSpy(found=True)
    read_through: Final = RegistryReadThrough(
        resync=spy, is_loaded=nothing_loaded, max_resyncs_per_window=1, resync_window_seconds=0.05
    )

    assert await read_through.attempt("model-a") is True
    assert await read_through.attempt("model-b") is False
    await asyncio.sleep(0.1)
    assert await read_through.attempt("model-b") is True
    assert spy.calls == ["model-a", "model-b"]


class FakeAgentRow:
    def __init__(self, agent_id: str, agent_name: str) -> None:
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.object_permission = None
        self.spend = 0.0

    def model_dump(self):
        return {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "agent_card_params": {"name": self.agent_name, "url": "http://db-agent"},
            "litellm_params": {},
            "object_permission": None,
            "spend": self.spend,
        }


@pytest.fixture
def clean_agent_registry():
    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

    original_agents: Final = list(global_agent_registry.agent_list)
    original_config_agents: Final = getattr(global_agent_registry, "config_agents", ())
    original_db_agent_names: Final = global_agent_registry.db_agent_names
    global_agent_registry.agent_list = []
    global_agent_registry.config_agents = ()
    global_agent_registry.db_agent_names = frozenset()
    try:
        yield global_agent_registry
    finally:
        global_agent_registry.agent_list = original_agents
        global_agent_registry.config_agents = original_config_agents
        global_agent_registry.db_agent_names = original_db_agent_names


@pytest.mark.asyncio
async def test_get_agent_with_read_through_recovers_agent_created_on_sibling_replica(clean_agent_registry, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import get_agent_with_read_through

    agent_id: Final = "read-through-db-agent-id"
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_agentstable.find_unique = AsyncMock(
        return_value=FakeAgentRow(agent_id, "read-through-db-agent")
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    assert clean_agent_registry.get_agent_by_id(agent_id=agent_id) is None
    agent: Final = await get_agent_with_read_through(agent_id)

    assert agent is not None
    assert agent.agent_id == agent_id
    prisma_client.db.litellm_agentstable.find_unique.assert_awaited_once_with(
        where={"agent_id": agent_id},
        include={"object_permission": True, "identity": True},
    )


@pytest.mark.asyncio
async def test_get_agent_with_read_through_recovers_agent_by_name(clean_agent_registry, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import get_agent_with_read_through

    agent_name: Final = "read-through-db-agent-by-name"
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_agentstable.find_unique = AsyncMock(
        side_effect=[None, FakeAgentRow("read-through-name-lookup-id", agent_name)]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    agent: Final = await get_agent_with_read_through(agent_name)

    assert agent is not None
    assert agent.agent_name == agent_name
    prisma_client.db.litellm_agentstable.find_unique.assert_awaited_with(
        where={"agent_name": agent_name},
        include={"object_permission": True, "identity": True},
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_agent_read_through")
@pytest.mark.parametrize("readable", (False, True))
async def test_agent_read_through_keeps_database_name_precedence_after_a_config_reload(
    readable: bool, clean_agent_registry: "AgentRegistry", monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.registry_read_through import get_agent_with_read_through
    from litellm.types.agents import AgentConfig

    config: Final[tuple[AgentConfig, ...]] = (
        {"agent_name": "shared-agent", "agent_card_params": {"name": "shared-agent", "url": "http://config-agent"}},
    )
    clean_agent_registry.load_agents_from_config(config)
    row: Final = MagicMock()
    row.model_dump.return_value = {
        **FakeAgentRow("db-id", "shared-agent").model_dump(),
        "agent_card_params": {"name": "shared-agent", "url": "http://db-agent"} if readable else "future-card-format",
    }
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_agentstable.find_unique = AsyncMock(return_value=row)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    agent: Final = await get_agent_with_read_through("db-id")
    assert (agent.agent_id if agent is not None else None) == ("db-id" if readable else None)
    clean_agent_registry.load_agents_from_config(config)

    assert tuple((agent.agent_id, agent.agent_name) for agent in clean_agent_registry.get_agent_list()) == (
        (("db-id", "shared-agent"),) if readable else ()
    )


@pytest.mark.asyncio
async def test_get_agent_with_read_through_returns_none_for_unknown_agent(
    clean_agent_registry, fresh_agent_read_through, monkeypatch
):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import get_agent_with_read_through

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_agentstable.find_unique = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    assert await get_agent_with_read_through("agent-nobody-created") is None
    assert prisma_client.db.litellm_agentstable.find_unique.await_count == 2


@pytest.mark.asyncio
async def test_resync_agents_already_registered_skips_db(clean_agent_registry, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import _resync_agents

    agent_id: Final = "read-through-dedup-agent-id"
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_agentstable.find_unique = AsyncMock(
        return_value=FakeAgentRow(agent_id, "read-through-dedup-agent")
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    assert await _resync_agents(agent_id) is True
    assert await _resync_agents(agent_id) is True
    assert prisma_client.db.litellm_agentstable.find_unique.await_count == 1
    assert len(clean_agent_registry.agent_list) == 1


class FakeGuardrailRow:
    def __init__(self, guardrail_id: str, guardrail_name: str) -> None:
        self.guardrail_id = guardrail_id
        self.guardrail_name = guardrail_name

    def __iter__(self):
        return iter(
            {
                "guardrail_id": self.guardrail_id,
                "guardrail_name": self.guardrail_name,
                "litellm_params": {
                    "guardrail": "litellm_content_filter",
                    "mode": "pre_call",
                    "default_on": True,
                    "blocked_words": [{"keyword": "secret", "action": "BLOCK"}],
                },
                "guardrail_info": {},
                "status": "active",
            }.items()
        )


@pytest.mark.asyncio
async def test_get_guardrail_with_read_through_recovers_guardrail_created_on_sibling_replica(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import (
        get_initialized_guardrail_with_read_through,
    )
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER

    guardrail_id: Final = "read-through-db-guardrail-id"
    guardrail_name: Final = "read-through-db-guardrail"
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_guardrailstable.find_first = AsyncMock(
        return_value=FakeGuardrailRow(guardrail_id, guardrail_name)
    )
    prisma_client.db.litellm_guardrailstable.find_many = AsyncMock(
        side_effect=AssertionError("full-table guardrail scan on read-through miss")
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    try:
        guardrail: Final = await get_initialized_guardrail_with_read_through(guardrail_name=guardrail_name)
        assert guardrail is not None
        assert guardrail.guardrail_name == guardrail_name
        prisma_client.db.litellm_guardrailstable.find_first.assert_awaited_once_with(
            where={"guardrail_name": guardrail_name, "status": "active"}
        )
    finally:
        IN_MEMORY_GUARDRAIL_HANDLER.delete_in_memory_guardrail(guardrail_id)


@pytest.mark.asyncio
async def test_get_guardrail_with_read_through_returns_none_for_unknown_guardrail(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import (
        get_initialized_guardrail_with_read_through,
    )

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_guardrailstable.find_first = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    assert await get_initialized_guardrail_with_read_through(guardrail_name="guardrail-nobody-created") is None


@pytest.mark.asyncio
async def test_resync_guardrails_never_loads_non_active_rows(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import _resync_guardrails

    pending_name: Final = "pending-review-guardrail"
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_guardrailstable.find_first = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    assert await _resync_guardrails(pending_name) is False
    prisma_client.db.litellm_guardrailstable.find_first.assert_awaited_once_with(
        where={"guardrail_name": pending_name, "status": "active"}
    )


@pytest.mark.asyncio
async def test_resync_guardrails_syncs_under_guardrail_reconcile_lock(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.common_utils.registry_read_through as read_through_module
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import _resync_guardrails
    from litellm.proxy.guardrails.guardrail_registry import (
        GUARDRAIL_RECONCILE_LOCK,
        IN_MEMORY_GUARDRAIL_HANDLER,
    )

    guardrail_name: Final = "lock-scope-guardrail"
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_guardrailstable.find_first = AsyncMock(
        return_value=FakeGuardrailRow("lock-scope-guardrail-id", guardrail_name)
    )
    lock_states: list[bool] = []

    def record_sync(guardrail) -> None:
        lock_states.append(GUARDRAIL_RECONCILE_LOCK.locked())

    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(IN_MEMORY_GUARDRAIL_HANDLER, "sync_guardrail_from_db", record_sync)
    monkeypatch.setattr(read_through_module, "_initialized_guardrail", lambda guardrail_name: MagicMock())

    assert await _resync_guardrails(guardrail_name) is True
    assert lock_states == [True]
    assert not GUARDRAIL_RECONCILE_LOCK.locked()


@pytest.mark.asyncio
async def test_resync_model_deployments_mutates_router_under_model_reconcile_lock(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import _resync_model_deployments

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[MagicMock()])
    router: Final = MagicMock()
    router.registry.return_value.deployments.return_value = []
    lock_states: list[bool] = []

    def record_add_deployment(db_models) -> int:
        lock_states.append(proxy_server.DB_RECONCILE_LOCK.locked())
        return 0

    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", None)
    monkeypatch.setattr(proxy_server.proxy_config, "_add_deployment", record_add_deployment)

    assert await _resync_model_deployments("lock-scope-model") is True
    assert lock_states == [True]
    assert not proxy_server.DB_RECONCILE_LOCK.locked()


@pytest.mark.asyncio
async def test_resync_model_deployments_loads_db_credentials_before_reconciling_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock, MagicMock

    import litellm
    import litellm.proxy.proxy_server as proxy_server
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
    from litellm.proxy.common_utils.registry_read_through import _resync_model_deployments
    from litellm.types.utils import CredentialItem

    rows: Final = [MagicMock()]
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_proxymodeltable.find_many = AsyncMock(return_value=rows)
    router: Final = MagicMock()
    router.registry.return_value.deployments.return_value = []
    installed: Final = MagicMock()

    async def load_credentials_from_db(prisma_client: object) -> None:
        CredentialAccessor.upsert_credentials(
            [
                CredentialItem(
                    credential_name="openai-cred",
                    credential_values={"api_key": "sk-from-db"},
                    credential_info={},
                )
            ]
        )

    def install_models(db_models: object) -> int:
        installed(db_models=db_models, credential=CredentialAccessor.get_credential_values("openai-cred"))
        return 0

    monkeypatch.setattr(litellm, "credential_list", [])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", None)
    monkeypatch.setattr(proxy_server.proxy_config, "get_credentials", load_credentials_from_db)
    monkeypatch.setattr(proxy_server.proxy_config, "_add_deployment", install_models)

    assert await _resync_model_deployments("model-created-on-a-sibling-replica") is True
    installed.assert_called_once_with(db_models=rows, credential={"api_key": "sk-from-db"})


@pytest.fixture
def stored_params_salt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-stored-model-rows")


def _stored_model_row(model_id: str, stored_params: Mapping[str, str]) -> "LiteLLM_ProxyModelTable":
    from litellm.proxy._types import LiteLLM_ProxyModelTable
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper

    return LiteLLM_ProxyModelTable(
        model_id=model_id,
        model_name="gpt-failover-group",
        litellm_params={key: encrypt_value_helper(value) for key, value in stored_params.items()},
        model_info={"id": model_id},
    )


def _backup_row(model_id: str, model: str = "openai/gpt-backup") -> "LiteLLM_ProxyModelTable":
    return _stored_model_row(model_id, {"model": model, "api_key": "sk-backup"})


def _router_serving(*model_ids: str) -> "Router":
    from litellm import Router

    return Router(
        model_list=[
            {
                "model_name": "gpt-failover-group",
                "litellm_params": {"model": "openai/gpt-primary", "api_key": "sk-primary"},
                "model_info": {"id": model_id},
            }
            for model_id in model_ids
        ]
    )


def _served_ids(deployments: "Sequence[Mapping[str, Mapping[str, object]]] | None") -> frozenset[object]:
    return frozenset(deployment["model_info"]["id"] for deployment in deployments or ())


class _ProxyModelTable:
    def __init__(self, rows: "tuple[LiteLLM_ProxyModelTable, ...]") -> None:
        self.rows = rows
        self.reads = 0

    async def find_many(
        self, where: Mapping[str, Mapping[str, Sequence[str]]]
    ) -> "tuple[LiteLLM_ProxyModelTable, ...]":
        self.reads += 1
        return tuple(row for row in self.rows if row.model_id in where["model_id"]["in"])

    async def create(self, data: Mapping[str, object]) -> None:
        raise AssertionError(f"a model load wrote a row: {data}")


class _CredentialsTable:
    def __init__(self, rows: "tuple[CredentialItem, ...]") -> None:
        self.rows = rows

    async def find_many(self) -> "tuple[CredentialItem, ...]":
        return self.rows


class _Db:
    def __init__(
        self, litellm_proxymodeltable: _ProxyModelTable, litellm_credentialstable: _CredentialsTable | None = None
    ) -> None:
        self.litellm_proxymodeltable = litellm_proxymodeltable
        self.litellm_credentialstable = litellm_credentialstable or _CredentialsTable(())
        self.other_tables_read: list[str] = []

    def __getattr__(self, table_name: str) -> object:
        self.other_tables_read.append(table_name)
        raise AttributeError(table_name)


class _PrismaClientWithoutConfigRows:
    def __init__(self, db: object) -> None:
        self.db = db

    async def get_generic_data(self, key: str, value: str, table_name: str) -> None:
        return None


def _serve_db_models(monkeypatch: pytest.MonkeyPatch, db: object, router: "Router | None") -> None:
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", _PrismaClientWithoutConfigRows(db))
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("stored_params_salt")
async def test_resync_model_deployments_by_ids_installs_only_the_published_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import resync_model_deployments_by_ids

    router: Final = _router_serving("primary-id")
    _serve_db_models(
        monkeypatch, _Db(_ProxyModelTable((_backup_row("m-1"), _backup_row("m-2"), _backup_row("m-3")))), router
    )

    await resync_model_deployments_by_ids(("m-1", "m-2"))

    assert _served_ids(router.registry().deployments()) == {"primary-id", "m-1", "m-2"}
    assert _served_ids(proxy_server.llm_model_list) == {"primary-id", "m-1", "m-2"}
    assert not proxy_server.DB_RECONCILE_LOCK.locked()


@pytest.mark.asyncio
@pytest.mark.usefixtures("stored_params_salt")
async def test_resync_model_deployments_by_ids_leaves_the_router_alone_for_deleted_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import resync_model_deployments_by_ids

    router: Final = _router_serving("primary-id")
    _serve_db_models(monkeypatch, _Db(_ProxyModelTable(())), router)

    await resync_model_deployments_by_ids(("deleted-id",))

    assert _served_ids(router.registry().deployments()) == {"primary-id"}
    assert proxy_server.llm_model_list is None
    assert not proxy_server.DB_RECONCILE_LOCK.locked()


@pytest.mark.asyncio
@pytest.mark.usefixtures("stored_params_salt")
async def test_resync_model_deployments_by_ids_without_a_router_leaves_the_reload_to_the_debounced_resync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import resync_model_deployments_by_ids

    table: Final = _ProxyModelTable((_backup_row("m-1"),))
    db: Final = _Db(table)
    _serve_db_models(monkeypatch, db, None)

    await resync_model_deployments_by_ids(("m-1",))

    assert proxy_server.llm_router is None
    assert table.reads == 1
    assert db.other_tables_read == []


@pytest.mark.asyncio
async def test_resync_model_deployments_by_ids_respects_supported_db_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import resync_model_deployments_by_ids

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_proxymodeltable.find_many = AsyncMock(
        side_effect=AssertionError("db hit for an object type this replica does not load")
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": ["guardrails"]})

    await resync_model_deployments_by_ids(("gated-out-id",))

    prisma_client.db.litellm_proxymodeltable.find_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_resync_model_deployments_respects_supported_db_objects(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import _resync_model_deployments

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_proxymodeltable.find_many = AsyncMock(
        side_effect=AssertionError("db hit for an object type this replica does not load")
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": ["guardrails"]})

    assert await _resync_model_deployments("gated-out-model") is False


@pytest.mark.asyncio
async def test_resync_guardrails_respects_supported_db_objects(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import _resync_guardrails

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_guardrailstable.find_unique = AsyncMock(
        side_effect=AssertionError("db hit for an object type this replica does not load")
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": ["models"]})

    assert await _resync_guardrails("gated-out-guardrail") is False


@pytest.mark.asyncio
async def test_resync_agents_respects_supported_db_objects(clean_agent_registry, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import _resync_agents

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_agentstable.find_unique = AsyncMock(
        side_effect=AssertionError("db hit for an object type this replica does not load")
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": ["models"]})

    assert await _resync_agents("gated-out-agent") is False


@pytest.mark.asyncio
async def test_resync_agents_waits_for_agent_reload_and_skips_duplicate_registration(clean_agent_registry, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.agent_endpoints.agent_registry import AGENT_RECONCILE_LOCK
    from litellm.proxy.common_utils.registry_read_through import _resync_agents
    from litellm.types.agents import AgentResponse

    agent_id: Final = "reload-race-agent-id"
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_agentstable.find_unique = AsyncMock(
        side_effect=AssertionError("db hit while the agent reload held the reconcile lock")
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    async with AGENT_RECONCILE_LOCK:
        resync_task: Final = asyncio.ensure_future(_resync_agents(agent_id))
        await asyncio.sleep(0.05)
        assert not resync_task.done()
        clean_agent_registry.register_agent(
            agent_config=AgentResponse.model_validate(FakeAgentRow(agent_id, "reload-race-agent").model_dump())
        )

    assert await resync_task is True
    assert len(clean_agent_registry.agent_list) == 1


@pytest.mark.asyncio
async def test_resync_guardrails_syncs_decrypted_litellm_params(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.common_utils.registry_read_through as read_through_module
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import _resync_guardrails
    from litellm.proxy.guardrails.guardrail_registry import (
        IN_MEMORY_GUARDRAIL_HANDLER,
        encrypt_guardrail_litellm_params,
    )

    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-guardrail-test")
    encrypted_params: Final = encrypt_guardrail_litellm_params(
        {"guardrail": "generic_guardrail_api", "mode": "pre_call", "api_key": "vendor-key"}
    )
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_guardrailstable.find_first = AsyncMock(
        return_value={
            "guardrail_id": "enc-id",
            "guardrail_name": "enc-guardrail",
            "litellm_params": encrypted_params,
            "guardrail_info": {},
            "status": "active",
        }
    )
    synced: list[dict] = []
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(
        IN_MEMORY_GUARDRAIL_HANDLER, "sync_guardrail_from_db", lambda guardrail: synced.append(guardrail)
    )
    monkeypatch.setattr(read_through_module, "_initialized_guardrail", lambda guardrail_name: MagicMock())

    assert await _resync_guardrails("enc-guardrail") is True
    assert synced[0]["litellm_params"]["api_key"] == "vendor-key"


@pytest.mark.asyncio
@pytest.mark.parametrize("lookup", ["agent-id", "Agent name"])
async def test_agent_read_through_hydrates_identity_binding(
    lookup, clean_agent_registry, fresh_agent_read_through, monkeypatch
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy.common_utils.registry_read_through import get_agent_with_read_through

    binding = {
        "agent_id": "agent-id",
        "provider": "microsoft_entra",
        "tenant_id": "tenant",
        "client_id": "client",
        "issuer": "https://login.microsoftonline.com/tenant/v2.0",
        "revision": "revision",
    }

    async def load_row(*, where, include):
        if where == {"agent_id": "Agent name"}:
            return None
        row = FakeAgentRow("agent-id", "Agent name").model_dump()
        return SimpleNamespace(model_dump=lambda: {**row, "identity": binding if include.get("identity") else None})

    prisma = MagicMock()
    prisma.db.litellm_agentstable.find_unique = AsyncMock(side_effect=load_row)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", True)
    agent = await get_agent_with_read_through(lookup)
    assert agent is not None
    assert agent.identity is not None
    assert agent.identity.model_dump(include=set(binding)) == binding
    assert clean_agent_registry.get_agent_by_id(agent_id="agent-id").identity == agent.identity


def test_model_is_loaded_matches_router_model_names_and_deployment_ids(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server
    from litellm import Router
    from litellm.proxy.common_utils.registry_read_through import _model_is_loaded

    router: Final = Router(
        model_list=[
            {
                "model_name": "loaded-model",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test"},
                "model_info": {"id": "loaded-deployment-id"},
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)

    assert _model_is_loaded("loaded-model") is True
    assert _model_is_loaded("loaded-deployment-id") is True
    assert _model_is_loaded("model-created-on-a-sibling") is False

    monkeypatch.setattr(proxy_server, "llm_router", None)
    assert _model_is_loaded("loaded-model") is False


@pytest.mark.asyncio
async def test_model_read_through_answers_a_loaded_model_without_reading_the_db(monkeypatch: pytest.MonkeyPatch):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm import Router
    from litellm.proxy.common_utils.registry_read_through import model_registry_read_through

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_proxymodeltable.find_many = AsyncMock(side_effect=AssertionError("db read"))
    router: Final = Router(
        model_list=[
            {
                "model_name": "wired-loaded-model",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test"},
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "llm_router", router)

    assert await model_registry_read_through.attempt("wired-loaded-model") is True
    prisma_client.db.litellm_proxymodeltable.find_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_guardrail_read_through_answers_a_loaded_guardrail_without_reading_the_db(
    monkeypatch: pytest.MonkeyPatch,
):
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import guardrail_registry_read_through
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER
    from litellm.types.guardrails import Guardrail

    guardrail_id: Final = "wired-loaded-guardrail-id"
    guardrail_name: Final = "wired-loaded-guardrail"
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_guardrailstable.find_first = AsyncMock(side_effect=AssertionError("db read"))
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    IN_MEMORY_GUARDRAIL_HANDLER.sync_guardrail_from_db(
        guardrail=Guardrail(**dict(FakeGuardrailRow(guardrail_id, guardrail_name)))
    )
    try:
        assert await guardrail_registry_read_through.attempt(guardrail_name) is True
        prisma_client.db.litellm_guardrailstable.find_first.assert_not_awaited()
    finally:
        IN_MEMORY_GUARDRAIL_HANDLER.delete_in_memory_guardrail(guardrail_id)


@pytest.mark.asyncio
async def test_agent_read_through_answers_a_loaded_agent_without_reading_the_db(
    clean_agent_registry: "AgentRegistry", monkeypatch: pytest.MonkeyPatch
):
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import agent_registry_read_through
    from litellm.types.agents import AgentResponse

    monkeypatch.setattr(proxy_server, "store_model_in_db", False)
    clean_agent_registry.register_agent(
        agent_config=AgentResponse.model_validate(
            FakeAgentRow("wired-loaded-agent-id", "wired-loaded-agent").model_dump()
        )
    )

    assert await agent_registry_read_through.attempt("wired-loaded-agent-id") is True
    assert await agent_registry_read_through.attempt("wired-loaded-agent") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("router_holds_the_name_after_reconcile", [True, False])
async def test_resync_model_deployments_reconciles_every_db_row_when_the_missed_model_is_an_auto_router(
    monkeypatch: pytest.MonkeyPatch, router_holds_the_name_after_reconcile: bool
) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
    from litellm.proxy.common_utils.registry_read_through import _resync_model_deployments

    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-auto-router-read-through")
    router_name: Final = "auto-router-created-on-a-sibling-replica"
    row: Final = MagicMock()
    row.model_name = router_name
    row.litellm_params = {
        "model": encrypt_value_helper("auto_router/complexity-router"),
        "auto_router_config": {"model_tiers": {"SIMPLE": "simple-tier", "COMPLEX": "complex-tier"}},
    }
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[row])
    router: Final = MagicMock()
    registry: Final = router.registry.return_value
    registry.names.return_value = []
    registry.has_deployment.return_value = False
    reconciled: Final = MagicMock()

    async def reconcile_every_row(prisma_client: object, proxy_logging_obj: object) -> None:
        reconciled(prisma_client=prisma_client, proxy_logging_obj=proxy_logging_obj)
        registry.names.return_value = (
            [router_name, "simple-tier", "complex-tier"] if router_holds_the_name_after_reconcile else []
        )

    def reject_single_row_path(db_models: object) -> None:
        raise AssertionError(f"an auto router row took the single-row path: {db_models}")

    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", None)
    monkeypatch.setattr(proxy_server.proxy_config, "add_deployment", reconcile_every_row)
    monkeypatch.setattr(proxy_server.proxy_config, "_add_deployment", reject_single_row_path)

    assert await _resync_model_deployments(router_name) is router_holds_the_name_after_reconcile
    reconciled.assert_called_once_with(prisma_client=prisma_client, proxy_logging_obj=proxy_server.proxy_logging_obj)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ReloadSpy:
    def __init__(self, error: Exception | None = None, gate: asyncio.Event | None = None) -> None:
        self.error = error
        self.gate = gate
        self.calls = 0
        self.finished = asyncio.Event()

    async def __call__(self) -> None:
        self.calls += 1
        if self.gate is not None:
            await self.gate.wait()
        self.finished.set()
        if self.error is not None:
            raise self.error


@pytest.mark.asyncio
async def test_table_reload_reads_once_for_concurrent_callers():
    spy: Final = ReloadSpy()
    reload: Final = ThrottledTableReload(reload=spy, min_interval_seconds=2.0, clock=FakeClock())

    results: Final = await asyncio.gather(*(reload.reload_if_stale() for _ in range(5)))

    assert results == [True] * 5
    assert spy.calls == 1


@pytest.mark.asyncio
async def test_table_reload_skips_the_db_inside_the_interval_and_reads_again_after_it():
    clock: Final = FakeClock()
    spy: Final = ReloadSpy()
    reload: Final = ThrottledTableReload(reload=spy, min_interval_seconds=2.0, clock=clock)

    assert await reload.reload_if_stale() is True
    clock.advance(1.5)
    assert await reload.reload_if_stale() is True
    assert spy.calls == 1
    clock.advance(0.5)
    assert await reload.reload_if_stale() is True
    assert spy.calls == 2


@pytest.mark.asyncio
async def test_failed_table_reload_answers_false_once_for_every_caller_until_the_interval_passes():
    clock: Final = FakeClock()
    spy: Final = ReloadSpy(error=RuntimeError("db down"))
    reload: Final = ThrottledTableReload(reload=spy, min_interval_seconds=2.0, clock=clock)

    results: Final = await asyncio.gather(*(reload.reload_if_stale() for _ in range(5)))

    assert results == [False] * 5
    clock.advance(1.5)
    assert await reload.reload_if_stale() is False
    assert spy.calls == 1


@pytest.mark.asyncio
async def test_slow_table_reload_frees_callers_at_the_wait_cap_and_cools_down_from_when_it_finished():
    clock: Final = FakeClock()
    spy: Final = ReloadSpy(gate=asyncio.Event())
    reload: Final = ThrottledTableReload(reload=spy, min_interval_seconds=2.0, max_wait_seconds=0.01, clock=clock)

    assert await reload.reload_if_stale() is False
    clock.advance(0.5)
    assert await reload.reload_if_stale() is False
    assert spy.gate is not None
    spy.gate.set()
    await spy.finished.wait()
    assert await reload.reload_if_stale() is True
    clock.advance(1.75)
    assert await reload.reload_if_stale() is True
    assert spy.calls == 1


def _index_prisma_client(find_many: AsyncMock) -> MagicMock:
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_managedvectorstoreindextable.find_many = find_many
    return prisma_client


def _serve_index_table(monkeypatch: pytest.MonkeyPatch, find_many: AsyncMock) -> None:
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", _index_prisma_client(find_many))
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_vector_store_index_lookup_recovers_index_created_on_sibling_replica(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.common_utils.registry_read_through import lookup_vector_store_index
    from tests.unit.proxy.conftest import FakeVectorStoreIndexRow

    find_many: Final = AsyncMock(return_value=[FakeVectorStoreIndexRow("index-made-on-a-sibling")])
    _serve_index_table(monkeypatch, find_many)

    assert await lookup_vector_store_index("index-made-on-a-sibling") == "managed"

    find_many.assert_awaited_once_with()
    assert litellm.vector_store_index_registry is not None
    index: Final = litellm.vector_store_index_registry.get_vector_store_index_by_name("index-made-on-a-sibling")
    assert index is not None
    assert index.litellm_params.vector_store_name == "config-vector-store"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_vector_store_index_lookup_keeps_indexes_already_in_the_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.common_utils.registry_read_through import lookup_vector_store_index
    from litellm.types.vector_stores import LiteLLM_ManagedVectorStoreIndex
    from litellm.vector_stores.vector_store_registry import VectorStoreIndexRegistry
    from tests.unit.proxy.conftest import FakeVectorStoreIndexRow

    monkeypatch.setattr(
        litellm,
        "vector_store_index_registry",
        VectorStoreIndexRegistry(
            vector_store_indexes=[
                LiteLLM_ManagedVectorStoreIndex.model_validate(dict(FakeVectorStoreIndexRow("loaded")))
            ]
        ),
    )
    _serve_index_table(monkeypatch, AsyncMock(return_value=[FakeVectorStoreIndexRow("index-made-later")]))

    assert await lookup_vector_store_index("index-made-later") == "managed"

    assert litellm.vector_store_index_registry.is_vector_store_index("loaded") is True
    assert litellm.vector_store_index_registry.is_vector_store_index("index-made-later") is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_a_burst_of_unknown_index_names_costs_one_db_read_and_never_hides_a_new_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils import registry_read_through
    from litellm.proxy.common_utils.registry_read_through import ThrottledTableReload, lookup_vector_store_index
    from tests.unit.proxy.conftest import FakeVectorStoreIndexRow

    clock: Final = FakeClock()
    monkeypatch.setattr(
        registry_read_through,
        "vector_store_index_table_reload",
        ThrottledTableReload(
            reload=registry_read_through._reload_vector_store_indexes, min_interval_seconds=2.0, clock=clock
        ),
    )
    find_many: Final = AsyncMock(side_effect=[[], [FakeVectorStoreIndexRow("index-made-on-a")]])
    _serve_index_table(monkeypatch, find_many)

    junk_lookups: Final = [await lookup_vector_store_index(f"junk-{n}") for n in range(25)]
    assert junk_lookups == ["unmanaged"] * 25
    assert find_many.await_count == 1
    clock.advance(2.0)

    assert await lookup_vector_store_index("index-made-on-a") == "managed"
    assert find_many.await_count == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_one_invalid_index_row_neither_hides_valid_indexes_nor_makes_every_unknown_name_a_db_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils.registry_read_through import lookup_vector_store_index
    from tests.unit.proxy.conftest import FakeVectorStoreIndexRow

    row_without_vector_store_name: Final = {
        **dict(FakeVectorStoreIndexRow("inserted-by-hand")),
        "litellm_params": {"vector_store_index": "physical-index"},
    }
    _serve_index_table(
        monkeypatch,
        AsyncMock(return_value=[row_without_vector_store_name, FakeVectorStoreIndexRow("index-made-on-a")]),
    )

    assert await lookup_vector_store_index("index-made-on-a") == "managed"
    assert await lookup_vector_store_index("index-nobody-created") == "unmanaged"
    assert await lookup_vector_store_index("inserted-by-hand") == "unmanaged"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_vector_store_index_lookup_answers_unknown_when_the_db_read_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils.registry_read_through import lookup_vector_store_index

    find_many: Final = AsyncMock(side_effect=RuntimeError("db down"))
    _serve_index_table(monkeypatch, find_many)

    assert await lookup_vector_store_index("index-made-on-a") == "unknown"
    assert await lookup_vector_store_index("index-made-on-a") == "unknown"
    assert find_many.await_count == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_vector_store_index_lookup_answers_unmanaged_for_an_index_nobody_created(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.common_utils.registry_read_through import lookup_vector_store_index

    _serve_index_table(monkeypatch, AsyncMock(return_value=[]))

    assert await lookup_vector_store_index("index-nobody-created") == "unmanaged"
    assert litellm.vector_store_index_registry is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_vector_store_index_lookup_answers_a_loaded_index_without_reading_the_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.common_utils.registry_read_through import lookup_vector_store_index
    from litellm.types.vector_stores import LiteLLM_ManagedVectorStoreIndex
    from litellm.vector_stores.vector_store_registry import VectorStoreIndexRegistry
    from tests.unit.proxy.conftest import FakeVectorStoreIndexRow

    monkeypatch.setattr(
        litellm,
        "vector_store_index_registry",
        VectorStoreIndexRegistry(
            vector_store_indexes=[
                LiteLLM_ManagedVectorStoreIndex.model_validate(dict(FakeVectorStoreIndexRow("loaded")))
            ]
        ),
    )
    _serve_index_table(monkeypatch, AsyncMock(side_effect=AssertionError("db read for an index already in memory")))

    assert await lookup_vector_store_index("loaded") == "managed"


def _store_prisma_client(find_many: AsyncMock) -> MagicMock:
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_managedvectorstorestable.find_many = find_many
    return prisma_client


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_vector_store_read_through_recovers_a_store_created_with_no_registry_in_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import get_vector_store_with_read_through
    from tests.unit.proxy.conftest import FakeVectorStoreRow

    find_many: Final = AsyncMock(
        return_value=[FakeVectorStoreRow("store-made-on-a", "azure_ai", {"api_base": "https://svc.search.windows.net"})]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", _store_prisma_client(find_many))
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    store: Final = await get_vector_store_with_read_through("store-made-on-a")

    assert store is not None
    assert store.get("litellm_params") == {"api_base": "https://svc.search.windows.net"}
    assert litellm.vector_store_registry is not None
    assert litellm.vector_store_registry.get_litellm_managed_vector_store_from_registry_by_name("store-made-on-a")


class _StoreTable:
    def __init__(self, rows: "tuple[FakeVectorStoreRow, ...]") -> None:
        self.rows: Final = rows

    async def find_many(
        self, where: dict[str, str], order: dict[str, Literal["asc", "desc"]]
    ) -> "list[FakeVectorStoreRow]":
        matching: Final = [row for row in self.rows if row.vector_store_name == where["vector_store_name"]]
        return sorted(matching, key=lambda row: row.created_at or datetime.min, reverse=order["created_at"] == "desc")


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_vector_store_read_through_picks_the_newest_store_when_two_share_a_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import get_vector_store_with_read_through
    from tests.unit.proxy.conftest import FakeVectorStoreRow

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_managedvectorstorestable = _StoreTable(
        (
            FakeVectorStoreRow("shared-name", "azure_ai", {}, "old-store", datetime(2026, 1, 1)),
            FakeVectorStoreRow("other-name", "azure_ai", {}, "unrelated-store", datetime(2026, 3, 1)),
            FakeVectorStoreRow("shared-name", "azure_ai", {}, "new-store", datetime(2026, 2, 1)),
        )
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    store: Final = await get_vector_store_with_read_through("shared-name")

    assert store is not None
    assert store.get("vector_store_id") == "new-store"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_vector_store_read_through_keeps_stores_already_in_the_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import get_vector_store_with_read_through
    from litellm.vector_stores.vector_store_registry import VectorStoreRegistry
    from tests.unit.proxy.conftest import FakeVectorStoreRow

    monkeypatch.setattr(
        litellm,
        "vector_store_registry",
        VectorStoreRegistry(
            vector_stores=[
                {"vector_store_id": "config-id", "custom_llm_provider": "azure_ai", "vector_store_name": "config-store"}
            ]
        ),
    )
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        _store_prisma_client(AsyncMock(return_value=[FakeVectorStoreRow("store-made-later", "azure_ai", {})])),
    )
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    assert await get_vector_store_with_read_through("store-made-later") is not None
    assert await get_vector_store_with_read_through("config-store") is not None


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_vector_store_read_through_loads_a_store_renamed_on_another_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import get_vector_store_with_read_through
    from litellm.vector_stores.vector_store_registry import VectorStoreRegistry
    from tests.unit.proxy.conftest import FakeVectorStoreRow

    monkeypatch.setattr(
        litellm,
        "vector_store_registry",
        VectorStoreRegistry(
            vector_stores=[
                {"vector_store_id": "store-1", "custom_llm_provider": "azure_ai", "vector_store_name": "old"}
            ]
        ),
    )
    find_many: Final = AsyncMock(return_value=[FakeVectorStoreRow("new", "azure_ai", {}, "store-1")])
    monkeypatch.setattr(proxy_server, "prisma_client", _store_prisma_client(find_many))
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    first: Final = await get_vector_store_with_read_through("new")
    second: Final = await get_vector_store_with_read_through("new")

    assert first is not None and first.get("vector_store_id") == "store-1"
    assert second == first
    assert find_many.await_count == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_vector_store_read_through_picks_the_newest_store_when_a_loaded_store_is_renamed_onto_a_shared_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import get_vector_store_with_read_through
    from litellm.vector_stores.vector_store_registry import VectorStoreRegistry
    from tests.unit.proxy.conftest import FakeVectorStoreRow

    monkeypatch.setattr(
        litellm,
        "vector_store_registry",
        VectorStoreRegistry(
            vector_stores=[{"vector_store_id": "older", "custom_llm_provider": "azure_ai", "vector_store_name": "old"}]
        ),
    )
    find_many: Final = AsyncMock(
        return_value=[
            FakeVectorStoreRow("shared", "azure_ai", {}, "newer"),
            FakeVectorStoreRow("shared", "azure_ai", {}, "older"),
        ]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", _store_prisma_client(find_many))
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    store: Final = await get_vector_store_with_read_through("shared")

    assert store is not None and store.get("vector_store_id") == "newer"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_vector_store_read_through_caches_the_miss_when_a_config_store_holds_the_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import get_vector_store_with_read_through
    from litellm.vector_stores.vector_store_registry import VectorStoreRegistry
    from tests.unit.proxy.conftest import FakeVectorStoreRow

    monkeypatch.setattr(
        litellm,
        "vector_store_registry",
        VectorStoreRegistry(
            vector_stores=[
                {
                    "vector_store_id": "store-1",
                    "custom_llm_provider": "azure_ai",
                    "vector_store_name": "from-config",
                    "is_config": True,
                }
            ]
        ),
    )
    find_many: Final = AsyncMock(return_value=[FakeVectorStoreRow("from-db", "azure_ai", {}, "store-1")])
    monkeypatch.setattr(proxy_server, "prisma_client", _store_prisma_client(find_many))
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    assert await get_vector_store_with_read_through("from-db") is None
    assert await get_vector_store_with_read_through("from-db") is None
    assert find_many.await_count == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_vector_store_read_through_answers_none_for_a_store_nobody_created(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import get_vector_store_with_read_through

    monkeypatch.setattr(proxy_server, "prisma_client", _store_prisma_client(AsyncMock(return_value=[])))
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    assert await get_vector_store_with_read_through("store-nobody-created") is None
    assert litellm.vector_store_registry is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
async def test_vector_store_read_throughs_read_the_writer_while_the_replica_lags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import (
        get_vector_store_with_read_through,
        lookup_vector_store_index,
    )
    from litellm.proxy.db.prisma_client import PrismaWrapper
    from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
    from tests.unit.proxy.conftest import FakeVectorStoreIndexRow, FakeVectorStoreRow

    lagging_replica: Final = SimpleNamespace(
        litellm_managedvectorstoreindextable=SimpleNamespace(find_many=AsyncMock(return_value=[]), create=AsyncMock()),
        litellm_managedvectorstorestable=SimpleNamespace(find_many=AsyncMock(return_value=[]), create=AsyncMock()),
    )
    writer: Final = SimpleNamespace(
        litellm_managedvectorstoreindextable=SimpleNamespace(
            find_many=AsyncMock(return_value=[FakeVectorStoreIndexRow("index-made-on-a", "store-made-on-a")]),
            create=AsyncMock(),
        ),
        litellm_managedvectorstorestable=SimpleNamespace(
            find_many=AsyncMock(return_value=[FakeVectorStoreRow("store-made-on-a", "azure_ai", {})]),
            create=AsyncMock(),
        ),
    )
    prisma_client: Final = MagicMock()
    prisma_client.db = RoutingPrismaWrapper(
        writer=PrismaWrapper(original_prisma=writer, iam_token_db_auth=False),
        reader=PrismaWrapper(original_prisma=lagging_replica, iam_token_db_auth=False),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)

    assert await lookup_vector_store_index("index-made-on-a") == "managed"
    assert await get_vector_store_with_read_through("store-made-on-a") is not None
    lagging_replica.litellm_managedvectorstoreindextable.find_many.assert_not_awaited()
    lagging_replica.litellm_managedvectorstorestable.find_many.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
@pytest.mark.parametrize(
    "store_model_in_db, general_settings",
    [(True, {"supported_db_objects": ["models"]}), (False, {})],
)
async def test_vector_store_index_lookup_respects_db_loading_settings(
    monkeypatch: pytest.MonkeyPatch, store_model_in_db: bool, general_settings: dict[str, object]
):
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import lookup_vector_store_index

    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        _index_prisma_client(
            AsyncMock(side_effect=AssertionError("db hit for an object type this replica does not load"))
        ),
    )
    monkeypatch.setattr(proxy_server, "store_model_in_db", store_model_in_db)
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)

    assert await lookup_vector_store_index("gated-out-index") == "unmanaged"


@pytest.mark.asyncio
@pytest.mark.usefixtures("stored_params_salt")
async def test_resync_model_deployments_by_ids_reads_the_writer_not_a_lagging_replica(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    from litellm.proxy.common_utils.registry_read_through import resync_model_deployments_by_ids
    from litellm.proxy.db.prisma_client import PrismaWrapper
    from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

    writer: Final = MagicMock(name="writer_prisma")
    writer.litellm_proxymodeltable = _ProxyModelTable((_backup_row("backup-id"),))
    replica_table: Final = _ProxyModelTable(())
    replica: Final = MagicMock(name="lagging_replica_prisma")
    replica.litellm_proxymodeltable = replica_table
    router: Final = _router_serving("primary-id")
    _serve_db_models(
        monkeypatch,
        RoutingPrismaWrapper(
            writer=PrismaWrapper(original_prisma=writer, iam_token_db_auth=False),
            reader=PrismaWrapper(original_prisma=replica, iam_token_db_auth=False),
        ),
        router,
    )

    await resync_model_deployments_by_ids(("backup-id",))

    assert router.registry().has_deployment("backup-id")
    assert replica_table.reads == 0


@pytest.mark.asyncio
async def test_unknown_model_name_read_through_reads_the_replica_without_waiting_for_a_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import _resync_model_deployments
    from litellm.proxy.db.prisma_client import PrismaWrapper
    from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

    writer: Final = MagicMock(name="writer_prisma")
    writer.litellm_proxymodeltable = SimpleNamespace(find_many=AsyncMock(return_value=[]), create=AsyncMock())
    replica: Final = MagicMock(name="replica_prisma")
    replica.litellm_proxymodeltable = SimpleNamespace(find_many=AsyncMock(return_value=[]), create=AsyncMock())
    prisma_client: Final = MagicMock()
    prisma_client.db = RoutingPrismaWrapper(
        writer=PrismaWrapper(original_prisma=writer, iam_token_db_auth=False),
        reader=PrismaWrapper(original_prisma=replica, iam_token_db_auth=False),
    )
    reload_in_progress: Final = asyncio.Lock()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(proxy_server, "DB_RECONCILE_LOCK", reload_in_progress)

    async with reload_in_progress:
        found: Final = await asyncio.wait_for(_resync_model_deployments("no-such-model"), timeout=2)

    assert found is False
    writer.litellm_proxymodeltable.find_many.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("stored_params_salt")
async def test_resync_model_deployments_by_ids_installs_the_row_a_concurrent_reload_left_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import resync_model_deployments_by_ids

    table: Final = _ProxyModelTable((_backup_row("m-1", model="openai/gpt-before-update"),))
    router: Final = _router_serving("primary-id")
    _serve_db_models(monkeypatch, _Db(table), router)
    reload_in_progress: Final = asyncio.Lock()
    monkeypatch.setattr(proxy_server, "DB_RECONCILE_LOCK", reload_in_progress)

    async with reload_in_progress:
        targeted_load: Final = asyncio.create_task(resync_model_deployments_by_ids(("m-1",)))
        for _ in range(5):
            await asyncio.sleep(0)
        assert not router.registry().has_deployment("m-1")
        table.rows = (_backup_row("m-1", model="openai/gpt-after-update"),)
    await targeted_load

    installed: Final = router.registry().deployment("m-1")
    assert installed is not None
    assert installed.litellm_params.model == "openai/gpt-after-update"


@pytest.mark.asyncio
@pytest.mark.usefixtures("stored_params_salt")
@pytest.mark.parametrize(
    ("stored_credential_name", "credentials_on_this_worker", "api_key_this_worker_uses"),
    [
        ("shared-openai", (), "sk-from-db"),
        ("shared-openai", ("another-openai",), "sk-from-db"),
        ("shared-openai", ("shared-openai",), "sk-on-this-worker"),
        (None, (), None),
    ],
)
async def test_resync_model_deployments_by_ids_reloads_credentials_only_for_one_this_worker_lacks(
    monkeypatch: pytest.MonkeyPatch,
    stored_credential_name: str | None,
    credentials_on_this_worker: tuple[str, ...],
    api_key_this_worker_uses: str | None,
) -> None:
    import litellm
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
    from litellm.proxy.common_utils.registry_read_through import resync_model_deployments_by_ids
    from litellm.types.utils import CredentialItem

    model_params: Final = {"model": "openai/gpt-backup"}
    row: Final = _stored_model_row(
        "backup-id",
        model_params
        if stored_credential_name is None
        else model_params | {"litellm_credential_name": stored_credential_name},
    )
    stored_credential: Final = CredentialItem(
        credential_name="shared-openai",
        credential_values={"api_key": encrypt_value_helper("sk-from-db")},
        credential_info={},
    )
    router: Final = _router_serving("primary-id")
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(credential_name=name, credential_values={"api_key": "sk-on-this-worker"}, credential_info={})
            for name in credentials_on_this_worker
        ],
    )
    _serve_db_models(monkeypatch, _Db(_ProxyModelTable((row,)), _CredentialsTable((stored_credential,))), router)

    await resync_model_deployments_by_ids(("backup-id",))

    credential: Final = CredentialAccessor.find_credential("shared-openai")
    assert (credential.credential_values.get("api_key") if credential else None) == api_key_this_worker_uses
    assert router.registry().has_deployment("backup-id")


@pytest.mark.asyncio
@pytest.mark.usefixtures("stored_params_salt")
async def test_resync_model_deployments_by_ids_installs_the_ordinary_rows_queued_with_an_auto_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils.registry_read_through import resync_model_deployments_by_ids

    table: Final = _ProxyModelTable(
        (
            _stored_model_row("auto-router-id", {"model": "auto_router/complexity-router"}),
            _backup_row("backup-id"),
        )
    )
    db: Final = _Db(table)
    router: Final = _router_serving("primary-id")
    _serve_db_models(monkeypatch, db, router)

    await resync_model_deployments_by_ids(("auto-router-id", "backup-id"))

    assert _served_ids(router.registry().deployments()) == {"primary-id", "backup-id"}
    assert _served_ids(proxy_server.llm_model_list) == {"primary-id", "backup-id"}
    assert table.reads == 1
    assert db.other_tables_read == []
    assert not proxy_server.DB_RECONCILE_LOCK.locked()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("litellm_params", "read_before_the_load"),
    [
        (
            {"model": "openai/gpt-4o", "litellm_credential_name": "named-cred"},
            ("os.environ/READ_THROUGH_TEST_NAMED",),
        ),
        ({"model": "openai/gpt-4o", "api_key": "sk-its-own"}, ()),
    ],
    ids=["model-naming-a-credential", "model-with-its-own-key"],
)
async def test_a_model_read_through_reads_the_references_of_only_the_credentials_its_models_name(
    litellm_params: dict[str, str], read_before_the_load: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import litellm
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import credential_hydration
    from litellm.proxy.common_utils.registry_read_through import model_registry_read_through
    from litellm.types.secret_managers.main import KeyManagementSettings
    from litellm.types.utils import CredentialItem

    read: Final[list[str]] = []
    loads_found_read: Final[list[tuple[str, ...]]] = []

    def get_secret(reference: str) -> str:
        read.append(reference)
        return f"secret of {reference}"

    async def load_credentials(prisma_client: object) -> None:
        loads_found_read.append(tuple(read))

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_proxymodeltable.find_many = AsyncMock(
        return_value=[SimpleNamespace(litellm_params=litellm_params)]
    )
    prisma_client.db.litellm_credentialstable.find_many = AsyncMock(
        return_value=[
            CredentialItem(
                credential_name=name, credential_values={"api_key": f"os.environ/{secret}"}, credential_info={}
            )
            for name, secret in (("named-cred", "READ_THROUGH_TEST_NAMED"), ("other-cred", "READ_THROUGH_TEST_OTHER"))
        ]
    )
    router: Final = MagicMock()
    router.registry.return_value.deployments.return_value = []
    monkeypatch.setattr(credential_hydration, "get_secret", get_secret)
    monkeypatch.setattr(litellm, "credential_list", [])
    monkeypatch.setattr(litellm, "secret_manager_client", MagicMock())
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings())
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", None)
    monkeypatch.setattr(proxy_server.proxy_config, "get_credentials", load_credentials)
    monkeypatch.setattr(proxy_server.proxy_config, "_add_deployment", lambda db_models: 0)
    _fresh_model_read_through(monkeypatch)

    assert await model_registry_read_through.attempt("read-through-model") is True
    assert loads_found_read == [read_before_the_load]


@pytest.mark.asyncio
async def test_a_redis_model_update_reads_ahead_only_the_named_credentials_this_worker_has_not_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import litellm
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import credential_hydration
    from litellm.proxy.common_utils.registry_read_through import resync_model_deployments_by_ids
    from litellm.types.secret_managers.main import KeyManagementSettings
    from litellm.types.utils import CredentialItem

    read: Final[list[str]] = []
    loads_found_read: Final[list[tuple[str, ...]]] = []

    def get_secret(reference: str) -> str:
        read.append(reference)
        return f"secret of {reference}"

    async def load_credentials(prisma_client: object) -> None:
        loads_found_read.append(tuple(sorted(read)))

    def credential(name: str, secret: str) -> CredentialItem:
        return CredentialItem(
            credential_name=name, credential_values={"api_key": f"os.environ/{secret}"}, credential_info={}
        )

    monkeypatch.setattr(credential_hydration, "get_secret", get_secret)
    monkeypatch.setattr(litellm, "secret_manager_client", MagicMock())
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings())
    monkeypatch.setattr(litellm, "credential_list", [])
    loaded: Final = credential_hydration.resolved_credentials((credential("loaded-cred", "REDIS_UPDATE_TEST_OLD"),))
    monkeypatch.setattr(litellm, "credential_list", list(loaded))
    read.clear()
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_proxymodeltable.find_many = AsyncMock(
        return_value=[
            SimpleNamespace(litellm_params={"model": "openai/gpt-4o", "litellm_credential_name": name})
            for name in ("loaded-cred", "unloaded-cred")
        ]
    )
    prisma_client.db.litellm_credentialstable.find_many = AsyncMock(
        return_value=[
            credential("loaded-cred", "REDIS_UPDATE_TEST_EDITED_ELSEWHERE"),
            credential("unloaded-cred", "REDIS_UPDATE_TEST_UNLOADED"),
        ]
    )
    router: Final = MagicMock()
    router.registry.return_value.deployments.return_value = []
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", None)
    monkeypatch.setattr(proxy_server.proxy_config, "get_credentials", load_credentials)
    monkeypatch.setattr(proxy_server.proxy_config, "_add_deployment", lambda db_models: 0)

    await resync_model_deployments_by_ids(("m-loaded", "m-unloaded"))

    assert loads_found_read == [("os.environ/REDIS_UPDATE_TEST_UNLOADED",)]


def _fresh_model_read_through(monkeypatch: pytest.MonkeyPatch) -> None:
    import weakref

    import litellm.proxy.proxy_server as proxy_server
    from litellm.caching.in_memory_cache import InMemoryCache
    from litellm.proxy.common_utils.registry_read_through import model_registry_read_through

    monkeypatch.setattr(proxy_server, "DB_RECONCILE_LOCK", asyncio.Lock())
    monkeypatch.setattr(model_registry_read_through, "_lock", asyncio.Lock())
    monkeypatch.setattr(model_registry_read_through, "_model_locks", weakref.WeakValueDictionary())
    monkeypatch.setattr(model_registry_read_through, "_units_held_for_reads", {})
    monkeypatch.setattr(model_registry_read_through, "_load_end", None)
    monkeypatch.setattr(model_registry_read_through, "_load_ends_by_model", {})
    monkeypatch.setattr(model_registry_read_through, "_recent_misses", InMemoryCache(max_size_in_memory=1000))
    monkeypatch.setattr(model_registry_read_through, "_is_loaded", nothing_loaded)
    monkeypatch.setattr(model_registry_read_through, "_window_started_at", float("-inf"))


def _model_read_through_rig(
    monkeypatch: pytest.MonkeyPatch,
    rows_by_model: "Mapping[str, Sequence[Mapping[str, str]]]",
    get_secret: object,
    credentials: "Mapping[str, str] | None" = None,
) -> "tuple[dict[str, int], list[str]]":
    from types import SimpleNamespace

    import litellm
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import credential_hydration
    from litellm.types.secret_managers.main import KeyManagementSettings
    from litellm.types.utils import CredentialItem

    lookups: Final = {"running": 0, "most_at_once": 0}
    loads: Final[list[str]] = []

    async def find_models(where: Mapping[str, str]) -> list[SimpleNamespace]:
        lookups["running"] += 1
        lookups["most_at_once"] = max(lookups["most_at_once"], lookups["running"])
        await asyncio.sleep(0.01)
        lookups["running"] -= 1
        return [SimpleNamespace(litellm_params=params) for params in rows_by_model.get(where.get("model_name", ""), ())]

    async def load_credentials(prisma_client: object) -> None:
        loads.append("credentials")

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_proxymodeltable.find_many = find_models
    prisma_client.db.litellm_credentialstable.find_many = AsyncMock(
        return_value=[
            CredentialItem(credential_name=name, credential_values={"api_key": reference}, credential_info={})
            for name, reference in (credentials or {"slow-cred": "os.environ/READ_THROUGH_TEST_SLOW"}).items()
        ]
    )
    router: Final = MagicMock()
    router.registry.return_value.deployments.return_value = []
    _fresh_model_read_through(monkeypatch)
    monkeypatch.setattr(credential_hydration, "get_secret", get_secret)
    monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_READ_SECONDS", 60)
    monkeypatch.setattr(litellm, "credential_list", [])
    monkeypatch.setattr(litellm, "secret_manager_client", MagicMock())
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings())
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", None)
    monkeypatch.setattr(proxy_server.proxy_config, "get_credentials", load_credentials)
    monkeypatch.setattr(proxy_server.proxy_config, "_add_deployment", lambda db_models: 0)
    return lookups, loads


@pytest.mark.asyncio
async def test_model_read_throughs_look_up_one_at_a_time_and_none_waits_on_another_models_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from litellm.proxy.common_utils import registry_read_through

    reading: Final = threading.Event()
    answer: Final = threading.Event()

    def get_secret(reference: str) -> str:
        reading.set()
        _ = answer.wait(timeout=30)
        return "the slow secret"

    own_keys: Final = tuple(f"no-credential-model-{n}" for n in range(4))
    lookups, _ = _model_read_through_rig(
        monkeypatch,
        {
            "waits-on-a-secret": ({"model": "openai/gpt-4o", "litellm_credential_name": "slow-cred"},),
            **{name: ({"model": "openai/gpt-4o"},) for name in own_keys},
        },
        get_secret,
    )
    read_through: Final = registry_read_through.model_registry_read_through
    waiting: Final = asyncio.ensure_future(read_through.attempt("waits-on-a-secret"))
    try:
        assert await asyncio.to_thread(reading.wait, 10)
        others: Final = await asyncio.wait_for(
            asyncio.gather(*(read_through.attempt(name) for name in own_keys)), timeout=10
        )
        still_waiting: Final = not waiting.done()
    finally:
        answer.set()

    assert (await waiting, others, still_waiting, lookups["most_at_once"]) == (True, [True] * 4, True, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("litellm_params", "handed_to_the_reload"),
    [
        ({"model": "openai/gpt-4o"}, ()),
        ({"model": "openai/gpt-4o", "litellm_credential_name": "fast-cred"}, ("os.environ/READ_THROUGH_TEST_FAST",)),
    ],
    ids=["model-with-its-own-key", "model-naming-a-credential"],
)
async def test_a_model_read_through_that_reloads_every_model_waits_on_no_other_credential(
    litellm_params: dict[str, str], handed_to_the_reload: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import credential_hydration, registry_read_through

    answer: Final = threading.Event()

    def get_secret(reference: str) -> str:
        if reference == "os.environ/READ_THROUGH_TEST_SLOW":
            _ = answer.wait(timeout=30)
        return f"secret of {reference}"

    _model_read_through_rig(
        monkeypatch,
        {"first-model": (litellm_params,)},
        get_secret,
        {"slow-cred": "os.environ/READ_THROUGH_TEST_SLOW", "fast-cred": "os.environ/READ_THROUGH_TEST_FAST"},
    )
    monkeypatch.setattr(proxy_server, "llm_router", None)
    handed: Final[list[tuple[str, ...]]] = []

    async def reload_every_model() -> None:
        assert proxy_server.prisma_client is not None
        handed.append(
            tuple(sorted(await credential_hydration.read_new_stored_references(proxy_server.prisma_client) or {}))
        )

    monkeypatch.setattr(registry_read_through, "_reload_every_model", reload_every_model)
    monkeypatch.setattr(registry_read_through, "_model_is_loaded", lambda name: bool(handed))
    try:
        found: Final = await asyncio.wait_for(
            registry_read_through.model_registry_read_through.attempt("first-model"), timeout=10
        )
    finally:
        answer.set()

    assert (found, handed) == (True, [handed_to_the_reload])


@pytest.mark.asyncio
async def test_a_model_deleted_while_its_read_through_waits_for_a_secret_is_not_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from litellm.proxy.common_utils import registry_read_through

    reading: Final = threading.Event()
    answer: Final = threading.Event()

    def get_secret(reference: str) -> str:
        reading.set()
        _ = answer.wait(timeout=30)
        return "the slow secret"

    rows_by_model: Final[dict[str, tuple[dict[str, str], ...]]] = {
        "deleted-while-waiting": ({"model": "openai/gpt-4o", "litellm_credential_name": "slow-cred"},)
    }
    _model_read_through_rig(monkeypatch, rows_by_model, get_secret)
    read_through: Final = registry_read_through.model_registry_read_through
    waiting: Final = asyncio.ensure_future(read_through.attempt("deleted-while-waiting"))
    try:
        assert await asyncio.to_thread(reading.wait, 10)
        del rows_by_model["deleted-while-waiting"]
    finally:
        answer.set()

    assert (await asyncio.wait_for(waiting, timeout=10), await read_through.attempt("deleted-while-waiting")) == (
        False,
        False,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("stored_params_salt")
@pytest.mark.parametrize(
    ("installed_meanwhile_with", "key_served_after_the_wait"),
    [
        ("os.environ/READ_THROUGH_TEST_SLOW", "the secret"),
        ("the secret another load read", "the secret another load read"),
    ],
    ids=["credential-still-holding-the-reference", "credential-already-resolved"],
)
async def test_a_model_another_load_installed_during_its_read_through_wait_takes_the_secret_read(
    installed_meanwhile_with: str, key_served_after_the_wait: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import litellm
    import litellm.proxy.proxy_server as proxy_server
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
    from litellm.proxy.common_utils import registry_read_through
    from litellm.types.utils import CredentialItem

    reading: Final = threading.Event()
    answer: Final = threading.Event()

    def get_secret(reference: str) -> str:
        reading.set()
        _ = answer.wait(timeout=30)
        return "the secret"

    _model_read_through_rig(
        monkeypatch,
        {"installed-meanwhile": ({"model": "openai/gpt-4o", "litellm_credential_name": "slow-cred"},)},
        get_secret,
    )
    monkeypatch.delattr(proxy_server.proxy_config, "get_credentials")
    proxy_server.prisma_client.get_generic_data = AsyncMock(return_value=None)
    read_through: Final = registry_read_through.model_registry_read_through
    installed: Final[set[str]] = set()
    monkeypatch.setattr(read_through, "_is_loaded", lambda name: name in installed)
    waiting: Final = asyncio.ensure_future(read_through.attempt("installed-meanwhile"))
    try:
        assert await asyncio.to_thread(reading.wait, 10)
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name="slow-cred",
                    credential_values={"api_key": installed_meanwhile_with},
                    credential_info={},
                )
            ],
        )
        installed.add("installed-meanwhile")
    finally:
        answer.set()

    found: Final = await asyncio.wait_for(waiting, timeout=10)
    served: Final = CredentialAccessor.get_credential_values("slow-cred")

    assert (found, served.get("api_key"), read_through._window_resyncs) == (True, key_served_after_the_wait, 0)


@pytest.mark.asyncio
async def test_credential_model_read_throughs_that_need_every_model_reloaded_reload_once_on_one_unit_of_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import registry_read_through

    names: Final = tuple(
        f"credential-model-{n}" for n in range(registry_read_through.READ_THROUGH_MAX_RESYNCS_PER_WINDOW + 10)
    )
    _model_read_through_rig(
        monkeypatch,
        {name: ({"model": "openai/gpt-4o", "litellm_credential_name": "slow-cred"},) for name in names},
        lambda reference: "the secret",
    )
    monkeypatch.setattr(proxy_server, "llm_router", None)
    loaded: Final[set[str]] = set()
    reloads: Final[list[str]] = []

    async def reload_every_model() -> None:
        reloads.append("every model")
        loaded.update(names)

    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(registry_read_through, "_reload_every_model", reload_every_model)
    monkeypatch.setattr(registry_read_through, "_model_is_loaded", lambda name: name in loaded)
    monkeypatch.setattr(read_through, "_is_loaded", lambda name: name in loaded)

    found: Final = await asyncio.wait_for(asyncio.gather(*(read_through.attempt(name) for name in names)), timeout=10)

    assert (found, reloads, read_through._window_resyncs) == ([True] * len(names), ["every model"], 1)


@pytest.mark.asyncio
async def test_model_read_throughs_that_install_their_model_spend_the_resync_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils import registry_read_through

    _model_read_through_rig(
        monkeypatch,
        {
            "first-own-key-model": ({"model": "openai/gpt-4o"},),
            "second-own-key-model": ({"model": "openai/gpt-4o"},),
            "credential-model": ({"model": "openai/gpt-4o", "litellm_credential_name": "slow-cred"},),
        },
        lambda reference: "the secret",
    )
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)

    found: Final = [
        await read_through.attempt(name) for name in ("first-own-key-model", "second-own-key-model", "credential-model")
    ]

    assert found == [True, False, False]


@pytest.mark.asyncio
async def test_a_read_through_for_an_unknown_model_answers_while_a_load_runs_and_looks_it_up_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import registry_read_through

    _model_read_through_rig(monkeypatch, {}, lambda reference: "the secret")
    model_table: Final = proxy_server.prisma_client.db.litellm_proxymodeltable
    find_models: Final = model_table.find_many
    looked_up_by: Final[list[tuple[str, ...]]] = []

    async def counted_find_models(where: "Mapping[str, str]") -> object:
        looked_up_by.append(tuple(where))
        return await find_models(where=where)

    model_table.find_many = counted_find_models
    read_through: Final = registry_read_through.model_registry_read_through
    async with proxy_server.DB_RECONCILE_LOCK:
        found: Final = await asyncio.wait_for(read_through.attempt("no-such-model"), timeout=10)

    assert (found, looked_up_by) == (False, [("model_name",), ("model_id",)])


@pytest.mark.asyncio
async def test_a_model_on_a_credential_with_plain_values_spends_the_resync_budget_on_arrival(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils import registry_read_through

    _model_read_through_rig(
        monkeypatch,
        {"plain-credential-model": ({"model": "openai/gpt-4o", "litellm_credential_name": "plain-cred"},)},
        lambda reference: "the secret",
        credentials={"plain-cred": "sk-a-plain-value"},
    )
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)

    found: Final = await asyncio.wait_for(
        asyncio.gather(read_through.attempt("plain-credential-model"), read_through.attempt("no-such-model")),
        timeout=10,
    )

    assert found == [True, False]


class _LockSignallingAWaiter(asyncio.Lock):
    def __init__(self, waiters: int = 1) -> None:
        super().__init__()
        self.waiters_left_to_signal = waiters
        self.waited_on = asyncio.Event()

    async def acquire(self) -> Literal[True]:
        if self.locked():
            self.waiters_left_to_signal -= 1
            if self.waiters_left_to_signal <= 0:
                self.waited_on.set()
        return await super().acquire()


@pytest.mark.asyncio
async def test_credential_model_read_throughs_during_a_load_that_installs_them_give_back_their_units(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import registry_read_through

    names: Final = tuple(f"credential-model-{n}" for n in range(3))
    _model_read_through_rig(
        monkeypatch,
        {name: ({"model": "openai/gpt-4o", "litellm_credential_name": "slow-cred"},) for name in names},
        lambda reference: "the secret",
    )
    load_lock: Final = _LockSignallingAWaiter(waiters=len(names) + 1)
    monkeypatch.setattr(proxy_server, "DB_RECONCILE_LOCK", load_lock)
    read_through: Final = registry_read_through.model_registry_read_through
    loaded: Final[set[str]] = set()
    monkeypatch.setattr(read_through, "_is_loaded", lambda name: name in loaded)
    async with load_lock:
        attempts: Final = tuple(asyncio.ensure_future(read_through.attempt(name)) for name in names)
        await asyncio.wait_for(load_lock.waited_on.wait(), timeout=10)
        held_during_the_load: Final = read_through._window_resyncs
        loaded.update(names)
    found: Final = await asyncio.wait_for(asyncio.gather(*attempts), timeout=10)

    assert (held_during_the_load, found, read_through._window_resyncs) == (3, [True] * 3, 0)


@pytest.mark.asyncio
async def test_a_credential_model_keeps_the_resync_budget_it_found_on_arrival_while_it_waits_for_a_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import registry_read_through

    reading: Final = threading.Event()
    answer: Final = threading.Event()

    def get_secret(reference: str) -> str:
        reading.set()
        _ = answer.wait(timeout=30)
        return "the secret"

    _model_read_through_rig(
        monkeypatch,
        {"credential-model": ({"model": "openai/gpt-4o", "litellm_credential_name": "slow-cred"},)},
        get_secret,
    )
    model_table: Final = proxy_server.prisma_client.db.litellm_proxymodeltable
    find_models: Final = model_table.find_many
    looked_up: Final[list[str]] = []

    async def counted_find_models(where: "Mapping[str, str]") -> object:
        looked_up.extend(where.values())
        return await find_models(where=where)

    model_table.find_many = counted_find_models
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 3)
    unknown_names: Final = ("no-such-model-0", "no-such-model-1", "no-such-model-2")
    waiting: Final = asyncio.ensure_future(read_through.attempt("credential-model"))
    try:
        assert await asyncio.to_thread(reading.wait, 10)
        found_with_budget_left: Final = await asyncio.wait_for(
            asyncio.gather(*(read_through.attempt(name) for name in unknown_names[:-1])), timeout=10
        )
        found_once_spent: Final = asyncio.ensure_future(read_through.attempt(unknown_names[-1]))
    finally:
        answer.set()

    found: Final = await asyncio.wait_for(asyncio.gather(waiting, found_once_spent), timeout=10)

    assert (
        found_with_budget_left,
        found,
        unknown_names[-1] in looked_up,
        read_through._units_held_for_reads,
        read_through._window_resyncs,
    ) == ([False, False], [True, False], False, {}, 3)


@pytest.mark.asyncio
async def test_a_credential_model_that_finds_the_budget_held_by_a_model_that_took_it_during_a_load_waits_for_the_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import registry_read_through

    names: Final = ("credential-model-0", "credential-model-1")
    _model_read_through_rig(
        monkeypatch,
        {name: ({"model": "openai/gpt-4o", "litellm_credential_name": "slow-cred"},) for name in names},
        lambda reference: "the secret",
    )
    load_lock: Final = _LockSignallingAWaiter()
    monkeypatch.setattr(proxy_server, "DB_RECONCILE_LOCK", load_lock)
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)
    loaded: Final[set[str]] = set()
    monkeypatch.setattr(read_through, "_is_loaded", lambda name: name in loaded)
    async with load_lock:
        attempts: Final = tuple(asyncio.ensure_future(read_through.attempt(name)) for name in names)
        await asyncio.wait_for(load_lock.waited_on.wait(), timeout=10)
        loaded.update(names)
    found: Final = await asyncio.wait_for(asyncio.gather(*attempts), timeout=10)

    assert found == [True, True]


def _without_a_router(monkeypatch: pytest.MonkeyPatch, names: Iterable[str]) -> list[str]:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import registry_read_through

    every_model: Final = frozenset(names)
    loaded: Final[set[str]] = set()
    reloads: Final[list[str]] = []

    async def reload_every_model() -> None:
        reloads.append("every model")
        loaded.update(every_model)

    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(registry_read_through, "_reload_every_model", reload_every_model)
    monkeypatch.setattr(registry_read_through, "_model_is_loaded", lambda name: name in loaded)
    monkeypatch.setattr(registry_read_through.model_registry_read_through, "_is_loaded", lambda name: name in loaded)
    return reloads


def _blocked_secret_read() -> tuple[Callable[[str], str], threading.Event, threading.Event]:
    reading: Final = threading.Event()
    answer: Final = threading.Event()

    def get_secret(reference: str) -> str:
        reading.set()
        _ = answer.wait(timeout=30)
        return "the secret"

    return get_secret, reading, answer


_CREDENTIAL_AND_OWN_KEY_MODELS: Final = MappingProxyType(
    {
        "credential-model": ({"model": "openai/gpt-4o", "litellm_credential_name": "slow-cred"},),
        "own-key-model": ({"model": "openai/gpt-4o"},),
    }
)


@pytest.mark.asyncio
async def test_a_model_that_finds_the_budget_held_by_a_waiting_model_another_load_installed_takes_its_unit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils import registry_read_through

    get_secret, reading, answer = _blocked_secret_read()
    _model_read_through_rig(monkeypatch, _CREDENTIAL_AND_OWN_KEY_MODELS, get_secret)
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)
    loaded: Final[set[str]] = set()
    monkeypatch.setattr(read_through, "_is_loaded", lambda name: name in loaded)
    waiting: Final = asyncio.ensure_future(read_through.attempt("credential-model"))
    try:
        assert await asyncio.to_thread(reading.wait, 10)
        loaded.add("credential-model")
        own_key_found: Final = await asyncio.wait_for(read_through.attempt("own-key-model"), timeout=5)
        spent_while_waiting: Final = read_through._window_resyncs
    finally:
        answer.set()
    found: Final = await asyncio.wait_for(waiting, timeout=10)

    assert (
        own_key_found,
        spent_while_waiting,
        found,
        read_through._window_resyncs,
        read_through._units_held_for_reads,
    ) == (
        True,
        1,
        True,
        1,
        {},
    )


@pytest.mark.asyncio
async def test_with_a_router_a_model_that_finds_the_budget_held_by_a_model_waiting_for_a_secret_is_refused_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils import registry_read_through

    get_secret, reading, answer = _blocked_secret_read()
    _model_read_through_rig(monkeypatch, _CREDENTIAL_AND_OWN_KEY_MODELS, get_secret)
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)
    waiting: Final = asyncio.ensure_future(read_through.attempt("credential-model"))
    try:
        assert await asyncio.to_thread(reading.wait, 10)
        own_key_found: Final = await asyncio.wait_for(read_through.attempt("own-key-model"), timeout=1)
        still_waiting: Final = not waiting.done()
    finally:
        answer.set()
    found: Final = await asyncio.wait_for(waiting, timeout=10)

    assert (own_key_found, still_waiting, found) == (False, True, True)


@pytest.mark.asyncio
async def test_with_a_router_a_model_that_finds_the_budget_spent_during_a_load_is_refused_at_once_when_no_unit_was_taken_during_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import registry_read_through

    get_secret, reading, answer = _blocked_secret_read()
    _model_read_through_rig(monkeypatch, _CREDENTIAL_AND_OWN_KEY_MODELS, get_secret)
    load_lock: Final = _LockSignallingAWaiter()
    monkeypatch.setattr(proxy_server, "DB_RECONCILE_LOCK", load_lock)
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)
    waiting: Final = asyncio.ensure_future(read_through.attempt("credential-model"))
    try:
        assert await asyncio.to_thread(reading.wait, 10)
        async with load_lock:
            own_key_found: Final = await asyncio.wait_for(read_through.attempt("own-key-model"), timeout=1)
            waited_on_the_load: Final = load_lock.waited_on.is_set()
    finally:
        answer.set()
    found: Final = await asyncio.wait_for(waiting, timeout=10)

    assert (own_key_found, waited_on_the_load, found) == (False, False, True)


def _signal_a_spent_budget_wait(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    from litellm.proxy.common_utils import registry_read_through

    reached: Final = asyncio.Event()
    read_through_class: Final = registry_read_through._ModelRegistryReadThrough
    spent_budget_wait: Final = read_through_class._spent_budget_wait

    def signalling_spent_budget_wait(self: "registry_read_through._ModelRegistryReadThrough") -> object:
        wait: Final = spent_budget_wait(self)
        if wait is not None:
            reached.set()
        return wait

    monkeypatch.setattr(read_through_class, "_spent_budget_wait", signalling_spent_budget_wait)
    return reached


@pytest.mark.asyncio
async def test_with_a_router_a_name_at_a_spent_budget_never_waits_for_a_load_that_started_after_the_waiting_units_were_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import registry_read_through

    get_secret, reading, answer = _blocked_secret_read()
    _model_read_through_rig(monkeypatch, _CREDENTIAL_AND_OWN_KEY_MODELS, get_secret)
    load_lock: Final = asyncio.Lock()
    monkeypatch.setattr(proxy_server, "DB_RECONCILE_LOCK", load_lock)
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)
    try:
        async with load_lock:
            waiting: Final = asyncio.ensure_future(read_through.attempt("credential-model"))
            assert await asyncio.to_thread(reading.wait, 10)
        async with load_lock:
            unknown_found: Final = await asyncio.wait_for(read_through.attempt("no-such-model"), timeout=1)
            still_waiting: Final = not waiting.done()
    finally:
        answer.set()
    found: Final = await asyncio.wait_for(waiting, timeout=10)

    assert (unknown_found, still_waiting, found) == (False, True, True)


@pytest.mark.asyncio
async def test_with_a_router_a_name_at_a_spent_budget_never_waits_for_a_load_once_the_model_that_took_its_unit_during_it_is_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import registry_read_through

    get_secret, reading, answer = _blocked_secret_read()
    _model_read_through_rig(monkeypatch, _CREDENTIAL_AND_OWN_KEY_MODELS, get_secret)
    load_lock: Final = asyncio.Lock()
    monkeypatch.setattr(proxy_server, "DB_RECONCILE_LOCK", load_lock)
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)
    try:
        async with load_lock:
            waiting: Final = asyncio.ensure_future(read_through.attempt("credential-model"))
            assert await asyncio.to_thread(reading.wait, 10)
            _ = waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            unknown_found: Final = await asyncio.wait_for(read_through.attempt("no-such-model"), timeout=1)
    finally:
        answer.set()

    assert (unknown_found, read_through._load_ends_by_model) == (False, {})


@pytest.mark.asyncio
async def test_with_a_router_a_name_that_waits_at_a_spent_budget_for_a_load_waits_only_until_the_window_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import registry_read_through

    from types import SimpleNamespace

    get_secret, reading, answer = _blocked_secret_read()
    _model_read_through_rig(monkeypatch, _CREDENTIAL_AND_OWN_KEY_MODELS, get_secret)
    load_lock: Final = asyncio.Lock()
    monkeypatch.setattr(proxy_server, "DB_RECONCILE_LOCK", load_lock)
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)
    clock: Final = FakeClock()
    monkeypatch.setattr(registry_read_through, "time", SimpleNamespace(monotonic=clock))
    reached_the_wait: Final = _signal_a_spent_budget_wait(monkeypatch)
    try:
        async with load_lock:
            waiting: Final = asyncio.ensure_future(read_through.attempt("credential-model"))
            assert await asyncio.to_thread(reading.wait, 10)
            clock.advance(read_through._resync_window_seconds - 0.5)
            unknown: Final = asyncio.ensure_future(read_through.attempt("no-such-model"))
            await asyncio.wait_for(reached_the_wait.wait(), timeout=10)
            clock.advance(1.0)
            unknown_found: Final = await asyncio.wait_for(unknown, timeout=5)
            still_waiting: Final = not waiting.done()
    finally:
        answer.set()
    found: Final = await asyncio.wait_for(waiting, timeout=10)

    assert (unknown_found, still_waiting, found) == (False, True, True)


@pytest.mark.asyncio
async def test_a_model_that_read_its_secrets_waits_for_a_running_load_without_holding_the_shared_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import registry_read_through

    get_secret, reading, answer = _blocked_secret_read()
    _model_read_through_rig(monkeypatch, _CREDENTIAL_AND_OWN_KEY_MODELS, get_secret)
    load_lock: Final = _LockSignallingAWaiter()
    monkeypatch.setattr(proxy_server, "DB_RECONCILE_LOCK", load_lock)
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)
    waiting: Final = asyncio.ensure_future(read_through.attempt("credential-model"))
    try:
        assert await asyncio.to_thread(reading.wait, 10)
        async with load_lock:
            answer.set()
            await asyncio.wait_for(load_lock.waited_on.wait(), timeout=10)
            unknown_found: Final = await asyncio.wait_for(read_through.attempt("no-such-model"), timeout=1)
            still_waiting: Final = not waiting.done()
    finally:
        answer.set()
    found: Final = await asyncio.wait_for(waiting, timeout=10)

    assert (unknown_found, still_waiting, found) == (False, True, True)


@pytest.mark.asyncio
async def test_with_no_router_a_model_that_finds_the_budget_held_by_a_model_waiting_for_a_secret_waits_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils import registry_read_through

    get_secret, reading, answer = _blocked_secret_read()
    _model_read_through_rig(monkeypatch, _CREDENTIAL_AND_OWN_KEY_MODELS, get_secret)
    reloads: Final = _without_a_router(monkeypatch, _CREDENTIAL_AND_OWN_KEY_MODELS)
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)
    holder_lock: Final = _LockSignallingAWaiter()
    read_through._model_locks["credential-model"] = holder_lock
    waiting: Final = asyncio.ensure_future(read_through.attempt("credential-model"))
    try:
        assert await asyncio.to_thread(reading.wait, 10)
        own_key: Final = asyncio.ensure_future(read_through.attempt("own-key-model"))
        await asyncio.wait_for(holder_lock.waited_on.wait(), timeout=10)
    finally:
        answer.set()
    found: Final = await asyncio.wait_for(asyncio.gather(waiting, own_key), timeout=10)

    assert (found, reloads, read_through._window_resyncs) == ([True, True], ["every model"], 1)


@pytest.mark.asyncio
async def test_with_no_router_a_model_that_finds_the_budget_held_by_a_model_whose_secret_read_hangs_waits_until_the_window_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils import registry_read_through

    from types import SimpleNamespace

    get_secret, reading, answer = _blocked_secret_read()
    _model_read_through_rig(monkeypatch, _CREDENTIAL_AND_OWN_KEY_MODELS, get_secret)
    _ = _without_a_router(monkeypatch, _CREDENTIAL_AND_OWN_KEY_MODELS)
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)
    clock: Final = FakeClock()
    monkeypatch.setattr(registry_read_through, "time", SimpleNamespace(monotonic=clock))
    holder_lock: Final = _LockSignallingAWaiter()
    read_through._model_locks["credential-model"] = holder_lock
    waiting: Final = asyncio.ensure_future(read_through.attempt("credential-model"))
    try:
        assert await asyncio.to_thread(reading.wait, 10)
        clock.advance(read_through._resync_window_seconds - 0.5)
        own_key: Final = asyncio.ensure_future(read_through.attempt("own-key-model"))
        await asyncio.wait_for(holder_lock.waited_on.wait(), timeout=10)
        clock.advance(1.0)
        own_key_found: Final = await asyncio.wait_for(own_key, timeout=5)
        still_waiting: Final = not waiting.done()
    finally:
        answer.set()
    found: Final = await asyncio.wait_for(waiting, timeout=10)

    assert (own_key_found, still_waiting, found) == (True, True, True)


@pytest.mark.asyncio
async def test_a_unit_a_waiting_model_took_in_an_earlier_window_never_goes_back_into_the_current_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils import registry_read_through

    get_secret, reading, answer = _blocked_secret_read()
    _model_read_through_rig(
        monkeypatch,
        {**_CREDENTIAL_AND_OWN_KEY_MODELS, "second-own-key-model": ({"model": "openai/gpt-4o"},)},
        get_secret,
    )
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)
    loaded: Final[set[str]] = set()
    monkeypatch.setattr(read_through, "_is_loaded", lambda name: name in loaded)
    waiting: Final = asyncio.ensure_future(read_through.attempt("credential-model"))
    try:
        assert await asyncio.to_thread(reading.wait, 10)
        read_through._window_started_at = float("-inf")
        found_in_the_next_window: Final = await asyncio.wait_for(read_through.attempt("own-key-model"), timeout=10)
        loaded.add("credential-model")
        second_found: Final = await asyncio.wait_for(read_through.attempt("second-own-key-model"), timeout=5)
    finally:
        answer.set()
    found: Final = await asyncio.wait_for(waiting, timeout=10)

    assert (found_in_the_next_window, second_found, found, read_through._window_resyncs) == (True, False, True, 1)


@pytest.mark.asyncio
async def test_a_model_read_through_makes_no_lookup_once_the_resync_budget_is_spent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.common_utils import registry_read_through

    _model_read_through_rig(
        monkeypatch, {"own-key-model": ({"model": "openai/gpt-4o"},)}, lambda reference: "the secret"
    )
    model_table: Final = proxy_server.prisma_client.db.litellm_proxymodeltable
    find_models: Final = model_table.find_many
    looked_up: Final[list[str]] = []

    async def counted_find_models(where: "Mapping[str, str]") -> object:
        looked_up.extend(where.values())
        return await find_models(where=where)

    model_table.find_many = counted_find_models
    read_through: Final = registry_read_through.model_registry_read_through
    monkeypatch.setattr(read_through, "_max_resyncs_per_window", 1)

    found: Final = [await read_through.attempt(name) for name in ("own-key-model", "no-such-model")]

    assert (found, looked_up) == ([True, False], ["own-key-model"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("finished_read", "loads_for_never_resolved"),
    [("the secret read since", 1), (None, 0)],
    ids=["a-read-gave-a-secret-since", "no-read-gave-a-secret"],
)
async def test_a_redis_model_update_loads_a_credential_that_never_gave_a_secret_only_once_a_read_gives_one(
    finished_read: str | None, loads_for_never_resolved: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import Future

    from litellm.proxy.common_utils import credential_hydration
    from litellm.proxy.common_utils.registry_read_through import resync_model_deployments_by_ids
    from litellm.types.utils import CredentialItem

    _, loads = _model_read_through_rig(monkeypatch, {}, lambda reference: None)
    import litellm
    import litellm.proxy.proxy_server as proxy_server

    (never_resolved,) = credential_hydration.resolved_credentials(
        (
            CredentialItem(
                credential_name="slow-cred",
                credential_values={"api_key": "os.environ/READ_THROUGH_TEST_SLOW"},
                credential_info={},
            ),
        )
    )
    (resolved,) = credential_hydration.resolved_credentials(
        (
            CredentialItem(
                credential_name="resolved-cred",
                credential_values={"api_key": "os.environ/READ_THROUGH_TEST_RESOLVED"},
                credential_info={},
            ),
        )
    )
    resolved.credential_values["api_key"] = "the secret it gave"
    monkeypatch.setattr(litellm, "credential_list", [never_resolved, resolved])
    read: Final[Future[str | None]] = Future()
    read.set_result(finished_read)
    monkeypatch.setitem(credential_hydration._PENDING_READS, "os.environ/READ_THROUGH_TEST_SLOW", read)
    loads_by_credential: Final[dict[str, int]] = {}
    for name in ("resolved-cred", "slow-cred"):
        proxy_server.prisma_client.db.litellm_proxymodeltable.find_many = AsyncMock(
            return_value=[MagicMock(litellm_params={"model": "openai/gpt-4o", "litellm_credential_name": name})]
        )
        await resync_model_deployments_by_ids((f"model-naming-{name}",))
        loads_by_credential[name] = len(loads)

    assert loads_by_credential == {"resolved-cred": 0, "slow-cred": loads_for_never_resolved}
