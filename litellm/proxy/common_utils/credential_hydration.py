"""Shared helper for resolving a named Credential's values server-side.

Memory first (``litellm.credential_list``, already decrypted -- matching
``CredentialAccessor.get_credential_values``), then a DB decrypt fallback for a pod whose
in-memory list has not yet picked up a credential another pod just wrote or updated.
"""

import asyncio
import threading
import time
from collections.abc import AsyncGenerator, Collection, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import asynccontextmanager
from contextvars import ContextVar
from itertools import chain
from types import MappingProxyType
from typing import Final, TypeAlias, cast  # noqa: TID251  # narrows untyped credential values at the decrypt boundary

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    CREDENTIAL_REFERENCE_LOAD_SECONDS,
    CREDENTIAL_REFERENCE_READ_SECONDS,
    CREDENTIAL_REFERENCE_READERS,
)
from litellm.litellm_core_utils.clientside_credential_handler import clientside_credential_keys
from litellm.models.credentials import ResolvedCredentialItem
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper
from litellm.proxy.db.routing_prisma_wrapper import WriterPinnedClient
from litellm.proxy.utils import PrismaClient
from litellm.repositories.credentials_repository import CredentialsRepository
from litellm.secret_managers.main import (
    _should_read_secret_from_secret_manager,  # pyright: ignore[reportPrivateUsage]  # canonical resolver is private
    get_secret,
    secret_manager_would_be_consulted,
)
from litellm.secret_managers.secret_manager_handler import reading_in_background, resolve_secret_manager_type
from litellm.types.router import (
    GenericLiteLLMParams,
    holds_secret_pointer,
    server_owned_wif_fields_present,
    server_owned_wif_fields_written,
)
from litellm.types.secret_managers.main import KeyManagementSystem
from litellm.types.utils import (
    OIDC_SECRET_REFERENCE_PREFIX,
    CredentialItem,
    LlmProviders,
    server_owned_wif_litellm_params,
)

_LITELLM_PROVIDER_IDS: Final = frozenset(provider.value for provider in LlmProviders)

_FEDERATION_SURFACE_FIELDS: Final = frozenset(
    (
        *clientside_credential_keys,
        "client_id",
        "client_secret",
        "configurable_clientside_auth_params",
        "litellm_credential_name",
        *server_owned_wif_litellm_params,
    )
)


def write_touches_federation_surface(incoming: Mapping[str, object] | None) -> bool:
    """Whether this write can move or re-scope a deployment's delegated token.

    Three groups of fields can. The federation parameters choose which server-side secret is read
    and what the minted token is scoped to. OAuth token-exchange parameters select the server-side
    token endpoint and grant profile, with ``client_id`` and ``client_secret`` authenticating to it.
    ``litellm_credential_name`` resolves to those same parameters
    by reference. ``api_key``, ``api_base``, ``base_url``, and the
    ``configurable_clientside_auth_params`` that let a caller override them decide where the
    resulting token is sent. A write setting none of them leaves the delegated-token configuration
    exactly as the proxy admin left it, so renaming a deployment or changing its rpm stays an
    ordinary team-admin edit.
    """
    return incoming is not None and not _FEDERATION_SURFACE_FIELDS.isdisjoint(incoming.keys())


_Secret: TypeAlias = str | bool | None
SecretsRead: TypeAlias = Mapping[str, _Secret]
_NOTHING_READ: Final[SecretsRead] = MappingProxyType({})
_READ_FIRST: Final[ContextVar[SecretsRead | None]] = ContextVar("credential_references_read_first", default=None)


def stored_credential_provider(credential_provider: object) -> str | None:
    """The dashboard stores its display casing (``Anthropic``) on credentials it creates, so the
    provider a credential names is the lowercased value when that is a litellm provider id."""
    if not isinstance(credential_provider, str):
        return None
    lowered: Final = credential_provider.lower()
    return lowered if lowered in _LITELLM_PROVIDER_IDS else None


def decrypted_or_stored(key: str, value: str) -> str:
    """The stored value decrypted, or as stored when it was never encrypted (a config.yaml value)."""
    decrypted: Final = decrypt_value_helper(value=value, key=key)
    return value if decrypted is None else decrypted


def decrypted_credential(db_credential: CredentialItem) -> CredentialItem:
    """The stored credential with every value decrypted, leaving already-plaintext values alone."""
    decrypted_values: Final = MappingProxyType(
        {
            key: decrypted_or_stored(key, cast("str", value))  # cast-ok: stored values are str
            for key, value in db_credential.credential_values.items()
        }
    )
    return CredentialItem(
        credential_name=db_credential.credential_name,
        credential_values=decrypted_values,  # pyright: ignore[reportArgumentType]  # declared dict[str, str], and pydantic copies this mapping into one on validation; LIT002 rules out building that dict here
        credential_info=db_credential.credential_info,
    )


def environment_reference(key: str, value: object) -> str | None:
    if isinstance(value, str) and value.startswith("os.environ/") and not holds_secret_pointer(key):
        return value
    return None


def _referenced_secret(credential_name: str, reference: str) -> _Secret:
    try:
        with reading_in_background():
            secret: Final = get_secret(reference)
    except Exception as e:  # noqa: BLE001  # one unreadable reference must not stop the other credentials loading
        verbose_proxy_logger.warning(
            "Credential '%s': reading %s failed with %s", credential_name, reference, type(e).__name__
        )
        return None
    if secret is None or secret == "":
        verbose_proxy_logger.warning("Credential '%s': %s has no value", credential_name, reference)
        return None
    return secret


_REFERENCE_READERS: Final = ThreadPoolExecutor(
    max_workers=CREDENTIAL_REFERENCE_READERS, thread_name_prefix="credential-reference"
)
_PENDING_READS: Final[dict[str, Future[_Secret]]] = {}  # mutable-ok: reads a later load uses, by reference
_PENDING_READS_LOCK: Final = threading.Lock()


def _read_from_a_manager(reference: str) -> bool:
    """Whether get_secret reads `reference` from the secret manager rather than the environment: a name hosted_keys
    lets it consult, or any name with an Azure Key Vault or Google KMS client, which get_secret reads past hosted_keys."""
    return secret_manager_would_be_consulted(reference) or (
        _should_read_secret_from_secret_manager()
        and resolve_secret_manager_type(litellm.secret_manager_client, KeyManagementSystem.LOCAL.value)
        != KeyManagementSystem.LOCAL.value
    )


def _resolvable_reference(key: str, value: object) -> str | None:
    """An ``os.environ/oidc/`` value is left as written: the ``oidc/`` form already resolves at call time, where the
    rules on who may attach such a credential apply."""
    reference: Final = environment_reference(key, value)
    if reference is None or reference.replace("os.environ/", "").startswith(OIDC_SECRET_REFERENCE_PREFIX):
        return None
    return reference


def _references_in(credential: CredentialItem) -> Mapping[str, str]:
    return MappingProxyType(
        {
            key: reference
            for key, value in credential.credential_values.items()
            if (reference := _resolvable_reference(key, value)) is not None
        }
    )


def _read_references(
    credential_names: Mapping[str, str], new: frozenset[str], in_use: frozenset[str]
) -> Mapping[str, _Secret]:
    from_environment: Final = MappingProxyType(
        {
            reference: _referenced_secret(name, reference)
            for reference, name in credential_names.items()
            if not _read_from_a_manager(reference)
        }
    )
    from_manager: Final = _read_from_manager(
        MappingProxyType(
            {reference: name for reference, name in credential_names.items() if reference not in from_environment}
        ),
        new,
        in_use,
    )
    return MappingProxyType({**from_environment, **from_manager})


def _start_reads(names_by_reference: Sequence[tuple[str, str]]) -> None:
    """Under _PENDING_READS_LOCK: starts a read of each reference no read is running for."""
    _PENDING_READS.update(
        {
            reference: _REFERENCE_READERS.submit(_referenced_secret, name, reference)
            for reference, name in dict(names_by_reference).items()
            if reference not in _PENDING_READS
        }
    )


class _ReadsToStart:
    """Under _PENDING_READS_LOCK: the reads the loads inside a loading_with block start when it ends. A load that runs
    after the block ended, in a task the block started, starts its reads at once."""

    __slots__ = ("_ended", "_names_by_reference")

    def __init__(self) -> None:
        self._names_by_reference: list[tuple[str, str]] = []  # mutable-ok: filled by the loads inside the block
        self._ended = False

    def add(self, names_by_reference: Sequence[tuple[str, str]]) -> None:
        if self._ended:
            _start_reads(names_by_reference)
        else:
            self._names_by_reference.extend(names_by_reference)

    def end(self) -> None:
        self._ended = True
        _start_reads(self._names_by_reference)


_READS_TO_START: Final[ContextVar[_ReadsToStart | None]] = ContextVar("credential_reads_to_start", default=None)


def _wait_while_reads_finish(reads: frozenset[Future[_Secret]]) -> None:
    """Returns once every read is done, once none has finished for the read deadline, or at the load deadline."""
    load_deadline: Final = time.monotonic() + CREDENTIAL_REFERENCE_LOAD_SECONDS
    pending: frozenset[Future[_Secret]] = reads
    while pending and (left := load_deadline - time.monotonic()) > 0:
        if not wait(pending, timeout=min(CREDENTIAL_REFERENCE_READ_SECONDS, left), return_when=FIRST_COMPLETED).done:
            return
        pending = frozenset(read for read in pending if not read.done())


def _read_from_manager(
    credential_names: Mapping[str, str], new: frozenset[str], in_use: frozenset[str]
) -> Mapping[str, _Secret]:
    """The secrets read since the last load, by reference, and a new read of each for the next load. A load waits, while
    its own reads keep finishing, only for references a credential did not hold before and that no read since
    the last load gave a secret. A finished read of a reference no loaded credential uses is dropped, so it cannot hand
    out an old secret later."""
    with _PENDING_READS_LOCK:
        for reference in tuple(
            reference for reference, read in _PENDING_READS.items() if reference not in in_use and read.done()
        ):
            _ = _PENDING_READS.pop(reference)
        finished: Final = MappingProxyType(
            {
                reference: _PENDING_READS.pop(reference).result()
                for reference in credential_names
                if reference in _PENDING_READS and _PENDING_READS[reference].done()
            }
        )
        in_flight: Final = frozenset(reference for reference in credential_names if reference in _PENDING_READS)
        to_start: Final = tuple(
            (reference, name) for reference, name in credential_names.items() if reference not in in_flight
        )
        started_later: Final = _READS_TO_START.get()
        if started_later is None:
            _start_reads(to_start)
        else:
            started_later.add(to_start)
        awaited: Final = MappingProxyType(
            {
                reference: _PENDING_READS[reference]
                for reference in credential_names
                if reference in new and finished.get(reference) is None
            }
        )
    _wait_while_reads_finish(frozenset(awaited.values()))
    with _PENDING_READS_LOCK:
        arrived: Final = MappingProxyType(
            {reference: read.result() for reference, read in awaited.items() if read.done()}
        )
        for reference in arrived:
            if _PENDING_READS.get(reference) is awaited[reference]:
                _ = _PENDING_READS.pop(reference)
    for reference in sorted((in_flight | awaited.keys()) - arrived.keys()):
        verbose_proxy_logger.warning(
            "Credential '%s': the secret manager has not answered for %s", credential_names[reference], reference
        )
    return MappingProxyType({**finished, **arrived})


def _new_names_by_reference(
    credentials: Sequence[CredentialItem], loaded_by_name: Mapping[str, CredentialItem]
) -> Iterator[tuple[str, str]]:
    for credential in credentials:
        for reference in _new_references(credential, loaded_by_name.get(credential.credential_name)):
            yield reference, credential.credential_name


def _worth_reusing(read: Future[_Secret] | None, in_use: bool) -> bool:
    """A read still running, or a finished one that gave a secret for a reference a loaded credential uses."""
    if read is None:
        return False
    if not read.done():
        return True
    return in_use and read.result() is not None


async def _until_reads_finish(reads: frozenset[Future[_Secret]]) -> None:
    """_wait_while_reads_finish on the event loop, holding no thread while it waits."""
    load_deadline: Final = time.monotonic() + CREDENTIAL_REFERENCE_LOAD_SECONDS
    pending: frozenset[Future[_Secret]] = reads
    while pending and (left := load_deadline - time.monotonic()) > 0:
        finished, _ = await asyncio.wait(
            {asyncio.wrap_future(read) for read in pending},
            timeout=min(CREDENTIAL_REFERENCE_READ_SECONDS, left),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not finished:
            return
        pending = frozenset(read for read in pending if not read.done())


def _gave_a_secret(read: Future[_Secret] | None) -> bool:
    return read is not None and read.done() and read.result() is not None


def has_an_unused_secret(loaded: CredentialItem) -> bool:
    """A loaded credential holding a secret manager reference that has never given a secret, whose read has since
    finished with one."""
    unresolved: Final = tuple(
        reference for reference in _references_in(loaded).values() if _read_from_a_manager(reference)
    )
    with _PENDING_READS_LOCK:
        return any(_gave_a_secret(_PENDING_READS.get(reference)) for reference in unresolved)


def _never_resolved(credential: CredentialItem, loaded: CredentialItem | None) -> Iterator[tuple[str, str]]:
    if loaded is None:
        return iter(())
    return (
        (reference, credential.credential_name)
        for key, reference in _references_in(credential).items()
        if loaded.written_values.get(key) == reference and loaded.credential_values.get(key) == reference
    )


def _never_resolved_by_manager(
    credentials: Sequence[CredentialItem], loaded_by_name: Mapping[str, CredentialItem]
) -> Iterator[tuple[str, str]]:
    for credential in credentials:
        for reference, name in _never_resolved(credential, loaded_by_name.get(credential.credential_name)):
            if _read_from_a_manager(reference):
                yield reference, name


def _loaded_references(credential_names: Collection[str]) -> Iterator[str]:
    for credential in litellm.credential_list:
        if credential.credential_name in credential_names:
            yield from _references_in(credential).values()


def misses_a_secret_read(credential_names: Collection[str], read: SecretsRead) -> bool:
    """A loaded credential among `credential_names` still holds as written a reference `read` has a secret for."""
    return any(read.get(reference) is not None for reference in _loaded_references(credential_names))


def _to_read(credentials: Sequence[CredentialItem], *, running_too: bool) -> Mapping[str, str]:
    """Under _PENDING_READS_LOCK: the references read_new_references reads or waits for, with the credential naming
    each."""
    loaded_by_name: Final = MappingProxyType(
        {credential.credential_name: credential for credential in litellm.credential_list}
    )
    never_resolved: Final = MappingProxyType(
        dict(_never_resolved_by_manager(credentials, loaded_by_name)) if running_too else {}
    )
    return MappingProxyType(
        {
            **{reference: name for reference, name in never_resolved.items() if reference in _PENDING_READS},
            **{
                reference: name
                for reference, name in _new_names_by_reference(credentials, loaded_by_name)
                if _read_from_a_manager(reference)
            },
        }
    )


def has_a_read_to_wait_for(credentials: Sequence[CredentialItem]) -> bool:
    """Whether read_new_references(credentials, running_too=True) would read or wait for any reference."""
    with _PENDING_READS_LOCK:
        return bool(_to_read(credentials, running_too=True))


async def read_new_references(credentials: Sequence[CredentialItem], *, running_too: bool = False) -> SecretsRead:
    """Reads the secret manager references the loaded credentials do not hold yet and waits for them as a load would,
    by reference, with None for a read that has not finished. With `running_too`, it also waits for a read already
    started of a reference a loaded credential holds that has never given a secret. Called before the lock a load
    runs under, and handed to the load through loading_with."""
    in_use: Final = frozenset(
        chain.from_iterable(_written_references(credential) for credential in litellm.credential_list)
    )
    with _PENDING_READS_LOCK:
        to_read: Final = _to_read(credentials, running_too=running_too)
        _PENDING_READS.update(
            {
                reference: _REFERENCE_READERS.submit(_referenced_secret, name, reference)
                for reference, name in to_read.items()
                if not _worth_reusing(_PENDING_READS.get(reference), reference in in_use)
            }
        )
        reads: Final = MappingProxyType({reference: _PENDING_READS[reference] for reference in to_read})
    await _until_reads_finish(frozenset(reads.values()))
    return MappingProxyType({reference: read.result() if read.done() else None for reference, read in reads.items()})


async def stored_credentials(
    prisma_client: PrismaClient, credential_names: Collection[str] | None = None
) -> tuple[CredentialItem, ...] | None:
    """The stored credentials, or only those named in `credential_names` when it is given; None without a secret
    manager, with no name given, or when the stored credentials cannot be read."""
    if litellm.secret_manager_client is None or (credential_names is not None and not credential_names):
        return None
    try:
        stored: Final = await CredentialsRepository(WriterPinnedClient(prisma_client.db)).find_all()
        return tuple(
            decrypted_credential(CredentialItem.model_validate(row.model_dump()))
            for row in stored
            if credential_names is None or row.credential_name in credential_names
        )
    except Exception as e:  # noqa: BLE001  # the load that follows reads them itself
        verbose_proxy_logger.warning("Reading new credential references failed with %s", type(e).__name__)
        return None


async def read_new_stored_references(
    prisma_client: PrismaClient, credential_names: Collection[str] | None = None
) -> SecretsRead | None:
    """read_new_references over stored_credentials, also waiting, when `credential_names` is given, for a running read
    of a reference they hold that has never given a secret. Inside loading_with, the reads it was handed, reading
    nothing."""
    handed: Final = _READ_FIRST.get()
    if handed is not None:
        return handed
    credentials: Final = await stored_credentials(prisma_client, credential_names)
    if credentials is None:
        return None
    return await read_new_references(credentials, running_too=credential_names is not None)


@asynccontextmanager
async def loading_with(read_first: SecretsRead | None) -> AsyncGenerator[None]:
    """Credential loads made inside this block take the reads in `read_first`, from read_new_references, and never
    wait on the secret manager. The background reads they start begin when the block ends, after the block has read
    the models' own references."""
    to_start: Final = _ReadsToStart()
    token: Final = _READ_FIRST.set(_NOTHING_READ if read_first is None else read_first)
    started_later: Final = _READS_TO_START.set(to_start)
    try:
        yield
    finally:
        _READS_TO_START.reset(started_later)
        _READ_FIRST.reset(token)
        with _PENDING_READS_LOCK:
            to_start.end()


def _either(read_first: SecretsRead, read_now: SecretsRead) -> SecretsRead:
    return MappingProxyType(
        {
            reference: read_now.get(reference) if read_now.get(reference) is not None else read_first.get(reference)
            for reference in read_first.keys() | read_now.keys()
        }
    )


def _last_secret(loaded: CredentialItem | None, key: str, reference: str) -> object:
    if loaded is None or loaded.written_values.get(key) != reference:
        return None
    last: Final = loaded.credential_values[key]
    return None if last == reference else last


def _served_value(secret: _Secret, loaded: CredentialItem | None, key: str, reference: str) -> object:
    return secret if secret is not None else _last_secret(loaded, key, reference)


def _resolved(
    credential: CredentialItem, loaded: CredentialItem | None, secrets: Mapping[str, _Secret]
) -> CredentialItem:
    references: Final = _references_in(credential)
    served: Final = MappingProxyType(
        {
            key: value
            for key, reference in references.items()
            if (value := _served_value(secrets.get(reference), loaded, key, reference)) is not None
        }
    )
    if not served:
        return credential
    return ResolvedCredentialItem(
        credential_name=credential.credential_name,
        display_name=credential.display_name,
        credential_values={**credential.credential_values, **served},
        credential_info=credential.credential_info,  # pyright: ignore[reportUnknownMemberType]  # untyped credential field
        source=credential.source,
        references=references,
    )


def _written_references(credential: CredentialItem) -> Iterator[str]:
    return (
        reference
        for key, value in credential.written_values.items()
        if (reference := _resolvable_reference(key, value)) is not None
    )


def _new_references(credential: CredentialItem, loaded: CredentialItem | None) -> Iterator[str]:
    return (
        reference
        for key, reference in _references_in(credential).items()
        if loaded is None or loaded.written_values.get(key) != reference
    )


def _names_by_reference(credential: CredentialItem) -> Iterator[tuple[str, str]]:
    return ((reference, credential.credential_name) for reference in _references_in(credential).values())


def _holds_an_unread_new_reference(
    credential: CredentialItem, loaded: CredentialItem, secrets: SecretsRead, read_first: SecretsRead
) -> bool:
    return any(
        reference not in read_first and secrets.get(reference) is None and _read_from_a_manager(reference)
        for reference in _new_references(credential, loaded)
    )


def resolved_credentials(credentials: Sequence[CredentialItem]) -> tuple[CredentialItem, ...]:
    """The credentials as requests use them. A reference keeps the secret it last gave until a newer read finishes,
    and one that never gave a secret stays as written, so the provider rejects it. Inside loading_with, the load takes
    the reads made before it and waits for none, and a loaded credential whose stored version holds a new secret
    manager reference that no read covers stays as loaded."""
    loaded_by_name: Final = MappingProxyType(
        {credential.credential_name: credential for credential in litellm.credential_list}
    )
    with_loaded: Final = tuple(
        (credential, loaded_by_name.get(credential.credential_name)) for credential in credentials
    )
    read_first: Final = _READ_FIRST.get()
    secrets: Final = _either(
        _NOTHING_READ if read_first is None else read_first,
        _read_references(
            MappingProxyType(dict(chain.from_iterable(_names_by_reference(credential) for credential in credentials))),
            frozenset(
                ()
                if read_first is not None
                else chain.from_iterable(_new_references(credential, loaded) for credential, loaded in with_loaded)
            ),
            frozenset(chain.from_iterable(_written_references(credential) for credential in litellm.credential_list)),
        ),
    )
    return tuple(
        loaded
        if loaded is not None
        and read_first is not None
        and _holds_an_unread_new_reference(credential, loaded, secrets, read_first)
        else _resolved(credential, loaded, secrets)
        for credential, loaded in with_loaded
    )


async def hydrate_named_credential_authoritative(
    credential_name: str,
    prisma_client: PrismaClient | None,
) -> CredentialItem | None:
    """The stored credential, preferring the row over this pod's in-memory copy.

    ``hydrate_named_credential`` reads memory first, which is right when serving a request. A
    management operation cannot: on a pod whose in-memory copy predates another pod's update, it
    would export the superseded JWKS, or discover models against superseded values. Same reason
    ``named_credential_wif_fields`` reads both.
    """
    if prisma_client is None:
        return await hydrate_named_credential(credential_name, prisma_client)
    db_credential: Final = await CredentialsRepository(prisma_client).find_by_name(credential_name)
    if db_credential is None:
        return await hydrate_named_credential(credential_name, prisma_client)
    return decrypted_credential(db_credential)


async def hydrate_named_credential(
    credential_name: str,
    prisma_client: PrismaClient | None,
) -> CredentialItem | None:
    for credential in litellm.credential_list:
        if credential.credential_name == credential_name:
            return credential
    if prisma_client is None:
        return None
    db_credential: Final = await CredentialsRepository(prisma_client).find_by_name(credential_name)
    if db_credential is None:
        return None
    return decrypted_credential(db_credential)


async def named_credential_wif_fields(
    credential_name: str,
    prisma_client: PrismaClient | None,
) -> tuple[str, ...]:
    """Federation field names a write to ``credential_name`` would touch, from memory AND the row.

    Resolution reads memory first and stops there, which is right when serving a request. An
    authorization decision cannot: a pod whose in-memory copy predates an admin adding federation
    fields would see none and allow the write. This reads both and returns the union, so the gate
    refuses whenever either side says the credential is server-owned.
    """
    matching: Final = tuple(c for c in litellm.credential_list if c.credential_name == credential_name)
    in_memory: Final = tuple(
        chain.from_iterable(server_owned_wif_fields_written(c.credential_values) for c in matching)
    )
    if prisma_client is None:
        return in_memory
    db_credential: Final = await CredentialsRepository(prisma_client).find_by_name(credential_name)
    stored: Final = (
        ()
        if db_credential is None
        else server_owned_wif_fields_written(decrypted_credential(db_credential).credential_values)
    )
    return tuple(dict.fromkeys(in_memory + stored))


def submitted_litellm_params(params: GenericLiteLLMParams | None) -> Mapping[str, object] | None:
    """The fields a pydantic write actually set, as the mapping the federation gate reads.

    Only the set fields belong here: ``GenericLiteLLMParams`` declares every federation field, so
    the whole model would report every write as touching all of them.
    """
    if params is None:
        return None
    return MappingProxyType({name: getattr(params, name, None) for name in params.model_fields_set})


async def effective_server_owned_wif_fields(
    stored: Mapping[str, object] | None,
    incoming: Mapping[str, object] | None,
    prisma_client: PrismaClient | None,
) -> tuple[str, ...]:
    """Federation field names the deployment would carry AFTER this write.

    Authorization has to read the resulting deployment, not the submitted payload. A patch that
    names no federation field still lands on a deployment that has them, and a patch that only
    attaches ``litellm_credential_name`` inherits whatever that credential holds.

    The two sides are matched differently on purpose. ``stored`` is matched by VALUE, since it is
    a full deployment and a declared-but-unset field is not a federation field it carries.
    ``incoming`` holds only the keys the write actually set, so an explicit null still counts as
    touching the field.
    """
    from_stored: Final = () if stored is None else server_owned_wif_fields_present(stored)
    from_incoming: Final = () if incoming is None else server_owned_wif_fields_written(incoming)
    from_credential: Final = tuple(
        chain.from_iterable(
            await asyncio.gather(
                *(
                    named_credential_wif_fields(credential_name, prisma_client)
                    for credential_name in _effective_credential_names(stored, incoming)
                )
            )
        )
    )
    return tuple(dict.fromkeys(from_stored + from_incoming + from_credential))


def _effective_credential_names(
    stored: Mapping[str, object] | None,
    incoming: Mapping[str, object] | None,
) -> tuple[str, ...]:
    """Both the credential the deployment already carries and the one this write names.

    Taking only the incoming name would let a write clear its way out: detaching a federated
    credential, by sending ``litellm_credential_name: null`` alongside an api_key or api_base of
    the caller's choosing, would leave nothing federated to find and the write would be allowed.
    Detaching an administrator's federated credential is itself an administrator's action, so the
    stored name counts whatever the write says.
    """
    from_stored: Final = None if stored is None else stored.get("litellm_credential_name")
    from_incoming: Final = None if incoming is None else incoming.get("litellm_credential_name")
    return tuple(dict.fromkeys(name for name in (from_stored, from_incoming) if isinstance(name, str)))
