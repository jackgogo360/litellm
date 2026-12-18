import asyncio
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from itertools import chain, repeat
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import litellm
from litellm.proxy.common_utils import credential_hydration
from litellm.proxy.common_utils.credential_hydration import (
    effective_server_owned_wif_fields,
    hydrate_named_credential_authoritative,
    loading_with,
    named_credential_wif_fields,
    read_new_references,
    read_new_stored_references,
    resolved_credentials,
)
from litellm.constants import CREDENTIAL_REFERENCE_READERS
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.types.secret_managers.main import KeyManagementSettings
from litellm.types.utils import CredentialItem


@pytest.fixture(autouse=True)
def _reads_a_test_started_end_before_the_next_test() -> Iterator[None]:
    yield
    _ = wait(tuple(read for read in credential_hydration._PENDING_READS.values() if not read.done()), timeout=10)


@pytest.mark.asyncio
async def test_authoritative_hydrate_returns_an_encrypted_empty_value_as_empty(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-hydration-test-salt")
    row = {
        "credential_name": "openai-wif",
        "credential_values": {
            "api_base": encrypt_value_helper(""),
            "openai_service_account_id": encrypt_value_helper("user-1"),
        },
        "credential_info": {"custom_llm_provider": "openai"},
    }
    prisma = MagicMock()
    prisma.db.litellm_credentialstable.find_unique = AsyncMock(return_value=row)

    with patch.object(litellm, "credential_list", []):  # test-quality-ok: the row under test must win over memory
        resolved = await hydrate_named_credential_authoritative("openai-wif", prisma)

    assert resolved is not None
    assert resolved.credential_values == {"api_base": "", "openai_service_account_id": "user-1"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "credential_api_key, expected",
    [
        ("oidc/file//var/run/secrets/kubernetes.io/serviceaccount/token", ("api_key",)),
        ("sk-static", ()),
    ],
    ids=["oidc_reference", "static_key"],
)
async def test_attaching_a_credential_is_server_owned_only_when_its_api_key_is_an_oidc_reference(
    credential_api_key: str, expected: tuple[str, ...]
):
    credential: Final = CredentialItem(
        credential_name="admin-oidc", credential_values={"api_key": credential_api_key}, credential_info={}
    )

    with patch.object(litellm, "credential_list", [credential]):  # test-quality-ok: the in-memory list is the input
        fields = await effective_server_owned_wif_fields(
            {"model": "mistral/devstral-latest"}, {"litellm_credential_name": "admin-oidc"}, None
        )

    assert fields == expected


@pytest.mark.asyncio
async def test_a_stored_credential_whose_encrypted_api_key_is_an_oidc_reference_is_server_owned(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-hydration-test-salt")
    row = {
        "credential_name": "admin-oidc",
        "credential_values": {
            "api_key": encrypt_value_helper("oidc/file//var/run/secrets/kubernetes.io/serviceaccount/token")
        },
        "credential_info": {"custom_llm_provider": "mistral"},
    }
    prisma = MagicMock()
    prisma.db.litellm_credentialstable.find_unique = AsyncMock(return_value=row)

    with patch.object(litellm, "credential_list", []):  # test-quality-ok: a pod that has not loaded the row yet
        fields = await named_credential_wif_fields("admin-oidc", prisma)

    assert fields == ("api_key",)


def _bedrock_credential(**credential_values: str) -> CredentialItem:
    return CredentialItem(
        credential_name="bedrock-prod",
        display_name="Bedrock prod",
        credential_values=credential_values,
        credential_info={"custom_llm_provider": "bedrock"},
    )


def test_a_reference_is_served_as_its_secret_and_still_reads_back_as_written(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HYDRATION_TEST_ACCESS_KEY", "AKIA-from-env")
    stored: Final = _bedrock_credential(
        aws_access_key_id="os.environ/HYDRATION_TEST_ACCESS_KEY", aws_region_name="us-west-2"
    )

    (served,) = resolved_credentials((stored,))

    assert served.credential_values == {"aws_access_key_id": "AKIA-from-env", "aws_region_name": "us-west-2"}
    assert served.written_values == stored.credential_values
    assert (served.credential_name, served.display_name, served.credential_info, served.source) == (
        stored.credential_name,
        stored.display_name,
        stored.credential_info,
        stored.source,
    )


def test_a_secret_pointer_field_is_left_for_the_identity_source_to_read(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HYDRATION_TEST_CLIENT_SECRET", "keycloak-secret")
    pointer: Final = {"anthropic_keycloak_client_secret_ref": "os.environ/HYDRATION_TEST_CLIENT_SECRET"}

    (served,) = resolved_credentials((_bedrock_credential(**pointer),))

    assert served.credential_values == pointer


@pytest.mark.parametrize(
    "reference",
    ["os.environ/HYDRATION_TEST_UNSET", "os.environ/HYDRATION_TEST_EMPTY", "os.environ/HYDRATION_TEST_UNREADABLE"],
    ids=["unset", "empty", "unreadable"],
)
def test_a_reference_without_a_value_stays_as_written_beside_the_ones_that_resolve(
    reference: str, monkeypatch: pytest.MonkeyPatch
):
    read_secret: Final = credential_hydration.get_secret

    def read(name: str) -> object:
        if name == "os.environ/HYDRATION_TEST_UNREADABLE":
            raise ValueError("unreadable")
        return read_secret(name)

    monkeypatch.setattr(credential_hydration, "get_secret", read)
    monkeypatch.delenv("HYDRATION_TEST_UNSET", raising=False)
    monkeypatch.setenv("HYDRATION_TEST_EMPTY", "")
    monkeypatch.setenv("HYDRATION_TEST_ACCESS_KEY", "AKIA-from-env")
    written: Final = {
        "aws_secret_access_key": reference,
        "aws_access_key_id": "os.environ/HYDRATION_TEST_ACCESS_KEY",
    }

    (served,) = resolved_credentials((_bedrock_credential(**written),))

    assert served.credential_values == {"aws_secret_access_key": reference, "aws_access_key_id": "AKIA-from-env"}
    assert served.written_values == written


@pytest.mark.parametrize(
    "failure", [None, "", ConnectionError("secret manager is down")], ids=["none", "empty", "error"]
)
def test_a_failed_read_keeps_the_last_secret_of_the_same_reference_only(
    failure: str | ConnectionError | None, monkeypatch: pytest.MonkeyPatch
):
    read: Final = MagicMock(side_effect=lambda reference: {"os.environ/FIRST": "AKIA-first"}[reference])
    monkeypatch.setattr(credential_hydration, "get_secret", read)
    stored: Final = _bedrock_credential(aws_access_key_id="os.environ/FIRST")
    monkeypatch.setattr(litellm, "credential_list", list(resolved_credentials((stored,))))

    read.side_effect = [failure, failure]
    (during_outage,) = resolved_credentials((stored,))
    (pointed_elsewhere,) = resolved_credentials((_bedrock_credential(aws_access_key_id="os.environ/SECOND"),))

    assert during_outage.credential_values == {"aws_access_key_id": "AKIA-first"}
    assert during_outage.written_values == stored.credential_values
    assert pointed_elsewhere.credential_values == {"aws_access_key_id": "os.environ/SECOND"}


def _secret_manager_holding(monkeypatch: pytest.MonkeyPatch, hosted_keys: list[str] | None = None) -> None:
    monkeypatch.setattr(litellm, "secret_manager_client", MagicMock())
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(hosted_keys=hosted_keys))


def _until(condition: Callable[[], bool]) -> bool:
    return any(condition() or threading.Event().wait(0.01) for _ in range(1000))


def test_a_read_that_hangs_holds_up_one_load_and_is_not_started_again(monkeypatch: pytest.MonkeyPatch):
    answer: Final = threading.Event()
    started: Final[list[str]] = []

    def read(reference: str) -> str:
        started.append(reference)
        if reference == "os.environ/HUNG":
            answer.wait(timeout=60)
        return f"secret of {reference}"

    monkeypatch.setattr(credential_hydration, "get_secret", read)
    monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_READ_SECONDS", 0.2)
    monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_LOAD_SECONDS", 60)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    hung: Final = _bedrock_credential(aws_access_key_id="os.environ/HUNG", aws_region_name="os.environ/QUICK")
    quick: Final = "secret of os.environ/QUICK"

    try:
        with ThreadPoolExecutor(max_workers=1) as caller:
            (first,) = caller.submit(resolved_credentials, (hung,)).result(timeout=10)
        assert first.credential_values == {"aws_access_key_id": "os.environ/HUNG", "aws_region_name": quick}

        monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_READ_SECONDS", 60)
        monkeypatch.setattr(litellm, "credential_list", [first])
        with ThreadPoolExecutor(max_workers=1) as caller:
            (second,) = caller.submit(resolved_credentials, (hung,)).result(timeout=10)
        assert second.credential_values == first.credential_values
        reads_while_hung: Final = started.count("os.environ/HUNG")
    finally:
        answer.set()

    assert _until(
        lambda: (
            resolved_credentials((hung,))[0].credential_values
            == {"aws_access_key_id": "secret of os.environ/HUNG", "aws_region_name": quick}
        )
    )
    assert reads_while_hung == 1


def test_a_reference_that_has_a_secret_keeps_it_without_waiting_until_a_newer_read_finishes(
    monkeypatch: pytest.MonkeyPatch,
):
    answer: Final = threading.Event()
    current: Final = {"secret": "AKIA-first"}  # mutable-ok: the secret the manager holds, rotated by the test

    def read(reference: str) -> str:
        if current["secret"] == "AKIA-rotated":
            answer.wait(timeout=60)
        return current["secret"]

    monkeypatch.setattr(credential_hydration, "get_secret", read)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    stored: Final = _bedrock_credential(aws_access_key_id="os.environ/HYDRATION_TEST_ROTATING")
    monkeypatch.setattr(litellm, "credential_list", list(resolved_credentials((stored,))))
    monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_READ_SECONDS", 60)
    current["secret"] = "AKIA-rotated"

    with ThreadPoolExecutor(max_workers=1) as caller:
        try:
            (while_reading,) = caller.submit(resolved_credentials, (stored,)).result(timeout=10)
        finally:
            answer.set()

    assert while_reading.credential_values == {"aws_access_key_id": "AKIA-first"}
    assert _until(lambda: resolved_credentials((stored,))[0].credential_values == {"aws_access_key_id": "AKIA-rotated"})


def test_a_reference_that_never_gave_a_secret_is_served_once_a_later_read_of_it_finishes(
    monkeypatch: pytest.MonkeyPatch,
):
    answers: Final = chain([None], repeat("AKIA-late"))
    monkeypatch.setattr(credential_hydration, "get_secret", lambda reference: next(answers))
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    stored: Final = _bedrock_credential(aws_access_key_id="os.environ/HYDRATION_TEST_NEVER_READ")
    (unserved,) = resolved_credentials((stored,))
    assert unserved.credential_values == {"aws_access_key_id": "os.environ/HYDRATION_TEST_NEVER_READ"}
    monkeypatch.setattr(litellm, "credential_list", [unserved])

    assert _until(lambda: resolved_credentials((stored,))[0].credential_values == {"aws_access_key_id": "AKIA-late"})


@pytest.mark.parametrize(
    "reference",
    ["os.environ/oidc/env/HYDRATION_TEST_OIDC_TOKEN", "os.environ/oidc/google/https://hydration-test.example"],
    ids=["env", "google"],
)
def test_an_oidc_reference_is_left_as_written_and_never_read(reference: str, monkeypatch: pytest.MonkeyPatch):
    reads: Final[list[str]] = []  # mutable-ok: the references the test's secret reader was asked for
    monkeypatch.setenv("HYDRATION_TEST_OIDC_TOKEN", "oidc-token")
    monkeypatch.setattr(credential_hydration, "get_secret", lambda name: reads.append(name) or "oidc-token")
    monkeypatch.setattr(litellm, "credential_list", [])

    (served,) = resolved_credentials((_bedrock_credential(api_key=reference),))

    assert (served.credential_values, reads) == ({"api_key": reference}, [])


class _ReadsPacedByTheLoad:
    """A secret manager that answers one read each time a load waits, and a clock that moves a second per wait."""

    def __init__(self) -> None:
        self.now = 0.0
        self._turns = threading.Semaphore(0)

    def monotonic(self) -> float:
        return self.now

    def read(self, reference: str) -> str:
        assert self._turns.acquire(timeout=60), "No load waited for this read"
        return f"secret of {reference}"

    def wait(
        self, reads: frozenset[Future[str | None]], timeout: float, return_when: str
    ) -> tuple[set[Future[str | None]], set[Future[str | None]]]:
        self.now += 1.0
        self._turns.release()
        return wait(reads, timeout=timeout, return_when=return_when)

    def answer_every_read(self) -> None:
        for _ in range(CREDENTIAL_REFERENCE_READERS):
            self._turns.release()


def _paced_by_the_load(monkeypatch: pytest.MonkeyPatch) -> _ReadsPacedByTheLoad:
    paced: Final = _ReadsPacedByTheLoad()
    monkeypatch.setattr(credential_hydration, "time", paced)
    monkeypatch.setattr(credential_hydration, "wait", paced.wait)
    monkeypatch.setattr(credential_hydration, "get_secret", paced.read)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    return paced


def test_every_reference_arrives_from_a_secret_manager_that_answers_one_read_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
):
    paced: Final = _paced_by_the_load(monkeypatch)
    monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_READ_SECONDS", CREDENTIAL_REFERENCE_READERS - 1)
    written: Final = {f"key_{i}": f"os.environ/HYDRATION_TEST_IN_TURN_{i}" for i in range(CREDENTIAL_REFERENCE_READERS)}

    try:
        (served,) = resolved_credentials((_bedrock_credential(**written),))
    finally:
        paced.answer_every_read()

    assert served.credential_values == {key: f"secret of {reference}" for key, reference in written.items()}


def test_a_load_stops_waiting_for_a_slow_secret_manager_at_the_load_deadline(monkeypatch: pytest.MonkeyPatch):
    paced: Final = _paced_by_the_load(monkeypatch)
    monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_READ_SECONDS", 30)
    monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_LOAD_SECONDS", 2.5)
    written: Final = {
        f"key_{i}": f"os.environ/HYDRATION_TEST_PAST_LOAD_{i}" for i in range(CREDENTIAL_REFERENCE_READERS)
    }

    try:
        (served,) = resolved_credentials((_bedrock_credential(**written),))
    finally:
        paced.answer_every_read()

    assert sorted(value.startswith("secret of") for value in served.credential_values.values()) == sorted(
        [True] * 3 + [False] * (CREDENTIAL_REFERENCE_READERS - 3)
    )


def _until_read(reference: str) -> bool:
    return _until(
        lambda: (
            reference in credential_hydration._PENDING_READS and credential_hydration._PENDING_READS[reference].done()
        )
    )


@pytest.mark.parametrize("still_loaded", [True, False], ids=["read_failed", "credential_deleted"])
def test_a_new_credential_never_takes_an_earlier_read_that_failed_or_that_nothing_used(
    still_loaded: bool, monkeypatch: pytest.MonkeyPatch
):
    reference: Final = f"os.environ/HYDRATION_TEST_EARLIER_READ_{still_loaded}"
    held: Final = {reference: "AKIA-first"}  # mutable-ok: the secret the manager holds, changed by the test
    monkeypatch.setattr(credential_hydration, "get_secret", lambda name: held[name])
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    first: Final = CredentialItem(credential_name="first", credential_values={"api_key": reference}, credential_info={})
    monkeypatch.setattr(litellm, "credential_list", list(resolved_credentials((first,))))
    held[reference] = None if still_loaded else "AKIA-stale"
    _ = resolved_credentials((first,))
    assert _until_read(reference)
    if not still_loaded:
        monkeypatch.setattr(litellm, "credential_list", [])
    held[reference] = "AKIA-current"

    (created,) = resolved_credentials(
        (CredentialItem(credential_name="second", credential_values={"api_key": reference}, credential_info={}),)
    )

    assert created.credential_values == {"api_key": "AKIA-current"}


def test_a_reference_that_gave_no_secret_never_holds_up_a_later_load(monkeypatch: pytest.MonkeyPatch):
    answer: Final = threading.Event()
    reads: Final[list[str]] = []
    reference: Final = "os.environ/HYDRATION_TEST_NO_SECRET"

    def read(name: str) -> None:
        reads.append(name)
        if len(reads) > 1:
            _ = answer.wait(timeout=10)

    monkeypatch.setattr(credential_hydration, "get_secret", read)
    monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_READ_SECONDS", 10)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    absent: Final = CredentialItem(
        credential_name="absent", credential_values={"api_key": reference}, credential_info={}
    )
    (first,) = resolved_credentials((absent,))
    assert first.credential_values == {"api_key": reference}
    monkeypatch.setattr(litellm, "credential_list", [first])

    caller: Final = ThreadPoolExecutor(max_workers=1)
    try:
        (second,) = caller.submit(resolved_credentials, (absent,)).result(timeout=2)
    finally:
        answer.set()
        caller.shutdown(wait=True)

    assert second.credential_values == {"api_key": reference}
    assert _until(lambda: len(reads) == 2)


@pytest.mark.parametrize("loaded_values", [None, {"api_key": "sk-written-before"}], ids=["created", "edited"])
def test_a_credential_new_to_a_reference_waits_for_a_read_of_it_that_another_load_started(
    monkeypatch: pytest.MonkeyPatch, loaded_values: dict[str, str] | None
):
    answer: Final = threading.Event()
    reference: Final = "os.environ/HYDRATION_TEST_SHARED_IN_FLIGHT"

    def read(name: str) -> str:
        answer.wait(timeout=10)
        return "AKIA-shared"

    monkeypatch.setattr(credential_hydration, "get_secret", read)
    monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_READ_SECONDS", 0.2)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    edited: Final = CredentialItem(
        credential_name="edited", credential_values={"api_key": reference}, credential_info={}
    )
    _ = resolved_credentials((edited,))
    assert reference in credential_hydration._PENDING_READS
    monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_READ_SECONDS", 10)
    if loaded_values is not None:
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [CredentialItem(credential_name="created", credential_values=loaded_values, credential_info={})],
        )
    threading.Timer(0.3, answer.set).start()

    (created,) = resolved_credentials(
        (CredentialItem(credential_name="created", credential_values={"api_key": reference}, credential_info={}),)
    )

    assert created.credential_values == {"api_key": "AKIA-shared"}


def test_references_are_read_side_by_side(monkeypatch: pytest.MonkeyPatch):
    both_in_flight: Final = threading.Barrier(2)

    def read(reference: str) -> str:
        both_in_flight.wait(timeout=10)
        return f"secret of {reference}"

    monkeypatch.setattr(credential_hydration, "get_secret", read)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)

    (served,) = resolved_credentials(
        (_bedrock_credential(aws_access_key_id="os.environ/ONE", aws_secret_access_key="os.environ/TWO"),)
    )

    assert served.credential_values == {
        "aws_access_key_id": "secret of os.environ/ONE",
        "aws_secret_access_key": "secret of os.environ/TWO",
    }


def test_a_name_the_secret_manager_is_not_asked_for_resolves_while_every_reader_is_stuck(
    monkeypatch: pytest.MonkeyPatch,
):
    answer: Final = threading.Event()
    hosted: Final = [f"HYDRATION_TEST_HUNG_{i}" for i in range(CREDENTIAL_REFERENCE_READERS)]

    def read(reference: str) -> str | None:
        if reference.removeprefix("os.environ/") in hosted:
            answer.wait(timeout=60)
        return {"os.environ/HYDRATION_TEST_LOCAL": "AKIA-local"}.get(reference)

    monkeypatch.setattr(credential_hydration, "get_secret", read)
    monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_READ_SECONDS", 0.2)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch, hosted_keys=hosted)

    try:
        resolved_credentials(
            (_bedrock_credential(**{f"key_{i}": f"os.environ/{name}" for i, name in enumerate(hosted)}),)
        )
        (served,) = resolved_credentials((_bedrock_credential(aws_access_key_id="os.environ/HYDRATION_TEST_LOCAL"),))
    finally:
        answer.set()

    assert served.credential_values == {"aws_access_key_id": "AKIA-local"}


@pytest.mark.asyncio
async def test_a_load_handed_the_reads_made_before_it_serves_them_and_never_waits_again(
    monkeypatch: pytest.MonkeyPatch,
):
    answer: Final = threading.Event()

    def read(reference: str) -> str:
        if reference.endswith("_HUNG"):
            answer.wait(timeout=60)
        return f"secret of {reference}"

    monkeypatch.setattr(credential_hydration, "get_secret", read)
    monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_READ_SECONDS", 0.2)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    credential: Final = _bedrock_credential(
        aws_access_key_id="os.environ/HYDRATION_TEST_READ_FIRST_HUNG",
        aws_region_name="os.environ/HYDRATION_TEST_READ_FIRST_QUICK",
    )

    saved_meanwhile: Final = CredentialItem(
        credential_name="saved-meanwhile",
        credential_values={"aws_secret_access_key": "os.environ/HYDRATION_TEST_SAVED_MEANWHILE_HUNG"},
        credential_info={},
    )

    try:
        read_first: Final = await read_new_references((credential,))
        monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_READ_SECONDS", 60)
        async with loading_with(read_first):
            loaded: Final = await asyncio.wait_for(
                asyncio.to_thread(resolved_credentials, (credential, saved_meanwhile)), timeout=10
            )
    finally:
        answer.set()

    assert (dict(read_first), tuple(each.credential_values for each in loaded)) == (
        {
            "os.environ/HYDRATION_TEST_READ_FIRST_HUNG": None,
            "os.environ/HYDRATION_TEST_READ_FIRST_QUICK": "secret of os.environ/HYDRATION_TEST_READ_FIRST_QUICK",
        },
        (
            {
                "aws_access_key_id": "os.environ/HYDRATION_TEST_READ_FIRST_HUNG",
                "aws_region_name": "secret of os.environ/HYDRATION_TEST_READ_FIRST_QUICK",
            },
            {"aws_secret_access_key": "os.environ/HYDRATION_TEST_SAVED_MEANWHILE_HUNG"},
        ),
    )


def test_a_load_waiting_on_the_secret_manager_never_holds_up_another_load(monkeypatch: pytest.MonkeyPatch):
    hung_read_started: Final = threading.Event()
    answer: Final = threading.Event()

    def read(reference: str) -> str:
        if reference == "os.environ/HYDRATION_TEST_WAITED_HUNG":
            hung_read_started.set()
            answer.wait(timeout=60)
        return f"secret of {reference}"

    monkeypatch.setattr(credential_hydration, "get_secret", read)
    monkeypatch.setattr(credential_hydration, "CREDENTIAL_REFERENCE_READ_SECONDS", 30)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    waiting: Final = CredentialItem(
        credential_name="waiting",
        credential_values={"api_key": "os.environ/HYDRATION_TEST_WAITED_HUNG"},
        credential_info={},
    )
    other: Final = CredentialItem(
        credential_name="other",
        credential_values={"api_key": "os.environ/HYDRATION_TEST_WAITED_QUICK"},
        credential_info={},
    )

    try:
        with ThreadPoolExecutor(max_workers=2) as callers:
            waiting_load: Final = callers.submit(resolved_credentials, (waiting,))
            assert hung_read_started.wait(timeout=10)
            (other_loaded,) = callers.submit(resolved_credentials, (other,)).result(timeout=5)
            still_waiting: Final = not waiting_load.done()
            answer.set()
            (waiting_loaded,) = waiting_load.result(timeout=10)
    finally:
        answer.set()

    assert (still_waiting, other_loaded.credential_values, waiting_loaded.credential_values) == (
        True,
        {"api_key": "secret of os.environ/HYDRATION_TEST_WAITED_QUICK"},
        {"api_key": "secret of os.environ/HYDRATION_TEST_WAITED_HUNG"},
    )


def _finished_read(secret: str | None) -> Future[str | None]:
    read: Final[Future[str | None]] = Future()
    read.set_result(secret)
    return read


@pytest.mark.parametrize(
    ("loaded", "left_over"),
    [
        (
            [_bedrock_credential(aws_access_key_id="os.environ/HYDRATION_TEST_LEFT_OVER")],
            None,
        ),
        ([], "secret of the deleted credential"),
    ],
    ids=["a-failed-read-of-a-reference-in-use", "a-read-for-a-deleted-credential"],
)
@pytest.mark.asyncio
async def test_a_saved_credential_reads_again_rather_than_take_a_failed_or_left_over_read(
    loaded: list[CredentialItem], left_over: str | None, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(credential_hydration, "get_secret", lambda reference: f"secret of {reference}")
    monkeypatch.setattr(litellm, "credential_list", loaded)
    monkeypatch.setitem(
        credential_hydration._PENDING_READS, "os.environ/HYDRATION_TEST_LEFT_OVER", _finished_read(left_over)
    )
    _secret_manager_holding(monkeypatch)
    saved: Final = CredentialItem(
        credential_name="saved-after",
        credential_values={"api_key": "os.environ/HYDRATION_TEST_LEFT_OVER"},
        credential_info={},
    )

    assert dict(await read_new_references((saved,))) == {
        "os.environ/HYDRATION_TEST_LEFT_OVER": "secret of os.environ/HYDRATION_TEST_LEFT_OVER"
    }


@pytest.mark.asyncio
async def test_a_saved_credential_takes_a_finished_read_of_a_reference_another_loaded_credential_uses(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(credential_hydration, "get_secret", lambda reference: "a second read")
    monkeypatch.setattr(
        litellm, "credential_list", [_bedrock_credential(aws_access_key_id="os.environ/HYDRATION_TEST_SHARED")]
    )
    monkeypatch.setitem(
        credential_hydration._PENDING_READS,
        "os.environ/HYDRATION_TEST_SHARED",
        _finished_read("read since the last load"),
    )
    _secret_manager_holding(monkeypatch)
    saved: Final = CredentialItem(
        credential_name="saved-after",
        credential_values={"api_key": "os.environ/HYDRATION_TEST_SHARED"},
        credential_info={},
    )

    assert dict(await read_new_references((saved,))) == {"os.environ/HYDRATION_TEST_SHARED": "read since the last load"}


def _openai_credential(credential_name: str, api_key: str) -> CredentialItem:
    return CredentialItem(credential_name=credential_name, credential_values={"api_key": api_key}, credential_info={})


@pytest.mark.parametrize(
    ("api_key", "loaded_secret", "read_running", "waits"),
    [
        ("sk-a-plain-value", None, False, False),
        ("os.environ/HYDRATION_TEST_WAIT_FOR", None, False, True),
        ("os.environ/HYDRATION_TEST_WAIT_FOR", "a secret this worker read", False, False),
        ("os.environ/HYDRATION_TEST_WAIT_FOR", "", True, True),
        ("os.environ/HYDRATION_TEST_WAIT_FOR", "", False, False),
    ],
    ids=[
        "plain-value",
        "reference-new-to-this-worker",
        "reference-this-worker-resolved",
        "never-resolved-reference-with-a-read-running",
        "never-resolved-reference-with-no-read-running",
    ],
)
def test_a_credential_has_a_read_to_wait_for_only_for_a_new_reference_or_a_running_read_of_a_never_resolved_one(
    api_key: str, loaded_secret: str | None, read_running: bool, waits: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored: Final = _openai_credential("wait-for-cred", api_key)
    monkeypatch.setenv("HYDRATION_TEST_WAIT_FOR", loaded_secret or "")
    monkeypatch.setattr(
        litellm, "credential_list", [] if loaded_secret is None else list(resolved_credentials((stored,)))
    )
    running_read: Final = Future()
    if read_running:
        monkeypatch.setitem(credential_hydration._PENDING_READS, "os.environ/HYDRATION_TEST_WAIT_FOR", running_read)
    _secret_manager_holding(monkeypatch)

    has_a_read_to_wait_for: Final = credential_hydration.has_a_read_to_wait_for((stored,))
    _ = running_read.cancel()

    assert has_a_read_to_wait_for is waits


@pytest.mark.asyncio
async def test_a_load_keeps_a_loaded_credential_whose_new_secret_manager_reference_no_read_covers(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(credential_hydration, "get_secret", lambda reference: f"secret of {reference}")
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    loaded: Final = resolved_credentials(
        (
            _openai_credential("edited-elsewhere", "os.environ/HYDRATION_TEST_KEEP_OLD"),
            _openai_credential("edited-here", "os.environ/HYDRATION_TEST_KEEP_OLD"),
        )
    )
    monkeypatch.setattr(litellm, "credential_list", list(loaded))

    async with loading_with({"os.environ/HYDRATION_TEST_EDITED_HERE": None}):
        reloaded: Final = resolved_credentials(
            (
                _openai_credential("edited-elsewhere", "os.environ/HYDRATION_TEST_EDITED_ELSEWHERE"),
                _openai_credential("edited-here", "os.environ/HYDRATION_TEST_EDITED_HERE"),
            )
        )

    assert tuple((each.credential_values, each.written_values) for each in reloaded) == (
        (
            {"api_key": "secret of os.environ/HYDRATION_TEST_KEEP_OLD"},
            {"api_key": "os.environ/HYDRATION_TEST_KEEP_OLD"},
        ),
        (
            {"api_key": "os.environ/HYDRATION_TEST_EDITED_HERE"},
            {"api_key": "os.environ/HYDRATION_TEST_EDITED_HERE"},
        ),
    )


def test_a_reference_that_names_an_oidc_value_through_a_second_prefix_stays_as_written(
    monkeypatch: pytest.MonkeyPatch,
):
    asked: Final[list[str]] = []

    def read(reference: str) -> str:
        asked.append(reference)
        return "an oidc token"

    monkeypatch.setattr(credential_hydration, "get_secret", read)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    credential: Final = _openai_credential("nested-oidc", "os.environ/os.environ/oidc/google/https://example.com")

    assert (resolved_credentials((credential,))[0].credential_values, asked) == (
        {"api_key": "os.environ/os.environ/oidc/google/https://example.com"},
        [],
    )


def _stored_credentials(*credentials: CredentialItem) -> MagicMock:
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_credentialstable.find_many = AsyncMock(return_value=list(credentials))
    return prisma_client


@pytest.mark.asyncio
async def test_reading_stored_references_reads_only_the_credentials_named(monkeypatch: pytest.MonkeyPatch):
    asked: Final[list[str]] = []

    def read(reference: str) -> str:
        asked.append(reference)
        return f"secret of {reference}"

    monkeypatch.setattr(credential_hydration, "get_secret", read)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    prisma_client: Final = _stored_credentials(
        _openai_credential("named", "os.environ/HYDRATION_TEST_NAMED"),
        _openai_credential("not-named", "os.environ/HYDRATION_TEST_NOT_NAMED"),
    )

    read_first: Final = await read_new_stored_references(prisma_client, frozenset({"named"}))
    nothing_named: Final = await read_new_stored_references(prisma_client, frozenset())

    assert (read_first, nothing_named, asked, prisma_client.db.litellm_credentialstable.find_many.await_count) == (
        {"os.environ/HYDRATION_TEST_NAMED": "secret of os.environ/HYDRATION_TEST_NAMED"},
        None,
        ["os.environ/HYDRATION_TEST_NAMED"],
        1,
    )


@pytest.mark.asyncio
async def test_reading_new_references_before_a_load_holds_no_thread_of_the_event_loop_while_a_read_hangs(
    monkeypatch: pytest.MonkeyPatch,
):
    reading: Final = threading.Event()
    answer: Final = threading.Event()

    def read(reference: str) -> str:
        reading.set()
        answer.wait(timeout=60)
        return f"secret of {reference}"

    monkeypatch.setattr(credential_hydration, "get_secret", read)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    one_thread: Final = ThreadPoolExecutor(max_workers=1)
    asyncio.get_running_loop().set_default_executor(one_thread)
    read_first: Final = asyncio.ensure_future(
        read_new_references((_openai_credential("hung", "os.environ/HYDRATION_TEST_NO_THREAD_HUNG"),))
    )
    try:
        assert await asyncio.to_thread(reading.wait, 10)
        other_work: Final = await asyncio.wait_for(asyncio.to_thread(lambda: "ran"), timeout=10)
        still_reading: Final = not read_first.done()
    finally:
        answer.set()
    await read_first

    assert (other_work, still_reading) == ("ran", True)


class KeyManagementServiceClient:
    """Stands in for a Google KMS client, which get_secret reads whatever hosted_keys lists."""


@pytest.mark.asyncio
async def test_a_reference_hosted_keys_leaves_out_is_read_ahead_when_the_client_reads_it_anyway(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(credential_hydration, "get_secret", lambda reference: f"secret of {reference}")
    monkeypatch.setattr(litellm, "credential_list", [])
    monkeypatch.setattr(litellm, "secret_manager_client", KeyManagementServiceClient())
    monkeypatch.setattr(
        litellm, "_key_management_settings", KeyManagementSettings(hosted_keys=["HYDRATION_TEST_LISTED"])
    )

    read_first: Final = await read_new_references(
        (_openai_credential("unlisted", "os.environ/HYDRATION_TEST_UNLISTED"),)
    )

    assert dict(read_first) == {"os.environ/HYDRATION_TEST_UNLISTED": "secret of os.environ/HYDRATION_TEST_UNLISTED"}


@pytest.mark.asyncio
@pytest.mark.parametrize("finished", [True, False], ids=["finished", "running"])
async def test_reading_named_credentials_takes_a_started_read_of_a_reference_that_never_gave_a_secret(
    finished: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(credential_hydration, "get_secret", lambda reference: None)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    stored: Final = _openai_credential("loaded-unread", "os.environ/HYDRATION_TEST_NEVER_RESOLVED")
    (unresolved,) = resolved_credentials((stored,))
    monkeypatch.setattr(litellm, "credential_list", [unresolved])
    started: Final[Future[str | None]] = _finished_read("secret read in the background") if finished else Future()
    monkeypatch.setitem(credential_hydration._PENDING_READS, "os.environ/HYDRATION_TEST_NEVER_RESOLVED", started)
    answer: Final = threading.Timer(0.05, lambda: started.done() or started.set_result("secret read in the background"))
    answer.start()
    prisma_client: Final = _stored_credentials(stored)

    try:
        named: Final = await read_new_stored_references(prisma_client, frozenset({"loaded-unread"}))
        every: Final = await read_new_stored_references(prisma_client)
    finally:
        answer.cancel()

    assert (unresolved.credential_values, dict(named), dict(every)) == (
        {"api_key": "os.environ/HYDRATION_TEST_NEVER_RESOLVED"},
        {"os.environ/HYDRATION_TEST_NEVER_RESOLVED": "secret read in the background"},
        {},
    )


@pytest.mark.asyncio
async def test_a_load_inside_loading_with_starts_its_background_reads_once_the_block_ends(
    monkeypatch: pytest.MonkeyPatch,
):
    reference: Final = "os.environ/HYDRATION_TEST_STARTED_AT_THE_END"
    read: Final[list[str]] = []

    def get_secret(name: str) -> str:
        read.append(name)
        return "AKIA-read-after-the-models"

    monkeypatch.setattr(credential_hydration, "get_secret", get_secret)
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    credential: Final = CredentialItem(
        credential_name="read-at-the-end", credential_values={"api_key": reference}, credential_info={}
    )

    async with loading_with(None):
        (loaded,) = await asyncio.to_thread(resolved_credentials, (credential,))
        started_inside: Final = reference in credential_hydration._PENDING_READS
    started: Final = credential_hydration._PENDING_READS.get(reference)

    assert started is not None
    assert (loaded.credential_values, started_inside, await asyncio.wrap_future(started), read) == (
        {"api_key": reference},
        False,
        "AKIA-read-after-the-models",
        [reference],
    )


@pytest.mark.asyncio
async def test_a_load_in_a_task_that_outlives_its_loading_with_block_starts_its_reads_at_once(
    monkeypatch: pytest.MonkeyPatch,
):
    reference: Final = "os.environ/HYDRATION_TEST_LOADED_AFTER_THE_BLOCK"
    block_ended: Final = asyncio.Event()
    monkeypatch.setattr(credential_hydration, "get_secret", lambda name: "AKIA-read-at-once")
    monkeypatch.setattr(litellm, "credential_list", [])
    _secret_manager_holding(monkeypatch)
    credential: Final = CredentialItem(
        credential_name="loaded-after-the-block", credential_values={"api_key": reference}, credential_info={}
    )

    async def load_after_the_block() -> bool:
        await block_ended.wait()
        _ = resolved_credentials((credential,))
        return reference in credential_hydration._PENDING_READS

    async with loading_with(None):
        late_load: Final = asyncio.ensure_future(load_after_the_block())
    block_ended.set()

    assert await asyncio.wait_for(late_load, timeout=10) is True
