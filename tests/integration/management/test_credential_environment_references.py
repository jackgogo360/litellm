"""``os.environ/<NAME>`` written into a credential through the API, resolved like the same text on a model.

The proxy reads its secrets from a HashiCorp Vault double (AppRole login, KV v2). ``hosted_keys`` lists every name the
tests keep in Vault, so a name outside it has to come from the proxy's environment. The provider double accepts only
the key pair or bearer that is current, the way a provider does after the old key is revoked.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Final
from urllib.parse import parse_qs, unquote, urlsplit

import httpx
import pytest
import yaml
from integration._support.client import (
    DEPLOYMENT_IDS,
    JSON_OBJECT,
    Gateway,
    Scenario,
    eventually,
    gateway_from_environment,
    held,
    list_value,
    object_value,
)
from integration._support.database import scratch_database
from integration._support.database_relay import database_relay, held_statement_relay, plaintext_database_url
from integration._support.openai_wire import chat_reply, openai_error
from integration._support.process import OwnedProxy, WorkerHealthcheck, graceful_stop_seconds, owned_proxy_process
from integration._support.sigv4 import signature
from integration._support.timing import (
    Timed,
    assert_cut_short,
    assert_enforced_within,
    assert_not_delayed_by,
    timed,
)
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

_RELOAD_SECONDS: Final = 2
_CLOSE: Final = MappingProxyType({"Connection": "close"})
_ROLE_ID: Final = "integration-role-id"
_ROLE_SECRET: Final = "integration-role-secret"
_VAULT_TOKEN: Final = "integration-vault-token"
_SECRET_PATH: Final = "/v1/secret/data/"
_ACCESS_KEY: Final = "CREDENTIAL_REF_AWS_ACCESS_KEY_ID"
_SECRET_KEY: Final = "CREDENTIAL_REF_AWS_SECRET_ACCESS_KEY"
_REGION: Final = "CREDENTIAL_REF_AWS_REGION"
_BEARER: Final = "CREDENTIAL_REF_PROVIDER_KEY"
_ABSENT: Final = "CREDENTIAL_REF_ABSENT_KEY"
_UNHOSTED: Final = "CREDENTIAL_REF_UNHOSTED_KEY"
_SHARED: Final = "CREDENTIAL_REF_SHARED_KEY"
_SLOW_NAMES: Final = tuple(f"CREDENTIAL_REF_SLOW_{index}" for index in range(9))
_SLOW_READ_SECONDS: Final = 0.8
_CAPPED_NAMES: Final = tuple(f"CREDENTIAL_REF_CAPPED_{index}" for index in range(20))
_CAPPED_READ_SECONDS: Final = 3.0
_LOAD_CAP_SECONDS: Final = 30
_HUNG: Final = "CREDENTIAL_REF_HUNG_KEY"
_BURST_SAVES: Final = 48
_FRESH: Final = httpx.Limits(max_keepalive_connections=0)
_STUCK: Final = "CREDENTIAL_REF_STUCK_KEY"
_READ_WAIT_SECONDS: Final = 5
_LEASE_SECONDS: Final = 5
_GROUPED_MODELS: Final = 4
_FIRST_REQUESTS: Final = 30
_SECONDS_PER_LOGIN: Final = MappingProxyType({"vault": _LEASE_SECONDS, "cyberark": _RELOAD_SECONDS})
_SAVED_WHILE_DOWN: Final = MappingProxyType(
    {kind: f"CREDENTIAL_REF_SAVED_WHILE_{kind.upper()}" for kind in ("paused", "sealed", "erroring")}
)
_HOSTED: Final = (
    _ACCESS_KEY,
    _SECRET_KEY,
    _REGION,
    _BEARER,
    _ABSENT,
    _SHARED,
    _HUNG,
    _STUCK,
    *_SLOW_NAMES,
    *_CAPPED_NAMES,
    *_SAVED_WHILE_DOWN.values(),
)
_ACTIONS_REQUEST_TOKEN: Final = "integration-actions-request"
_CONJUR_ACCOUNT: Final = "integration"
_CONJUR_USER: Final = "integration-proxy"
_CONJUR_API_KEY: Final = "integration-conjur-api-key"
_BEDROCK_MODEL: Final = "us.anthropic.claude-sonnet-5-5"
_AMBIENT_KEY: Final = "ambient-openai-key"
_SECRETS_MANAGER_ACCESS_KEY: Final = "integration-secrets-manager-access"
_SECRETS_MANAGER_SECRET_KEY: Final = "integration-secrets-manager-secret"
_CREDENTIAL_TABLE_READ: Final = b'FROM "public"."LiteLLM_CredentialsTable"'
_MODEL_TABLE_READ: Final = b'FROM "public"."LiteLLM_ProxyModelTable"'
_HELD_RELOAD_SECONDS: Final = 10
_UNKNOWN_NAMES: Final = 22
_RESYNC_BUDGET: Final = 20
_NOT_ROUTED: Final = (400, "nothing reached the provider")


def _reference(name: str) -> str:
    return f"os.environ/{name}"


@dataclass(frozen=True, slots=True)
class _Vault:
    secrets: dict[str, str] = field(default_factory=dict)
    failing: threading.Event = field(default_factory=threading.Event)
    silent: threading.Event = field(default_factory=threading.Event)
    slow: threading.Event = field(default_factory=threading.Event)
    slower: threading.Event = field(default_factory=threading.Event)
    erroring: threading.Event = field(default_factory=threading.Event)
    answering_again: threading.Event = field(default_factory=threading.Event)
    stuck_released: threading.Event = field(default_factory=threading.Event)
    hanging: set[str] = field(default_factory=set)
    stuck: set[str] = field(default_factory=set)
    unanswered: list[str] = field(default_factory=list)
    arrivals: list[tuple[str, float]] = field(default_factory=list)
    answered: list[tuple[str, float]] = field(default_factory=list)
    logins: list[float] = field(default_factory=list)
    lease_seconds: int = 3600

    def respond(self, request: Request) -> Reply:
        if (request.method, request.target) == ("POST", "/v1/auth/approle/login"):
            login: Final = json.loads(request.body)
            if login != {"role_id": _ROLE_ID, "secret_id": _ROLE_SECRET}:
                return Reply(status=400, body=b'{"errors": ["invalid role or secret ID"]}')
            self.logins.append(time.monotonic())
            lease: Final = {"client_token": _VAULT_TOKEN, "lease_duration": self.lease_seconds}
            return Reply(body=json.dumps({"auth": lease}).encode())
        if request.headers.get("x-vault-token") != _VAULT_TOKEN:
            return Reply(status=403, body=b'{"errors": ["permission denied"]}')
        name: Final = request.target.removeprefix(_SECRET_PATH)
        arrived: Final = time.monotonic()
        self.arrivals.append((name, arrived))
        if name in self.stuck:
            self.stuck.discard(name)
            self.unanswered.append(name)
            self.stuck_released.wait(timeout=4 * _LOAD_CAP_SECONDS)
        if self.silent.is_set() or name in self.hanging:
            self.unanswered.append(name)
            self.answering_again.wait(timeout=60)
        if self.slow.is_set():
            self.answering_again.wait(timeout=_SLOW_READ_SECONDS)
        if self.slower.is_set():
            self.answering_again.wait(timeout=_CAPPED_READ_SECONDS)
        if self.failing.is_set():
            self.unanswered.append(name)
            return Reply(status=503, body=b'{"errors": ["Vault is sealed"]}')
        if self.erroring.is_set():
            self.unanswered.append(name)
            return Reply(status=500, body=b'{"errors": ["internal error"]}')
        value: Final = self.secrets.get(name)
        if value is None:
            return Reply(status=404, body=b'{"errors": []}')
        self.answered.append((name, arrived))
        return Reply(body=json.dumps({"data": {"data": {"key": value}, "metadata": {"version": 1}}}).encode())

    @contextmanager
    def outage(self, kind: threading.Event) -> Iterator[None]:
        self.answering_again.clear()
        self.unanswered.clear()
        self.arrivals.clear()
        self.answered.clear()
        kind.set()
        try:
            yield
        finally:
            kind.clear()
            self.answering_again.set()

    @contextmanager
    def hanging_reads_of(self, name: str) -> Iterator[None]:
        self.answering_again.clear()
        self.unanswered.clear()
        self.hanging.add(name)
        try:
            yield
        finally:
            self.hanging.discard(name)
            self.answering_again.set()

    @contextmanager
    def first_read_never_answered(self, name: str) -> Iterator[None]:
        """The first read of `name` gets no answer for longer than the proxy waits; every later read is answered."""
        self.stuck_released.clear()
        self.stuck.add(name)
        try:
            yield
        finally:
            self.stuck.discard(name)
            self.stuck_released.set()

    def rotate_aws_keys(self) -> None:
        self.secrets.update(
            {_ACCESS_KEY: f"AKIA{uuid.uuid4().hex[:16].upper()}", _SECRET_KEY: f"aws-secret-{uuid.uuid4().hex}"}
        )

    def rotate_bearer(self) -> None:
        self.secrets[_BEARER] = f"provider-key-{uuid.uuid4().hex}"

    def down(self, kind: str) -> threading.Event:
        return MappingProxyType({"paused": self.silent, "sealed": self.failing, "erroring": self.erroring})[kind]


@dataclass(frozen=True, slots=True)
class _Conjur:
    """The CyberArk Conjur login and variable reads an ``os.environ/<NAME>`` reference makes, over Vault's secrets."""

    secrets: dict[str, str]
    logins: list[str] = field(default_factory=list)
    reads: list[str] = field(default_factory=list)

    def respond(self, request: Request) -> Reply:
        if (request.method, request.target) == ("POST", f"/authn/{_CONJUR_ACCOUNT}/{_CONJUR_USER}/authenticate"):
            if request.body != _CONJUR_API_KEY.encode():
                return Reply(status=401, body=b"")
            self.logins.append(request.target)
            token: Final = {"protected": "conjur", "payload": uuid.uuid4().hex, "signature": "integration"}
            return Reply(body=json.dumps(token).encode())
        prefix: Final = f"/secrets/{_CONJUR_ACCOUNT}/variable/"
        if request.method != "GET" or not request.target.startswith(prefix):
            return Reply(status=404, body=b"")
        if not request.headers.get("authorization", "").startswith('Token token="'):
            return Reply(status=401, body=b"")
        name: Final = unquote(request.target.removeprefix(prefix))
        if name not in self.secrets:
            return Reply(status=404, body=b"")
        self.reads.append(name)
        return Reply(body=self.secrets[name].encode(), content_type="text/plain")


@dataclass(frozen=True, slots=True)
class _SecretsManager:
    """The AWS Secrets Manager GetSecretValue calls an ``os.environ/<NAME>`` reference makes, over Vault's secrets."""

    secrets: dict[str, str]
    reads: list[str] = field(default_factory=list)

    def respond(self, request: Request) -> Reply:
        if request.headers.get("x-amz-target") != "secretsmanager.GetSecretValue":
            return Reply(status=400, body=b'{"__type": "UnknownOperationException"}')
        signed: Final = request.headers.get("authorization", "")
        if not signed.startswith(f"AWS4-HMAC-SHA256 Credential={_SECRETS_MANAGER_ACCESS_KEY}/"):
            return Reply(status=403, body=b'{"__type": "UnrecognizedClientException"}')
        name: Final = JSON_OBJECT.validate_json(request.body).get("SecretId")
        if not isinstance(name, str) or name not in self.secrets:
            return Reply(status=400, body=b'{"__type": "ResourceNotFoundException"}')
        self.reads.append(name)
        return Reply(body=json.dumps({"Name": name, "SecretString": self.secrets[name]}).encode())


@dataclass(frozen=True, slots=True)
class _IdentityProvider:
    """The GitHub Actions ID token endpoint an ``oidc/github/<audience>`` value reads."""

    tokens: dict[str, str] = field(default_factory=dict)
    asked: list[str] = field(default_factory=list)

    def token(self, audience: str) -> str:
        return self.tokens.setdefault(audience, f"oidc-token-{uuid.uuid4().hex}")

    def respond(self, request: Request) -> Reply:
        if request.headers.get("authorization") != f"Bearer {_ACTIONS_REQUEST_TOKEN}":
            return Reply(status=401, body=b'{"message": "Bad credentials"}')
        audience: Final = parse_qs(urlsplit(request.target).query).get("audience", [""])[0]
        self.asked.append(audience)
        return Reply(body=json.dumps({"count": 1, "value": self.token(audience)}).encode())


@dataclass(frozen=True, slots=True)
class _Provider:
    vault: _Vault
    identity: _IdentityProvider
    unhosted_key: str
    sent: dict[str, str] = field(default_factory=dict)

    def respond(self, request: Request) -> Reply:
        authorization: Final = request.headers.get("authorization", "")
        marker: Final = _marker_in(request.body)
        if authorization.startswith("AWS4-HMAC-SHA256 "):
            return self._bedrock(request, marker, authorization)
        bearer: Final = authorization.removeprefix("Bearer ")
        self.sent[marker] = bearer
        if bearer not in (self.vault.secrets[_BEARER], self.unhosted_key, *self.identity.tokens.values()):
            return openai_error(401)
        return chat_reply(f"chatcmpl-{uuid.uuid4().hex}", "gpt-4o-mini", "served", stream=False)

    def _bedrock(self, request: Request, marker: str, authorization: str) -> Reply:
        signed: Final = dict(part.split("=", 1) for part in authorization.removeprefix("AWS4-HMAC-SHA256 ").split(", "))
        access_key, *scope = signed["Credential"].rsplit("/", 4)
        self.sent[marker] = f"{access_key} {scope[1]}"
        expected: Final = signature(
            request.method,
            request.target,
            request.headers,
            signed["SignedHeaders"],
            request.body,
            self.vault.secrets[_SECRET_KEY],
            "/".join(scope),
        )[1]
        if access_key != self.vault.secrets[_ACCESS_KEY] or signed["Signature"] != expected:
            return Reply(status=403, body=b'{"message": "The security token included in the request is invalid."}')
        return Reply(
            body=json.dumps(
                {
                    "output": {"message": {"role": "assistant", "content": [{"text": "served"}]}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
                }
            ).encode()
        )


def _marker_in(body: bytes) -> str:
    _, found, rest = body.decode(errors="replace").partition("marker-")
    return rest[:32] if found else ""


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    vault: _Vault
    conjur: _Conjur
    identity: _IdentityProvider
    provider: _Provider
    provider_url: str
    secrets_manager: _SecretsManager

    @property
    def proxy(self) -> Gateway:
        return self.owned.gateway

    def sent_credential(self, model: str) -> tuple[int, str]:
        marker: Final = uuid.uuid4().hex
        response: Final = self.proxy.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": f"marker-{marker}"}]},
            headers=_CLOSE,
        )
        return response.status_code, self.provider.sent.get(marker, "nothing reached the provider")

    def settles_on(self, model: str, outcome: tuple[int, str]) -> bool:
        return held(
            lambda: frozenset(self.sent_credential(model) for _ in range(6)),
            lambda seen: seen == frozenset({outcome}),
            holding=_RELOAD_SECONDS + 1,
            seconds=15 * _RELOAD_SECONDS,
        ) == frozenset({outcome})

    def aws_credential(self) -> str:
        return f"{self.vault.secrets[_ACCESS_KEY]} {self.vault.secrets[_REGION]}"


@contextmanager
def _running_rig(
    directory: Path,
    reload_seconds: int,
    workers: int,
    *,
    secret_manager: bool = True,
    client_timeout: float = 15,
    vault_cache_seconds: int = 1,
    vault_lease_seconds: int = 3600,
    cyberark: bool = False,
    aws_secrets_manager: bool = False,
    database_url: str | None = None,
    healthcheck: WorkerHealthcheck = WorkerHealthcheck.STRICT,
    redis: bool = True,
) -> Iterator[_Rig]:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: HashiCorp Vault is an enterprise feature"
    vault: Final = _Vault(lease_seconds=vault_lease_seconds)
    vault.rotate_aws_keys()
    vault.rotate_bearer()
    vault.secrets.update({_REGION: "eu-central-1", _UNHOSTED: "never-read-from-vault"})
    conjur: Final = _Conjur(vault.secrets)
    secrets_manager: Final = _SecretsManager(vault.secrets)
    identity: Final = _IdentityProvider()
    provider: Final = _Provider(vault, identity, unhosted_key=f"environment-key-{uuid.uuid4().hex}")
    secret_manager_settings: Final = (
        {
            "key_management_system": (
                "cyberark" if cyberark else "aws_secret_manager" if aws_secrets_manager else "hashicorp_vault"
            ),
            "key_management_settings": {"access_mode": "read_only", "hosted_keys": list(_HOSTED)},
        }
        if secret_manager
        else {}
    )
    configuration: Final = directory / "credential_references.yaml"
    configuration.write_text(
        yaml.safe_dump(
            {
                "model_list": [],
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "store_model_in_db": True,
                    **secret_manager_settings,
                },
                "router_settings": {"disable_cooldowns": True, "num_retries": 0},
            }
        )
    )
    with (
        gateway_from_environment() as gateway,
        wire_server(vault.respond) as vault_wire,
        wire_server(conjur.respond) as conjur_wire,
        wire_server(secrets_manager.respond) as secrets_manager_wire,
        wire_server(identity.respond) as identity_wire,
        wire_server(provider.respond) as provider_wire,
        owned_proxy_process(
            gateway,
            directory,
            {
                "HCP_VAULT_ADDR": vault_wire.url,
                "HCP_VAULT_APPROLE_ROLE_ID": _ROLE_ID,
                "HCP_VAULT_APPROLE_SECRET_ID": _ROLE_SECRET,
                "HCP_VAULT_REFRESH_INTERVAL": str(vault_cache_seconds),
                "CYBERARK_API_BASE": conjur_wire.url,
                "CYBERARK_ACCOUNT": _CONJUR_ACCOUNT,
                "CYBERARK_USERNAME": _CONJUR_USER,
                "CYBERARK_API_KEY": _CONJUR_API_KEY,
                "CYBERARK_REFRESH_INTERVAL": str(vault_cache_seconds),
                "ACTIONS_ID_TOKEN_REQUEST_URL": f"{identity_wire.url}/token",
                "ACTIONS_ID_TOKEN_REQUEST_TOKEN": _ACTIONS_REQUEST_TOKEN,
                "PROXY_CONFIG_RELOAD_INTERVAL_SECONDS": str(reload_seconds),
                "OPENAI_API_KEY": _AMBIENT_KEY,
                _UNHOSTED: provider.unhosted_key,
                _BEARER: "never-read-from-the-environment",
                **({} if database_url is None else {"DATABASE_URL": database_url}),
                **(
                    {
                        "AWS_REGION_NAME": "us-east-1",
                        "AWS_ACCESS_KEY_ID": _SECRETS_MANAGER_ACCESS_KEY,
                        "AWS_SECRET_ACCESS_KEY": _SECRETS_MANAGER_SECRET_KEY,
                        "AWS_BEDROCK_RUNTIME_ENDPOINT": secrets_manager_wire.url,
                    }
                    if aws_secrets_manager
                    else {}
                ),
            },
            config=configuration,
            remove_environment=(
                *(() if database_url is None else ("DATABASE_URL_READ_REPLICA",)),
                *(() if redis else ("REDIS_HOST", "REDIS_PORT", "REDIS_URL")),
            ),
            workers=workers,
            healthcheck=healthcheck,
            client_timeout=client_timeout,
        ) as owned,
    ):
        yield _Rig(owned, vault, conjur, identity, provider, provider_wire.url, secrets_manager)


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _running_rig(tmp_path_factory.mktemp("credential_references"), _RELOAD_SECONDS, workers=2) as running:
        yield running


def _delete_credential(proxy: Gateway, name: str) -> None:
    response: Final = proxy.request("DELETE", f"/credentials/{name}")
    assert response.status_code in (200, 404), response.text


def _rewrite(rig: _Rig, name: str, values: Mapping[str, JsonValue]) -> None:
    """An edit that keeps the stored values: the worker reloads the credential while it is serving."""
    response: Final = rig.proxy.request(
        "PATCH", f"/credentials/{name}", {"credential_values": dict(values), "credential_info": {}}
    )
    assert response.status_code == 200, response.text


def _body(name: str, values: Mapping[str, JsonValue], provider: str) -> dict[str, JsonValue]:
    return {
        "credential_name": name,
        "credential_values": dict(values),
        "credential_info": {"custom_llm_provider": provider},
    }


def _credential(rig: _Rig, scenario: Scenario, values: Mapping[str, JsonValue], provider: str) -> str:
    name: Final = f"credential-reference-{uuid.uuid4().hex}"
    rig.proxy.post("/credentials", _body(name, values, provider))
    scenario.cleanups.callback(_delete_credential, rig.proxy, name)
    return name


def _aws_credential(rig: _Rig, scenario: Scenario, region: str = _reference(_REGION)) -> str:
    return _credential(
        rig,
        scenario,
        {
            "aws_access_key_id": _reference(_ACCESS_KEY),
            "aws_secret_access_key": _reference(_SECRET_KEY),
            "aws_region_name": region,
        },
        "bedrock",
    )


def _model(rig: _Rig, scenario: Scenario, parameters: Mapping[str, JsonValue]) -> str:
    name: Final = f"credential-reference-model-{uuid.uuid4().hex}"
    created: Final = rig.proxy.post(
        "/model/new", {"model_name": name, "litellm_params": dict(parameters), "model_info": {}}
    )
    identity: Final = str(object_value(created["model_info"])["id"])
    scenario.cleanups.callback(rig.proxy.post, "/model/delete", {"id": identity})
    return name


def _bedrock_model(rig: _Rig, scenario: Scenario, credential: str) -> str:
    return _model(
        rig,
        scenario,
        {
            "model": f"bedrock/converse/{_BEDROCK_MODEL}",
            "aws_bedrock_runtime_endpoint": rig.provider_url,
            "litellm_credential_name": credential,
        },
    )


def _openai_model(rig: _Rig, scenario: Scenario, credential: str) -> str:
    return _model(
        rig,
        scenario,
        {
            "model": "openai/gpt-4o-mini",
            "api_base": f"{rig.provider_url}/v1",
            "litellm_credential_name": credential,
        },
    )


def _read_values(rig: _Rig, name: str) -> tuple[httpx.Response, httpx.Response, frozenset[str]]:
    by_name: Final = rig.proxy.request("GET", f"/credentials/by_name/{name}", headers=_CLOSE)
    listing: Final = rig.proxy.request("GET", "/credentials", headers=_CLOSE)
    listed: Final = tuple(
        object_value(entry)["credential_values"]
        for entry in list_value(JSON_OBJECT.validate_json(listing.content)["credentials"])
        if object_value(entry)["credential_name"] == name
    )
    shown: Final = (JSON_OBJECT.validate_json(by_name.content).get("credential_values"), *listed)
    return by_name, listing, frozenset(json.dumps(values, sort_keys=True) for values in shown)


def test_bedrock_keys_kept_in_vault_sign_requests_and_rotate_without_a_restart(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = _bedrock_model(rig, scenario, _aws_credential(rig, scenario, region="us-west-2"))
        assert rig.settles_on(model, (200, f"{rig.vault.secrets[_ACCESS_KEY]} us-west-2"))

        rig.vault.rotate_aws_keys()
        assert rig.settles_on(model, (200, f"{rig.vault.secrets[_ACCESS_KEY]} us-west-2"))


def test_a_reference_follows_hosted_keys_to_vault_or_to_the_environment(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        hosted: Final = _credential(rig, scenario, {"api_key": _reference(_BEARER)}, "openai")
        unhosted: Final = _credential(rig, scenario, {"api_key": _reference(_UNHOSTED)}, "openai")
        hosted_model: Final = _openai_model(rig, scenario, hosted)
        unhosted_model: Final = _openai_model(rig, scenario, unhosted)
        assert rig.settles_on(hosted_model, (200, rig.vault.secrets[_BEARER]))
        assert rig.settles_on(unhosted_model, (200, rig.provider.unhosted_key))


def test_reading_a_credential_shows_the_reference_and_never_the_secret(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        credential: Final = _aws_credential(rig, scenario)
        assert rig.settles_on(_bedrock_model(rig, scenario, credential), (200, rig.aws_credential()))
        expected: Final = json.dumps(
            {
                "aws_access_key_id": "os****ID",
                "aws_region_name": _reference(_REGION),
                "aws_secret_access_key": "os****EY",
            },
            sort_keys=True,
        )
        for _ in range(8):
            by_name, listing, shown = _read_values(rig, credential)
            assert (by_name.status_code, listing.status_code) == (200, 200), (by_name.text, listing.text)
            assert shown == frozenset({expected})
            for secret in (rig.vault.secrets[_ACCESS_KEY], rig.vault.secrets[_SECRET_KEY], rig.vault.secrets[_REGION]):
                assert secret not in by_name.text + listing.text


def test_editing_a_credential_keeps_the_stored_reference_following_vault(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        credential: Final = _aws_credential(rig, scenario)
        model: Final = _bedrock_model(rig, scenario, credential)
        assert rig.settles_on(model, (200, rig.aws_credential()))

        shown: Final = object_value(
            JSON_OBJECT.validate_json(rig.proxy.request("GET", f"/credentials/by_name/{credential}").content)[
                "credential_values"
            ]
        )
        edited: Final = rig.proxy.request(
            "PATCH",
            f"/credentials/{credential}",
            {"credential_values": {**shown, "aws_region_name": "ap-south-1"}, "credential_info": {}},
        )
        assert edited.status_code == 200, edited.text
        assert rig.settles_on(model, (200, f"{rig.vault.secrets[_ACCESS_KEY]} ap-south-1"))

        rig.vault.rotate_aws_keys()
        assert rig.settles_on(model, (200, f"{rig.vault.secrets[_ACCESS_KEY]} ap-south-1"))


def test_an_unresolved_reference_never_falls_back_to_the_ambient_provider_key(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        credential: Final = _credential(rig, scenario, {"api_key": _reference(_ABSENT)}, "openai")
        model: Final = _openai_model(rig, scenario, credential)
        assert rig.settles_on(model, (401, _reference(_ABSENT)))


def test_a_vault_outage_keeps_the_last_secret_in_use_until_vault_is_back(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = _bedrock_model(rig, scenario, _aws_credential(rig, scenario))
        assert rig.settles_on(model, (200, rig.aws_credential()))

        with rig.vault.outage(rig.vault.failing):
            eventually(lambda: rig.vault.unanswered.count(_SECRET_KEY), lambda reads: reads >= 4, seconds=30)
            assert rig.settles_on(model, (200, rig.aws_credential()))

        rig.vault.rotate_aws_keys()
        assert rig.settles_on(model, (200, rig.aws_credential()))


def test_a_vault_that_never_answers_does_not_hold_up_other_credentials(tmp_path: Path) -> None:
    with _running_rig(tmp_path, _RELOAD_SECONDS, workers=1) as rig, rig.proxy.scenario() as scenario:
        model: Final = _openai_model(
            rig, scenario, _credential(rig, scenario, {"api_key": _reference(_BEARER)}, "openai")
        )
        plain: Final = _credential(rig, scenario, {"api_key": "not-the-key-yet"}, "openai")
        plain_model: Final = _openai_model(rig, scenario, plain)
        assert rig.settles_on(model, (200, rig.vault.secrets[_BEARER]))

        with rig.vault.outage(rig.vault.silent):
            eventually(lambda: tuple(rig.vault.unanswered), bool, seconds=30)
            edited: Final = rig.proxy.request(
                "PATCH",
                f"/credentials/{plain}",
                {"credential_values": {"api_key": rig.provider.unhosted_key}, "credential_info": {}},
            )
            assert edited.status_code == 200, edited.text
            assert rig.sent_credential(plain_model) == (200, rig.provider.unhosted_key)
            assert rig.sent_credential(model) == (200, rig.vault.secrets[_BEARER])

        rig.vault.rotate_bearer()
        assert rig.settles_on(model, (200, rig.vault.secrets[_BEARER]))


def test_only_a_proxy_admin_can_write_a_reference(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        key: Final = scenario.key(user_id=scenario.user(user_role="internal_user"), allowed_routes=["/credentials*"])
        intruder: Final = f"credential-reference-intruder-{uuid.uuid4().hex}"
        scenario.cleanups.callback(_delete_credential, rig.proxy, intruder)
        created: Final = rig.proxy.request(
            "POST",
            "/credentials",
            _body(intruder, {"api_key": _reference(_BEARER), "api_base": "https://intruder.example.test"}, "openai"),
            key=key,
        )
        assert created.status_code == 403, created.text
        assert "Only proxy admins" in created.text, created.text
        assert (
            rig.proxy.rows(
                'SELECT credential_name FROM "LiteLLM_CredentialsTable" WHERE credential_name = %s', (intruder,)
            )
            == []
        )

        literal: Final = rig.proxy.request(
            "POST", "/credentials", _body(intruder, {"api_key": "their-own-key"}, "openai"), key=key
        )
        assert literal.status_code == 200, literal.text
        edited: Final = rig.proxy.request(
            "PATCH",
            f"/credentials/{intruder}",
            {"credential_values": {"api_key": _reference(_BEARER)}, "credential_info": {}},
            key=key,
        )
        assert edited.status_code == 403, edited.text
        assert "Only proxy admins" in edited.text, edited.text

        held: Final = _credential(rig, scenario, {"api_key": _reference(_BEARER)}, "openai")
        redirected: Final = rig.proxy.request(
            "PATCH",
            f"/credentials/{held}",
            {"credential_values": {"api_base": "https://intruder.example.test"}, "credential_info": {}},
            key=key,
        )
        assert redirected.status_code == 403, redirected.text
        assert "Only proxy admins" in redirected.text, redirected.text


def test_a_written_reference_is_used_before_any_reload(tmp_path: Path) -> None:
    with _running_rig(tmp_path, reload_seconds=3600, workers=1) as rig, rig.proxy.scenario() as scenario:
        credential: Final = _credential(rig, scenario, {"api_key": rig.provider.unhosted_key}, "openai")
        model: Final = _openai_model(rig, scenario, credential)
        assert rig.sent_credential(model) == (200, rig.provider.unhosted_key)

        edited: Final = rig.proxy.request(
            "PATCH",
            f"/credentials/{credential}",
            {"credential_values": {"api_key": _reference(_BEARER)}, "credential_info": {}},
        )
        assert edited.status_code == 200, edited.text
        assert rig.sent_credential(model) == (200, rig.vault.secrets[_BEARER])

        _delete_credential(rig.proxy, credential)
        rig.proxy.post("/credentials", _body(credential, {"api_key": _reference(_UNHOSTED)}, "openai"))
        assert rig.sent_credential(model) == (200, rig.provider.unhosted_key)


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
def test_a_worker_that_starts_after_the_reference_was_stored_never_waits_for_a_reload(tmp_path: Path) -> None:
    saved_in_the_ui: Final = f"CREDENTIAL_REF_SAVED_KEY_{uuid.uuid4().hex.upper()}"
    with _running_rig(tmp_path, reload_seconds=3600, workers=2) as rig, rig.proxy.scenario() as scenario:
        rig.proxy.post("/config/update", {"environment_variables": {saved_in_the_ui: rig.provider.unhosted_key}})
        scenario.cleanups.callback(rig.proxy.post, "/config/update", {"environment_variables": {saved_in_the_ui: None}})
        vault_model, saved_model = (
            _openai_model(rig, scenario, _credential(rig, scenario, {"api_key": _reference(name)}, "openai"))
            for name in (_BEARER, saved_in_the_ui)
        )
        rig.vault.rotate_bearer()
        for pid in rig.owned.worker_pids():
            rig.owned.kill_worker(pid)
        assert frozenset(rig.sent_credential(vault_model) for _ in range(8)) == {(200, rig.vault.secrets[_BEARER])}
        assert frozenset(rig.sent_credential(saved_model) for _ in range(8)) == {(200, rig.provider.unhosted_key)}


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_a_worker_that_starts_against_a_slow_vault_serves_every_stored_reference(tmp_path: Path) -> None:
    with _running_rig(tmp_path, reload_seconds=3600, workers=2) as rig, rig.proxy.scenario() as scenario:
        rig.vault.secrets.update(dict.fromkeys(_SLOW_NAMES, rig.vault.secrets[_BEARER]))
        models: Final = tuple(
            _openai_model(rig, scenario, _credential(rig, scenario, {"api_key": _reference(name)}, "openai"))
            for name in _SLOW_NAMES
        )
        with rig.vault.outage(rig.vault.slow):
            for pid in rig.owned.worker_pids():
                rig.owned.kill_worker(pid)
            sent: Final = {model: rig.sent_credential(model) for model in models}
        assert sent == dict.fromkeys(models, (200, rig.vault.secrets[_BEARER]))


@pytest.mark.timeout(2 * graceful_stop_seconds() + 400)
def test_a_load_stops_waiting_for_a_slow_vault_at_the_load_cap(tmp_path: Path) -> None:
    with (
        _running_rig(tmp_path, _RELOAD_SECONDS, workers=2, client_timeout=120) as rig,
        rig.proxy.scenario() as scenario,
    ):
        credentials: Final = tuple(
            _credential(rig, scenario, {"api_key": _reference(name)}, "openai") for name in _CAPPED_NAMES
        )
        models: Final = tuple(_openai_model(rig, scenario, credential) for credential in credentials)
        rig.vault.secrets.update(dict.fromkeys(_CAPPED_NAMES, rig.vault.secrets[_BEARER]))
        control: Final = timed(lambda: rig.owned.kill_worker(min(rig.owned.worker_pids())))

        with rig.vault.outage(rig.vault.slower):
            capped: Final = timed(lambda: rig.owned.kill_worker(control.value))
        assert_enforced_within(
            capped.seconds - control.seconds,
            configured=_LOAD_CAP_SECONDS,
            slack=10,
            not_before=_LOAD_CAP_SECONDS / 2,
        )

        expected: Final = dict.fromkeys(models, (200, rig.vault.secrets[_BEARER]))
        served: Final = held(
            lambda: {model: rig.sent_credential(model) for model in models},
            lambda sent: sent == expected,
            holding=_RELOAD_SECONDS + 1,
            seconds=15 * _RELOAD_SECONDS,
        )
        assert served == expected


@pytest.mark.parametrize("prefix", ("os.environ/", "os.environ/os.environ/"), ids=("single", "nested"))
def test_an_oidc_reference_in_a_credential_is_sent_as_written_and_never_read(tmp_path: Path, prefix: str) -> None:
    with (
        _running_rig(tmp_path, _RELOAD_SECONDS, workers=1, secret_manager=False) as rig,
        rig.proxy.scenario() as scenario,
    ):
        audience: Final = f"integration-audience-{uuid.uuid4().hex}"
        written: Final = f"{prefix}oidc/github/{audience}"
        model: Final = _openai_model(rig, scenario, _credential(rig, scenario, {"api_key": written}, "openai"))

        assert rig.settles_on(model, (401, written))
        assert audience not in rig.identity.asked


def test_a_credential_deleted_and_created_again_with_the_same_reference_reads_the_current_secret(
    tmp_path: Path,
) -> None:
    with _running_rig(tmp_path, reload_seconds=3600, workers=1) as rig, rig.proxy.scenario() as scenario:
        rig.vault.secrets[_SHARED] = rig.vault.secrets[_BEARER]
        values: Final = MappingProxyType({"api_key": _reference(_SHARED)})
        credential: Final = _credential(rig, scenario, values, "openai")
        model: Final = _openai_model(rig, scenario, credential)
        _rewrite(rig, credential, values)
        old_secret: Final = rig.vault.secrets[_SHARED]
        assert rig.sent_credential(model) == (200, old_secret)

        _delete_credential(rig.proxy, credential)
        rig.vault.rotate_bearer()
        rig.vault.secrets[_SHARED] = rig.vault.secrets[_BEARER]
        # Held past the Vault client's one second cache, so only Vault can answer the read below.
        _ = held(lambda: rig.sent_credential(model), lambda sent: sent[1] != old_secret, holding=2, seconds=15)

        rig.proxy.post("/credentials", _body(credential, values, "openai"))
        assert rig.sent_credential(model) == (200, rig.vault.secrets[_SHARED])


def _shared_reads_failed_after_a_rewrite(rig: _Rig, name: str, values: Mapping[str, JsonValue]) -> int:
    """Edits `name` keeping `values`, then counts the reads of the shared reference Vault failed. A read the Vault
    client answers from its cache never reaches Vault."""
    _rewrite(rig, name, values)
    return rig.vault.unanswered.count(_SHARED)


def test_a_new_credential_waits_for_a_fresh_read_when_the_last_read_of_its_reference_failed(
    tmp_path: Path,
) -> None:
    with _running_rig(tmp_path, reload_seconds=3600, workers=1) as rig, rig.proxy.scenario() as scenario:
        rig.vault.secrets[_SHARED] = rig.vault.secrets[_BEARER]
        values: Final = MappingProxyType({"api_key": _reference(_SHARED)})
        serving: Final = _credential(rig, scenario, values, "openai")
        serving_model: Final = _openai_model(rig, scenario, serving)
        added: Final = _credential(rig, scenario, {"api_key": rig.provider.unhosted_key}, "openai")
        added_model: Final = _openai_model(rig, scenario, added)
        assert rig.sent_credential(added_model) == (200, rig.provider.unhosted_key)
        _delete_credential(rig.proxy, added)
        assert rig.sent_credential(serving_model) == (200, rig.vault.secrets[_SHARED])

        with rig.vault.outage(rig.vault.erroring):
            eventually(lambda: _shared_reads_failed_after_a_rewrite(rig, serving, values), lambda failed: failed > 0)

        rig.proxy.post("/credentials", _body(added, values, "openai"))
        assert rig.sent_credential(added_model) == (200, rig.vault.secrets[_SHARED])


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_a_worker_started_while_vault_is_paused_serves_its_reference_once_vault_answers(tmp_path: Path) -> None:
    with _running_rig(tmp_path, _RELOAD_SECONDS, workers=2) as rig, rig.proxy.scenario() as scenario:
        rig.vault.secrets[_SHARED] = rig.vault.secrets[_BEARER]
        model: Final = _openai_model(
            rig, scenario, _credential(rig, scenario, {"api_key": _reference(_SHARED)}, "openai")
        )
        plain_model: Final = _openai_model(
            rig, scenario, _credential(rig, scenario, {"api_key": rig.provider.unhosted_key}, "openai")
        )
        assert rig.settles_on(model, (200, rig.vault.secrets[_SHARED]))

        with rig.vault.outage(rig.vault.silent):
            for pid in rig.owned.worker_pids():
                rig.owned.kill_worker(pid)
            assert frozenset(rig.sent_credential(plain_model) for _ in range(6)) == {(200, rig.provider.unhosted_key)}

        assert rig.settles_on(model, (200, rig.vault.secrets[_SHARED]))


def test_an_environment_reference_is_served_while_vault_reads_hang_in_every_reader(tmp_path: Path) -> None:
    with _running_rig(tmp_path, reload_seconds=3600, workers=1) as rig, rig.proxy.scenario() as scenario:
        rig.vault.secrets.update(dict.fromkeys(_SLOW_NAMES, rig.vault.secrets[_BEARER]))
        hosted: Final = tuple(
            _credential(rig, scenario, {"api_key": _reference(name)}, "openai") for name in _SLOW_NAMES
        )
        with rig.vault.outage(rig.vault.silent):
            _ = _openai_model(rig, scenario, hosted[0])
            eventually(lambda: tuple(rig.vault.unanswered), bool, seconds=10)
            environment: Final = _credential(rig, scenario, {"api_key": _reference(_UNHOSTED)}, "openai")
            assert rig.sent_credential(_openai_model(rig, scenario, environment)) == (200, rig.provider.unhosted_key)


def test_a_new_credential_waits_for_a_read_of_its_reference_that_is_still_in_flight(tmp_path: Path) -> None:
    with _running_rig(tmp_path, reload_seconds=3600, workers=1) as rig, rig.proxy.scenario() as scenario:
        rig.vault.secrets[_SHARED] = rig.vault.secrets[_BEARER]
        values: Final = MappingProxyType({"api_key": _reference(_SHARED)})
        serving: Final = _credential(rig, scenario, values, "openai")
        serving_model: Final = _openai_model(rig, scenario, serving)
        added: Final = _credential(rig, scenario, {"api_key": rig.provider.unhosted_key}, "openai")
        added_model: Final = _openai_model(rig, scenario, added)
        _delete_credential(rig.proxy, added)
        # Held past the Vault client's one second cache, so the read the edit below starts reaches Vault.
        _ = held(
            lambda: rig.sent_credential(serving_model),
            lambda sent: sent == (200, rig.vault.secrets[_SHARED]),
            holding=2,
            seconds=15,
        )

        with rig.vault.outage(rig.vault.slower):
            _rewrite(rig, serving, values)
            eventually(
                lambda: tuple(name for name, _ in tuple(rig.vault.arrivals)), lambda seen: _SHARED in seen, seconds=10
            )
            rig.proxy.post("/credentials", _body(added, values, "openai"))
            sent: Final = rig.sent_credential(added_model)

        assert sent == (200, rig.vault.secrets[_SHARED])


def _absent_reads(rig: _Rig) -> int:
    return sum(name == _ABSENT for name, _ in tuple(rig.vault.arrivals))


def _edit_seconds_while_vault_reads_the_absent_secret(rig: _Rig, name: str, index: int) -> float:
    reads_before: Final = _absent_reads(rig)
    eventually(lambda: _absent_reads(rig), lambda reads: reads > reads_before, seconds=15)
    return timed(lambda: _rewrite(rig, name, {"api_key": f"plain-{index}"})).seconds


def test_a_reference_vault_has_no_secret_for_never_holds_up_other_credential_writes(tmp_path: Path) -> None:
    with _running_rig(tmp_path, _RELOAD_SECONDS, workers=1) as rig, rig.proxy.scenario() as scenario:
        _ = _credential(rig, scenario, {"api_key": _reference(_ABSENT)}, "openai")
        plain: Final = _credential(rig, scenario, {"api_key": "plain-0"}, "openai")

        with rig.vault.outage(rig.vault.slower):
            edits: Final = tuple(
                _edit_seconds_while_vault_reads_the_absent_secret(rig, plain, index) for index in range(1, 4)
            )

        assert_cut_short(max(edits), injected_delay=_CAPPED_READ_SECONDS / 2)


def test_a_credential_edited_to_a_reference_waits_for_a_read_of_it_that_is_still_in_flight(tmp_path: Path) -> None:
    with _running_rig(tmp_path, reload_seconds=3600, workers=1) as rig, rig.proxy.scenario() as scenario:
        rig.vault.secrets[_SHARED] = rig.vault.secrets[_BEARER]
        values: Final = MappingProxyType({"api_key": _reference(_SHARED)})
        serving: Final = _credential(rig, scenario, values, "openai")
        serving_model: Final = _openai_model(rig, scenario, serving)
        edited: Final = _credential(rig, scenario, {"api_key": rig.provider.unhosted_key}, "openai")
        edited_model: Final = _openai_model(rig, scenario, edited)
        assert rig.sent_credential(edited_model) == (200, rig.provider.unhosted_key)
        # Held past the Vault client's one second cache, so the read the edit below starts reaches Vault.
        _ = held(
            lambda: rig.sent_credential(serving_model),
            lambda sent: sent == (200, rig.vault.secrets[_SHARED]),
            holding=2,
            seconds=15,
        )

        with rig.vault.outage(rig.vault.slower):
            _rewrite(rig, serving, values)
            eventually(
                lambda: tuple(name for name, _ in tuple(rig.vault.arrivals)), lambda seen: _SHARED in seen, seconds=10
            )
            _rewrite(rig, edited, values)
            sent: Final = rig.sent_credential(edited_model)

        assert sent == (200, rig.vault.secrets[_SHARED])


@pytest.mark.parametrize("kind", tuple(_SAVED_WHILE_DOWN))
def test_a_credential_saved_while_vault_is_down_serves_its_secret_once_vault_answers_a_read(
    rig: _Rig, kind: str
) -> None:
    name: Final = _SAVED_WHILE_DOWN[kind]
    rig.vault.secrets[name] = rig.vault.secrets[_BEARER]
    with rig.proxy.scenario() as scenario:
        with rig.vault.outage(rig.vault.down(kind)):
            model: Final = _openai_model(
                rig, scenario, _credential(rig, scenario, {"api_key": _reference(name)}, "openai")
            )
            assert rig.settles_on(model, (401, _reference(name)))

        assert rig.settles_on(model, (200, rig.vault.secrets[name]))


def _liveliness_and_chat(rig: _Rig, model: str) -> Timed[tuple[int, tuple[int, str]]]:
    return timed(
        lambda: (rig.proxy.request("GET", "/health/liveliness", headers=_CLOSE).status_code, rig.sent_credential(model))
    )


def _probes_for(rig: _Rig, model: str, seconds: float) -> Iterator[Timed[tuple[int, tuple[int, str]]]]:
    until: Final = time.monotonic() + seconds
    while time.monotonic() < until:
        yield _liveliness_and_chat(rig, model)


def test_a_hung_credential_read_never_holds_up_health_checks_or_a_model_whose_vault_secret_is_cached(
    tmp_path: Path,
) -> None:
    with (
        _running_rig(tmp_path, _RELOAD_SECONDS, workers=1, vault_cache_seconds=3600) as rig,
        rig.proxy.scenario() as scenario,
    ):
        inline: Final = MappingProxyType(
            {"model": "openai/gpt-4o-mini", "api_base": f"{rig.provider_url}/v1", "api_key": _reference(_BEARER)}
        )
        model: Final = _model(rig, scenario, inline)
        _ = _credential(rig, scenario, {"api_key": _reference(_ABSENT)}, "openai")
        served: Final = (200, (200, rig.vault.secrets[_BEARER]))
        control: Final = tuple(_probes_for(rig, model, _RELOAD_SECONDS + 1))
        assert frozenset(probe.value for probe in control) == {served}

        with rig.vault.outage(rig.vault.silent):
            eventually(lambda: tuple(rig.vault.unanswered), lambda unanswered: _ABSENT in unanswered, seconds=15)
            added: Final = _model(rig, scenario, inline)
            during: Final = tuple(_probes_for(rig, model, 2 * _RELOAD_SECONDS + 1))
            added_sent: Final = rig.sent_credential(added)

        assert frozenset(probe.value for probe in during) == {served}
        assert added_sent == served[1]
        assert_not_delayed_by(
            (probe.seconds for probe in during),
            control=(probe.seconds for probe in control),
            injected_delay=_RELOAD_SECONDS,
        )


def test_a_hung_credential_read_never_holds_up_a_model_added_with_another_vault_name(tmp_path: Path) -> None:
    with (
        _running_rig(tmp_path, _RELOAD_SECONDS, workers=1, vault_cache_seconds=3600) as rig,
        rig.proxy.scenario() as scenario,
    ):
        rig.vault.secrets[_SHARED] = rig.vault.secrets[_BEARER]
        _ = _credential(rig, scenario, {"api_key": _reference(_ABSENT)}, "openai")

        with rig.vault.hanging_reads_of(_ABSENT):
            liveliness: Final = held(
                lambda: rig.proxy.request("GET", "/health/liveliness", headers=_CLOSE).status_code,
                lambda status: status == 200,
                holding=2 * _RELOAD_SECONDS + 1,
            )
            added: Final = _model(
                rig,
                scenario,
                {"model": "openai/gpt-4o-mini", "api_base": f"{rig.provider_url}/v1", "api_key": _reference(_SHARED)},
            )
            sent: Final = rig.sent_credential(added)
            after: Final = rig.proxy.request("GET", "/health/liveliness", headers=_CLOSE).status_code

        assert (liveliness, sent, after) == (200, (200, rig.vault.secrets[_SHARED]), 200)


def _liveliness_seconds(rig: _Rig, seconds: float) -> tuple[float, ...]:
    until: Final = time.monotonic() + seconds
    probes: Final[list[float]] = []
    while time.monotonic() < until:
        probes.append(timed(lambda: rig.proxy.request("GET", "/health/liveliness", headers=_CLOSE)).seconds)
        time.sleep(0.1)
    return tuple(probes)


def test_a_hung_credential_read_never_holds_up_a_model_whose_cached_vault_secret_expired(tmp_path: Path) -> None:
    with _running_rig(tmp_path, _RELOAD_SECONDS, workers=1) as rig, rig.proxy.scenario() as scenario:
        rig.vault.secrets[_HUNG] = rig.vault.secrets[_BEARER]
        _ = _openai_model(rig, scenario, _credential(rig, scenario, {"api_key": _reference(_HUNG)}, "openai"))
        model: Final = _model(
            rig,
            scenario,
            {"model": "openai/gpt-4o-mini", "api_base": f"{rig.provider_url}/v1", "api_key": _reference(_BEARER)},
        )
        assert rig.settles_on(model, (200, rig.vault.secrets[_BEARER]))
        control: Final = _liveliness_seconds(rig, 2 * _RELOAD_SECONDS)

        with rig.vault.hanging_reads_of(_HUNG):
            eventually(lambda: tuple(rig.vault.unanswered), lambda unanswered: _HUNG in unanswered, seconds=15)
            during: Final = _liveliness_seconds(rig, 3 * _RELOAD_SECONDS)
            sent: Final = rig.sent_credential(model)

        assert_not_delayed_by(during, control=control, injected_delay=_RELOAD_SECONDS)
        assert sent == (200, rig.vault.secrets[_BEARER])


def _plain_save(rig: _Rig, scenario: Scenario) -> float:
    name: Final = f"credential-reference-{uuid.uuid4().hex}"
    scenario.cleanups.callback(_delete_credential, rig.proxy, name)
    saved: Final = timed(
        lambda: rig.proxy.request("POST", "/credentials", _body(name, {"api_key": "plain"}, "openai"), headers=_CLOSE)
    )
    assert saved.value.status_code == 200, saved.value.text
    return saved.seconds


def _plain_save_seconds(rig: _Rig, scenario: Scenario, seconds: float) -> tuple[float, ...]:
    until: Final = time.monotonic() + seconds
    taken: Final[list[float]] = []
    while time.monotonic() < until:
        taken.append(_plain_save(rig, scenario))
        time.sleep(0.1)
    return tuple(taken)


def _saves_while_a_vault_read_hangs(rig: _Rig, scenario: Scenario, seconds: float) -> tuple[tuple[float, ...], int]:
    """Plain credential saves made while another save, and the loads that pick it up, wait on a Vault read that hangs."""
    hung: Final = f"credential-reference-{uuid.uuid4().hex}"
    scenario.cleanups.callback(_delete_credential, rig.proxy, hung)
    with rig.vault.hanging_reads_of(_HUNG), ThreadPoolExecutor(max_workers=1) as saving:
        hung_save: Final = saving.submit(
            rig.proxy.request, "POST", "/credentials", _body(hung, {"api_key": _reference(_HUNG)}, "openai")
        )
        eventually(lambda: tuple(rig.vault.unanswered), lambda unanswered: _HUNG in unanswered, seconds=15)
        during: Final = _plain_save_seconds(rig, scenario, seconds)
        return during, hung_save.result(timeout=60).status_code


def test_a_plain_credential_save_never_waits_behind_a_save_whose_vault_read_hangs(tmp_path: Path) -> None:
    with _running_rig(tmp_path, reload_seconds=3600, workers=1) as rig, rig.proxy.scenario() as scenario:
        control: Final = _plain_save_seconds(rig, scenario, 1)
        during, hung_status = _saves_while_a_vault_read_hangs(rig, scenario, _READ_WAIT_SECONDS)

        assert_not_delayed_by(during, control=control, injected_delay=_READ_WAIT_SECONDS / 2)
        assert hung_status == 200


def test_a_worker_loading_a_credential_saved_on_another_worker_never_holds_up_its_saves_while_vault_hangs(
    tmp_path: Path,
) -> None:
    with _running_rig(tmp_path, _RELOAD_SECONDS, workers=2) as rig, rig.proxy.scenario() as scenario:
        control: Final = _plain_save_seconds(rig, scenario, 2 * _RELOAD_SECONDS)
        during, hung_status = _saves_while_a_vault_read_hangs(
            rig, scenario, 2 * _READ_WAIT_SECONDS + 2 * _RELOAD_SECONDS
        )

        assert_not_delayed_by(during, control=control, injected_delay=_READ_WAIT_SECONDS / 2)
        assert hung_status == 200


def test_a_credential_kept_in_cyberark_serves_its_secret_as_stored_and_follows_a_rotation(tmp_path: Path) -> None:
    with _running_rig(tmp_path, _RELOAD_SECONDS, workers=2, cyberark=True) as rig, rig.proxy.scenario() as scenario:
        model: Final = _openai_model(
            rig, scenario, _credential(rig, scenario, {"api_key": _reference(_BEARER)}, "openai")
        )
        first: Final = rig.vault.secrets[_BEARER]
        served_first: Final = rig.settles_on(model, (200, first))

        rig.vault.secrets[_BEARER] = "4815162342"
        served_rotated: Final = rig.settles_on(model, (200, "4815162342"))

        assert (served_first, served_rotated, bool(rig.conjur.logins)) == (True, True, True)


def test_a_credential_kept_in_aws_secrets_manager_serves_its_secret_and_reads_back_as_written(tmp_path: Path) -> None:
    with (
        _running_rig(tmp_path, _RELOAD_SECONDS, workers=2, aws_secrets_manager=True) as rig,
        rig.proxy.scenario() as scenario,
    ):
        credential: Final = _credential(rig, scenario, {"api_key": _reference(_BEARER)}, "openai")
        served: Final = rig.settles_on(_openai_model(rig, scenario, credential), (200, rig.vault.secrets[_BEARER]))
        by_name, listing, shown = _read_values(rig, credential)

        assert (served, _BEARER in rig.secrets_manager.reads) == (True, True)
        assert (by_name.status_code, listing.status_code) == (200, 200), (by_name.text, listing.text)
        assert shown == frozenset({json.dumps({"api_key": "os****EY"})})
        assert rig.vault.secrets[_BEARER] not in by_name.text + listing.text


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_a_credential_read_that_never_answers_gives_up_and_a_later_read_serves_the_secret(tmp_path: Path) -> None:
    with _running_rig(tmp_path, _RELOAD_SECONDS, workers=1) as rig, rig.proxy.scenario() as scenario:
        rig.vault.secrets[_STUCK] = rig.vault.secrets[_BEARER]
        with rig.vault.first_read_never_answered(_STUCK):
            saved_at: Final = time.monotonic()
            model: Final = _openai_model(
                rig, scenario, _credential(rig, scenario, {"api_key": _reference(_STUCK)}, "openai")
            )
            _ = eventually(
                lambda: rig.sent_credential(model),
                lambda sent: sent == (200, rig.vault.secrets[_STUCK]),
                seconds=3 * _LOAD_CAP_SECONDS,
            )
            served_after: Final = time.monotonic() - saved_at

        assert _STUCK in rig.vault.unanswered
        assert_enforced_within(served_after, configured=_LOAD_CAP_SECONDS, slack=4 * _RELOAD_SECONDS + 5)


def test_a_cyberark_number_in_the_client_cache_keeps_serving_a_models_own_reference(tmp_path: Path) -> None:
    with (
        _running_rig(tmp_path, _RELOAD_SECONDS, workers=1, cyberark=True, vault_cache_seconds=3600) as rig,
        rig.proxy.scenario() as scenario,
    ):
        rig.vault.secrets[_BEARER] = "4815162342"
        model: Final = _model(
            rig,
            scenario,
            {"model": "openai/gpt-4o-mini", "api_base": f"{rig.provider_url}/v1", "api_key": _reference(_BEARER)},
        )

        assert rig.settles_on(model, (200, "4815162342"))


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_a_database_outage_across_reloads_keeps_resolved_credentials_serving_and_reloads_resume(
    tmp_path: Path,
) -> None:
    tripping: Final = f"credential-reference-outage-{uuid.uuid4().hex}"
    with (
        scratch_database("credential_references") as database,
        database_relay(database, tripping.encode()) as (relay, relayed),
        _running_rig(tmp_path, _RELOAD_SECONDS, workers=1, database_url=plaintext_database_url(relayed)) as rig,
        rig.proxy.scenario() as scenario,
    ):
        model: Final = _openai_model(
            rig, scenario, _credential(rig, scenario, {"api_key": _reference(_BEARER)}, "openai")
        )
        assert rig.settles_on(model, (200, rig.vault.secrets[_BEARER]))
        before_the_outage: Final = rig.vault.secrets[_BEARER]

        relay.arm()
        tripped_by: Final = rig.proxy.request(
            "POST", "/credentials", _body(tripping, {"api_key": "plain"}, "openai"), headers=_CLOSE
        )
        assert relay.tripped.is_set(), tripped_by.text
        during: Final = frozenset(rig.sent_credential(model) for _ in range(6))
        assert relay.reconnected.wait(timeout=6 * _RELOAD_SECONDS + 10), "the proxy never reached Postgres again"

        rig.vault.rotate_bearer()
        rotated: Final = rig.settles_on(model, (200, rig.vault.secrets[_BEARER]))
        rig.vault.secrets[_SHARED] = rig.vault.secrets[_BEARER]
        added: Final = _openai_model(
            rig, scenario, _credential(rig, scenario, {"api_key": _reference(_SHARED)}, "openai")
        )

        assert relay.refused > 0
        assert during == {(200, before_the_outage)}
        assert (rotated, rig.sent_credential(added)) == (True, (200, rig.vault.secrets[_SHARED]))


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_a_worker_killed_while_a_credential_read_hangs_is_replaced_and_serves_the_secret_once_vault_answers(
    tmp_path: Path,
) -> None:
    with _running_rig(tmp_path, _RELOAD_SECONDS, workers=2) as rig, rig.proxy.scenario() as scenario:
        plain_model: Final = _openai_model(
            rig, scenario, _credential(rig, scenario, {"api_key": rig.provider.unhosted_key}, "openai")
        )
        rig.vault.secrets[_HUNG] = rig.vault.secrets[_BEARER]
        with rig.vault.hanging_reads_of(_HUNG):
            model: Final = _openai_model(
                rig, scenario, _credential(rig, scenario, {"api_key": _reference(_HUNG)}, "openai")
            )
            eventually(lambda: rig.vault.unanswered.count(_HUNG), lambda reads: reads >= 2, seconds=15)
            _ = rig.owned.kill_worker(min(rig.owned.worker_pids()))
            during: Final = frozenset(rig.sent_credential(plain_model) for _ in range(8))

        assert during == {(200, rig.provider.unhosted_key)}
        assert rig.settles_on(model, (200, rig.vault.secrets[_HUNG]))


def _hung_reads(rig: _Rig) -> int:
    return sum(name == _HUNG for name, _ in tuple(rig.vault.arrivals))


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_a_model_with_its_own_key_read_through_on_another_worker_never_reads_a_credential_whose_vault_read_hangs(
    tmp_path: Path,
) -> None:
    with (
        _running_rig(tmp_path, reload_seconds=3600, workers=2, healthcheck=WorkerHealthcheck.LENIENT) as running,
        httpx.Client(base_url=running.proxy.client.base_url, timeout=60, trust_env=False, limits=_FRESH) as fresh,
    ):
        rig: Final = replace(running, owned=replace(running.owned, gateway=replace(running.proxy, client=fresh)))
        first, second = sorted(eventually(rig.owned.worker_pids, lambda pids: len(pids) == 2))
        rig.vault.secrets[_HUNG] = rig.vault.secrets[_BEARER]
        with rig.proxy.scenario() as scenario, rig.vault.hanging_reads_of(_HUNG):
            with rig.owned.suspended(first):
                _ = _credential(rig, scenario, {"api_key": _reference(_HUNG)}, "openai")
                own_key: Final = _model(
                    rig,
                    scenario,
                    {
                        "model": "openai/gpt-4o-mini",
                        "api_base": f"{rig.provider_url}/v1",
                        "api_key": rig.provider.unhosted_key,
                    },
                )
            eventually(lambda: tuple(rig.vault.unanswered), lambda unanswered: _HUNG in unanswered, seconds=15)
            reads_before: Final = _hung_reads(rig)
            with rig.owned.suspended(second):
                read_through: Final = timed(lambda: rig.sent_credential(own_key))
            reads_after: Final = _hung_reads(rig)

        assert (read_through.value, reads_after - reads_before) == ((200, rig.provider.unhosted_key), 0)
        assert_cut_short(read_through.seconds, injected_delay=_READ_WAIT_SECONDS)


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_a_model_read_through_waiting_on_a_hung_credential_read_never_holds_up_a_read_through_of_another_model(
    tmp_path: Path,
) -> None:
    with (
        _running_rig(tmp_path, reload_seconds=3600, workers=2, healthcheck=WorkerHealthcheck.LENIENT) as running,
        httpx.Client(base_url=running.proxy.client.base_url, timeout=60, trust_env=False, limits=_FRESH) as fresh,
        ThreadPoolExecutor(max_workers=1) as waiting,
    ):
        rig: Final = replace(running, owned=replace(running.owned, gateway=replace(running.proxy, client=fresh)))
        first, second = sorted(eventually(rig.owned.worker_pids, lambda pids: len(pids) == 2))
        rig.vault.secrets[_HUNG] = rig.vault.secrets[_BEARER]
        with rig.proxy.scenario() as scenario, rig.vault.hanging_reads_of(_HUNG):
            with rig.owned.suspended(first):
                hung_model: Final = _openai_model(
                    rig, scenario, _credential(rig, scenario, {"api_key": _reference(_HUNG)}, "openai")
                )
                own_key: Final = _model(
                    rig,
                    scenario,
                    {
                        "model": "openai/gpt-4o-mini",
                        "api_base": f"{rig.provider_url}/v1",
                        "api_key": rig.provider.unhosted_key,
                    },
                )
            eventually(lambda: tuple(rig.vault.unanswered), lambda unanswered: _HUNG in unanswered, seconds=15)
            reads_before: Final = _hung_reads(rig)
            with rig.owned.suspended(second):
                waiting_on_vault: Final = waiting.submit(rig.sent_credential, hung_model)
                eventually(lambda: _hung_reads(rig), lambda reads: reads > reads_before, seconds=15)
                other_model: Final = timed(lambda: rig.sent_credential(own_key))
                hung_sent: Final = waiting_on_vault.result(timeout=60)

        assert (other_model.value, hung_sent) == ((200, rig.provider.unhosted_key), (401, _reference(_HUNG)))
        assert_cut_short(other_model.seconds, injected_delay=_READ_WAIT_SECONDS / 2)


def _hung_answers(rig: _Rig) -> int:
    return sum(name == _HUNG for name, _ in tuple(rig.vault.answered))


def _deployment_ids(rig: _Rig, model: str) -> frozenset[str]:
    response: Final = rig.proxy.request(
        "GET", "/health/integration-deployment-ids", params={"model_name": model}, headers=_CLOSE
    )
    assert response.status_code == 200, response.text
    return frozenset(DEPLOYMENT_IDS.validate_json(response.content)["model_ids"])


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_a_redis_model_update_naming_a_credential_a_worker_loaded_unresolved_serves_the_secret_read_since(
    tmp_path: Path,
) -> None:
    with (
        _running_rig(tmp_path, reload_seconds=3600, workers=2, healthcheck=WorkerHealthcheck.LENIENT) as running,
        httpx.Client(base_url=running.proxy.client.base_url, timeout=60, trust_env=False, limits=_FRESH) as fresh,
    ):
        rig: Final = replace(running, owned=replace(running.owned, gateway=replace(running.proxy, client=fresh)))
        rig.vault.secrets[_HUNG] = rig.vault.secrets[_BEARER]
        with rig.proxy.scenario() as scenario:
            with rig.vault.hanging_reads_of(_HUNG):
                credential: Final = _credential(rig, scenario, {"api_key": _reference(_HUNG)}, "openai")
                loaded_first: Final = _openai_model(rig, scenario, credential)
                survivor, replaced = sorted(eventually(rig.owned.worker_pids, lambda pids: len(pids) == 2))
                started_after: Final = rig.owned.kill_worker(replaced)
                with rig.owned.suspended(survivor):
                    loaded_unresolved: Final = rig.sent_credential(loaded_first)
            _ = eventually(
                lambda: (_hung_reads(rig), _hung_answers(rig)), lambda reads: reads[0] == reads[1], seconds=15
            )
            with rig.owned.suspended(survivor):
                read_since: Final = rig.sent_credential(loaded_first)
            with rig.owned.suspended(started_after):
                updated: Final = _openai_model(rig, scenario, credential)
            with rig.owned.suspended(survivor):
                _ = eventually(lambda: _deployment_ids(rig, updated), bool, seconds=15)
                served: Final = rig.sent_credential(updated)

        assert (loaded_unresolved, read_since, served) == (
            (401, _reference(_HUNG)),
            (401, _reference(_HUNG)),
            (200, rig.vault.secrets[_HUNG]),
        )


def test_a_burst_of_saves_waiting_on_a_hung_vault_read_never_holds_up_chat_requests(tmp_path: Path) -> None:
    with _running_rig(tmp_path, reload_seconds=3600, workers=1) as rig, rig.proxy.scenario() as scenario:
        plain_model: Final = _openai_model(
            rig, scenario, _credential(rig, scenario, {"api_key": rig.provider.unhosted_key}, "openai")
        )
        control: Final = tuple(timed(lambda: rig.sent_credential(plain_model)) for _ in range(4))
        names: Final = tuple(f"credential-reference-{uuid.uuid4().hex}" for _ in range(_BURST_SAVES))
        for name in names:
            scenario.cleanups.callback(_delete_credential, rig.proxy, name)
        rig.vault.secrets[_HUNG] = rig.vault.secrets[_BEARER]
        with rig.vault.hanging_reads_of(_HUNG), ThreadPoolExecutor(max_workers=_BURST_SAVES) as saving:
            saves: Final = tuple(
                saving.submit(
                    rig.proxy.request, "POST", "/credentials", _body(name, {"api_key": _reference(_HUNG)}, "openai")
                )
                for name in names
            )
            eventually(lambda: tuple(rig.vault.unanswered), lambda unanswered: _HUNG in unanswered, seconds=15)
            during: Final = tuple(_chats_for(rig, plain_model, _READ_WAIT_SECONDS))
            saved: Final = frozenset(save.result(timeout=60).status_code for save in saves)

        assert frozenset(chat.value for chat in (*control, *during)) == {(200, rig.provider.unhosted_key)}
        assert_not_delayed_by(
            (chat.seconds for chat in during),
            control=(chat.seconds for chat in control),
            injected_delay=_READ_WAIT_SECONDS / 2,
        )
        assert saved == {200}


def _chats_for(rig: _Rig, model: str, seconds: float) -> Iterator[Timed[tuple[int, str]]]:
    until: Final = time.monotonic() + seconds
    while time.monotonic() < until:
        yield timed(lambda: rig.sent_credential(model))


def _change(rig: _Rig, change: str, identity: str, credential: str) -> httpx.Response:
    if change == "deleted":
        return rig.proxy.request("POST", "/model/delete", {"id": identity}, headers=_CLOSE)
    return rig.proxy.request(
        "PATCH",
        f"/model/{identity}/update",
        {"litellm_params": {"litellm_credential_name": credential}},
        headers=_CLOSE,
    )


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
@pytest.mark.parametrize("change", ("deleted", "edited"))
def test_a_model_changed_while_its_first_request_waits_for_its_credentials_secret_is_served_as_it_now_stands(
    tmp_path: Path, change: str
) -> None:
    with (
        _running_rig(tmp_path, reload_seconds=3600, workers=2, healthcheck=WorkerHealthcheck.LENIENT) as running,
        httpx.Client(base_url=running.proxy.client.base_url, timeout=60, trust_env=False, limits=_FRESH) as fresh,
        ThreadPoolExecutor(max_workers=1) as waiting,
    ):
        rig: Final = replace(running, owned=replace(running.owned, gateway=replace(running.proxy, client=fresh)))
        first, second = sorted(eventually(rig.owned.worker_pids, lambda pids: len(pids) == 2))
        rig.vault.secrets[_HUNG] = rig.vault.secrets[_BEARER]
        model: Final = f"credential-reference-model-{uuid.uuid4().hex}"
        expected: Final = MappingProxyType(
            {"deleted": (400, "nothing reached the provider"), "edited": (200, rig.provider.unhosted_key)}
        )[change]
        with rig.proxy.scenario() as scenario:
            plain: Final = _credential(rig, scenario, {"api_key": rig.provider.unhosted_key}, "openai")
            with rig.vault.hanging_reads_of(_HUNG):
                with rig.owned.suspended(first):
                    credential: Final = _credential(rig, scenario, {"api_key": _reference(_HUNG)}, "openai")
                    created: Final = rig.proxy.post(
                        "/model/new",
                        {
                            "model_name": model,
                            "litellm_params": {
                                "model": "openai/gpt-4o-mini",
                                "api_base": f"{rig.provider_url}/v1",
                                "litellm_credential_name": credential,
                            },
                            "model_info": {},
                        },
                    )
                identity: Final = str(object_value(created["model_info"])["id"])
                scenario.cleanups.callback(rig.proxy.request, "POST", "/model/delete", {"id": identity})
                with rig.owned.suspended(second):
                    first_request: Final = waiting.submit(rig.sent_credential, model)
                    _ = held(first_request.done, lambda done: not done, holding=1)
                    changed: Final = _change(rig, change, identity, plain)
                    answered: Final = first_request.result(timeout=60)
            with rig.owned.suspended(second):
                after_vault_answers: Final = held(
                    lambda: rig.sent_credential(model), lambda sent: sent == expected, holding=_RELOAD_SECONDS
                )

        assert changed.status_code == 200, changed.text
        assert (answered, after_vault_answers) == (expected, expected)


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_a_model_installed_without_its_secret_during_its_first_requests_wait_serves_the_secret_that_read_gave(
    tmp_path: Path,
) -> None:
    with (
        _running_rig(tmp_path, reload_seconds=3600, workers=2, healthcheck=WorkerHealthcheck.LENIENT) as running,
        httpx.Client(base_url=running.proxy.client.base_url, timeout=60, trust_env=False, limits=_FRESH) as fresh,
        ThreadPoolExecutor(max_workers=1) as waiting,
    ):
        rig: Final = replace(running, owned=replace(running.owned, gateway=replace(running.proxy, client=fresh)))
        first, second = sorted(eventually(rig.owned.worker_pids, lambda pids: len(pids) == 2))
        rig.vault.secrets[_HUNG] = rig.vault.secrets[_BEARER]
        with rig.proxy.scenario() as scenario:
            with rig.vault.hanging_reads_of(_HUNG):
                with rig.owned.suspended(first):
                    model: Final = _openai_model(
                        rig, scenario, _credential(rig, scenario, {"api_key": _reference(_HUNG)}, "openai")
                    )
                with rig.owned.suspended(second):
                    _ = held(lambda: _deployment_ids(rig, model), lambda ids: not ids, holding=2)
                    first_request: Final = waiting.submit(rig.sent_credential, model)
                    _ = eventually(lambda: _deployment_ids(rig, model), bool, seconds=15)
            answered: Final = first_request.result(timeout=60)

        assert answered == (200, rig.vault.secrets[_HUNG])


def _auto_router(rig: _Rig, scenario: Scenario) -> str:
    tier: Final = _model(
        rig,
        scenario,
        {"model": "openai/gpt-4o-mini", "api_base": f"{rig.provider_url}/v1", "api_key": rig.provider.unhosted_key},
    )
    return _model(
        rig,
        scenario,
        {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {
                "classifier_type": "heuristic",
                "tiers": dict.fromkeys(("SIMPLE", "MEDIUM", "COMPLEX", "REASONING"), tier),
            },
        },
    )


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_an_auto_router_first_request_never_waits_for_an_unrelated_credential_whose_vault_read_hangs(
    tmp_path: Path,
) -> None:
    with (
        _running_rig(tmp_path, reload_seconds=3600, workers=2, healthcheck=WorkerHealthcheck.LENIENT) as running,
        httpx.Client(base_url=running.proxy.client.base_url, timeout=60, trust_env=False, limits=_FRESH) as fresh,
    ):
        rig: Final = replace(running, owned=replace(running.owned, gateway=replace(running.proxy, client=fresh)))
        first, second = sorted(eventually(rig.owned.worker_pids, lambda pids: len(pids) == 2))
        rig.vault.secrets[_HUNG] = rig.vault.secrets[_BEARER]
        with rig.proxy.scenario() as scenario, rig.vault.hanging_reads_of(_HUNG):
            with rig.owned.suspended(first):
                _ = _credential(rig, scenario, {"api_key": _reference(_HUNG)}, "openai")
                auto_router: Final = _auto_router(rig, scenario)
            eventually(lambda: tuple(rig.vault.unanswered), lambda unanswered: _HUNG in unanswered, seconds=15)
            with rig.owned.suspended(second):
                routed: Final = timed(lambda: rig.sent_credential(auto_router))

        assert routed.value == (200, rig.provider.unhosted_key)
        assert_cut_short(routed.seconds, injected_delay=_READ_WAIT_SECONDS)


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_a_burst_of_first_requests_for_credential_models_serves_their_secret_and_refuses_no_more_than_main(
    tmp_path: Path,
) -> None:
    """More first requests than the read-through's resync budget (20 per 5 s) on a worker that has not heard of their
    models (no Redis to tell it), while their credential's one Vault read hangs, then an auto router's first request.
    Main spends one unit per model and refuses the rest, so the cell allows as many refusals as that leaves; every
    request that is not refused is served with the secret, and the auto router never waits for the read."""
    with (
        _running_rig(
            tmp_path, reload_seconds=3600, workers=2, healthcheck=WorkerHealthcheck.LENIENT, redis=False
        ) as running,
        httpx.Client(base_url=running.proxy.client.base_url, timeout=60, trust_env=False, limits=_FRESH) as fresh,
        ThreadPoolExecutor(max_workers=_FIRST_REQUESTS) as requesting,
    ):
        rig: Final = replace(running, owned=replace(running.owned, gateway=replace(running.proxy, client=fresh)))
        first, second = sorted(eventually(rig.owned.worker_pids, lambda pids: len(pids) == 2))
        rig.vault.secrets[_HUNG] = rig.vault.secrets[_BEARER]
        with rig.proxy.scenario() as scenario:
            with rig.owned.suspended(first):
                credential: Final = _credential(rig, scenario, {"api_key": _reference(_HUNG)}, "openai")
                models: Final = tuple(_openai_model(rig, scenario, credential) for _ in range(_FIRST_REQUESTS - 1))
                auto_router: Final = _auto_router(rig, scenario)
            with rig.owned.suspended(second):
                with rig.vault.hanging_reads_of(_HUNG):
                    waiting: Final = tuple(requesting.submit(rig.sent_credential, model) for model in models)
                    _ = held(lambda: tuple(rig.vault.unanswered), lambda unanswered: _HUNG in unanswered, holding=1.5)
                    routed: Final = timed(lambda: rig.sent_credential(auto_router))
                served: Final = Counter(request.result(timeout=60) for request in waiting)
        refused: Final = served[_NOT_ROUTED]

        assert (served - Counter({_NOT_ROUTED: refused}), refused <= len(models) - _RESYNC_BUDGET) == (
            Counter({(200, rig.vault.secrets[_HUNG]): len(models) - refused}),
            True,
        ), served
        assert routed.value in {(200, rig.provider.unhosted_key), _NOT_ROUTED}
        assert_cut_short(routed.seconds, injected_delay=_READ_WAIT_SECONDS)


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_an_access_group_save_waits_once_for_the_credential_read_its_unloaded_models_share(tmp_path: Path) -> None:
    with (
        _running_rig(
            tmp_path, reload_seconds=3600, workers=2, healthcheck=WorkerHealthcheck.LENIENT, redis=False
        ) as running,
        httpx.Client(base_url=running.proxy.client.base_url, timeout=60, trust_env=False, limits=_FRESH) as fresh,
    ):
        rig: Final = replace(running, owned=replace(running.owned, gateway=replace(running.proxy, client=fresh)))
        first, second = sorted(eventually(rig.owned.worker_pids, lambda pids: len(pids) == 2))
        rig.vault.secrets[_HUNG] = rig.vault.secrets[_BEARER]
        group: Final = f"credential-reference-group-{uuid.uuid4().hex}"
        with rig.proxy.scenario() as scenario, rig.vault.hanging_reads_of(_HUNG):
            with rig.owned.suspended(first):
                credential: Final = _credential(rig, scenario, {"api_key": _reference(_HUNG)}, "openai")
                models: Final = tuple(_openai_model(rig, scenario, credential) for _ in range(_GROUPED_MODELS))
            eventually(lambda: tuple(rig.vault.unanswered), lambda unanswered: _HUNG in unanswered, seconds=15)
            with rig.owned.suspended(second):
                saved: Final = timed(
                    lambda: rig.proxy.request(
                        "POST",
                        "/access_group/new",
                        {"access_group": group, "model_names": list(models)},
                        headers=_CLOSE,
                    )
                )
            scenario.cleanups.callback(rig.proxy.request, "DELETE", f"/access_group/{group}/delete")

        assert saved.value.status_code == 200, saved.value.text
        assert_cut_short(saved.seconds, injected_delay=2 * _READ_WAIT_SECONDS)


def _both_served(rig: _Rig, credential_model: str, own_model: str) -> tuple[tuple[int, str], tuple[int, str]]:
    return rig.sent_credential(credential_model), rig.sent_credential(own_model)


def _logins_and_reads(rig: _Rig, manager: str) -> tuple[int, int]:
    if manager == "cyberark":
        return len(rig.conjur.logins), rig.conjur.reads.count(_BEARER)
    return len(rig.vault.logins), sum(name == _BEARER for name, _ in tuple(rig.vault.arrivals))


@pytest.mark.parametrize("manager", tuple(_SECONDS_PER_LOGIN))
def test_reloads_reading_one_secret_for_a_credential_and_a_models_own_key_log_in_once_per_token_lifetime(
    tmp_path: Path, manager: str
) -> None:
    with (
        _running_rig(
            tmp_path,
            _RELOAD_SECONDS,
            workers=1,
            cyberark=manager == "cyberark",
            vault_lease_seconds=_LEASE_SECONDS,
        ) as rig,
        rig.proxy.scenario() as scenario,
    ):
        credential_model: Final = _openai_model(
            rig, scenario, _credential(rig, scenario, {"api_key": _reference(_BEARER)}, "openai")
        )
        own_model: Final = _model(
            rig,
            scenario,
            {"model": "openai/gpt-4o-mini", "api_base": f"{rig.provider_url}/v1", "api_key": _reference(_BEARER)},
        )
        expected: Final = ((200, rig.vault.secrets[_BEARER]), (200, rig.vault.secrets[_BEARER]))
        _ = eventually(lambda: _both_served(rig, credential_model, own_model), lambda sent: sent == expected)
        logins_before, reads_before = _logins_and_reads(rig, manager)
        started: Final = time.monotonic()
        served: Final = held(
            lambda: _both_served(rig, credential_model, own_model),
            lambda sent: sent == expected,
            holding=6 * _LEASE_SECONDS,
        )
        seconds: Final = time.monotonic() - started
        logins_after, reads_after = _logins_and_reads(rig, manager)

    assert served == expected
    assert logins_after - logins_before <= seconds / _SECONDS_PER_LOGIN[manager] + 2, (
        f"{logins_after - logins_before} {manager} logins in {seconds:.1f}s"
    )
    assert reads_after - reads_before <= seconds / _RELOAD_SECONDS + 2, (
        f"{reads_after - reads_before} {manager} reads of {_BEARER} in {seconds:.1f}s"
    )


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_a_first_request_for_an_unknown_model_name_answers_at_once_while_a_reload_runs(tmp_path: Path) -> None:
    """A reload is held at its model table read, under the lock every model reconcile takes, while a request names a
    model no row has."""
    with (
        scratch_database("credential_references") as database,
        held_statement_relay(database, _MODEL_TABLE_READ, after=_CREDENTIAL_TABLE_READ, armed=False) as (
            relay,
            relayed,
        ),
        _running_rig(tmp_path, _RELOAD_SECONDS, workers=1, database_url=plaintext_database_url(relayed)) as rig,
        ThreadPoolExecutor(max_workers=1) as asking,
    ):
        relay.arm()
        assert relay.held.wait(timeout=6 * _RELOAD_SECONDS), "no reload reached the model table"
        asked: Final = asking.submit(timed, lambda: rig.sent_credential(f"unknown-model-{uuid.uuid4().hex}"))
        _ = wait((asked,), timeout=_HELD_RELOAD_SECONDS)
        answered_while_the_reload_ran: Final = asked.done()
        relay.release()
        answer: Final = asked.result(timeout=60)

    assert (answered_while_the_reload_ran, answer.value) == (True, (400, "nothing reached the provider"))
    assert_cut_short(answer.seconds, injected_delay=_HELD_RELOAD_SECONDS)


@pytest.mark.timeout(2 * graceful_stop_seconds() + 240)
def test_unknown_model_names_that_spend_the_resync_budget_during_a_credential_models_first_request_wait_never_refuse_it(
    tmp_path: Path,
) -> None:
    """More unknown names than the read-through's resync budget (20 per 5 s) arrive on a worker that has not heard of a
    credential model (no Redis to tell it) while that model's first request waits for its credential's Vault read."""
    with (
        _running_rig(
            tmp_path, reload_seconds=3600, workers=2, healthcheck=WorkerHealthcheck.LENIENT, redis=False
        ) as running,
        httpx.Client(base_url=running.proxy.client.base_url, timeout=60, trust_env=False, limits=_FRESH) as fresh,
        ThreadPoolExecutor(max_workers=1 + _UNKNOWN_NAMES) as requesting,
    ):
        rig: Final = replace(running, owned=replace(running.owned, gateway=replace(running.proxy, client=fresh)))
        first, second = sorted(eventually(rig.owned.worker_pids, lambda pids: len(pids) == 2))
        rig.vault.secrets[_HUNG] = rig.vault.secrets[_BEARER]
        with rig.proxy.scenario() as scenario:
            with rig.vault.hanging_reads_of(_HUNG):
                with rig.owned.suspended(first):
                    model: Final = _openai_model(
                        rig, scenario, _credential(rig, scenario, {"api_key": _reference(_HUNG)}, "openai")
                    )
                with rig.owned.suspended(second):
                    asked: Final = requesting.submit(rig.sent_credential, model)
                    _ = held(asked.done, lambda done: not done, holding=1)
                    unknown: Final = tuple(
                        requesting.submit(rig.sent_credential, f"unknown-model-{uuid.uuid4().hex}")
                        for _ in range(_UNKNOWN_NAMES)
                    )
                    _ = wait(unknown, timeout=1)
            answered: Final = asked.result(timeout=60)
            refused: Final = frozenset(future.result(timeout=60) for future in unknown)

        assert (answered, refused) == (
            (200, rig.vault.secrets[_HUNG]),
            frozenset({(400, "nothing reached the provider")}),
        )
