import json

import httpx
import pytest

from tars.gateway.errors import GatewayConfigError, ProviderError
from tars.gateway.providers.base import ProviderRequest
from tars.gateway.providers.llamacpp import LlamaCppProvider, check_local_url, parse_chat
from tests.gateway.helpers import TRIAGE_SCHEMA, chat_payload, load_json, user

URL = "http://127.0.0.1:8081"


def provider(handler, *, timer=None) -> LlamaCppProvider:
    kwargs = {} if timer is None else {"timer": timer}
    return LlamaCppProvider(
        URL, httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False), **kwargs
    )


def preq(**over) -> ProviderRequest:
    fields = {
        "model": "local-test-model", "system": "Be brief.", "messages": [user("hi")],
        "output_schema": None, "max_tokens": 64, "cache_policy": "none", "params": {},
    }  # fmt: skip
    return ProviderRequest(**{**fields, **over})


def test_llamacpp_ignores_reasoning_content():
    out = parse_chat(load_json("llamacpp/with_reasoning.json"))
    assert out.text == '{"category":"bug"}' and out.tokens_per_second == pytest.approx(45.3)
    assert (out.usage.input_tokens, out.usage.output_tokens) == (41, 7)
    assert "reasoning" not in repr(out)


def test_missing_speed_is_unknown_not_an_error():
    payload = chat_payload("x")
    del payload["timings"]
    assert parse_chat(payload).tokens_per_second is None


@pytest.mark.parametrize("speed", [0, -3.0, float("inf"), "fast", True, None])
def test_a_malformed_speed_is_unknown(speed):
    payload = chat_payload("x")
    payload["timings"] = {"predicted_per_second": speed}
    assert parse_chat(payload).tokens_per_second is None


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {},
        {"prompt_tokens": 3},
        {"prompt_tokens": -1, "completion_tokens": 2},
        {"prompt_tokens": "3", "completion_tokens": 2},
        {"prompt_tokens": True, "completion_tokens": 2},
        {"prompt_tokens": 3, "completion_tokens": 2.5},
        [1, 2],
    ],
)
def test_missing_or_malformed_usage_is_a_provider_error(usage):
    payload = chat_payload("x")
    if usage is None:
        del payload["usage"]
    else:
        payload["usage"] = usage
    with pytest.raises(ProviderError) as e:
        parse_chat(payload)
    assert e.value.retryable is False


@pytest.mark.parametrize(
    "payload",
    [{}, {"choices": []}, {"choices": [{}]}, {"choices": [{"message": {"content": None}}]},
     {"choices": [{"message": {"content": 5}}]}],
)  # fmt: skip
def test_a_reply_without_text_is_a_provider_error(payload):
    with pytest.raises(ProviderError):
        parse_chat({**payload, "usage": {"prompt_tokens": 1, "completion_tokens": 1}})


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:8081", "http://localhost:8081/", "http://[::1]:8081", "http://10.1.2.3:80",
     "http://172.20.0.5", "http://192.168.1.9:8080", "http://100.101.102.103:8080",
     "http://[fd7a:115c:a1e0::1]:8080", "https://127.0.0.1:9"],
)  # fmt: skip
def test_loopback_private_and_tailnet_addresses_are_accepted(url):
    assert check_local_url(url) == url.rstrip("/")


@pytest.mark.parametrize(
    "url",
    ["http://8.8.8.8", "http://example.com", "http://169.254.169.254", "http://0.0.0.0:8080",
     "http://172.32.0.1", "http://100.128.0.1", "http://[2001:db8::1]", "http://[::ffff:8.8.8.8]",
     "ftp://127.0.0.1", "http://", "127.0.0.1:8080", "http://user:pw@127.0.0.1", "http://127.0.0.1?x=1",
     "http://127.0.0.1:99999", "http://localhost.evil.com", "http://box.tail1234.ts.net:8080", "http://llama",
     "http://evil.ts.net.example.com"],
)  # fmt: skip
def test_public_or_odd_addresses_are_refused_at_construction(url):
    with pytest.raises(GatewayConfigError):
        check_local_url(url)
    with pytest.raises(GatewayConfigError):
        LlamaCppProvider(url, httpx.AsyncClient())


async def test_request_is_the_chat_completions_shape_with_structured_output():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=chat_payload('{"category":"bug"}'))

    out = await provider(handler).complete(
        preq(output_schema=TRIAGE_SCHEMA, params={"temperature": 0.1, "stop": ["END"]})
    )
    (request,) = seen
    body = json.loads(request.content)
    assert str(request.url) == f"{URL}/v1/chat/completions"
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
    ]
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "output", "strict": True, "schema": TRIAGE_SCHEMA},
    }
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert (body["model"], body["max_tokens"], body["stream"]) == ("local-test-model", 64, False)
    assert (body["temperature"], body["stop"]) == (0.1, ["END"])
    assert out.text == '{"category":"bug"}' and out.latency_ms >= 0


async def test_a_plain_request_sends_no_response_format_and_no_system_message_when_none():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=chat_payload("hello"))

    await provider(handler).complete(preq(system=None))
    assert "response_format" not in seen[0] and seen[0]["messages"] == [user("hi")]


async def test_every_request_has_explicit_timeouts_and_does_not_follow_redirects():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(302, headers={"location": "http://203.0.113.9/steal"})

    with pytest.raises(ProviderError) as e:
        await provider(handler).complete(preq())
    assert e.value.retryable is False and len(seen) == 1  # the redirect was not followed
    timeout = seen[0].extensions["timeout"]
    assert set(timeout) == {"connect", "read", "write", "pool"}
    assert all(v is not None and v > 0 for v in timeout.values())


async def test_latency_comes_from_the_injected_timer():
    ticks = iter([10.0, 10.25])
    p = provider(lambda r: httpx.Response(200, json=chat_payload("x")), timer=lambda: next(ticks))
    assert (await p.complete(preq())).latency_ms == 250


@pytest.mark.parametrize(
    ("status", "retryable"), [(400, False), (404, False), (429, True), (500, True), (503, True)]
)
async def test_http_errors_are_provider_errors_that_say_whether_to_retry(status, retryable):
    p = provider(lambda r: httpx.Response(status, text="SECRET-body"))
    with pytest.raises(ProviderError) as e:
        await p.complete(preq())
    assert e.value.retryable is retryable and "SECRET" not in repr(e.value.detail())


@pytest.mark.parametrize("failure", [httpx.ConnectError("x"), httpx.ReadTimeout("x")])
async def test_network_failures_are_retryable_provider_errors(failure):
    def handler(request):
        raise failure

    with pytest.raises(ProviderError) as e:
        await provider(handler).complete(preq())
    assert e.value.retryable is True


@pytest.mark.parametrize("body", [b"not json", b"[1,2]", b""])
async def test_a_reply_that_is_not_a_json_object_is_a_provider_error(body):
    with pytest.raises(ProviderError) as e:
        await provider(lambda r: httpx.Response(200, content=body)).complete(preq())
    assert e.value.retryable is False


async def test_embeddings_are_returned_in_input_order_with_usage():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=load_json("llamacpp/embeddings.json"))

    vectors, usage, latency = await provider(handler).embed("local-embed", ["a", "b"])
    assert vectors == [[0.125, 0.0, -1.0], [0.5, -0.25, 1.0]]
    assert (usage.input_tokens, usage.output_tokens) == (9, 0) and latency >= 0
    assert seen == [{"model": "local-embed", "input": ["a", "b"]}]


@pytest.mark.parametrize(
    "data",
    [
        [],
        [{"embedding": [1.0]}],
        [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}],
        [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": [1.0, 2.0]}],
        [{"index": 0, "embedding": [float("nan")]}, {"index": 1, "embedding": [1.0]}],
        [{"index": 0, "embedding": ["x"]}, {"index": 1, "embedding": [1.0]}],
    ],
)
async def test_malformed_embeddings_are_a_provider_error(data):
    payload = {"data": data, "usage": {"prompt_tokens": 2}}
    p = provider(lambda r: httpx.Response(200, content=json.dumps(payload).encode()))
    with pytest.raises(ProviderError):
        await p.embed("m", ["a", "b"])


async def test_local_models_have_no_token_count():
    with pytest.raises(ProviderError) as e:
        await provider(lambda r: httpx.Response(500)).count_tokens(preq())
    assert e.value.retryable is False


def test_a_client_that_reads_proxy_settings_from_the_environment_is_refused():
    with pytest.raises(GatewayConfigError):
        LlamaCppProvider(URL, httpx.AsyncClient(trust_env=True))


async def test_connect_builds_a_client_that_ignores_the_environment(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://203.0.113.9:3128")
    monkeypatch.setenv("ALL_PROXY", "http://203.0.113.9:3128")
    p = LlamaCppProvider.connect(URL)
    assert p._http.trust_env is False
    assert not p._http._mounts  # no proxy transport was mounted from the environment
    await p._http.aclose()
