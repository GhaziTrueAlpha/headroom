"""Request-body forwarding through the ASGI compression middleware."""

import json
from typing import Any

import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.testclient import TestClient

from headroom.integrations.asgi import CompressionMiddleware
from headroom.offline import OfflineEgressBlocked


@pytest.mark.parametrize("compress", [True, False])
def test_forwarded_length_matches_request_body(monkeypatch, compress):
    async def downstream(request: Request):
        body = await request.body()
        return JSONResponse(
            {
                "declared_length": int(request.headers["content-length"]),
                "received_length": len(body),
                "messages": json.loads(body)["messages"],
            }
        )

    original = [{"role": "tool", "content": "Repeated build output\n" * 200}]
    compressed = [{"role": "tool", "content": "Build output"}]
    monkeypatch.setattr(
        CompressionMiddleware,
        "_local_compress",
        lambda *_: {"messages": compressed, "tokens_saved": 100} if compress else None,
    )
    app = Starlette(routes=[Route("/v1/chat/completions", downstream, methods=["POST"])])
    app.add_middleware(CompressionMiddleware)
    request_body = json.dumps({"model": "gpt-4o", "messages": original}).encode()

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", content=request_body)

    response.raise_for_status()
    observed = response.json()
    assert observed["declared_length"] == observed["received_length"]
    assert observed["messages"] == (compressed if compress else original)
    if compress:
        assert observed["received_length"] < len(request_body)
        assert response.headers["x-headroom-compressed"] == "true"
    else:
        assert observed["received_length"] == len(request_body)


@pytest.mark.asyncio
async def test_streamed_request_updates_mixed_case_content_length(monkeypatch):
    original = [{"role": "tool", "content": "Repeated build output\n" * 200}]
    compressed = [{"role": "tool", "content": "Build output"}]
    monkeypatch.setattr(
        CompressionMiddleware,
        "_local_compress",
        lambda *_: {"messages": compressed, "tokens_saved": 100},
    )
    request_body = json.dumps({"model": "gpt-4o", "messages": original}).encode()
    split = len(request_body) // 2
    chunks = iter(
        [
            {"type": "http.request", "body": request_body[:split], "more_body": True},
            {"type": "http.request", "body": request_body[split:], "more_body": False},
        ]
    )
    headers = [(b"Content-Length", str(len(request_body)).encode()), (b"x-request-id", b"123")]
    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": headers}
    sent = []

    async def receive():
        return next(chunks)

    async def send(message):
        sent.append(message)

    async def downstream(forwarded_scope, forwarded_receive, forwarded_send):
        request = await forwarded_receive()
        body = request["body"]
        assert request["more_body"] is False
        assert json.loads(body)["messages"] == compressed
        assert len(body) < len(request_body)
        assert forwarded_scope["headers"] == [
            (b"Content-Length", str(len(body)).encode()),
            (b"x-request-id", b"123"),
        ]
        await forwarded_send({"type": "http.response.start", "status": 204})
        await forwarded_send({"type": "http.response.body", "body": b""})

    await CompressionMiddleware(downstream)(scope, receive, send)

    assert headers[0] == (b"Content-Length", str(len(request_body)).encode())
    assert (b"x-headroom-compressed", b"true") in sent[0]["headers"]


def _echo_app() -> Starlette:
    async def echo(request: Request) -> Response:
        return Response(content=await request.body(), media_type="application/octet-stream")

    return Starlette(routes=[Route("/v1/messages", echo, methods=["POST"])])


class _FakeCloudClient:
    """Stands in for httpx.AsyncClient; raises or returns a canned outcome."""

    def __init__(self, outcome: httpx.Response | Exception) -> None:
        self._outcome = outcome

    async def post(self, *args: object, **kwargs: object) -> httpx.Response:
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


@pytest.mark.parametrize(
    "body",
    [
        b"[1]",
        b'"x"',
        b"null",
        b'{"a":"\xff"}',
        b"not json at all",
    ],
    ids=["json-array", "json-string", "json-null", "non-utf8", "not-json"],
)
def test_malformed_or_non_object_body_is_forwarded_unchanged(body: bytes) -> None:
    app = _echo_app()
    app.add_middleware(CompressionMiddleware)

    with TestClient(app) as client:
        response = client.post("/v1/messages", content=body)

    assert response.status_code == 200
    assert response.content == body
    assert "x-headroom-compressed" not in response.headers


@pytest.mark.parametrize(
    "outcome",
    [
        httpx.ConnectError("connection refused"),
        httpx.ReadTimeout("upstream timed out"),
        httpx.Response(200, json=[1]),
        httpx.Response(200, content=b"<html>not json</html>"),
    ],
    ids=["connect-error", "read-timeout", "json-array-reply", "html-reply"],
)
def test_cloud_failures_forward_request_uncompressed(
    monkeypatch: pytest.MonkeyPatch, outcome: httpx.Response | Exception
) -> None:
    monkeypatch.setattr(
        "headroom.integrations._compress_backend.guard_egress", lambda *args, **kwargs: None
    )
    body = json.dumps(
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]}
    ).encode()
    middleware = CompressionMiddleware(
        _echo_app(), api_key="test-key", api_url="http://127.0.0.1:9"
    )
    middleware._client = _FakeCloudClient(outcome)

    with TestClient(middleware) as client:
        response = client.post("/v1/messages", content=body)

    assert response.status_code == 200
    assert response.content == body
    assert "x-headroom-compressed" not in response.headers


@pytest.mark.asyncio
async def test_offline_egress_block_is_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    body = json.dumps(
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]}
    ).encode()
    scope = {"type": "http", "method": "POST", "path": "/v1/messages", "headers": []}

    async def receive() -> Any:
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: Any) -> None:
        raise AssertionError(f"downstream must not be reached: {message}")

    async def downstream(scope: Any, receive: Any, send: Any) -> None:
        raise AssertionError("downstream must not be reached")

    middleware = CompressionMiddleware(
        downstream, api_key="test-key", api_url="https://api.headroomlabs.ai"
    )
    with pytest.raises(OfflineEgressBlocked):
        await middleware(scope, receive, send)
