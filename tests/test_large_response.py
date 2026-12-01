"""Regression tests for cooperative large-response JSON streaming.

The query endpoints used to answer with a plain ``JSONResponse``: rendering a
bucket sample whose chain carried many spans meant one blocking
``json.dumps`` (plus pydantic response serialisation) on the event loop for
seconds, so concurrent ``/reports`` and ``/chains`` receipts queued behind
the whole response.  These tests pin the required behaviour:

* the streamed bytes are exactly the standard compact JSON encoding and the
  public JSON fields are unchanged;
* encoding a very large chain yields to the loop frequently enough that
  concurrent ingestion receipts stay prompt;
* both ``GET /viz/buckets`` and ``POST /viz/query`` behave this way;
* a query returns the counts and the *complete* sample captured when it
  started, even if that chain is refreshed and evicted while the body is
  still streaming; later queries sample the updated state.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import pytest

import app.main as main_mod
from app.config import Settings
from app.json_stream import iter_json_chunks
from app.main import create_app


def big_chain(n: int, marker: str = "ORIG") -> dict[str, Any]:
    """A tracer payload with ``n`` span objects (the expensive sample shape)."""
    return {
        "trace_id": "big",
        "marker": marker,
        "spans": [
            {
                "i": i,
                "span_id": f"{i:016x}",
                "service": f"svc-{i % 32}",
                "operation": "GET /orders/items/with-a-long-name",
                "duration_ms": (i * 7) % 5000,
                "marker": marker,
                "tags": {"http.method": "GET", "status": 200 if i % 17 else 504},
                "events": [{"name": "attempt", "at_us": i * 137}],
            }
            for i in range(n)
        ],
    }


def query_content(n: int) -> dict[str, Any]:
    return {
        "snapshot_version": 7,
        "bucket_width_ms": 100.0,
        "routes": [
            {
                "route": "/slow",
                "buckets": [
                    {
                        "index": 1,
                        "range_ms": [100.0, 200.0],
                        "count": 1,
                        "sample": {
                            "trace_id": "big",
                            "duration_ms": 150.0,
                            "first_reported_seq": 1,
                            "chain": big_chain(n),
                        },
                    }
                ],
            }
        ],
        "total_buckets": 1,
        "buckets_with_sample": 1,
    }


# ----------------------------------------------------------------- encoder


async def test_streamed_json_is_byte_identical_to_stdlib():
    content = query_content(4000)
    # Exercise escaping, unicode and float formatting alongside the big list.
    content["routes"][0]["buckets"][0]["sample"]["chain"]["notes"] = (
        "é😀\t\n\"\\ "
    )
    content["routes"][0]["buckets"][0]["range_ms"] = [0.1, 0.2]
    expected = json.dumps(
        content, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )

    chunks = [chunk async for chunk in iter_json_chunks(content)]
    streamed = b"".join(chunks).decode("utf-8")

    assert streamed == expected
    assert len(chunks) > 1  # the ~1 MB body is split into several ASGI chunks


async def test_encoder_yields_to_event_loop_during_large_chain():
    content = query_content(60_000)
    gaps: list[float] = []
    stop = asyncio.Event()

    async def heartbeat() -> None:
        last = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(0.002)
            now = time.perf_counter()
            gaps.append((now - last) * 1000)
            last = now

    hb = asyncio.create_task(heartbeat())
    await asyncio.sleep(0.01)
    async for _ in iter_json_chunks(content):
        pass
    stop.set()
    await hb

    # Without cooperative chunking a single json.dumps stalls the loop for
    # hundreds of milliseconds here; the walker keeps every gap well below
    # this generous bound (the thresholds only guard against regression to a
    # single blocking encode; slow/loaded CI hosts get ample margin).
    assert max(gaps) < 1000, f"event-loop stall while streaming: {max(gaps):.0f} ms"


# ----------------------------------------------------------------- HTTP e2e


@pytest.fixture
async def client():
    app = create_app(Settings(bucket_width_ms=100, max_chains=5))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as ac:
        async with app.router.lifespan_context(app):
            yield ac


@pytest.mark.parametrize("method", ["get", "post"])
async def test_large_query_keeps_ingest_receipts_prompt(client, method: str):
    n = 50_000
    await client.post(
        "/reports", json={"route": "/slow", "duration_ms": 150, "trace_id": "big"}
    )
    await client.post("/chains", json={"trace_id": "big", "payload": big_chain(n)})

    gaps: list[float] = []
    stop = asyncio.Event()

    async def heartbeat() -> None:
        last = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(0.002)
            now = time.perf_counter()
            gaps.append((now - last) * 1000)
            last = now

    hb = asyncio.create_task(heartbeat())
    await asyncio.sleep(0.01)

    async def big_query() -> httpx.Response:
        if method == "get":
            return await client.get("/viz/buckets", params={"route": "/slow"})
        return await client.post("/viz/query", json={"routes": ["/slow"]})

    qtask = asyncio.create_task(big_query())

    async def report(i: int) -> tuple[float, int, dict]:
        started = time.perf_counter()
        resp = await client.post(
            "/reports",
            json={"route": "/ping", "duration_ms": 10 + i, "trace_id": f"ping-{i}"},
        )
        return (time.perf_counter() - started) * 1000, resp.status_code, resp.json()

    async def chain(i: int) -> tuple[float, int]:
        started = time.perf_counter()
        resp = await client.post(
            "/chains",
            json={"trace_id": f"fill-{i}", "payload": {"spans": [{"i": i}]}},
        )
        return (time.perf_counter() - started) * 1000, resp.status_code

    report_results = await asyncio.gather(*[report(i) for i in range(8)])
    chain_results = await asyncio.gather(*[chain(i) for i in range(4)])
    response = await asyncio.wait_for(qtask, timeout=60)

    stop.set()
    await hb

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    bucket = body["routes"][0]["buckets"][0]
    assert bucket["count"] == 1
    assert bucket["sample"]["trace_id"] == "big"
    assert len(bucket["sample"]["chain"]["spans"]) == n

    ingest_latencies = [r[0] for r in report_results] + [c[0] for c in chain_results]
    assert max(ingest_latencies) < 5000, ingest_latencies
    assert all(code == 202 for _, code, _ in report_results)
    assert all(code == 202 for _, code in chain_results)
    assert all(payload["counted"] is True for _, _, payload in report_results)
    assert max(gaps) < 1000, f"event-loop stall during query: {max(gaps):.0f} ms"

    stats = (await client.get("/stats")).json()
    # big report + 8 concurrent ping reports.
    assert stats["unique_reports"] == 9


# ------------------------------------------------- snapshot isolation mid-stream


@pytest.fixture
async def small_client():
    app = create_app(Settings(bucket_width_ms=100, max_chains=3))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as ac:
        async with app.router.lifespan_context(app):
            yield ac


async def test_inflight_query_returns_snapshot_sample_after_refresh_and_eviction(
    small_client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = small_client
    await client.post(
        "/reports", json={"route": "/slow", "duration_ms": 150, "trace_id": "big"}
    )
    await client.post(
        "/chains", json={"trace_id": "big", "payload": big_chain(2000, marker="ORIG")}
    )

    # Gate the JSON stream right after the snapshot/response is set up but
    # before the body is encoded, giving a deterministic "query in flight"
    # window in which to refresh and evict the sample chain.
    stream_started = asyncio.Event()
    release_stream = asyncio.Event()
    real_encoder = main_mod.iter_json_chunks

    async def gated_encoder(content: Any):
        stream_started.set()
        await release_stream.wait()
        async for chunk in real_encoder(content):
            yield chunk

    monkeypatch.setattr(main_mod, "iter_json_chunks", gated_encoder)

    query_task = asyncio.create_task(
        client.get("/viz/buckets", params={"route": "/slow"})
    )
    await asyncio.wait_for(stream_started.wait(), timeout=5)
    assert query_task.done() is False

    # Refresh the in-flight sample's chain to a tiny payload...
    refreshed = await client.post(
        "/chains", json={"trace_id": "big", "payload": {"marker": "REFRESHED", "spans": []}}
    )
    assert refreshed.status_code == 202
    assert refreshed.json()["refreshed"] is True

    # ...then push three more chains through max_chains=3 to evict "big".
    evicted: dict[str, Any] = {}
    for name in ("e1", "e2", "e3"):
        ack = await client.post(
            "/chains", json={"trace_id": name, "payload": {"spans": []}}
        )
        evicted = ack.json()
    assert evicted["evicted_trace_id"] == "big"
    assert evicted["retained"] == 3

    release_stream.set()
    response = await asyncio.wait_for(query_task, timeout=10)
    assert response.status_code == 200

    bucket = response.json()["routes"][0]["buckets"][0]
    # Counts and sample are those of the instant the query started.
    assert bucket["count"] == 1
    sample = bucket["sample"]
    assert sample is not None
    assert sample["trace_id"] == "big"
    assert sample["first_reported_seq"] == 1
    assert sample["chain"]["marker"] == "ORIG"
    assert len(sample["chain"]["spans"]) == 2000
    assert sample["chain"]["spans"][-1]["i"] == 1999

    # A later query samples the updated state: big's chain is gone, so the
    # bucket keeps its count but has no surviving sample.
    fresh = (await client.get("/viz/buckets", params={"route": "/slow"})).json()
    fresh_bucket = fresh["routes"][0]["buckets"][0]
    assert fresh_bucket["count"] == 1
    assert fresh_bucket["sample"] is None
    stats = (await client.get("/stats")).json()
    assert stats["chains_retained"] == 3
