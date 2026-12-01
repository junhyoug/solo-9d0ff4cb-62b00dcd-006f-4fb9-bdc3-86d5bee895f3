"""FastAPI application: ingestion, histogram query, and demo-friendly docs."""

from collections.abc import Mapping
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Query, Request
from starlette.background import BackgroundTask
from starlette.responses import Response, StreamingResponse

from .config import Settings
from .json_stream import iter_json_chunks
from .models import (
    ChainAccepted,
    ChainIn,
    QueryIn,
    QueryResult,
    ReportAccepted,
    ReportIn,
    StatsOut,
)
from .store import HistogramStore, Snapshot

# How many buckets to render between event-loop yields inside one response.
# Keeps a wide query from monopolising the loop while it serialises itself.
RENDER_CHUNK = 256


class ChunkedJSONResponse(StreamingResponse):
    """JSON response encoded cooperatively in small chunks.

    The endpoint builds the plain ``QueryResult``-shaped content (same fields
    and order as the ``response_model`` schema documented on ``/docs``) and
    returns this response directly, so FastAPI skips its blocking
    response-model dump.  A plain ``JSONResponse`` would then run one
    blocking ``json.dumps`` over the whole body -- including a bucket sample
    whose chain may contain hundreds of thousands of spans -- stalling
    every concurrent ingest receipt for the duration.  Here
    :func:`app.json_stream.iter_json_chunks` emits the same JSON bytes while
    yielding to the event loop at regular work boundaries, so ``/reports``
    and ``/chains`` keep being processed during a large response.
    """

    media_type = "application/json"

    def __init__(
        self,
        content: Any,
        status_code: int = 200,
        headers: Mapping[str, str] | None = None,
        media_type: str | None = None,
        background: BackgroundTask | None = None,
    ) -> None:
        super().__init__(
            iter_json_chunks(content),
            status_code=status_code,
            headers=dict(headers) if headers is not None else None,
            media_type=media_type or self.media_type,
            background=background,
        )


DESCRIPTION = """
Ingests gateway latency reports (route, duration, trace ID) and tracer call
chains (full trace), in either arrival order, and serves a bucketed latency
histogram where each bucket carries the full chain of its latest
chain-bearing request.

* Reports are counted once per trace ID. Repeated reports are acknowledged but
  not re-counted.
* Only the last ``HISTOGRAM_MAX_CHAINS`` chains received are retained;
  eviction never changes bucket counts.
* A bucket's sample is the still-retained chain-bearing request with the
  *latest* first report; buckets with no surviving chain return null.
* One query may span several routes and always reflects a single instant.
* Reports and evictions keep working while a query is in flight.
* Large responses (a sample chain with very many spans) are encoded in
  cooperative chunks, so a multi-megabyte JSON body never stalls ingest
  receipts; the in-flight answer stays frozen at query time.

Configure via ``HISTOGRAM_BUCKET_WIDTH_MS`` (default 100) and
``HISTOGRAM_MAX_CHAINS`` (default 100).
"""


def create_app(
    settings: Settings | None = None,
    store: HistogramStore | None = None,
    *,
    title: str = "Gateway Latency Histogram",
) -> FastAPI:
    resolved = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = store or HistogramStore(resolved)
        app.state.settings = resolved
        yield

    app = FastAPI(
        title=title,
        version="1.0.0",
        description=DESCRIPTION,
        lifespan=lifespan,
        openapi_tags=[
            {"name": "ingest", "description": "Reports and call chains from upstream."},
            {"name": "query", "description": "Bucketed latency histograms."},
            {"name": "ops", "description": "Health and counters."},
        ],
    )

    def get_store(request: Request) -> HistogramStore:
        return request.app.state.store

    StoreDep = Annotated[HistogramStore, Depends(get_store)]

    # ---------------------------------------------------------------- ingest

    @app.post(
        "/reports",
        response_model=ReportAccepted,
        status_code=202,
        tags=["ingest"],
        summary="Report one gateway request",
        description=(
            "Counts the request in the bucket for (route, duration). A second "
            "report with the same trace_id is acknowledged with `duplicate=true` "
            "and is not counted again."
        ),
    )
    async def add_report(payload: ReportIn, store: StoreDep) -> ReportAccepted:
        result = await store.add_report(
            payload.route, payload.duration_ms, payload.trace_id
        )
        bucket = None
        if result.bucket_key is not None:
            bucket = _bucket_label(result.bucket_key, store)
        return ReportAccepted(
            duplicate=result.duplicate,
            trace_id=result.trace_id,
            counted=not result.duplicate,
            bucket=bucket,
            bucket_count=result.bucket_count,
        )

    @app.post(
        "/chains",
        response_model=ChainAccepted,
        status_code=202,
        tags=["ingest"],
        summary="Deliver a full call chain",
        description=(
            "Retains the chain among the most recent `max_chains` received. "
            "Chains are accepted before or after their report. Repeat "
            "delivery of the same trace refreshes it without using a second slot."
        ),
    )
    async def add_chain(payload: ChainIn, store: StoreDep) -> ChainAccepted:
        result = await store.add_chain(payload.trace_id, payload.payload)
        return ChainAccepted(
            trace_id=result.trace_id,
            refreshed=result.refreshed,
            retained=result.retained,
            evicted_trace_id=result.evicted_trace_id,
        )

    # ----------------------------------------------------------------- query

    @app.get(
        "/viz/buckets",
        response_model=QueryResult,
        tags=["query"],
        summary="Histogram across one or more routes",
        description=(
            "Pass `route` repeatedly to cover several routes in one atomic "
            "snapshot, or omit it for all routes. Each bucket returns its count "
            "and the full chain of its latest still-retained request, or `null`. "
            "Large responses (for example a sample with very many spans) are "
            "encoded in cooperative chunks so ingestion receipts are not blocked."
        ),
    )
    async def query_buckets(
        store: StoreDep,
        route: Annotated[
            list[str] | None,
            Query(
                description="Route to include; repeat the parameter for several routes."
            ),
        ] = None,
    ) -> Response:
        return await _render_query(store, _clean_routes(route))

    @app.post(
        "/viz/query",
        response_model=QueryResult,
        tags=["query"],
        summary="Histogram across one or more routes (JSON body)",
        description=(
            "Same atomic snapshot as GET /viz/buckets, but takes the route set "
            "in a JSON body for routes with characters awkward in a query string. "
            "Large responses are encoded in cooperative chunks so ingestion "
            "receipts are not blocked."
        ),
    )
    async def query_buckets_post(payload: QueryIn, store: StoreDep) -> Response:
        return await _render_query(store, payload.routes)

    # ------------------------------------------------------------------- ops

    @app.get("/healthz", tags=["ops"], summary="Liveness and counters")
    async def healthz(store: StoreDep) -> dict[str, Any]:
        stats = await store.stats()
        return {
            "status": "ok",
            "bucket_width_ms": stats.bucket_width_ms,
            "max_chains": stats.max_chains,
            "unique_reports": stats.unique_reports,
            "used_buckets": stats.used_buckets,
            "chains_retained": stats.chains_retained,
            "version": stats.version,
        }

    @app.get("/stats", response_model=StatsOut, tags=["ops"], summary="Store counters")
    async def stats(store: StoreDep) -> StatsOut:
        current = await store.stats()
        return StatsOut(
            unique_reports=current.unique_reports,
            used_buckets=current.used_buckets,
            chains_retained=current.chains_retained,
            max_chains=current.max_chains,
            bucket_width_ms=current.bucket_width_ms,
            version=current.version,
        )

    return app


def _clean_routes(routes: list[str] | None) -> list[str] | None:
    """Trim query-string routes and drop blank ones; ``None`` means all routes."""
    if routes is None:
        return None
    cleaned = [route.strip() for route in routes if route.strip()]
    return cleaned or None


def _bucket_label(key: tuple[str, int], store: HistogramStore) -> str:
    route, index = key
    low, high = store.bucket_bounds(index)
    return f"{route}:[{low:g},{high:g})ms"


async def _render_query(
    store: HistogramStore, routes: list[str] | None
) -> ChunkedJSONResponse:
    """Build the wire content for one atomic snapshot and stream it.

    The snapshot is frozen by the store before this runs; every value here
    (including the opaque ``chain`` object) is the snapshot's own object
    graph, so a chain refreshed or evicted while the body is being encoded
    cannot alter the response.  The content is assembled as plain JSON-ready
    dicts with the same fields and field order as ``QueryResult`` (which still
    documents the schema on ``/docs``); the cooperative chunked encoder in
    :mod:`app.json_stream` then emits the bytes without one blocking
    ``json.dumps`` call over a huge chain.
    """
    snapshot: Snapshot = await store.query(routes)
    # Rendering happens outside the store lock; chunked yields let ingestion
    # proceed even while a wide result is being assembled.
    if routes is None:
        ordered_routes = sorted({key[0] for key in snapshot.counts})
    else:
        # Preserve the caller's order, dropping duplicates, while still
        # listing every requested route (empty ones included).
        seen: set[str] = set()
        ordered_routes = []
        for route_name in routes:
            if route_name not in seen:
                seen.add(route_name)
                ordered_routes.append(route_name)

    route_outputs: list[dict[str, Any]] = []
    total_buckets = 0
    buckets_with_sample = 0
    rendered = 0
    for route_name in ordered_routes:
        buckets: list[dict[str, Any]] = []
        for key in sorted(
            (k for k in snapshot.counts if k[0] == route_name), key=lambda k: k[1]
        ):
            count = snapshot.counts[key]
            sample = snapshot.samples.get(key)
            if sample is not None:
                buckets_with_sample += 1
            low, high = store.bucket_bounds(key[1])
            bucket: dict[str, Any] = {
                "index": key[1],
                "range_ms": [low, high],
                "count": count,
                "sample": None,
            }
            if sample is not None:
                # ``sample.chain`` is the exact payload object captured in
                # the snapshot; the streamer only reads it.
                bucket["sample"] = {
                    "trace_id": sample.trace_id,
                    "duration_ms": sample.duration_ms,
                    "first_reported_seq": sample.first_reported_seq,
                    "chain": sample.chain,
                }
            buckets.append(bucket)
            rendered += 1
            if rendered % RENDER_CHUNK == 0:
                await store.render_yield_point()
        total_buckets += len(buckets)
        route_outputs.append({"route": route_name, "buckets": buckets})

    content: dict[str, Any] = {
        "snapshot_version": snapshot.version,
        "bucket_width_ms": snapshot.bucket_width_ms,
        "routes": route_outputs,
        "total_buckets": total_buckets,
        "buckets_with_sample": buckets_with_sample,
    }
    return ChunkedJSONResponse(content)


app = create_app()
