# Gateway latency histogram with chain samples

FastAPI service that ingests gateway latency reports and tracer call chains in
**any arrival order** and serves a bucketed latency histogram where every
bucket carries the **full chain of its latest chain-bearing request**.

## Run

```bash
docker compose up --build      # http://localhost:8000/docs
```

Configuration (environment):

| variable | default | meaning |
|---|---|---|
| `HISTOGRAM_BUCKET_WIDTH_MS` | `100` | bucket width in milliseconds |
| `HISTOGRAM_MAX_CHAINS` | `100` | how many chains to retain (most recent) |
| `HOST_PORT` | `8000` | host port mapped by Compose |

Without Docker: `pip install -r requirements.txt` then
`uvicorn app.main:app --port 8000`.

## API

| method | path | purpose |
|---|---|---|
| POST | `/reports` | one gateway report: `{route, duration_ms, trace_id}` |
| POST | `/chains` | one full chain: `{trace_id, payload}` (payload is opaque JSON) |
| GET | `/viz/buckets?route=/a&route=/b` | histogram for one or many routes (omit `route` for all) |
| POST | `/viz/query` | same, routes in a JSON body `{routes: [...]}` |
| GET | `/stats` | report/bucket/chain counters |
| GET | `/healthz` | liveness + configuration |

`/docs` has all schemas, and the two query endpoints can be run from there.

## Semantics

* **Bucketing** — `bucket index = floor(duration_ms / width)` using `Decimal`,
  so exact boundaries (100ms → bucket 1) and sub-ms widths are not distorted by
  binary floating point.
* **Dedup** — the first report for a `trace_id` fixes its route, bucket and
  report order; later reports for the same trace are acked with
  `duplicate=true` and never counted.
* **Chain retention** — only the `HISTOGRAM_MAX_CHAINS` most recently received
  chains are kept (LRU by receipt order). Re-delivering a trace refreshes its payload
  and recency instead of consuming a second slot. Eviction only drops chains;
  **bucket counts are never decremented**.
* **Sample selection** — per bucket, among requests whose chain is *still
  retained*, the one with the latest **first report** wins; ties cannot occur
  because report sequence numbers are unique. Buckets with no surviving
  chain-bearing request return `sample: null` while keeping their count.
* **Atomic multi-route queries** — a query takes one snapshot (counters +
  per-bucket sample candidates) under the store lock, then renders outside it.
  Reports and evictions arriving mid-query are processed normally; the response
  reflects the instant of the snapshot. Snapshot capture is bounded by
  `max_chains` + bucket lookups, so the lock is never held for long.
* **Cooperative large-response encoding** — a bucket sample can carry a chain
  with hundreds of thousands of spans, and one normal `json.dumps` of that
  body blocks the single event loop for seconds (offloading the call to a
  thread does not help: the C encoder keeps the GIL). Both query endpoints
  therefore return a `StreamingResponse` whose JSON is produced by
  `app/json_stream.py`: the same compact JSON the old `JSONResponse`
  produced (verified byte-for-byte), but walked in small fragments with an
  event-loop yield every few hundred nodes. While a big response is streaming,
  `/reports` and `/chains` are still handled and acknowledged promptly, and
  chain retention/eviction proceeds normally. The stream reads only the
  snapshot's own payload objects, so refreshing or evicting the sampled
  chain mid-query cannot change the in-flight answer; a later query takes a
  fresh snapshot and samples the updated state.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Covers both arrival orders, duplicate reports, sample selection by first-report
order, eviction (including buckets losing their sample), multi-route atomicity,
and a gated-slow-query test proving ingest/eviction continue during a query.
`tests/test_large_response.py` additionally pins the large-response fix:
streamed bytes are identical to stdlib `json.dumps`, the encoder yields to the
loop while encoding a huge chain, concurrent `/reports` and `/chains` receipts
stay prompt during GET/POST large queries, and a stream gated after the snapshot
returns the original complete sample even after that chain is refreshed and
evicted, while the next query sees `sample: null`.

`scripts/demo.py` drives a running service through the two arrival orders and
eviction and prints the resulting histogram:

```bash
python scripts/demo.py http://127.0.0.1:8000
```

## Notes / limits

* State is in memory and single-process (no persistence, no cross-worker
  sharing); the container runs one uvicorn worker. Horizontal scaling would need
  a shared store.
* The duplicate-suppression index keeps one small record per distinct trace
  ID, so process memory grows with the number of *distinct* traces seen, not
  just with the retained chains.
* Reports for traces whose chain is evicted stay counted, but those requests
  are no longer eligible as bucket samples.
* The chain payload is stored verbatim; its size is bounded only by the HTTP
  request body limit of the server in front of it.
