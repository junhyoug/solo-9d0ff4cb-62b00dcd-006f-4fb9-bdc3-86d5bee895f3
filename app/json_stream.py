"""Cooperative, chunked JSON encoding for large query responses.

The default ``JSONResponse`` renders the whole body with one
``json.dumps`` call.  For a bucket sample carrying a chain with hundreds of
thousands of spans that single call runs for seconds *on the event loop*
(and even offloaded to a thread the C encoder keeps the GIL long enough to
starve the loop), so incoming ``/reports`` and ``/chains`` receipts queue
behind it.

``iter_json_chunks`` walks the response content with an ordinary synchronous
fragment generator (so recursion and ``yield from`` stay cheap) and drives
it from an async generator that buffers UTF-8 output into ~64 KiB chunks and
yields to the event loop every few hundred fragments.  Small subtrees are
handed to the C ``json.dumps`` in one call; the long span lists that make a
response huge are walked element by element, so no single synchronous step
can block the loop for long.

Every fragment is produced by the standard-library encoder with the same
compact settings Starlette's ``JSONResponse`` uses
(``separators=(",", ":")``, ``ensure_ascii=False``, ``allow_nan=False``);
punctuation is emitted by the walker in the same grammar, so the assembled
bytes are identical to a normal JSON response.

The walker only reads the already-serialised response content (a snapshot of
the store at query time); it never touches the live store, so chains
refreshed or evicted while the body is streaming cannot change the answer.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any

# Compact JSON settings, kept in lock-step with Starlette's JSONResponse.
_DUMPS_KWARGS: dict[str, Any] = {
    "ensure_ascii": False,
    "allow_nan": False,
    "separators": (",", ":"),
}

# How many sync fragments the driver consumes between event-loop yields.
# Each fragment is either punctuation or one C-level json.dumps of a scalar
# / small subtree (for the long span lists, one whole span per fragment), so
# one burst is only a few milliseconds for realistic payloads.
FRAGMENTS_PER_YIELD = 512

# A container with at most this many nodes is encoded with one C json.dumps
# call instead of being walked fragment by fragment.  Large containers (the
# long ``spans`` lists) stay incremental.
BULK_NODE_LIMIT = 64

# Target size of one yielded ASGI body chunk (bytes).
CHUNK_TARGET_BYTES = 64 * 1024


def _dumps(value: Any) -> str:
    return json.dumps(value, **_DUMPS_KWARGS)


def _node_count(value: Any, cap: int = BULK_NODE_LIMIT + 1) -> int:
    """Count nodes in a JSON tree, stopping early at ``cap``.

    Returns the exact count when it is ``<= cap`` (so callers can decide to
    bulk-encode), otherwise ``cap`` as a "too big" sentinel.
    """
    count = 0
    stack: list[Any] = [value]
    while stack:
        node = stack.pop()
        count += 1
        if count >= cap:
            return cap
        if isinstance(node, Mapping):
            stack.extend(node.values())
        elif isinstance(node, (list, tuple)):
            stack.extend(node)
    return count


def _iter_fragments(value: Any) -> Iterator[str]:
    """Yield JSON text fragments for ``value`` synchronously.

    The output concatenation equals ``json.dumps(value, **_DUMPS_KWARGS)``.
    """
    if value is None:
        yield "null"
    elif value is True:
        yield "true"
    elif value is False:
        yield "false"
    elif isinstance(value, (str, int, float)):
        # bool is handled above; the C encoder gives exact escaping/number
        # formatting (and raises on NaN/Infinity just like JSONResponse).
        yield _dumps(value)
    elif isinstance(value, Mapping):
        if _node_count(value) <= BULK_NODE_LIMIT:
            yield _dumps(value)
            return
        yield "{"
        first = True
        for key, item in value.items():
            if not first:
                yield ","
            first = False
            if not isinstance(key, str):
                # json.dumps coerces non-string object keys with str().
                key = str(key)
            yield _dumps(key)
            yield ":"
            yield from _iter_fragments(item)
        yield "}"
    elif isinstance(value, (list, tuple)):
        if _node_count(value) <= BULK_NODE_LIMIT:
            yield _dumps(value)
            return
        yield "["
        first = True
        for item in value:
            if not first:
                yield ","
            first = False
            yield from _iter_fragments(item)
        yield "]"
    else:
        # Exotic values fall back to the stdlib encoder, which raises
        # TypeError exactly as JSONResponse.render would for unsupported types.
        yield _dumps(value)


async def iter_json_chunks(value: Any) -> AsyncIterator[bytes]:
    """Encode ``value`` to JSON and yield UTF-8 ``bytes`` chunks.

    The event loop is yielded periodically while the synchronous walker runs,
    so concurrent ingestion requests are serviced during a large response.
    """
    buffer = bytearray()
    since_yield = 0
    for fragment in _iter_fragments(value):
        buffer.extend(fragment.encode("utf-8"))
        since_yield += 1
        if len(buffer) >= CHUNK_TARGET_BYTES:
            yield bytes(buffer)
            buffer.clear()
        if since_yield >= FRAGMENTS_PER_YIELD:
            since_yield = 0
            await asyncio.sleep(0)
    if buffer:
        yield bytes(buffer)
