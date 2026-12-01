import json
from collections.abc import Iterator
from typing import Any

import httpx


def stream_sse_events(
    url: str,
    payload: dict[str, Any],
    timeout: float = 300.0,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream SSE events from a FastAPI endpoint and yield (event, data) tuples."""
    current_event = "message"
    with (
        httpx.Client(timeout=timeout) as client,
        client.stream("POST", url, json=payload) as response,
    ):
        if response.status_code >= 400:
            raw_err = response.read().decode("utf-8", errors="replace")
            try:
                err_json = json.loads(raw_err)
                detail = err_json.get("detail", raw_err)
            except json.JSONDecodeError:
                detail = raw_err
            yield "error", {"detail": f"HTTP {response.status_code}: {detail}"}
            return

        for raw_line in response.iter_lines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("event:"):
                current_event = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                raw_data = line.removeprefix("data:").strip()
                try:
                    data = json.loads(raw_data)
                except json.JSONDecodeError:
                    data = {"raw": raw_data}
                yield current_event, data