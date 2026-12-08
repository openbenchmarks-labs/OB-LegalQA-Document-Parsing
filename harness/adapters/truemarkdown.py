"""TrueMarkdown (Zipmd) over HTTP. Mode and base URL come from tools/truemarkdown.yaml
and the TRUEMARKDOWN_API_URL / TRUEMARKDOWN_API_KEY environment variables.

TrueMarkdown has no tracked-changes opt-in: it detects struck/underlined runs of
PDF text from the page's own stroke geometry (bold horizontal rule through a
glyph run) and emits them as `~~struck~~` whenever it finds them, the same way
on every call. `fast` is a single deterministic pass (PDFium text + layout,
no model); `smart` additionally escalates pages the router flags as hard
(scans, borderless tables) to a vision model, so it is billed in credits
rather than a flat per-page rate -- see `cost_of_parse`'s "vendor credits"
branch in harness/pricing.py, which tools/truemarkdown.yaml's `usd_per_credit`
feeds.

The sync `/convert` endpoint caps `mode=smart` at 10 PDF pages
(`sync_page_limit_exceeded`); longer contracts fall back to the real async
`/convert/batch` + `/jobs/{id}` path (a single-file batch) so the benchmark
does not silently drop every long document, which would skew results toward
short files.

Credit accounting mirrors the server's own `page_usage.credit_cost`: fast
pages cost 1 credit, vision-escalated pages cost `VISION_PAGE_CREDIT_WEIGHT`
(7 by default). The API only echoes `page_routing`/`credits_charged` on a
sync `mode=smart` response under the page cap; `mode=fast` never reports a
page count at all, and the batch job's `_batch_report.json` row carries
`page_routing` but not `credits_charged`. So this adapter counts pages
itself (`page_count`, pypdf) and recomputes credits locally rather than
leaving cost unpriced whenever the server is silent about it.

Only `truemarkdown-fast` is registered in tools/truemarkdown.yaml for this
submission: `mode=smart`'s vision escalation scored lower than `fast` on our
own evaluation of this benchmark's public split, so it is not represented
here yet. This adapter still handles `mode=smart` correctly (including the
batch fallback above) for when that gap is closed.
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from ..vendor_errors import VendorError
from .common import exchange, page_count, redact

BATCH_POLL_TIMEOUT_SECONDS = 900
VISION_PAGE_CREDIT_WEIGHT = 7


def _page_and_credit_meta(payload: dict, pdf: Path, mode: str) -> dict:
    page_routing = payload.get("page_routing") or []
    if page_routing:
        n_pages = len(page_routing)
        vision_pages = sum(1 for page in page_routing if page.get("tier") == "vision")
    else:
        n_pages = page_count(pdf)
        vision_pages = 0
    credits = payload.get("credits_charged")
    if credits is None:
        fast_pages = n_pages - vision_pages
        credits = fast_pages + vision_pages * VISION_PAGE_CREDIT_WEIGHT if mode != "fast" else n_pages
    return {"n_pages": n_pages or None, "vision_pages": vision_pages or None, "credits": credits}


def parse(pdf: Path, settings: dict) -> tuple[str, dict]:
    import httpx

    from ..llm_client import load_environment

    load_environment()
    base_url = os.environ.get("TRUEMARKDOWN_API_URL")
    api_key = os.environ.get("TRUEMARKDOWN_API_KEY")
    if not base_url or not api_key:
        raise RuntimeError("TRUEMARKDOWN_API_URL and TRUEMARKDOWN_API_KEY are required for truemarkdown")

    mode = settings["mode"]
    base = base_url.rstrip("/")
    headers = {"X-API-Key": api_key}
    data = {"mode": mode} if mode != "fast" else {}
    pdf_bytes = pdf.read_bytes()

    with httpx.Client(timeout=1800) as client:
        response = client.post(base + "/convert", headers=headers, data=data,
                               files={"file": (pdf.name, pdf_bytes, "application/pdf")})
        if response.status_code == 400 and mode != "fast":
            try:
                detail = response.json()
            except ValueError:
                detail = {}
            if detail.get("code") == "sync_page_limit_exceeded":
                return _parse_via_batch(client, base, headers, pdf, pdf_bytes, mode)
        if response.status_code >= 400:
            raise VendorError(f"truemarkdown ({mode}) {response.status_code}: {response.text[:400]}",
                              status=response.status_code, arm=f"truemarkdown-{mode}")
        payload = response.json()
        markdown = payload.get("markdown") or ""
        meta = {
            "mode": payload.get("mode", mode),
            "converter_version": payload.get("converter_version"),
            "server_timing": response.headers.get("server-timing"),
            "parsed_at": datetime.now(timezone.utc).isoformat(),
            **_page_and_credit_meta(payload, pdf, mode),
        }
        meta["io"] = exchange(
            {"method": "POST", "url": base + "/convert", "headers": redact(headers), "data": data,
             "files": {"file": pdf.name}},
            {"status": response.status_code, "headers": dict(response.headers),
             "body": {**payload, "markdown": f"<{len(markdown)} chars of markdown>"}},
        )
    return markdown, meta


def _parse_via_batch(client, base: str, headers: dict, pdf: Path, pdf_bytes: bytes,
                     mode: str) -> tuple[str, dict]:
    submit = client.post(base + "/convert/batch", headers=headers, data={"mode": mode},
                         files={"files": (pdf.name, pdf_bytes, "application/pdf")})
    if submit.status_code >= 400:
        raise VendorError(f"truemarkdown ({mode}) convert/batch {submit.status_code}: "
                          f"{submit.text[:400]}", status=submit.status_code,
                          arm=f"truemarkdown-{mode}")
    job_id = submit.json()["job_id"]

    deadline = time.monotonic() + BATCH_POLL_TIMEOUT_SECONDS
    delay = 0.5
    status_body = None
    while time.monotonic() < deadline:
        poll = client.get(f"{base}/jobs/{job_id}", headers=headers)
        if poll.status_code >= 400:
            raise VendorError(f"truemarkdown ({mode}) jobs/{job_id} {poll.status_code}: "
                              f"{poll.text[:400]}", status=poll.status_code,
                              arm=f"truemarkdown-{mode}")
        status_body = poll.json()
        if status_body.get("status") == "failed":
            raise VendorError(f"truemarkdown ({mode}) batch job {job_id} failed: "
                              f"{str(status_body)[:300]}", arm=f"truemarkdown-{mode}")
        if status_body.get("status") == "done":
            break
        time.sleep(delay)
        delay = min(delay * 1.3, 3)
    else:
        raise VendorError(f"truemarkdown ({mode}) batch job {job_id} timed out after "
                          f"{BATCH_POLL_TIMEOUT_SECONDS}s", arm=f"truemarkdown-{mode}")

    result = client.get(f"{base}/jobs/{job_id}/result", headers=headers)
    if result.status_code >= 400:
        raise VendorError(f"truemarkdown ({mode}) jobs/{job_id}/result {result.status_code}: "
                          f"{result.text[:400]}", status=result.status_code,
                          arm=f"truemarkdown-{mode}")
    with zipfile.ZipFile(io.BytesIO(result.content)) as archive:
        rows = json.loads(archive.read("_batch_report.json"))
        row = next((r for r in rows if r.get("filename") == pdf.name), rows[0] if rows else {})
        if row.get("status") != "ok":
            raise VendorError(f"truemarkdown ({mode}) batch conversion failed: "
                              f"{str(row)[:300]}", arm=f"truemarkdown-{mode}")
        markdown = archive.read(pdf.name + ".md").decode("utf-8", errors="replace")

    meta = {
        "mode": row.get("conversion_mode", mode),
        "converter_version": row.get("converter_version"),
        "via_batch": True,
        "parsed_at": datetime.now(timezone.utc).isoformat(),
        **_page_and_credit_meta(row, pdf, mode),
    }
    meta["io"] = exchange(
        {"method": "POST", "url": f"{base}/convert/batch -> jobs/{job_id}",
         "headers": redact(headers), "data": {"mode": mode}, "files": {"files": pdf.name}},
        {"status": result.status_code, "job_status": status_body,
         "body": {**row, "markdown": f"<{len(markdown)} chars of markdown>"}},
    )
    return markdown, meta
