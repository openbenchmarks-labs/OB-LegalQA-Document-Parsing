"""PDF Craft Transform API over HTTP: create, upload, launch, poll, download ZIP.

API base URL and conversion parameters come from tools/pdfcraft.yaml; credentials
come from PDF_CRAFT_API_KEY (or PDFCRAFT_API_KEY) in the environment.

Docs: https://pdfcraft.ai/docs/getting-started/overview/
OpenAPI: https://pdfcraft.ai/openapi.json
"""
from __future__ import annotations

import io
import os
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlparse

from ..vendor_errors import VendorError, classify, retry_after
from .common import exchange, page_count, redact

POLL_SECONDS = 5
MAX_WAIT = 1800
POLL_FAILURES = 5
MAX_LAUNCH_CONCURRENCY_RETRIES = 6
ARM_LABEL = "pdfcraft"


def _require_https(url: str, label: str) -> str:
    parsed = urlparse(url) if isinstance(url, str) else None
    if not parsed or parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
        raise RuntimeError(f"{ARM_LABEL} returned invalid HTTPS {label} url")
    return url


def _extract_markdown(zip_bytes: bytes) -> str:
    """Markdown output from PDF Craft is a ZIP archive containing .md files and assets."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        md_entries = sorted(
            info for info in archive.infolist()
            if not info.is_dir()
            and info.filename.lower().endswith(".md")
            and not info.filename.startswith("__MACOSX/")
        )
        if not md_entries:
            names = [info.filename for info in archive.infolist()][:10]
            raise RuntimeError(f"{ARM_LABEL} ZIP archive contained no .md files; entries={names}")
        parts = [
            archive.read(info).decode("utf-8", errors="replace").strip()
            for info in md_entries
        ]
    markdown = "\n\n".join(part for part in parts if part)
    if not markdown:
        raise RuntimeError(f"{ARM_LABEL} returned empty markdown inside ZIP archive")
    return markdown


def _error_detail(response) -> tuple[str | None, str]:
    try:
        body = response.json()
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            return err.get("code"), str(err.get("message") or response.text[:300])
    except ValueError:
        pass
    return None, response.text[:300]


def parse(pdf: Path, settings: dict) -> tuple[str, dict]:
    """Run one PDF -> Markdown conversion via the hosted PDF Craft Transform API."""
    import httpx

    from ..llm_client import load_environment

    load_environment()
    api_key = (os.environ.get("PDF_CRAFT_API_KEY") or os.environ.get("PDFCRAFT_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("PDF_CRAFT_API_KEY is required for pdfcraft")

    base = settings["base_url"].rstrip("/")
    output_format = settings.get("output_format", "markdown")
    refinement = settings.get("refinement", "disabled")
    api_headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }
    launch_payload = {
        "output_format": output_format,
        "refinement": refinement,
    }

    with (
        httpx.Client(timeout=120, follow_redirects=False) as api_client,
        httpx.Client(timeout=300, follow_redirects=False) as storage_client,
    ):
        # 1. Create transform task
        create_resp = api_client.post(
            f"{base}/transforms",
            headers=api_headers,
            json={"input_format": "pdf", "input_filename": pdf.name},
        )
        if create_resp.status_code >= 400:
            code, msg = _error_detail(create_resp)
            raise VendorError(
                f"{ARM_LABEL} create {create_resp.status_code} ({code or 'error'}): {msg}",
                status=create_resp.status_code, arm=ARM_LABEL,
            )
        created = create_resp.json()
        task_id = created.get("uuid")
        if not isinstance(task_id, str) or not task_id:
            raise RuntimeError(f"{ARM_LABEL} create returned no uuid: {str(created)[:300]}")
        task_url = f"{base}/transforms/{quote(task_id, safe='')}"

        # 2. Request signed upload URL and PUT PDF bytes directly without API credentials
        upload_resp = api_client.get(f"{task_url}/upload-urls", headers=api_headers)
        if upload_resp.status_code >= 400:
            code, msg = _error_detail(upload_resp)
            raise VendorError(
                f"{ARM_LABEL} upload-urls {upload_resp.status_code} ({code or 'error'}): {msg}",
                status=upload_resp.status_code, arm=ARM_LABEL,
            )
        upload_info = upload_resp.json()
        put_url = _require_https(upload_info.get("put_url", ""), "upload")
        put_headers = upload_info.get("headers") or {}
        if not isinstance(put_headers, dict) or any(k.lower() == "authorization" for k in put_headers):
            raise RuntimeError(f"{ARM_LABEL} returned invalid signed upload headers")

        put_resp = storage_client.put(put_url, headers=put_headers, content=pdf.read_bytes())
        if put_resp.status_code >= 400:
            raise VendorError(
                f"{ARM_LABEL} storage upload {put_resp.status_code}: {put_resp.text[:300]}",
                status=put_resp.status_code, arm=ARM_LABEL,
            )

        # 3. Launch conversion (API allows at most 3 concurrent running transforms per user)
        launched = None
        for attempt in range(1, MAX_LAUNCH_CONCURRENCY_RETRIES + 1):
            launch_resp = api_client.post(
                f"{task_url}/launch", headers=api_headers, json=launch_payload,
            )
            if launch_resp.status_code < 400:
                launched = launch_resp.json()
                break
            code, msg = _error_detail(launch_resp)
            if launch_resp.status_code == 409 and code == "TRANSFORM_CONCURRENCY_LIMIT" and attempt < MAX_LAUNCH_CONCURRENCY_RETRIES:
                time.sleep(min(60, POLL_SECONDS * attempt))
                continue
            raise VendorError(
                f"{ARM_LABEL} launch {launch_resp.status_code} ({code or 'error'}): {msg}",
                status=launch_resp.status_code, arm=ARM_LABEL,
            )

        # 4. Poll until terminal state (do not resubmit on transient poll failures)
        deadline = time.time() + MAX_WAIT
        polls: list[dict] = []
        failed_in_a_row = 0
        wait = POLL_SECONDS
        final: dict = {}
        while True:
            time.sleep(wait)
            wait = POLL_SECONDS
            try:
                poll_resp = api_client.get(task_url, headers=api_headers)
                if poll_resp.status_code >= 400:
                    code, msg = _error_detail(poll_resp)
                    raise VendorError(
                        f"{ARM_LABEL} poll {poll_resp.status_code} ({code or 'error'}): {msg}",
                        status=poll_resp.status_code, arm=ARM_LABEL,
                    )
                polled = poll_resp.json()
            except Exception as exc:  # noqa: BLE001 - classified immediately below
                status, verdict = classify(exc)
                failed_in_a_row += 1
                polls.append({
                    "n": len(polls) + 1,
                    "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                    "http_status": status,
                })
                if verdict == "fatal":
                    raise
                if failed_in_a_row >= POLL_FAILURES or time.time() > deadline:
                    raise VendorError(
                        f"{ARM_LABEL} poll failed {failed_in_a_row} times in a row: {exc}",
                        status=status, arm=ARM_LABEL,
                    ) from exc
                wait = retry_after(exc, failed_in_a_row)
                continue

            failed_in_a_row = 0
            task_status = polled.get("status")
            polls.append({"n": len(polls) + 1, "status": task_status})
            if task_status == "succeeded":
                final = polled
                break
            if task_status in {"failed", "cancelled"}:
                err = polled.get("error") or {}
                raise VendorError(
                    f"{ARM_LABEL} {task_status}: {err.get('code', 'unknown')} {err.get('message', '')}".strip(),
                    arm=ARM_LABEL,
                )
            if time.time() > deadline:
                raise VendorError(f"{ARM_LABEL} timed out after {MAX_WAIT}s", arm=ARM_LABEL)

        # 5. Fetch signed download URL and unpack Markdown ZIP without API credentials
        dl_meta_resp = api_client.get(f"{task_url}/download-urls", headers=api_headers)
        if dl_meta_resp.status_code >= 400:
            code, msg = _error_detail(dl_meta_resp)
            raise VendorError(
                f"{ARM_LABEL} download-urls {dl_meta_resp.status_code} ({code or 'error'}): {msg}",
                status=dl_meta_resp.status_code, arm=ARM_LABEL,
            )
        get_url = _require_https(dl_meta_resp.json().get("get_url", ""), "download")
        archive_resp = storage_client.get(get_url)
        if archive_resp.status_code >= 400:
            raise VendorError(
                f"{ARM_LABEL} download {archive_resp.status_code}: {archive_resp.text[:300]}",
                status=archive_resp.status_code, arm=ARM_LABEL,
            )

    markdown = _extract_markdown(archive_resp.content)
    stats = final.get("statistics") or {}
    n_pages = stats.get("processed_pages") or page_count(pdf)

    meta = {
        "task_id": task_id,
        "refinement": refinement,
        "n_pages": n_pages,
        "parsed_at": datetime.now(timezone.utc).isoformat(),
    }
    meta["io"] = exchange(
        {
            "create": {"method": "POST", "url": f"{base}/transforms",
                       "headers": redact(api_headers),
                       "json": {"input_format": "pdf", "input_filename": pdf.name}},
            "launch": {"method": "POST", "url": f"{task_url}/launch",
                       "headers": redact(api_headers), "json": launch_payload},
            "poll": {"method": "GET", "url": task_url,
                     "headers": redact(api_headers), "every_seconds": POLL_SECONDS},
        },
        {
            "create": {"status": create_resp.status_code, "body": created},
            "launch": {"body": launched},
            "polls": polls,
            "final": final,
            "markdown": f"<{len(markdown)} chars extracted from ZIP>",
        },
    )
    return markdown, meta
